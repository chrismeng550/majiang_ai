# -*- coding: utf-8 -*-
"""防抖迟滞 + 槽位锚点死牌视图（包在生产 table_history 候选外的显示层稳定器）离线 A/B。

与「只增不删死牌账本」的区别：
  - 有入列表迟滞（连续/窗口内出现 K 次才显示 → 挡一次性幽灵）；
  - 有退出迟滞（连续 miss 达 exit_s 秒才退役 → 手遮挡几帧不摘牌；一旦退役或超 TTL 退役不回弹振荡）；
  - 槽位入列表后 label 固定（不改名，user_fix 除外），位置只在锚点 ±max_drift_px 内微调（不跟漂移轨迹乱跑）；
  - 槽位显示顺序 = 首次进入列表顺序（只追加），不随 first_t/seq 变化而重排 → 顺序逆序恒为 0。
"""
from __future__ import annotations
import json, math, multiprocessing as mp, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L
import eval_dynamic_ab as E
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.table_memory import box_iou, tile_distance, warp_box
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

OUT = LIVE / "main_hysteresis_view_ab.json"


def extract_baseline_cands(cache_name: str):
    """每帧生产 table_history 候选（与 L.baseline_frames 完全同源）+ 对应完整字段行。"""
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    out = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        cands = []
        for r in h:
            if r.get("meld") or r.get("claimed") or r.get("predeal"):
                continue
            tile = str(r.get("tile") or "")
            b = r.get("box") or []
            if tile in ("", "?") or len(b) < 4 or meld_zone_of_box(b, 1920, 1080):
                continue
            cands.append({
                "track_id": r.get("track_id"), "tile": tile,
                "box": [float(v) for v in b],
                "locked": bool(r.get("locked")),
                "first_t": float(r.get("first_t") or t),
                "seq": int(r.get("seq") or 0),
                "track_state": str(r.get("track_state") or ""),
            })
        out.append((float(t), cands))
    return out


def simulate(cand_frames, p):
    slots = []          # 当前显示的槽位
    tombstones = set()  # 已退役过的 (round(cx/15), round(cy/15)) 或位置短期不再立即重进（可选）
    next_seq = 1
    next_lid = 1
    ret_hist = []       # 最近退役位置（retain_s 秒内不允许同位置立刻复活建一个新槽位占同位置，可选）
    out_frames = []
    for t, cands in cand_frames:
        used = set()
        # 1) 把候选匹配到现有槽位（优先同 track_id 或最近位置；只看位置不看牌名，保死牌稳定）
        pairs = []
        for si, s in enumerate(slots):
            for ci, c in enumerate(cands):
                d = math.hypot((s["box"][0]+s["box"][2])/2 - (c["box"][0]+c["box"][2])/2,
                               (s["box"][1]+s["box"][3])/2 - (c["box"][1]+c["box"][3])/2)
                # 位置锚点中心（固定参考点 anchor）
                ax, ay = s["_ax"], s["_ay"]
                da = math.hypot(ax - (c["box"][0]+c["box"][2])/2, ay - (c["box"][1]+c["box"][3])/2)
                if da <= p["match_px"]:
                    pairs.append((da, si, ci))
        pairs.sort()
        used_s, used_c = set(), set()
        for _, si, ci in pairs:
            if si in used_s or ci in used_c: continue
            used_s.add(si); used_c.add(ci)
            s = slots[si]; c = cands[ci]
            s["_miss_t0"] = None  # 有匹配，清连续缺席计时
            s["_last_t"] = t
            # 位置在锚点 ±max_drift_px 内限幅微调（EMA）
            cx, cy = (c["box"][0]+c["box"][2])/2, (c["box"][1]+c["box"][3])/2
            ax, ay = s["_ax"], s["_ay"]
            dx, dy = cx - ax, cy - ay
            md = p["max_drift_px"]
            if math.hypot(dx, dy) > md and math.hypot(dx, dy) > 1e-6:
                k = md / math.hypot(dx, dy)
                cx, cy = ax + dx * k, ay + dy * k
            # box 宽度保持不变，中心限幅移动
            w = s["box"][2] - s["box"][0]; h = s["box"][3] - s["box"][1]
            s["box"] = [cx - w/2, cy - h/2, cx + w/2, cy + h/2]
            # 用户确认在 TableMemory 里 user_fixed 时可同步改牌
            if p.get("sync_user") and c.get("locked"):
                pass

        # 2) 候选池累计：未匹配现有槽位的候选 → 挂到 pending 槽位（未显示）
        pend = p["_pend"]  # list of dict(cx, cy, first_seen, last_seen, n_frames, tile, box)
        new_cand_idx = []
        for ci, c in enumerate(cands):
            if ci in used_c: continue
            cx, cy = (c["box"][0]+c["box"][2])/2, (c["box"][1]+c["box"][3])/2
            best_pi, bd = None, p["match_px"]
            for pi, pd in enumerate(pend):
                d = math.hypot(pd["cx"] - cx, pd["cy"] - cy)
                if d <= bd: bd, best_pi = d, pi
            if best_pi is None:
                pend.append({"cx": cx, "cy": cy, "t0": t, "last_t": t, "n": 1, "tile": c["tile"], "box": list(c["box"])})
            else:
                pd = pend[best_pi]
                pd["cx"] = pd["cx"] * 0.7 + cx * 0.3
                pd["cy"] = pd["cy"] * 0.7 + cy * 0.3
                pd["last_t"] = t; pd["n"] += 1
                if p["label_mode"] == "latest" or p["label_mode"] == "cand_latest":
                    pd["tile"] = c["tile"]

        # 晋升 pending → 正式槽位
        keep_pend = []
        for pd in pend:
            # 近期活跃度（未连续缺席超 pend_exit_s）由下面 TTL 管
            span_ok = (t - pd["t0"]) >= p["min_span_s"] or pd["n"] >= p["enter_n_fast"]
            if pd["n"] >= p["enter_min_n"] and span_ok:
                # 与已显示槽位保持最小距离
                if any(math.hypot(pd["cx"]-(s["box"][0]+s["box"][2])/2, pd["cy"]-(s["box"][1]+s["box"][3])/2) <= p["match_px"] for s in slots):
                    continue
                w = pd["box"][2] - pd["box"][0]; h = pd["box"][3] - pd["box"][1]
                slots.append({
                    "ledger_id": next_lid, "track_id": next_lid + 10_000_000,
                    "tile": pd["tile"], "box": [pd["cx"]-w/2, pd["cy"]-h/2, pd["cx"]+w/2, pd["cy"]+h/2],
                    "seq": next_seq, "first_t": pd["t0"], "t": t,
                    "status": "DEAD", "meld": False, "claimed": False, "predeal": False, "locked": True,
                    "_ax": pd["cx"], "_ay": pd["cy"], "_miss_t0": None, "_last_t": t,
                })
                next_lid += 1; next_seq += 1
            elif t - pd["last_t"] <= p["pend_ttl_s"]:
                keep_pend.append(pd)
        p["_pend"] = keep_pend

        # 3) 退役：连续缺席超过 exit_s（或超总寿命 ttl_s，若开启）→ 从显示移除且进入冷却，不回弹
        alive = []
        for s in slots:
            # 计算本帧是否匹配上了：_last_t == t 表示本帧更新过
            seen_now = abs(s["_last_t"] - t) < 1e-6
            if seen_now:
                s["_miss_t0"] = None
            else:
                if s["_miss_t0"] is None:
                    s["_miss_t0"] = t
            miss_dur = 0.0 if s["_miss_t0"] is None else (t - s["_miss_t0"])
            if miss_dur > p["exit_s"]:
                continue  # 单向退役：不进任何后续列表，不复活
            alive.append(s)
        slots = alive
        out_frames.append((t, [dict(s) for s in slots]))
    return out_frames


def run_one(p, mode="tune"):
    p = dict(p)
    p["_pend"] = []
    if mode == "holdout":
        return L.eval_frames(simulate(extract_baseline_cands("cache_dyn_280_320.pkl"), p), (280, 320))
    rd = L.eval_frames(simulate(extract_baseline_cands("cache_dyn_40_100_s3.pkl"), p), (40, 100))
    rs = L.eval_frames(simulate(extract_baseline_cands("cache_dyn_40_100.pkl"), p), (40, 100))
    rd.pop("per_snapshot", None); rs.pop("per_snapshot", None)
    return rd, rs


def _job(arg):
    name, p, mode = arg
    if mode == "holdout":
        r = run_one(p, "holdout"); r.pop("per_snapshot", None)
        return name, r
    rd, rs = run_one(p, "tune")
    return name, {"p": {k: v for k, v in p.items() if not k.startswith("_")}, "dense": rd, "sparse": rs}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="tune")
    ap.add_argument("--configs", default="")
    args = ap.parse_args()
    if args.mode == "tune":
        jobs = []
        for enter_min_n in (1, 2, 3):
            for exit_s in (1.5, 4.0, 8.0):
                p = dict(match_px=38.0, max_drift_px=18.0, enter_min_n=enter_min_n, enter_n_fast=999,
                         min_span_s=0.0, pend_ttl_s=2.0, exit_s=exit_s, label_mode="sticky")
                jobs.append((f"n{enter_min_n}_ex{exit_s}", p, "tune"))
        # 额外测 label 非 sticky（跟随候选新名字但保持槽位）对照
        for exit_s in (4.0, 8.0):
            p = dict(match_px=38.0, max_drift_px=18.0, enter_min_n=2, enter_n_fast=999, min_span_s=0.0, pend_ttl_s=2.0, exit_s=exit_s, label_mode="latest")
            jobs.append((f"lbl_latest_n2_ex{exit_s}", p, "tune"))
        res = {}
        with mp.Pool(4) as pool:
            for name, r in pool.imap_unordered(_job, jobs):
                res[name] = r
                rd, rs = r["dense"], r["sparse"]
                print(f"{name:20s} | d P={rd['precision']} R={rd['recall']} T={rd['top1']} rm/ren/inv={rd['churn']['removed_events']}/{rd['churn']['renamed_at_pos_events']}/{rd['churn']['order_inversions']} | s P={rs['precision']} R={rs['recall']} T={rs['top1']} rm/ren/inv={rs['churn']['removed_events']}/{rs['churn']['renamed_at_pos_events']}/{rs['churn']['order_inversions']}", flush=True)
                OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        cfgs = json.loads(args.configs)
        jobs = [(n, p, "holdout") for n, p in cfgs]
        out = {}
        with mp.Pool(min(4, len(jobs))) as pool:
            for name, rh in pool.map(_job, jobs):
                out[name] = rh
                print(f"[HOLDOUT] {name:20s} P={rh['precision']} R={rh['recall']} T={rh['top1']} rm/ren/inv={rh['churn']['removed_events']}/{rh['churn']['renamed_at_pos_events']}/{rh['churn']['order_inversions']}", flush=True)
        (LIVE / "main_hysteresis_holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
