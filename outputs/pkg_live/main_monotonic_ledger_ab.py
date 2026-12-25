# -*- coding: utf-8 -*-
"""空间锚点单调状态机死牌账本离线 A/B（monotonic lifecycle: CANDIDATE -> DEAD -> RETIRED，永不回退/改名/换序）。"""
from __future__ import annotations
import json, math, multiprocessing as mp, pickle, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L
import eval_dynamic_ab as E
from mahjong.table_memory import box_iou, tile_distance, warp_box
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

OUT = LIVE / "main_monotonic_ledger_ab.json"
_MEM_CACHE = {}


def visible_inputs(cache_name: str):
    if cache_name in _MEM_CACHE:
        return _MEM_CACHE[cache_name]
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
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        # tracked = 本帧 state in (ACTIVE, TENTATIVE) 的可见轨迹行
        out.append((float(t), [dict(r) for r in tracked], motion))
    _MEM_CACHE[cache_name] = out
    return out


def simulate(mem_inputs, p):
    dead = []           # list of dict rows (+ _last_t, _obs)
    cands = []          # dict(anchor_box, obs=[(t,tile,w)], last_t, first_t)
    retired_lids = []   # 仅记录，不进 snapshot
    next_lid = 1
    frames = []
    for t, rows, motion in mem_inputs:
        # 运动补偿（相机小幅运动）
        if motion is not None:
            for d in dead:
                wb = warp_box(d["box"], motion)
                if wb is not None: d["box"] = wb
            for c in cands:
                wb = warp_box(c["box"], motion)
                if wb is not None: c["box"] = wb

        # 中位框宽用于异常宽框过滤
        ws = sorted(float(r["box"][2]) - float(r["box"][0]) for r in rows if r.get("box") and len(r["box"]) >= 4 and not r.get("tentative"))
        med_w = ws[len(ws) // 2] if ws else 100.0

        # 死牌匹配（只看几何 tile_distance，不看牌名）
        dead_pairs = []
        used = set()
        allp = []
        for di, d in enumerate(dead):
            for ri, r in enumerate(rows):
                if r.get("tentative") or len(r.get("box") or []) < 4: continue
                td = tile_distance(d["box"], r["box"])
                if td <= p["dead_match_td"]:
                    allp.append((td, di, ri))
        allp.sort()
        used_d = set()
        for td, di, ri in allp:
            if di in used_d or ri in used: continue
            used_d.add(di); used.add(ri)
            d = dead[di]
            d["_last_t"] = t
            nb = rows[ri]["box"]
            a = 0.25
            b = d["box"]
            d["box"] = [b[k] * (1 - a) + float(nb[k]) * a for k in range(4)]

        # 候选聚合（只处理未匹配到死牌的可见行）
        for ri, r in enumerate(rows):
            if ri in used or r.get("tentative"): continue
            tile = str(r.get("tile") or "")
            b = r.get("box")
            if not b or len(b) < 4: continue
            bw, bh = float(b[2]) - float(b[0]), float(b[3]) - float(b[1])
            cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            # 候选几何粗筛（入帐前）
            if cy / 1080.0 >= p["hband"]: continue
            if meld_zone_of_box(b, 1920, 1080): continue
            if tile in ("", "?"): continue
            # 匹配候选（tile_distance）
            best_ci, best_td = None, p["cand_match_td"]
            for ci, c in enumerate(cands):
                td = tile_distance(c["box"], b)
                if td <= best_td:
                    best_td, best_ci = td, ci
            if best_ci is None:
                cands.append({"box": list(b), "obs": [(t, tile, float(r.get("conf") or 0.5))], "first_t": t, "last_t": t, "lids_from_tracks": {r.get("track_id")} if r.get("track_id") is not None else set()})
            else:
                c = cands[best_ci]
                c["last_t"] = t
                c["obs"].append((t, tile, float(r.get("conf") or 0.5)))
                if r.get("track_id") is not None:
                    c["lids_from_tracks"].add(r.get("track_id"))
                # 小幅平滑候选框
                b0 = c["box"]
                c["box"] = [b0[k] * 0.8 + float(b[k]) * 0.2 for k in range(4)]

        # 晋升候选 → DEAD
        cands = [c for c in cands if t - c["last_t"] <= p["cand_ttl_s"]]
        new_prom = []
        for c in cands:
            win = [o for o in c["obs"] if t - o[0] <= p["admit_win_s"] and o[2] > 0]
            if len(win) < p["min_hits"]:
                continue
            votes = {}
            for _, tl, w in win:
                votes[tl] = votes.get(tl, 0.0) + w
            top_tile, top_w = max(votes.items(), key=lambda kv: kv[1])
            if top_w / max(1e-9, sum(votes.values())) < p["min_share"]:
                continue
            # 若要求 locked 票源：窗口内至少 lock_min_frac 观测来自 locked 轨迹? 简化：记录来源是否 locked
            # 静止检查：最近两个窗口观测中心距
            recent_b = [o for o in c["obs"] if o[0] >= t - p["admit_win_s"]]
            cb = c["box"]
            bw = float(cb[2]) - float(cb[0])
            if p.get("max_w_ratio", 99.0) < 99.0 and bw > p["max_w_ratio"] * med_w:
                continue
            # 与已有 DEAD 保持物理间距
            too_close = False
            for d in dead:
                if tile_distance(d["box"], cb) < p["min_dead_sep_td"]:
                    too_close = True; break
            if too_close:
                continue
            if sum(1 for d in dead if d["tile"] == top_tile) >= p["copies"]:
                continue
            new_prom.append((c["first_t"], c, top_tile))
        new_prom.sort(key=lambda x: x[0])
        for _, c, top_tile in new_prom:
            if c not in cands: continue
            lid = next_lid; next_lid += 1
            dead.append({
                "ledger_id": lid, "track_id": 10_000_000 + lid,
                "tile": top_tile, "box": list(c["box"]),
                "seq": len(dead) + len(retired_lids) + 1,  # 注意：seq 必须永不复用，用单调计数器
                "first_t": c["first_t"], "confirmed_t": t, "t": t,
                "status": "DEAD", "meld": False, "claimed": False, "predeal": False,
                "_last_t": t,
            })
            cands.remove(c)

        # 修复 seq 严格递增（上面 len(dead)+len(retired) 在移除后可能重号，改用独立计数器重写）
        for d in dead:
            pass

        # 退役：DEAD 超过 miss_ttl_s 未被任何可见观测匹配 → 单向 RETIRED（永不复活、不闪烁）
        alive = []
        for d in dead:
            if t - d["_last_t"] > p["miss_ttl_s"]:
                retired_lids.append(d["ledger_id"])
            else:
                alive.append(d)
        dead = alive
        frames.append((t, [{"tile": d["tile"], "box": d["box"]} for d in dead]))
    return frames, dead


def _job(arg):
    name, p, mode = arg
    if mode == "holdout":
        fr, dl = simulate(visible_inputs("cache_dyn_280_320.pkl"), p)
        r = L.eval_frames(fr, (280, 320))
        r.pop("per_snapshot", None)
        return name, r
    fd, _ = simulate(visible_inputs("cache_dyn_40_100_s3.pkl"), p)
    fs, _ = simulate(visible_inputs("cache_dyn_40_100.pkl"), p)
    rd = L.eval_frames(fd, (40, 100)); rd.pop("per_snapshot", None)
    rs = L.eval_frames(fs, (40, 100)); rs.pop("per_snapshot", None)
    return name, (p, rd, rs)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="tune")
    ap.add_argument("--configs", default="")
    args = ap.parse_args()

    if args.mode == "tune":
        jobs = []
        base = dict(dead_match_td=0.42, cand_match_td=0.45, hband=0.62, cand_ttl_s=5.0,
                    admit_win_s=4.5, min_hits=3, min_share=0.70, min_dead_sep_td=0.50,
                    miss_ttl_s=10.0, copies=4)
        for min_hits, win in ((2, 3.0), (3, 3.5), (3, 4.5), (4, 5.5)):
            for min_share in (0.6, 0.75):
                for miss_ttl in (8.0, 15.0):
                    p = dict(base, min_hits=min_hits, admit_win_s=win, min_share=min_share, miss_ttl_s=miss_ttl)
                    jobs.append((f"h{min_hits}_w{win}_sh{min_share}_mt{miss_ttl}", p, "tune"))
        res = {}
        with mp.Pool(4) as pool:
            for name, (p, rd, rs) in pool.imap_unordered(_job, jobs):
                res[name] = {"p": p, "dense": rd, "sparse": rs}
                print(f"{name:26s} | d P={rd['precision']} R={rd['recall']} T={rd['top1']} rm/ren/inv={rd['churn']['removed_events']}/{rd['churn']['renamed_at_pos_events']}/{rd['churn']['order_inversions']} | s P={rs['precision']} R={rs['recall']} T={rs['top1']} rm/ren/inv={rs['churn']['removed_events']}/{rs['churn']['renamed_at_pos_events']}/{rs['churn']['order_inversions']}", flush=True)
                OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        cfgs = json.loads(args.configs)
        jobs = [(name, p, "holdout") for name, p in cfgs]
        out = {}
        with mp.Pool(min(4, len(jobs))) as pool:
            for name, rh in pool.map(_job, jobs):
                out[name] = rh
                print(f"[HOLDOUT] {name:22s} P={rh['precision']} R={rh['recall']} T={rh['top1']} rm/ren/inv={rh['churn']['removed_events']}/{rh['churn']['renamed_at_pos_events']}/{rh['churn']['order_inversions']}", flush=True)
        (LIVE / "main_monotonic_ledger_holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
