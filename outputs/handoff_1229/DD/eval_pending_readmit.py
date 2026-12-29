# -*- coding: utf-8 -*-
"""DD 离线评估：pending_association 超时回填候选（纯 pkl 缓存，禁读留出、禁 1x、不占 CPU 槽）。

链路 = 生产默认视图基线（与主线 R4 逐位一致：稠密 P0.8645/R0.8196、稀疏 P0.7717/R0.6514）：
  E.make_memory(row_box_mode=current, refresh_moved=True, strong_refresh=True, conf .90/.97)
  → update(fast=False) → history_rows → _drop_stale_occluded_history(8)
  → filter_dead_history_rows(hide_occluded=True) → _filter_hand_band_history → apply_fp_filter
回填注入：每帧 update 前对仍 pending 的轨迹跑 pending_readmit_plan / apply_readmit（只清标志）。

指标：L.eval_frames(P/R/Top1/correct/churn) + 直接漏口(pending-attributable GT-missing)
+ 双身份(GT 被 ≥2 条账本行覆盖) + 消失/重现(track_id 进出账本) + COORD_paired 配对 Δ(dedup/raw m45)。
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "mainline_1228")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
from mahjong.dd_pending_readmit_cand import RECOMMENDED_CONFIG, apply_readmit, pending_readmit_plan  # noqa: E402

PKG = ROOT / "outputs" / "pkg_live"
OUT = HERE.parent
CACHES = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_40_100.pkl"}
SEG = (40.0, 100.0)
MATCH_PX = 45.0
SWEEP = [0, 2, 3, 4, 5]   # 0 = 基线（禁用）


def _cc(box):
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


def replay(cache_name: str, cfg: dict):
    items = pickle.loads((PKG / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    enable = float(cfg.get("readmit_s", 0) or 0) > 0.0
    pending_since: dict[int, float] = {}
    readmit_total = 0
    readmit_events: list[dict] = []
    frames: list[tuple[float, list[dict]]] = []
    pending_at: list[tuple[float, dict[int, list]]] = []
    tid_seq: list[set] = []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        if enable:
            trs = list(mem._tracks.values())
            plan = pending_readmit_plan(
                trs, t, pending_since=pending_since,
                readmit_s=float(cfg["readmit_s"]), min_hits=int(cfg.get("min_hits", RECOMMENDED_CONFIG["min_hits"])),
                cover_tiles=float(cfg.get("cover_tiles", RECOMMENDED_CONFIG["cover_tiles"])),
                max_per_frame=int(cfg.get("max_per_frame", 0)),
                require_observed=bool(cfg.get("require_observed", RECOMMENDED_CONFIG["require_observed"])),
            )
            if plan["readmit"]:
                n = apply_readmit(trs, plan["readmit"])
                readmit_total += n
                for tid in plan["readmit"]:
                    readmit_events.append({"t": round(t, 3), "tid": int(tid)})
                    pending_since.pop(int(tid), None)
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        for tr in mem._tracks.values():
            if tr.pending_association:
                pending_since.setdefault(int(tr.track_id), t)
            else:
                pending_since.pop(int(tr.track_id), None)

        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h1 = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        hd = filter_dead_history_rows(h1, hide_occluded=True)
        hb = _filter_hand_band_history(hd, [], 1920, 1080)
        fp = apply_fp_filter(hb, now_t=t, tracks=all_tr)
        led = [{"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
               for r in fp if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
        frames.append((t, led))
        pending_at.append((t, {int(tr.track_id): list(tr.box) for tr in mem._tracks.values() if tr.pending_association}))
        tid_seq.append({int(r["track_id"]) for r in led if r.get("track_id") is not None})
    return {"frames": frames, "pending_at": pending_at, "readmit_total": readmit_total,
            "readmit_events": readmit_events, "tid_seq": tid_seq}


def leak_and_dual(rep: dict) -> dict:
    """逐 GT 快照：pending-attributable 漏口 + 双身份（同一 GT 被 ≥2 账本行覆盖）。"""
    snaps = L.gt_snapshots()
    frames = rep["frames"]
    pend_by_t = {round(t, 4): p for t, p in rep["pending_at"]}
    tkeys = sorted(pend_by_t)
    leak = 0
    dual = 0
    leak_cases = []
    for tg, glist in sorted(snaps.items()):
        if not (SEG[0] - L.TOL_S <= tg <= SEG[1] + L.TOL_S) or not frames:
            continue
        ft, led = min(frames, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        pk = min(tkeys, key=lambda x: abs(x - ft)) if tkeys else None
        pend = pend_by_t.get(pk, {}) if pk is not None else {}
        # 每条账本行匹配到最近未用 GT
        used_led = set()
        gt_hits: dict[int, list[int]] = {}
        for li, p in enumerate(led):
            px, py = _cc(p["box"])
            bj, bd = None, MATCH_PX
            for j, g in enumerate(glist):
                d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
                if d <= bd:
                    bd, bj = d, j
            if bj is not None:
                gt_hits.setdefault(bj, []).append(li)
                used_led.add(li)
        for j, g in enumerate(glist):
            hits = gt_hits.get(j, [])
            if len(hits) >= 2:
                dual += 1
            if hits:
                # 已匹配：若某条命中行牌名对，则非漏口
                if any(str(led[li]["tile"]) == str(g["tile"]) for li in hits):
                    continue
            # 未正确匹配（missing 或错名）→ 看是否有 pending 轨迹落在 45px 内
            gx, gy = float(g["cx"]), float(g["cy"])
            near_pend = [tid for tid, b in pend.items()
                         if len(b) >= 4 and math.hypot(_cc(b)[0] - gx, _cc(b)[1] - gy) <= MATCH_PX]
            if near_pend:
                leak += 1
                if len(leak_cases) < 40:
                    leak_cases.append({"t": round(tg, 3), "gt": str(g["tile"]), "pending_tids": near_pend[:4]})
    return {"pending_leak": leak, "dual_identity": dual, "leak_cases": leak_cases}


def disappear_reappear(rep: dict) -> dict:
    seq = rep["tid_seq"]
    seen = set()
    dis = reap = 0
    prev = None
    for s in seq:
        if prev is not None:
            dis += len(prev - s)
            reap += len(s - prev)
        seen |= s
        prev = s
    return {"disappear": dis, "reappear": reap, "unique_tids": len(seen)}


def metrics(rep: dict) -> dict:
    m = L.eval_frames(rep["frames"], SEG)
    ch = m["churn"]
    lr = leak_and_dual(rep)
    dr = disappear_reappear(rep)
    return {"P": m["precision"], "R": m["recall"], "Top1": m["top1"], "pos_R": m["pos_recall"],
            "correct": m["correct"], "pred": m["pred_rows"], "gt": m["gt_rows"], "snaps": m["snap_times"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
            "pending_leak": lr["pending_leak"], "dual_identity": lr["dual_identity"],
            "disappear": dr["disappear"], "reappear": dr["reappear"], "unique_tids": dr["unique_tids"],
            "readmit_total": rep["readmit_total"], "leak_cases": lr["leak_cases"][:20]}


def main():
    t0 = time.time()
    result: dict = {"seg": list(SEG), "sweep_S": SWEEP, "base_cfg": RECOMMENDED_CONFIG, "caches": {}}
    for name, cache in CACHES.items():
        reps: dict[int, dict] = {}
        mets: dict[int, dict] = {}
        for S in SWEEP:
            cfg = {"readmit_s": S}
            reps[S] = replay(cache, cfg)
            mets[S] = metrics(reps[S])
            print(f"[{name} S={S}] P={mets[S]['P']:.4f} R={mets[S]['R']:.4f} Top1={mets[S]['Top1']:.4f} "
                  f"correct={mets[S]['correct']}/{mets[S]['gt']} churn={mets[S]['churn']} "
                  f"leak={mets[S]['pending_leak']} dual={mets[S]['dual_identity']} "
                  f"dis/ap={mets[S]['disappear']}/{mets[S]['reappear']} readmit={mets[S]['readmit_total']}", flush=True)
        # 配对 vs 基线(S=0)
        for S in SWEEP:
            if S == 0:
                continue
            comp = CE.compare_arms(reps[0]["frames"], reps[S]["frames"], seg=SEG)
            d = comp["paired"]["dedup_gt"]["m45"]["delta"]
            dr = comp["paired"]["raw_gt"]["m45"]["delta"]
            mets[S]["paired_vs_base"] = {
                "n_common_snaps": comp["n_common_snaps"],
                "dedup_dP_pp": d["dP_pp"], "dedup_dR_pp": d["dR_pp"], "dedup_dTop1_pp": d["dTop1_pp"],
                "raw_dP_pp": dr["dP_pp"], "raw_dR_pp": dr["dR_pp"], "raw_dTop1_pp": dr["dTop1_pp"],
            }
            # fixed/broken（净增正确）
            fb = _fixed_broken(reps[0]["frames"], reps[S]["frames"])
            mets[S]["fixed_broken"] = fb
            print(f"[{name} S={S}] paired dedup dP={d['dP_pp']} dR={d['dR_pp']} dTop1={d['dTop1_pp']} "
                  f"raw dP={dr['dP_pp']} dR={dr['dR_pp']} fixed/broken={fb}", flush=True)
        result["caches"][name] = {"cache": cache, "metrics_by_S": {str(k): v for k, v in mets.items()}}
    result["elapsed_s"] = round(time.time() - t0, 1)
    (OUT / "pending_readmit_offline.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved pending_readmit_offline.json", flush=True)


def _fixed_broken(base_frames, cand_frames):
    """共同 GT 快照上：基线错/缺→候选对 = fixed；基线对→候选错/缺 = broken。"""
    snaps = L.gt_snapshots()

    def status(frames):
        out = {}
        for tg, glist in sorted(snaps.items()):
            if not (SEG[0] - L.TOL_S <= tg <= SEG[1] + L.TOL_S) or not frames:
                continue
            ft, led = min(frames, key=lambda x: abs(x[0] - tg))
            if abs(ft - tg) > L.TOL_S:
                continue
            used = set()
            for j, g in enumerate(glist):
                gx, gy = float(g["cx"]), float(g["cy"])
                bj, bd = None, MATCH_PX
                for li, p in enumerate(led):
                    if li in used:
                        continue
                    d = math.hypot(_cc(p["box"])[0] - gx, _cc(p["box"])[1] - gy)
                    if d <= bd:
                        bd, bj = d, li
                if bj is None:
                    out[(round(tg, 3), j)] = "missing"
                else:
                    used.add(bj)
                    out[(round(tg, 3), j)] = "correct" if str(led[bj]["tile"]) == str(g["tile"]) else "wrong"
        return out

    b, c = status(base_frames), status(cand_frames)
    fixed = broken = 0
    for k, bs in b.items():
        cs = c.get(k, "missing")
        if bs != "correct" and cs == "correct":
            fixed += 1
        elif bs == "correct" and cs != "correct":
            broken += 1
    return {"fixed": fixed, "broken": broken, "net": fixed - broken}


if __name__ == "__main__":
    main()
