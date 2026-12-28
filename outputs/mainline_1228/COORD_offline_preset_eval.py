# -*- coding: utf-8 -*-
"""协调者纯 pkl 离线验收 river_live_preset 候选（禁读留出 280_320）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "outputs" / "mainline_1228"
for p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(HERE), str(ROOT / "outputs" / "proposal_eval_1227")):
    if p not in sys.path:
        sys.path.insert(0, p)

import dead_ledger_eval_lib as L
import P1_replay_lib as P
import COORD_paired_eval as CE
from mahjong.river_ledger import apply_strict_lock_policy
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter
from mahjong.live_correct import _exclude_meldzone_ledger_rows
from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.river_live_preset import (
    RiverDisplayHold,
    install_clean_copies_fixes,
    install_surgical_label_refresh,
)

DENSE_NAME = "cache_dyn_40_100_s3.pkl"
SPARSE_NAME = "cache_dyn_40_100.pkl"


def run_chain(items, *, recheck_n=0, use_hold=False, hold_s=1.2, surgical=False, use_bowl=True):
    mem = P.make_table_memory("prod")
    apply_strict_lock_policy(mem)
    if surgical:
        install_clean_copies_fixes(mem)
        install_surgical_label_refresh(mem, enabled=True, min_cls_conf=0.85, max_anchor_shift_px=25.0)
    bowls = P.bowl_map_from_dense(P.load_cache(DENSE_NAME))
    cm = P.R.copies_map()
    from mahjong.river_ledger import BowlViewGate
    bvg = BowlViewGate()
    hold = RiverDisplayHold(hold_s=hold_s, match_px=26.0, relink_px=26.0, relink_s=12.0) if use_hold else None

    th: list = []
    u_th: list = []
    prev_t = None
    for it in items:
        t = float(it["t"])
        dt = None if prev_t is None else (t - prev_t)
        prev_t = t
        is_fast = bool(dt is not None and dt > 1.2)
        if recheck_n > 0 and not is_fast:
            ids = mem.pick_recheck_ids(t, recheck_n)
            known = mem.locked_boxes(it["motion"], exclude_ids=ids)
        else:
            known = mem.locked_boxes(it["motion"])
        rows_in, _ = P.apply_cls_policy(
            it.get("rows") or [], known, "prod_fast_exact",
            is_fast=is_fast, fast1_proxy="cls",
        )
        from mahjong.vision_gates import withhold_ghost_white_rows
        rows_c = [dict(r) for r in rows_in]
        withhold_ghost_white_rows(rows_c)
        mem.update(t, rows_c, motion=it["motion"], fast=is_fast, hand_tiles=it.get("hand") or None, hand_discard=None)

        hr = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=t, tracks=all_tr)
        h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
        excl = None
        if use_bowl:
            bb = bowls.get(str(round(t, 4)))
            if bb:
                h = bvg.filter_rows(h, bb)
                excl = bvg.exclude_circle(bb)
        if hold is not None:
            out = hold.update(h, t, motion=it["motion"], copies=cm, all_tr=all_tr, exclude_circle=excl)
        else:
            out = h
        th.append((t, out))
        u_th.append((t, P.R.unowned_of(out)))

    s = L.eval_frames(th, (40, 100))
    info = {"removed": s["churn"]["removed_events"], "renamed": s["churn"]["renamed_at_pos_events"],
            "order_inv": s["churn"]["order_inversions"], "pred": s["pred_rows"], "correct": s["correct"]}
    if hold is not None:
        info["created"] = hold.created_count
        info["relink"] = hold.relink_count
        info["bridge_emits"] = hold.bridge_emit_count
    if surgical:
        info["surgical"] = dict(mem._surgical_refresh_stats)
    return th, u_th, info


def main():
    dense = P.load_cache(DENSE_NAME)
    sparse = P.load_cache(SPARSE_NAME)
    arms_spec = {
        "base_nostab": dict(recheck_n=0, use_hold=False, surgical=False),
        "hold_1.2": dict(recheck_n=0, use_hold=True, hold_s=1.2, surgical=False),
        "hold_0.8": dict(recheck_n=0, use_hold=True, hold_s=0.8, surgical=False),
        "surg_rec2": dict(recheck_n=2, use_hold=False, surgical=True),
        "surg_rec2_hold1.2": dict(recheck_n=2, use_hold=True, hold_s=1.2, surgical=True),
        "hold1.2_rec2_only": dict(recheck_n=2, use_hold=True, hold_s=1.2, surgical=False),
    }
    seqs = [("dense0.3", dense)]
    for st, phases in ((0.9, (0.0, 0.3, 0.6)), (1.2, (0.0, 0.3, 0.6, 0.9))):
        for ph in phases:
            seqs.append((f"step{st}_ph{ph}", P.resample_with_phase(dense, st, phase_s=ph)))
    seqs.append(("native_sparse", sparse))

    out = {"by_seq": {}, "summary_vs_nostab": {}}
    for sname, items in seqs:
        res = {aname: run_chain(items, **kw) for aname, kw in arms_spec.items()}
        base_th = res["base_nostab"][0]
        base_u = res["base_nostab"][1]
        row = {}
        for aname, (th, u_th, info) in res.items():
            # 主口径：未过稳定器语义 h 原样（与 table_history 一致，stab=False 时生产直接输出 h）——用 th 评估！
            comp = CE.compare_arms(base_th, th)
            d_main = comp["paired"]["dedup_gt"]["m45"]["delta"]
            d_raw = comp["paired"]["raw_gt"]["m45"]["delta"]
            d_m30 = comp["paired"]["raw_gt"]["m30"]["delta"]
            s_raw = L.eval_frames(th, (40, 100))
            row[aname] = {
                "P": s_raw["precision"], "R": s_raw["recall"], "Top1": s_raw["top1"], "pos_R": s_raw["pos_recall"],
                "info": info,
                "paired_dedup_dP": d_main["dP_pp"], "paired_dedup_dR": d_main["dR_pp"], "paired_dedup_dTop1": d_main["dTop1_pp"],
                "paired_raw_dP": d_raw["dP_pp"], "paired_raw_dR": d_raw["dR_pp"],
                "m30_dP": d_m30["dP_pp"], "m30_dR": d_m30["dR_pp"],
                "d_removed": info["removed"] - res["base_nostab"][2]["removed"],
            }
        out["by_seq"][sname] = row
        print(f"=== {sname} ===", flush=True)
        for aname, r in row.items():
            print(f"  {aname:22s} P={r['P']:.4f} R={r['R']:.4f} Top1={r['Top1']:.4f} | dP={r['paired_dedup_dP']:+.2f} dR={r['paired_dedup_dR']:+.2f} dT1={r['paired_dedup_dTop1']:+.2f} dRemoved={r['d_removed']:+d} m30dP={r['m30_dP']:+.2f} info={r['info']}", flush=True)

    # aggregate across low-fps sequences
    for aname in arms_spec:
        lfr = [out["by_seq"][k][aname] for k in out["by_seq"] if k.startswith("step")]
        out["summary_vs_nostab"][aname] = {
            "lowfps_mean_dP": round(sum(x["paired_dedup_dP"] for x in lfr) / len(lfr), 2),
            "lowfps_mean_dR": round(sum(x["paired_dedup_dR"] for x in lfr) / len(lfr), 2),
            "lowfps_mean_dTop1": round(sum(x["paired_dedup_dTop1"] for x in lfr) / len(lfr), 2),
            "lowfps_mean_dRemoved": round(sum(x["d_removed"] for x in lfr) / len(lfr), 2),
        }
    (HERE / "COORD_offline_preset_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== LOWFPS MEAN SUMMARY ===", flush=True)
    for k, v in out["summary_vs_nostab"].items():
        print(k, v, flush=True)


if __name__ == "__main__":
    main()
