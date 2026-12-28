# -*- coding: utf-8 -*-
"""离线回放评估：手牌顶边细条过滤 + 副露守卫（meld_guard）对 P/R/Top1/churn 的影响。

只读标准缓存（40–100 稠密/稀疏、100–145 稠密），不读 280–320 留出缓存；不写用户学习库。
"""
from __future__ import annotations

import collections
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
sys.path.insert(0, str(ROOT / "outputs" / "proposal_eval_1227"))

import replay_official as R  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
from eval_stable_river import stability_metrics  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_correct import _exclude_meldzone_ledger_rows  # noqa: E402
from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.meld_guard import (  # noqa: E402
    MeldGuardState, apply_meld_guard, filter_hand_edge_slivers,
)
from mahjong.river_ledger import BowlViewGate, apply_strict_lock_policy  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402


def unowned_of(h):
    return [r for r in h if not r.get("meld") and not r.get("predeal") and not r.get("claimed")
            and str(r.get("tile") or "") not in ("", "?")
            and not (r.get("tentative") and not r.get("confirmed"))]


def run(items, cache_name, *, use_guard=False, use_sliver=False, min_hits=2, min_age_s=0.0):
    mem = R.prod_table_memory()
    apply_strict_lock_policy(mem)
    bvg = BowlViewGate()
    bowls = R.BOWL_PRE.get(cache_name, {})
    cm = R.copies_map()
    guard_state = MeldGuardState(min_hits=min_hits)
    u_frames, all_frames, seq = [], [], []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        known = mem.locked_boxes(motion)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        hr = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=t, tracks=all_tr)
        h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
        bowl_box = bowls.get(str(round(t, 4)))
        if bowl_box is not None:
            h = bvg.filter_rows(h, bowl_box)
        if use_sliver:
            h = filter_hand_edge_slivers(h, 1920, 1080)
        if use_guard:
            h, _new = apply_meld_guard(h, all_tr, t=t, frame_w=1920, frame_h=1080, memory=mem, state=guard_state)
        if min_age_s > 0:
            h = [r for r in h if (t - float(r.get("first_t") or t)) >= min_age_s or r.get("user") or r.get("marked")]
        u = unowned_of(h)
        u_frames.append((t, u))
        all_frames.append((t, h))
        seq.append((t, [(r.get("track_id"), str(r.get("tile"))) for r in u], u))
    return {"u_frames": u_frames, "all_frames": all_frames, "seq": seq, "mem": mem}


def summary(res, seg):
    r = L.eval_frames(res["u_frames"], seg)
    st = stability_metrics(res["seq"])
    ch = r["churn"]
    return {
        "P": round(r["precision"], 4), "R": round(r["recall"], 4), "Top1": round(r["top1"], 4),
        "snaps": r["snap_times"],
        "churn_removed": ch["removed_events"], "churn_renamed": ch["renamed_at_pos_events"],
        "churn_inv": ch["order_inversions"],
        "lblChg": st["label_changes"], "newTot": st["new_items_total"], "reentry": st["reentry"],
    }


def main():
    dense = pickle.load(open(ROOT / "outputs/pkg_live/cache_dyn_40_100_s3.pkl", "rb"))
    sparse = pickle.load(open(ROOT / "outputs/pkg_live/cache_dyn_40_100.pkl", "rb"))
    mid = pickle.load(open(ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl", "rb"))
    out = {}
    arms = [
        ("baseline", dict(use_guard=False, use_sliver=False)),
        ("guard", dict(use_guard=True, use_sliver=False)),
        ("sliver", dict(use_guard=False, use_sliver=True)),
        ("guard+sliver", dict(use_guard=True, use_sliver=True)),
        ("guard+sliver+age0.6", dict(use_guard=True, use_sliver=True, min_age_s=0.6)),
    ]
    for name, items, cache, segs in (
        ("dense_40_100", dense, "cache_dyn_40_100_s3.pkl", [(40, 100), (64, 99)]),
        ("sparse_40_100", sparse, "cache_dyn_40_100.pkl", [(40, 100)]),
        ("mid_100_145", mid, "cache_100_145", [(119.5, 120.5), (100, 145)]),
    ):
        for arm, kw in arms:
            if name.startswith("mid") and arm not in ("baseline", "guard+sliver"):
                continue
            res = run(items, cache, **kw)
            for seg in segs:
                out[f"{name}|{arm}|{seg[0]}-{seg[1]}"] = summary(res, seg)
            if name.startswith("mid") and arm == "baseline":
                # 记录 120s 附近 unowned 行（检查是否吞掉 GT 河牌）
                for t, rows in res["u_frames"]:
                    if abs(t - 120.0) <= 0.4:
                        out["mid_pred_120_baseline"] = [(r["tile"], [round(v) for v in r["box"]]) for r in rows]
            if name.startswith("mid") and arm == "guard+sliver":
                for t, rows in res["u_frames"]:
                    if abs(t - 120.0) <= 0.4:
                        out["mid_pred_120_guard"] = [(r["tile"], [round(v) for v in r["box"]]) for r in rows]
    for k, v in out.items():
        print(k, json.dumps(v, ensure_ascii=False), flush=True)
    (ROOT / "outputs/handoff_1226/main_r9/exp_guard_offline.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
