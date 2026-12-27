# -*- coding: utf-8 -*-
"""评测 TrackRiverV2：官方 L.eval_frames + 严格稳定性指标，先稠密+稀疏调参再验证留出。"""
from __future__ import annotations

import collections
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
sys.path.insert(0, str(HERE))

import dead_ledger_eval_lib as L
import eval_dynamic_ab as E
from eval_stable_river import make_live_track_states, stability_metrics
from proto_track_river2 import TrackRiverV2
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

BOWL_PRE = json.loads((HERE / "bowl_boxes_precomputed.json").read_text(encoding="utf-8"))


def run_v2(items, cache_name, kw):
    bowls = BOWL_PRE.get(cache_name, {})
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    led = TrackRiverV2(**kw)
    frames, seq = [], []
    over4 = 0
    max_c = 0
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = led.update(
            t, make_live_track_states(mem), motion=motion, bowl_box=bowls.get(str(round(t, 4))),
            copies={str(k): 4 for k in (set(str(r.get("tile")) for r in rows) | set(led.dead_tiles()))},
        )
        u = [r for r in h if not r.get("meld") and not r.get("predeal") and not r.get("claimed")
             and str(r.get("tile") or "") not in ("", "?") and not (r.get("tentative") and not r.get("confirmed"))]
        cnt = collections.Counter(str(r["tile"]) for r in u)
        mc = max(cnt.values()) if cnt else 0
        max_c = max(max_c, mc)
        if mc > 4:
            over4 += 1
        frames.append((t, h))
        seq.append((t, [(r["track_id"], str(r["tile"])) for r in u], u))
    return frames, seq, over4, max_c


def summarize(frames, seq, seg, over4, max_c):
    r = L.eval_frames(frames, seg)
    st = stability_metrics(seq)
    ch = r["churn"]
    return {
        "P": r["precision"], "R": r["recall"], "Top1": r["top1"], "pos_R": r["pos_recall"],
        "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
        "over4": over4, "max_tile": max_c,
        "st": {k: st[k] for k in ("len_mean", "len_max", "shrink_events", "shrink_amount", "reentry", "label_changes", "mid_insert_frames", "order_violation_frames", "new_items_total")},
    }


def main():
    d_name, s_name, h_name = "cache_dyn_40_100_s3.pkl", "cache_dyn_40_100_v5.pkl", "cache_dyn_280_320.pkl"
    items_d = pickle.loads((LIVE / d_name).read_bytes())
    items_s = pickle.loads((LIVE / s_name).read_bytes())

    grids = [
        {},
        {"dedup_px": 40.0, "min_age_s": 1.5, "label_hold_s": 1.5},
        {"dedup_px": 40.0, "min_age_s": 1.5, "label_hold_s": 1.5, "min_hits": 3},
        {"dedup_px": 45.0, "min_age_s": 2.0, "label_hold_s": 1.5, "min_hits": 3, "hand_band_y_ratio": 0.60},
        {"dedup_px": 45.0, "min_age_s": 2.5, "label_hold_s": 2.0, "min_hits": 3, "hand_band_y_ratio": 0.60, "gone_grace_s": 3.0},
    ]
    best_kw = None
    for i, kw in enumerate(grids):
        print(f"\n=== grid {i}: {kw} ===", flush=True)
        for label, items, cn, seg in (("DENSE", items_d, d_name, (40, 100)), ("SPARSE", items_s, s_name, (40, 100))):
            fr, sq, o4, mc = run_v2(items, cn, kw)
            m = summarize(fr, sq, seg, o4, mc)
            print(label, json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
