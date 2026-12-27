# -*- coding: utf-8 -*-
"""V3 只用 40–100s 稠密 + 稀疏调参；参数选定后再对 280–320 留出跑一次验证。"""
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
from proto_stable_river3 import StableRiverV3
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter
from mahjong.glasses import load_ruleset_config
from mahjong.live_correct import _exclude_meldzone_ledger_rows
from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.rules import get_tile_spec
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known


def run_items(items, led=None):
    rules = load_ruleset_config("hainan_mahjong")
    spec = get_tile_spec(rules)
    copies_map = {str(k): int(v) for k, v in spec.copies.items()}
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    frames, seq = [], []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
        h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
        if led is not None:
            h = led.update(
                h, t, turn=mem.summary(), melds=[dict(m) for m in mem.melds[-6:]],
                copies=copies_map, own_hand=list(hand) if (hand and len(hand) >= 10) else (),
                motion=motion, live_tracks=make_live_track_states(mem),
            )
        frames.append((t, h))
        u = [r for r in h if r.get("tile") not in ("", "?", None) and not r.get("meld") and not r.get("claimed")]
        seq.append((t, [(r["track_id"], str(r["tile"])) for r in u], u))
    return frames, seq


def summarize(frames, seq, seg):
    r = L.eval_frames(frames, seg)
    st = stability_metrics(seq)
    over4 = 0
    max_c = 0
    for _, h in frames:
        cnt = collections.Counter(str(x.get("tile")) for x in h if x.get("tile") not in ("", "?", None) and not x.get("meld") and not x.get("claimed"))
        mc = max(cnt.values()) if cnt else 0
        max_c = max(max_c, mc)
        if mc > 4:
            over4 += 1
    ch = r["churn"]
    return {
        "P": r["precision"], "R": r["recall"], "Top1": r["top1"], "pos_R": r["pos_recall"],
        "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
        "over4": over4, "max_tile": max_c,
        "st": {k: st[k] for k in ("shrink_events", "shrink_amount", "reentry", "label_changes", "mid_insert_frames", "order_violation_frames")},
    }


def main():
    items_d = pickle.loads((LIVE / "cache_dyn_40_100_s3.pkl").read_bytes())
    items_s = pickle.loads((LIVE / "cache_dyn_40_100_v5.pkl").read_bytes())

    base_d, seq_d = run_items(items_d)
    base_s, seq_s = run_items(items_s)
    print("BASE dense :", json.dumps(summarize(base_d, seq_d, (40, 100)), ensure_ascii=False), flush=True)
    print("BASE sparse:", json.dumps(summarize(base_s, seq_s, (40, 100)), ensure_ascii=False), flush=True)

    grids = [
        {"min_lock_age_s": 1.5, "min_hits": 2},
        {"min_lock_age_s": 2.0, "min_hits": 2},
        {"min_lock_age_s": 2.0, "min_hits": 3},
        {"min_lock_age_s": 2.5, "min_hits": 3},
        {"min_lock_age_s": 1.2, "min_hits": 2},
        {"min_lock_age_s": 2.0, "min_hits": 2, "handoff_px": 0.0},   # 禁用接管纯对照
        {"min_lock_age_s": 2.0, "min_hits": 3, "handoff_px": 0.0},
    ]
    for kw in grids:
        rd, sd = run_items(items_d, StableRiverV3(**kw))
        rs, ss = run_items(items_s, StableRiverV3(**kw))
        md = summarize(rd, sd, (40, 100))
        ms = summarize(rs, ss, (40, 100))
        print("\nKW:", kw)
        print("  DENSE :", json.dumps(md, ensure_ascii=False), flush=True)
        print("  SPARSE:", json.dumps(ms, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
