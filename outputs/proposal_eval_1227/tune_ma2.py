# -*- coding: utf-8 -*-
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
from eval_stable_river import stability_metrics, make_live_track_states
from proto_motion_anchor2 import MotionAnchorRiverV2
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter
from mahjong.live_correct import _exclude_meldzone_ledger_rows
from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

BOWL_PRE = json.loads((HERE / "bowl_boxes_precomputed.json").read_text(encoding="utf-8"))


def apply_view_bowl(h, bowl_box):
    if not bowl_box:
        return h
    out = []
    for r in h:
        b = r.get("box")
        if b and len(b) >= 4:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if bowl_box[0] <= cx <= bowl_box[2] and bowl_box[1] <= cy <= bowl_box[3]:
                continue
        out.append(r)
    return out


def run(items, cn, use_ledger, kw, use_bowl=True):
    bowls = BOWL_PRE.get(cn, {})
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda b: meld_zone_of_box(b, 1920, 1080))
    led = MotionAnchorRiverV2(**kw) if use_ledger else None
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
        if use_bowl:
            h = apply_view_bowl(h, bowls.get(str(round(t, 4))))
        if led is not None:
            h = led.update(h, t, motion=motion, live_tracks=make_live_track_states(mem),
                           copies={str(k): 4 for k in (set(str(r.get("tile")) for r in h) | set(led.dead_tiles()))})
        frames.append((t, h))
        u = [r for r in h if r.get("tile") not in ("", "?", None) and not r.get("meld")]
        seq.append((t, [(r["track_id"], str(r["tile"])) for r in u], u))
    return frames, seq


def fmt(m, st):
    ch = m["churn"]
    return (f"P={m['precision']:.4f} R={m['recall']:.4f} Top1={m['top1']:.4f} | "
            f"churn={ch['removed_events']}/{ch['renamed_at_pos_events']}/{ch['order_inversions']} | "
            f"shrink={st['shrink_events']} reentry={st['reentry']} lblChg={st['label_changes']} "
            f"midIns={st['mid_insert_frames']} ordV={st['order_violation_frames']} newTot={st['new_items_total']}")


def main():
    items_d = pickle.loads((LIVE / "cache_dyn_40_100_s3.pkl").read_bytes())
    items_s = pickle.loads((LIVE / "cache_dyn_40_100_v5.pkl").read_bytes())
    for kw in [
        {"exit_grace_s": 0.9, "match_px": 40, "only_locked_label": True},
        {"exit_grace_s": 1.2, "match_px": 40, "only_locked_label": True},
        {"exit_grace_s": 1.5, "match_px": 40, "only_locked_label": True},
        {"exit_grace_s": 1.2, "match_px": 36, "only_locked_label": True},
        {"exit_grace_s": 1.2, "match_px": 40, "only_locked_label": False},
    ]:
        print(f"KW={kw}")
        for label, items, cn in (("D", items_d, "cache_dyn_40_100_s3.pkl"), ("S", items_s, "cache_dyn_40_100_v5.pkl")):
            f, s = run(items, cn, True, kw, use_bowl=True)
            print(f"  {label}: {fmt(L.eval_frames(f, (40, 100)), stability_metrics(s))}", flush=True)


if __name__ == "__main__":
    main()
