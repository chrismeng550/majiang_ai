# -*- coding: utf-8 -*-
import copy, json, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(LIVE))
import dead_ledger_eval_lib as L
import eval_dynamic_ab as E
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

class _T:
    def __init__(self, tid, st, m):
        self.track_id, self.state, self.misses = tid, st, m

for cache_name, seg, tag in L.CACHE_SPECS:
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    snaps = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = copy.deepcopy(mem.history_rows())
        trs = [_T(x.track_id, x.state, x.misses) for x in list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))]
        snaps.append((float(t), h, trs))

    base_bf = L.baseline_frames(cache_name)
    print(f"== {tag}:")
    for mm in (0, 1, 2, 3, 4, 6, 8, 10, 12):
        for hide_occ in ((False,) if mm != 8 else (False, True)):
            frames = []
            for (t, h, trs) in snaps:
                hh = _drop_stale_occluded_history(h, trs, max_misses=mm)
                if hide_occ:
                    hh = [r for r in hh if r.get("track_state") != "occluded"]
                hh = _filter_hand_band_history(hh, [], 1920, 1080)
                rr = [{"tile": str(r.get("tile") or ""), "box": list(r["box"])} for r in hh
                      if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
                frames.append((t, L.filter_output_rows(rr)))
            r = L.eval_frames(frames, seg)
            ch = r["churn"]
            if mm == 8 and not hide_occ:
                rb = L.eval_frames(base_bf, seg)
                assert r["correct"] == rb["correct"] and r["pred_rows"] == rb["pred_rows"], (r["correct"], rb["correct"])
            print(f"  mm={mm:2d} hide_occ={int(hide_occ)} P={r['precision']:.4f} R={r['recall']:.4f} top1={r['top1']:.4f} corr={r['correct']} pred={r['pred_rows']} rm={ch['removed_events']} rn={ch['renamed_at_pos_events']} inv={ch['order_inversions']}", flush=True)
