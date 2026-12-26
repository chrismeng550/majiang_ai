# -*- coding: utf-8 -*-
import sys, pickle, collections, json
sys.path.insert(0, "outputs/pkg_live")
import eval_dynamic_ab as E
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter

items = pickle.loads(open("outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl", "rb").read())
mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                    strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                    meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
prev_ids = set()
drop_stage = {}   # tid -> 上次离开时在哪一步被删
reentry_by_stage = collections.Counter()
stage_drop_cnt = collections.Counter()
for it in items:
    t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
    ids = mem.pick_recheck_ids(t, 4)
    known = mem.locked_boxes(motion, exclude_ids=ids)
    rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
    mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
    h0 = mem.history_rows()
    all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
    h1 = _drop_stale_occluded_history(h0, all_tr, max_misses=8)
    h2 = filter_dead_history_rows(h1, hide_occluded=True)
    h3 = _filter_hand_band_history(h2, [], 1920, 1080)
    h4 = apply_fp_filter(h3, now_t=float(t), tracks=all_tr)
    steps = [("history_rows本身", h0), ("1_stale8删", h1), ("2_hide_occluded", h2), ("3_手牌横带滤", h3), ("4_fp_filter", h4)]
    cur_ids = {r.get("track_id") for r in h4}
    for tid in (prev_ids - cur_ids):
        # 找它最后存在于哪一步、消失在哪一步
        stage = "unknown"
        for name, lst in steps:
            if any(r.get("track_id") == tid for r in lst):
                stage = name
            else:
                break
        drop_stage[tid] = stage
        stage_drop_cnt[stage] += 1
    for tid in (cur_ids - prev_ids):
        if tid in drop_stage:
            reentry_by_stage[drop_stage[tid]] += 1
    prev_ids = cur_ids
print("离场事件按'消失发生在哪一步'统计:", dict(stage_drop_cnt.most_common()))
print("reentry(离开后又回来)按'上次消失发生在哪一步'统计:", dict(reentry_by_stage.most_common()))
