# -*- coding: utf-8 -*-
import sys, pickle, collections, json
sys.path.insert(0, "outputs/pkg_live")
import eval_dynamic_ab as E
import dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter

def reason_of(mem, tid):
    tr = mem._tracks.get(tid)
    in_gone = any(g.track_id == tid for g in mem._gone)
    if tr is None:
        return f"removed_track(in_gone={in_gone})"
    if tr.meld_id is not None:
        return "became_meld(进副露)"
    if tr.pending_association:
        return "pending_assoc(关联歧义)"
    if tr.predeal or mem._is_predeal(tr):
        return "predeal(当开局旧物)"
    if tr.zone_source == "meld_zone":
        return "meld_zone_cand(副露带候补窗口)"
    if tr.state == "occluded":
        return "occluded_stale(超8帧遮挡被stale删)"
    if tr.collision:
        return "collision_other(碰撞/其它视图规则)"
    return f"other(state={tr.state},zone_src={tr.zone_source},misses={tr.misses},collision={tr.collision})"

for cache in ["cache_dyn_40_100_s3_v5.pkl", "cache_dyn_40_100_v5.pkl"]:
    items = pickle.loads(open(f"outputs/pkg_live/{cache}", "rb").read())
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    prev_ids = set()
    absent_reason = {}   # tid -> reason at first absent
    ever_in = set()
    reentry_reason = collections.Counter()
    drop_reason = collections.Counter()
    samples = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
        cur_ids = {r.get("track_id") for r in h}
        for tid in (prev_ids - cur_ids):
            rsn = reason_of(mem, tid)
            absent_reason[tid] = rsn
            drop_reason[rsn] += 1
        for tid in (cur_ids - prev_ids):
            if tid in ever_in:
                rsn = absent_reason.get(tid, "?")
                reentry_reason[rsn] += 1
                if len(samples) < 10:
                    tr = mem._tracks.get(tid)
                    samples.append((round(t,1), tid, tr.label if tr else None, rsn))
            ever_in.add(tid)
        prev_ids = cur_ids
    print(f"=== {cache} 账本消失原因分布（离场事件数）===")
    for k, v in drop_reason.most_common():
        print(f"  {v:4d}  {k}")
    print(f"同track_id离开后又回来（reentry）总数={sum(reentry_reason.values())}，按上次离开原因:")
    for k, v in reentry_reason.most_common():
        print(f"  {v:4d}  {k}")
    print("样例(t, tid, tile, 上次离开原因):", samples[:6])
