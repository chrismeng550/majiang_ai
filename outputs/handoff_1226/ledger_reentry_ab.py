# -*- coding: utf-8 -*-
import sys, pickle, json, collections
sys.path.insert(0, "outputs/pkg_live")
import eval_dynamic_ab as E
import dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter

def run(cache_name, policy):
    items = pickle.loads(open(f"outputs/pkg_live/{cache_name}", "rb").read())
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    gt = L.gt_snapshots()
    frames = []
    seen_sets = {}   # track_id -> 最近一次非遮挡可见时匹配到的 (gt_pos)
    ever_present = collections.Counter()   # track_id 出现在 table_history 的次数转换计数
    prev_ids = set()
    reentry = 0        # 曾在 table_history 里、消失过、又以同 track_id 回来的次数
    lost_forever = set()
    occluded_removed_true_track = 0   # 曾被证实真牌的轨迹，在 occluded 时被视图删掉（帧次累计与轨迹去重）
    occluded_removed_tracks = set()
    last_vis_box = {}
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        # 记录每个轨迹最近一次非 occluded 可见时的位置（接近 GT 时记证）
        near_gt = collections.defaultdict(list)
        for tg, gl in gt.items():
            if abs(tg - t) <= 0.31:
                for g in gl:
                    near_gt[g["tile"]].append(g)
        for tr in list(mem._tracks.values()):
            if tr.state == "occluded" or tr.removed:
                continue
            last_vis_box[tr.track_id] = list(tr.box)
            label = tr.label or ""
            for g in near_gt.get(label, []):
                cx, cy = (g.get("cx") or 0), (g.get("cy") or 0)
                if not cx:
                    b = g.get("box") or []
                    cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
                bx = tr.box
                if ((bx[0]+bx[2])/2 - cx)**2 + ((bx[1]+bx[3])/2 - cy)**2 <= 45**2:
                    seen_sets[tr.track_id] = True
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        # 记录 occluded 删除真牌轨迹事件
        if policy.get("count_occluded_cut"):
            pass
        h1 = _drop_stale_occluded_history(h, all_tr, max_misses=policy.get("stale_max_misses", 8)) if policy.get("stale", True) else list(h)
        h2 = filter_dead_history_rows(h1, hide_occluded=policy.get("hide_occ", True)) if policy.get("dead", True) else list(h1)
        h3 = _filter_hand_band_history(h2, [], 1920, 1080)
        if policy.get("fp", True):
            h4 = apply_fp_filter(h3, now_t=float(t), tracks=_all_tr_ref(all_tr),
                                 hide_conflict_mismatch=policy.get("hide_conflict", True),
                                 low_conf_pair=policy.get("low_conf_pair", (0.8, 0.7)),
                                 dedup_px=policy.get("dedup_px", 30.0))
        else:
            h4 = list(h3)
        # 补 track_id 对应的 last_vis_box（若策略需要）
        out = []
        cur_ids = set()
        for r in h4:
            if r.get("meld") or r.get("claimed") or r.get("predeal"):
                continue
            b = list(r["box"])
            if policy.get("use_last_vis_box") and r.get("track_state") == "occluded" and r.get("track_id") in last_vis_box:
                b = list(last_vis_box[r["track_id"]])
            tid = r.get("track_id")
            cur_ids.add(tid)
            if tid in lost_forever:
                reentry += 1
                lost_forever.discard(tid)
            out.append({"tile": str(r.get("tile") or ""), "box": b, "track_id": tid})
        for tid in (prev_ids - cur_ids):
            lost_forever.add(tid)
        prev_ids = cur_ids
        frames.append((float(t), out))
    m = L.eval_frames(frames, (40, 100))
    ch = m["churn"]
    return dict(P=round(m["precision"], 4), R=round(m["recall"], 4), posR=round(m["pos_recall"], 4),
                Top1=round(m["top1"], 4), pred=m["pred_rows"], correct=m["correct"],
                removed_ev=ch["removed_events"], renamed_ev=ch["renamed_at_pos_events"],
                order_inv=ch["order_inversions"], reentry_same_tid=reentry)

def _all_tr_ref(all_tr):
    return all_tr

policies = {
    "P0_现网完整链": dict(stale=True, hide_occ=True, dead=True, fp=True, hide_conflict=True, low_conf_pair=(0.8, 0.7)),
    "P1_不隐藏occluded": dict(stale=True, hide_occ=False, dead=True, fp=True, hide_conflict=True, low_conf_pair=(0.8, 0.7)),
    "P2_P1+不去conflict": dict(stale=True, hide_occ=False, dead=True, fp=True, hide_conflict=False, low_conf_pair=None),
    "P3_P2+保留框稳定": dict(stale=True, hide_occ=False, dead=True, fp=True, hide_conflict=False, low_conf_pair=None, use_last_vis_box=True),
    "P4_P3+stale上限放大": dict(stale=True, stale_max_misses=40, hide_occ=False, dead=True, fp=True, hide_conflict=False, low_conf_pair=None, use_last_vis_box=True),
}
for cache in ["cache_dyn_40_100_s3_v5.pkl", "cache_dyn_40_100_v5.pkl"]:
    print(f"=== {cache} ===")
    for name, p in policies.items():
        print(f"{name:24s}", run(cache, p))
