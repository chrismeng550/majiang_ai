# -*- coding: utf-8 -*-
import sys, pickle
sys.path.insert(0, "outputs/pkg_live")
import eval_dynamic_ab as E
import dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter

ITEMS = {c: pickle.loads(open(f"outputs/pkg_live/{c}", "rb").read())
         for c in ("cache_dyn_40_100_s3_v5.pkl", "cache_dyn_40_100_v5.pkl")}

def run(tag, ho_dist=0.9, excl_meldzone_view=False, excl_meldzone_chain=False):
    for cache, items in ITEMS.items():
        mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                            meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
                            handover_dist=ho_dist)
        if excl_meldzone_chain:
            # 包装 history_rows 在账本源头排除副露带多边形内未 meld 行（等效于修 _chain）
            orig_hr = mem.history_rows
            def hr_filter(mem=mem, orig_hr=orig_hr):
                return [r for r in orig_hr() if not meld_zone_of_box(r.get("box"), 1920, 1080)]
            mem.history_rows = hr_filter
        f_out = []
        prev_ids, lost = set(), set()
        reentry = 0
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
            if excl_meldzone_view and not excl_meldzone_chain:
                h = [r for r in h if not meld_zone_of_box(r.get("box"), 1920, 1080)]
            h = _filter_hand_band_history(h, [], 1920, 1080)
            h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
            out = [{"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
                   for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
            cur = {r["track_id"] for r in out}
            for tid in (cur - prev_ids):
                if tid in lost:
                    reentry += 1; lost.discard(tid)
            for tid in (prev_ids - cur):
                lost.add(tid)
            prev_ids = cur
            f_out.append((float(t), out))
        m = L.eval_frames(f_out, (40, 100))
        seg = "稠密" if "s3" in cache else "稀疏"
        print(f"{tag:32s}[{seg}] P={m['precision']:.4f} R={m['recall']:.4f} Top1={m['top1']:.4f} 对={m['correct']}/{m['gt_rows']} "
              f"pred={m['pred_rows']} 闪没={m['churn']['removed_events']} 改名={m['churn']['renamed_at_pos_events']} reentry={reentry}")

run("基线P0")
run("仅ho_dist=0.5", ho_dist=0.5)
run("仅排除副露带视图行", excl_meldzone_view=True)
run("排除副露带+ho0.5", ho_dist=0.5, excl_meldzone_chain=True)
