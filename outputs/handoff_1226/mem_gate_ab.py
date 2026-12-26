# -*- coding: utf-8 -*-
import sys, pickle, collections, types
sys.path.insert(0, "outputs/pkg_live")
import eval_dynamic_ab as E
import dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter

gt = L.gt_snapshots()
ITEMS = {
    c: pickle.loads(open(f"outputs/pkg_live/{c}", "rb").read())
    for c in ("cache_dyn_40_100_s3_v5.pkl", "cache_dyn_40_100_v5.pkl")
}

def run(tag, mem_kw=None, wrap_chain=None, view_mode="prod"):
    for cache, items in ITEMS.items():
        mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                            meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080), **(mem_kw or {}))
        if wrap_chain is not None:
            orig_chain = mem._chain
            def custom_chain(mem=mem, orig_chain=orig_chain, wrap_chain=wrap_chain):
                return wrap_chain(mem, orig_chain)
            mem._chain = custom_chain
        f_vis, f_out = [], []
        prev_ids = set()
        reentry = 0
        lost = set()
        for it in items:
            t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
            ids = mem.pick_recheck_ids(t, 4)
            known = mem.locked_boxes(motion, exclude_ids=ids)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
            f_vis.append((float(t), [{"tile": r.get("tile"), "box": r.get("box")} for r in mem.rows()
                                     if r.get("tile") and r.get("tile") != "?" and not r.get("meld") and not r.get("claimed") and not r.get("predeal")]))
            h = mem.history_rows()
            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            if view_mode == "prod":
                h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
                h = filter_dead_history_rows(h, hide_occluded=True)
                h = _filter_hand_band_history(h, [], 1920, 1080)
                h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
            elif view_mode == "no_handband":
                h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
                h = filter_dead_history_rows(h, hide_occluded=True)
                h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
            elif view_mode == "handband_fixed_gate":
                # 手牌横带过滤只滤真正落在手牌固定区的行（cy/h >= 0.62），不按动态手牌框扩大
                h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
                h = filter_dead_history_rows(h, hide_occluded=True)
                h = [r for r in h if ((r["box"][1]+r["box"][3])/2) < 0.62 * 1080]
                h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
            out = [{"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
                   for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
            cur_ids = {r["track_id"] for r in out}
            for tid in (cur_ids - prev_ids):
                if tid in lost:
                    reentry += 1; lost.discard(tid)
            for tid in (prev_ids - cur_ids):
                lost.add(tid)
            prev_ids = cur_ids
            f_out.append((float(t), out))
        mv = L.eval_frames(f_vis, (40, 100))
        mo = L.eval_frames(f_out, (40, 100))
        seg = "稠密" if "s3" in cache else "稀疏"
        print(f"{tag:30s} [{seg}] 账本P={mo['precision']:.4f} R={mo['recall']:.4f} Top1={mo['top1']:.4f} 对={mo['correct']}/{mo['gt_rows']} "
              f"闪没={mo['churn']['removed_events']} 改名={mo['churn']['renamed_at_pos_events']} reentry={reentry} (可见行R={mv['recall']:.4f})")

def chain_include_confirmed_pend(mem, orig_chain):
    # 复制 _chain 逻辑，但 pending_association 仅排除未 confirmed 的
    out = []
    for tr in mem._history():
        if mem._is_predeal(tr) or tr.meld_id is not None:
            continue
        if tr.pending_association and not (tr.confirmed and tr.hits >= 3):
            continue
        if mem.live_tracking and tr.zone_source == "meld_zone" and tr.meld_id is None:
            _now = float(mem._last_t if mem._last_t is not None else 0.0)
            if not (mem.live_ambiguity_pass and _now - float(tr.first_t) > 6.0):
                continue
        out.append(tr)
    return out

run("基线(现网P0)")
run("去掉手牌横带视图过滤", view_mode="no_handband")
run("手牌横带固定0.62线", view_mode="handband_fixed_gate")
run("chain放宽pending_assoc(已确认)", wrap_chain=chain_include_confirmed_pend)
run("chain放宽pending+无手带", wrap_chain=chain_include_confirmed_pend, view_mode="handband_fixed_gate")
run("handover_dist=0.5", mem_kw={"handover_dist": 0.5})
