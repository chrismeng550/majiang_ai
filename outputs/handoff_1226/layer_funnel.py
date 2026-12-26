# -*- coding: utf-8 -*-
import sys, pickle, collections
sys.path.insert(0, "outputs/pkg_live")
import eval_dynamic_ab as E
import dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter

gt = L.gt_snapshots()

def score(frames, name):
    m = L.eval_frames(frames, (40, 100))
    print(f"{name:32s} P={m['precision']:.4f} R={m['recall']:.4f} Top1={m['top1']:.4f} correct={m['correct']}/{m['gt_rows']} pred={m['pred_rows']} "
          f"removed_ev={m['churn']['removed_events']}")

for cache in ["cache_dyn_40_100_s3_v5.pkl", "cache_dyn_40_100_v5.pkl"]:
    print(f"\n================ {cache} ================")
    items = pickle.loads(open(f"outputs/pkg_live/{cache}", "rb").read())
    # 1) 感知输入 rows 直接对 GT（感知上限）
    f_perc = [(float(it["t"]), [{"tile": r.get("tile"), "box": r.get("box")} for r in it["rows"] if r.get("tile")]) for it in items]
    score(f_perc, "L0_单帧输入rows(感知上限)")

    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    f_vis = []      # memory.rows()（当前可见行，未过滤 predeal/tentative）
    f_hist_raw = [] # history_rows()（原始账本，未视图过滤）
    f_view = []     # 现网视图链后
    not_chain_reason = collections.Counter()
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        vr = [{"tile": r.get("tile"), "box": r.get("box")} for r in mem.rows()
              if r.get("tile") and r.get("tile") != "?" and not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
        f_vis.append((float(t), vr))
        h = mem.history_rows()
        f_hist_raw.append((float(t), [{"tile": str(r.get("tile") or ""), "box": r["box"]}
                                      for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]))
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
        f_view.append((float(t), [{"tile": str(r.get("tile") or ""), "box": r["box"]}
                                  for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]))
        # 统计为什么 GT 快照时刻没进 history：找 memory.rows() 里位置匹配但没进 history 的行原因
        for tg, gl in gt.items():
            if abs(tg - t) > 0.16:
                continue
            for g in gl:
                gx, gy = g["cx"], g["cy"]
                in_hist = any(r["tile"] == g["tile"] and ((r["box"][0]+r["box"][2])/2-gx)**2 + ((r["box"][1]+r["box"][3])/2-gy)**2 <= 45**2
                              for _, lst in f_hist_raw[-1:] for r in lst)
                if in_hist:
                    continue
                # 看 tracks 里对应框的轨迹状态
                best = None; bd = 1e9
                for tr in list(mem._tracks.values()) + list(mem._gone):
                    bx = tr.box
                    d = (((bx[0]+bx[2])/2-gx)**2 + ((bx[1]+bx[3])/2-gy)**2) ** 0.5
                    if d < bd:
                        bd, best = d, tr
                if best is None or bd > 60:
                    not_chain_reason["无轨迹匹配(感知漏检或未建轨迹)"] += 1
                else:
                    reasons = []
                    if best.removed: reasons.append("removed")
                    if not best.confirmed: reasons.append("未confirmed")
                    if best.meld_id is not None: reasons.append("meld")
                    if best.pending_association: reasons.append("pending_assoc")
                    if mem._is_predeal(best): reasons.append("predeal")
                    if best.hidden: reasons.append("hidden(用户忽略)")
                    if best.claimed: reasons.append("claimed")
                    if not reasons: reasons.append(f"其他(同牌名未中或冲突:{best.label} vs {g['tile']},state={best.state})")
                    not_chain_reason["+".join(reasons)] += 1
    score(f_vis, "L1_memory.rows()可见行(未过滤)")
    score(f_hist_raw, "L2_history_rows原始账本")
    score(f_view, "L3_现网视图过滤链后")
    print("账本未覆盖GT的原因分布(GT快照×条，同一GT在多帧重复计入仅供参考):")
    for k, v in not_chain_reason.most_common(15):
        print(f"  {v:4d}  {k}")
