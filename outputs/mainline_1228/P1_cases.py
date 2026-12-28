# -*- coding: utf-8 -*-
"""P1 错误案例与三类误差定量分解（纯 pkl 回放，不跑 ONNX/1x/视频）。"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import P1_replay_lib as P
import dead_ledger_eval_lib as L

HERE = Path(__file__).resolve().parent
MATCH_PX = 45.0


def decompose_frame_errors(u_frames, seg=(40, 100)):
    """逐 GT 快照做与 L.eval_frames 完全相同的 45px 一对一贪心匹配，把每快照拆成 TP / 错名 / 多余FP / 位置漏框。"""
    cleaned = [(float(t), L.filter_output_rows(rows)) for t, rows in u_frames]
    agg = {"tp": 0, "pos_wrong_tile": 0, "fp_pos_unmatched": 0, "fn_pos_missing": 0, "gt_rows": 0, "pred_rows": 0}
    per_snap = []
    for tg, glist in sorted(L.gt_snapshots().items()):
        if not (seg[0] - L.TOL_S <= tg <= seg[1] + TOL_OK):
            continue
        if not cleaned:
            continue
        ft, rr = min(cleaned, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        used = set()
        tp = ww = 0
        details = []
        for pi, p in enumerate(rr):
            px, py = (p["box"][0] + p["box"][2]) / 2.0, (p["box"][1] + p["box"][3]) / 2.0
            bj, bd = None, MATCH_PX
            for j, g in enumerate(glist):
                if j in used:
                    continue
                d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
                if d <= bd:
                    bj, bd = j, d
            if bj is not None:
                used.add(bj)
                if p["tile"] == str(glist[bj]["tile"]):
                    tp += 1
                    details.append({"kind": "TP", "pred": p, "gt": glist[bj], "dist_px": round(bd, 1)})
                else:
                    ww += 1
                    details.append({"kind": "WRONG_TILE", "pred": p, "gt": glist[bj], "dist_px": round(bd, 1)})
            else:
                details.append({"kind": "FP_UNMATCHED_POS", "pred": p, "gt": None})
        miss_g = [g for j, g in enumerate(glist) if j not in used]
        for g in miss_g:
            details.append({"kind": "FN_POS_MISSING", "pred": None, "gt": g})
        agg["tp"] += tp
        agg["pos_wrong_tile"] += ww
        agg["fp_pos_unmatched"] += (len(rr) - tp - ww)
        agg["fn_pos_missing"] += len(miss_g)
        agg["gt_rows"] += len(glist)
        agg["pred_rows"] += len(rr)
        per_snap.append({"tg": round(tg, 3), "ft": round(ft, 3), "dt_match": round(ft - tg, 3),
                         "gt_n": len(glist), "pred_n": len(rr), "tp": tp, "wrong_tile": ww,
                         "fp_unmatched": len(rr) - tp - ww, "fn_missing": len(miss_g), "details": details})
    return agg, per_snap


TOL_OK = 0.45


def cache_evidence_near(dense, t_center, cx, cy, win_s=0.6, px=45.0):
    """在 t_center±win_s 的稠密缓存原始行里找位置相近的检测，看完整 cls_tile 与 det_tile 各是什么（只作离线诊断证据）。"""
    obs = []
    for it in dense:
        t = float(it["t"])
        if abs(t - t_center) > win_s:
            continue
        for r in it.get("rows") or []:
            b = r["box"]
            d = math.hypot((b[0] + b[2]) / 2.0 - cx, (b[1] + b[3]) / 2.0 - cy)
            if d <= px:
                obs.append({"t": round(t, 3), "dt": round(t - t_center, 3), "dist_px": round(d, 1),
                            "tile": str(r.get("tile")), "cls_tile": str(r.get("cls_tile") or ""),
                            "cls_conf": r.get("cls_conf"), "det_tile": str(r.get("det_tile") or ""),
                            "det_conf": r.get("det_conf"), "roi": bool(r.get("roi"))})
    obs.sort(key=lambda x: (abs(x["dt"]), x["dist_px"]))
    # 汇总 ±win_s 内 cls_tile / det_tile 命中 GT 的比例由调用方算
    return obs


def summarize_cache_ev(obs, gt_tile):
    n = len(obs)
    cls_hit = sum(1 for o in obs if o["cls_tile"] == gt_tile)
    det_hit = sum(1 for o in obs if o["det_tile"] == gt_tile)
    return {"n_nearby_rows_in_win": n, "cls_tile_eq_gt": cls_hit, "det_tile_eq_gt": det_hit,
            "cls_gt_ratio": round(cls_hit / max(1, n), 3), "det_gt_ratio": round(det_hit / max(1, n), 3),
            "nearest_5": obs[:5]}


def classify_fn(track_near, hr_known, t):
    """track_near: 45px 内轨迹诊断 dict 或 None；hr_known 参数保留。"""
    if track_near is None:
        return "NO_TRACK_WITHIN_45PX（采样帧无轨迹覆盖该位置）"
    st = track_near["stages"]
    if track_near["retracted"]:
        return "RETRACTED（轨迹被确认后撤回 retracted=True，不入 history_rows）"
    if track_near["hidden"]:
        return "HIDDEN（轨迹 hidden）"
    if track_near["meld"] or track_near["claimed"]:
        return "MELD_OR_CLAIMED（轨迹判副露/被吃碰认领，从牌河链排除）"
    if not track_near["confirmed"]:
        return f"NOT_CONFIRMED（confirmed=False, hits={track_near['hits']}, state={track_near['track_state']}，未达 min_hits=2 或处 tentative）"
    if track_near["pending_association"]:
        return f"PENDING_ASSOC（pending_association=True, collision={track_near['collision']}，卡在关联歧义待确认）"
    if track_near["track_state"] == "occluded":
        return f"OCCLUDED_HIDDEN（state=occluded, misses={track_near['misses']}，hide_occluded=True 视图隐藏）"
    if not track_near["tile"] or track_near["tile"] == "?":
        return f"NO_LOCKED_LABEL（tr.label={track_near['tile']} 未锁出有效牌名, hits={track_near['hits']}, cls_conf={track_near['cls_conf']}）"
    # 在轨迹内部状态是正常 active+confirmed+label，看卡在哪一环视图过滤
    for stage, label in (
        ("history_rows", "FILTERED_IN_HISTORY_ROWS（被 history_rows 的 4 张副本上限或位置去重 hist_dedup 滤掉）"),
        ("drop_stale", "DROP_STALE_OCCLUDED（连续漏检超 max_misses=8 被 stale 过滤）"),
        ("hide_occluded", "HIDE_OCCLUDED"),
        ("hand_band", "HAND_BAND_FILTER（落入本家手牌横带过滤）"),
        ("fp_filter", "FP_FILTER（apply_fp_filter 隐藏：低置信未静止/冲突/30px 近距去重）"),
        ("meldzone", "MELDZONE_LEDGER_EXCL（落入副露区排除）"),
        ("bowl", "BOWL_GATE（骰盅内碗视图门滤掉）"),
        ("stabilizer", "STABILIZER（稳定器未输出：4 张名额满/25px 极近去重/未桥接存活）"),
    ):
        if not st.get(stage, False):
            return f"{label} [track label={track_near['tile']}, misses={track_near['misses']}]"
    return "TAIL_UNOWNED_OR_1TO1_OCCUPIED（链存活但最终未配对：被 unowned/filter_output 尾部标记滤掉，或一对一匹配被更近同行占用）"


def _cache_obs_in_range(dense, t_lo, t_hi, cx, cy, px):
    obs = []
    for it in dense:
        t = float(it["t"])
        if t < t_lo - 1e-6 or t > t_hi + 1e-6:
            continue
        for r in it.get("rows") or []:
            b = r["box"]
            d = math.hypot((b[0] + b[2]) / 2.0 - cx, (b[1] + b[3]) / 2.0 - cy)
            if d <= px:
                obs.append({"t": round(t, 3), "dt": round(t - t_hi, 3), "dist_px": round(d, 1),
                            "tile": str(r.get("tile")), "cls_tile": str(r.get("cls_tile") or ""),
                            "cls_conf": r.get("cls_conf"), "det_tile": str(r.get("det_tile") or ""),
                            "det_conf": r.get("det_conf"), "roi": bool(r.get("roi"))})
    obs.sort(key=lambda x: (-x["t"], x["dist_px"]))
    return obs


def trace_wrong_label(tid, ft, res, dense, gt_tile, t_win=2.5):
    """回溯该轨迹在锁定前后的牌名变化与附近缓存 cls_tile/det_tile 证据（锁定窗用锁定时刻的框）。"""
    evs = [e for e in res["label_events"] if e["track_id"] == tid]
    hist = res["track_hist"].get(tid, [])
    first_e = evs[0] if evs else None
    t_lock = first_e["t"] if first_e else ft
    hist_near = min(hist, key=lambda h: abs(h["t"] - ft)) if hist else {}
    if first_e and first_e.get("box"):
        lb = first_e["box"]
        lcx, lcy = (lb[0] + lb[2]) / 2.0, (lb[1] + lb[3]) / 2.0
        obs_lock = _cache_obs_in_range(dense, t_lock - 0.5, t_lock + 0.05, lcx, lcy, 45.0)
    else:
        obs_lock = []
    ev_sum = summarize_cache_ev(obs_lock, gt_tile)
    # 快照前 2.0s（[ft-2.0, ft]）内当前位置 50px 内的缓存完整分类认对 GT 的比例（衡量“后续本可刷新的证据强度”）
    nb = hist_near["box"] or [0, 0, 0, 0]
    ncx, ncy = (nb[0] + nb[2]) / 2.0, (nb[1] + nb[3]) / 2.0
    later_ev = _cache_obs_in_range(dense, ft - 2.0, ft, ncx, ncy, 50.0)
    later_gt_ratio = round(sum(1 for o in later_ev if o["cls_tile"] == gt_tile) / max(1, len(later_ev)), 3)

    if ev_sum["cls_gt_ratio"] >= 0.6 and ev_sum["det_gt_ratio"] < 0.5:
        cat = "EARLY_CLS_RIGHT_BUT_DET_WRONG_LOCK（锁名窗内缓存完整 cls_tile 多数正确，但轨迹锁成了别的：输入剥 cls 用 det_tile 投票/首锁造成）"
    elif ev_sum["cls_gt_ratio"] < 0.5 and later_gt_ratio >= 0.6:
        cat = "EARLY_CLS_WRONG_LOCKED_NO_REFRESH（锁名窗内缓存完整 cls_tile 本身就多数错；后续缓存 cls_tile 转对但严格锁 v1/已知框跳分类不再修正）"
    elif ev_sum["cls_gt_ratio"] < 0.5:
        cat = "INTRINSIC_CLS_WRONG（锁名窗与后续附近缓存完整 cls_tile 持续认错为该牌名，分类模型本身混淆）"
    else:
        cat = "MIXED_OR_TRACK_BINDING（锁名窗 cls 部分正确，可能伴随轨迹错位绑定/槽位合并）"
    return {
        "track_id": tid, "first_label_event": first_e, "label_events_near": evs[:5],
        "n_label_events": len(evs), "label_at_frame_t": hist_near["tile"],
        "hits_at_ft": hist_near["hits"], "misses_at_ft": hist_near["misses"],
        "stages_at_ft": hist_near["stages"],
        "lock_window_cache_evidence": ev_sum, "later_cache_cls_gt_ratio": later_gt_ratio,
        "root_cause_category": cat,
    }


def collect_cases_for_run(tag, res, items, dense, max_examples=10):
    seg = (40, 100)
    agg, per_snap = decompose_frame_errors(res["u_frames"], seg)
    # 抽最有代表性的快照：fn_missing 多 / wrong_tile 多，各挑 3 个快照展开
    cand_snaps = sorted(per_snap, key=lambda s: (s["fn_missing"] + s["wrong_tile"] + s["fp_unmatched"]), reverse=True)
    selected = cand_snaps[:5]
    # 也带上 t=98.5 附近快照（主线报告引用过的末段快照）
    for s in per_snap:
        if abs(s["tg"] - 98.5) < 0.35 and s not in selected:
            selected.append(s)
            break

    fn_cases, wrong_cases = [], []
    fn_cause_counts = collections.Counter()
    wrong_cause_counts = collections.Counter()

    # 全量统计错名/漏框根因分布（在选中的代表性快照上给详例；全体快照只统计分类计数）
    for s in per_snap:
        t = s["ft"]
        df = min(res["diag_frames"], key=lambda d: abs(d["t"] - t))
        all_trs = df["tracks"]
        for d in s["details"]:
            if d["kind"] == "FN_POS_MISSING":
                g = d["gt"]
                cx, cy = float(g["cx"]), float(g["cy"])
                near_trs = []
                for tr in all_trs:
                    b = tr.get("box") or []
                    if len(b) >= 4:
                        dist = math.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy)
                        if dist <= 45.0:
                            near_trs.append((dist, tr))
                near_trs.sort(key=lambda x: x[0])
                tr_near = near_trs[0][1] if near_trs else None
                cause = classify_fn(tr_near, None, t)
                fn_cause_counts[cause.split(" [")[0]] += 1
                if len(fn_cases) < max_examples and (s in selected or len(fn_cases) < 4):
                    obs = cache_evidence_near(dense, t, cx, cy, win_s=0.45, px=45.0)
                    fn_cases.append({
                        "config": tag, "t_gt_snapshot": s["tg"], "t_replay_frame": round(t, 3),
                        "gt_tile": str(g["tile"]), "gt_center": [round(cx, 1), round(cy, 1)],
                        "track_id_near": (tr_near["track_id"] if tr_near else None),
                        "track_box_near": (tr_near["box"] if tr_near else None),
                        "track_label_near": (tr_near["tile"] if tr_near else None),
                        "dist_px": (round(near_trs[0][0], 1) if near_trs else None),
                        "root_cause": cause,
                        "track_state_near": (tr_near if tr_near else None),
                        "cache_nearby_evidence": summarize_cache_ev(obs, str(g["tile"])),
                    })
            elif d["kind"] == "WRONG_TILE":
                p, g = d["pred"], d["gt"]
                cx, cy = (float(g["cx"]) + 0) / 1, float(g["cy"])
                # 优先用 table_track_id（稳定器行真实最后关联轨迹），找不到则用 45px 内最近轨迹
                tid = p.get("table_track_id") or p.get("track_id")
                tr_match = next((tr for tr in all_trs if tr["track_id"] == tid), None)
                if tr_match is None:
                    b = p["box"]
                    pcx, pcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    cands = [(math.hypot((tr["box"][0] + tr["box"][2]) / 2 - pcx, (tr["box"][1] + tr["box"][3]) / 2 - pcy), tr)
                             for tr in all_trs if len(tr.get("box") or []) == 4]
                    cands.sort(key=lambda x: x[0])
                    tr_match = cands[0][1] if cands and cands[0][0] <= 60 else None
                tid_real = tr_match["track_id"] if tr_match else tid
                wtrace = trace_wrong_label(tid_real, t, res, dense, str(g["tile"])) if tr_match else {"track_id": tid_real, "root_cause_category": "NO_TRACK_DIAG"}
                wrong_cause_counts[wtrace["root_cause_category"]] += 1
                if len(wrong_cases) < max_examples and (s in selected or len(wrong_cases) < 5):
                    wrong_cases.append({
                        "config": tag, "t_gt_snapshot": s["tg"], "t_replay_frame": round(t, 3),
                        "track_id": tid_real, "slot_id_in_u": p.get("track_id"),
                        "pred_tile": p["tile"], "gt_tile": str(g["tile"]),
                        "pred_box": [round(float(v), 1) for v in p["box"]], "gt_center": [round(float(g["cx"]), 1), round(float(g["cy"]), 1)],
                        "dist_px": d["dist_px"], "label_trace": wtrace,
                    })
    return {
        "config": tag,
        "aggregate_3way_error": agg,
        "fn_cause_counts_all_snapshots": dict(fn_cause_counts.most_common()),
        "wrong_label_cause_counts_all_snapshots": dict(wrong_cause_counts.most_common()),
        "fn_examples": fn_cases[:max_examples],
        "wrong_label_examples": wrong_cases[:max_examples],
    }


def main():
    dense = P.load_cache(P.DENSE_NAME)
    out = {}

    # Case 1: 提示词网格代表 cell：step=1.2, fast_mix(dt_fast=1.2), prod_v1（默认白稳全开，raw pkl 口径）
    its1 = P.resample_with_phase(dense, 1.2)
    r1 = P.run_p1_replay(its1, strict_lock=True, policy="fast_mix", dt_fast=1.2, recheck_n=0,
                         use_bowl=True, use_stab=True, white_guard=False, collect_diagnostics=True)
    out["case1_step1.2_fastmix_dt1.2_prod_v1"] = collect_cases_for_run(
        "step=1.2|fast_mix(dt1.2)|prod_v1(raw pkl)", r1, its1, dense, max_examples=30)

    # Case 2 & 3: 模拟 CPU 1x 轨迹回放（对齐吞吐滞后；白门对齐生产），严格锁+稳定器全链 vs 关锁/稳链
    tr = P.simulate_worker_trace(
        60.0, 100.0,
        lambda k, rng, fast: max(0.25, rng.gauss(0.62 if fast else 0.90, 0.11)),
        poll_gap=0.38, poll_overhead=0.012, loop_overhead_s=0.0, seed=22,
    )
    wf = tr["all_worker_frames"]
    sel = P.select_items_for_trace(dense, [x["run_t"] for x in wf])
    for it, w in zip(sel, wf):
        it["_fast_flag"] = bool(w["fast"])
    obs_idx = set()
    for wp in tr["poll_wall_times"]:
        last_i = None
        for i, w in enumerate(wf):
            if w["wall_done"] <= wp + 1e-6:
                last_i = i
            else:
                break
        if last_i is not None and (60.0 - 0.5 <= wf[last_i]["run_t"] <= 100.0 + 1.0):
            obs_idx.add(last_i)
    obs_sorted = sorted(obs_idx, key=lambda i: wf[i]["run_t"])

    for tag, skw, pkw in (
        ("trace_strict1_stab1_prodDefault", dict(strict_lock=True, use_stab=True, use_bowl=True),
         dict(policy="prod_fast_exact", fast1_proxy="cls", use_item_fast_flag=True, mem_update_fast=True, hand_skip_on_fast=True, det_mode="all")),
        ("trace_strict0_stab0_closeTo1x", dict(strict_lock=False, use_stab=False, use_bowl=True),
         dict(policy="prod_fast_exact", fast1_proxy="cls", use_item_fast_flag=True, mem_update_fast=True, hand_skip_on_fast=True, det_mode="live_like", wide_proxy="union_in_wroi", roi_on_nofast="time_gap")),
    ):
        r = P.run_p1_replay(sel, recheck_n=0, white_guard=True, collect_diagnostics=True, **skw, **pkw)
        # 用观察到的帧构造 (t_eval, u) 供 collect（diag_frames 索引与 u_frames 一致）
        u_obs = [(round(wf[i]["run_t"], 4), r["u_frames"][i][1]) for i in obs_sorted]
        r_sub = dict(r)
        r_sub["u_frames"] = u_obs
        # diag_frames 保持全序列供最近 t 查找（用 dense t 对齐 u_obs 最近帧）
        out[tag] = collect_cases_for_run(tag, r_sub, sel, dense, max_examples=30)
        out[tag]["trace_info"] = {"n_raw_frames_obs": len(obs_sorted), "lag_mean": tr["mean_poll_lag"], "fast_frac_obs": tr["fast_frac_observed"]}
        # L.eval_frames 官方指标核对
        s_eval = L.eval_frames(u_obs, (40, 100))
        out[tag]["official_eval_check"] = {"P": s_eval["precision"], "R": s_eval["recall"], "Top1": s_eval["top1"], "pos_R": s_eval["pos_recall"], "snaps": s_eval["snap_times"]}
        a3 = out[tag]["aggregate_3way_error"]
        # 核对 decompose 与 L.eval_frames 完全一致（TP == correct）
        out[tag]["decompose_matches_official_tp"] = (a3["tp"] == s_eval["correct"] and a3["pred_rows"] == s_eval["pred_rows"] and a3["gt_rows"] == s_eval["gt_rows"])

    (HERE / "P1_error_cases.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved P1_error_cases.json")
    for k, v in out.items():
        print(k, "agg3way:", v["aggregate_3way_error"], "official match:", v.get("decompose_matches_official_tp"))
        print("  FN causes:", v["fn_cause_counts_all_snapshots"])
        print("  Wrong causes:", v["wrong_label_cause_counts_all_snapshots"])


if __name__ == "__main__":
    main()
