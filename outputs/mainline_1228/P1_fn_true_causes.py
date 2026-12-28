# -*- coding: utf-8 -*-
"""P1 未匹配 GT 点双层精确归因：A=30px 内有其它 GT 点已被匹配（近重复/密标挤占）；B=真实位置簇未命中（逐点精确根因）。"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import P1_replay_lib as P
import dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box

HERE = Path(__file__).resolve().parent


def exact_classify_fn_point(g, tkey, df, raw_u_at_frame):
    """对 B 类（真实位置簇未命中）的单个 GT 点给唯一、优先级明确的根因。

    raw_u_at_frame: 该输出帧在 L.filter_output_rows 之前的 u 原始行（带 track_id/table_track_id）。
    """
    gx, gy = float(g["cx"]), float(g["cy"])
    # 1) 45px 内若已有 u 原始行：说明该簇其实输出了行，但一对一匹配输给了别的未占用 GT 点（或多个近邻 GT 竞争）
    near_u = []
    for r in raw_u_at_frame:
        b = r["box"]
        d = math.hypot((b[0] + b[2]) / 2 - gx, (b[1] + b[3]) / 2 - gy)
        if d <= 45.0:
            near_u.append((d, r))
    if near_u:
        near_u.sort(key=lambda x: x[0])
        r0 = near_u[0][1]
        return ("U_ROW_NEARBY_TAKEN_BY_OTHER_GT",
                f"45px 内有 u 原始行 tile={r0.get('tile')}（距 {near_u[0][0]:.1f}px，table_tid={r0.get('table_track_id')}），但该点未被 1对1 选中（该行配给了其它 GT，或两邻 GT 共享一行位置精度不足）")

    # 2) u 原始行 45px 内也没有 → 查底层轨迹状态（45px 内最近 track）
    cands = []
    for tr in df["tracks"]:
        b = tr.get("box") or []
        if len(b) >= 4:
            d = math.hypot((b[0] + b[2]) / 2 - gx, (b[1] + b[3]) / 2 - gy)
            if d <= 45.0:
                cands.append((d, tr))
    cands.sort(key=lambda x: x[0])
    if not cands:
        return ("NO_TRACK_WITHIN_45PX", "45px 内无任何轨迹覆盖，纯采样/检测漏框或轨迹已消失")
    tr = cands[0][1]
    st = tr["stages"]
    if tr["retracted"]:
        return ("RETRACTED", "轨迹被撤回 retracted=True")
    if not tr["confirmed"]:
        return ("NOT_CONFIRMED", f"confirmed=False, hits={tr['hits']}, state={tr['track_state']}，未达 min_hits=2")
    if tr["pending_association"]:
        return ("PENDING_ASSOC", f"pending_association=True, collision={tr['collision']}，关联歧义被排除出链")
    if tr["track_state"] == "occluded":
        return ("OCCLUDED_HIDDEN", f"state=occluded, misses={tr['misses']}，被 hide_occluded 视图隐藏")
    if not st.get("history_rows"):
        return ("FILTERED_IN_HISTORY_ROWS", "history_rows 4 张副本上限 / hist_dedup 位置去重 / predeal/meld/claimed 排除")
    if not tr["tile"] or tr["tile"] in ("", "?"):
        return ("NO_LOCKED_LABEL", f"tr.label={tr['tile']!r} 未锁出有效牌名, hits={tr['hits']}")
    if not st.get("drop_stale"):
        return ("DROP_STALE", "连续漏检超 max_misses=8 被 stale 过滤")
    if not st.get("fp_filter"):
        return ("FP_FILTER", "apply_fp_filter 隐藏（低置信未静止/冲突/30px 去重）")
    if not st.get("bowl"):
        return ("BOWL_OR_MELDZONE_VIEW", "内碗门或副露区排除")
    if not st.get("stabilizer"):
        return ("STABILIZER_DROPPED", "轨迹存活到碗门后但稳定器未输出（4 张名额/25px 极近去重）")
    return ("CHAIN_OK_BUT_NOT_IN_RR", f"stages 全过但未进 filter_output 后的 rr（tile={tr['tile']}，疑 predeal/tentative 标记差异或框位差）")


def audit_config(items, u_frames, diag_frames, raw_u_frames):
    gt_all = L.gt_snapshots()
    cleaned = [(float(t), L.filter_output_rows(u)) for t, u in u_frames]
    aggA = 0
    aggB = 0
    causeB = collections.Counter()
    examplesB = []
    examplesA = []

    for tg, glist in sorted(gt_all.items()):
        if not (40 - L.TOL_S <= tg <= 100 + L.TOL_S) or not cleaned:
            continue
        ft, rr = min(cleaned, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        _, raw_u = min(raw_u_frames, key=lambda x: abs(x[0] - ft))
        used = set()
        for p in rr:
            px, py = (p["box"][0] + p["box"][2]) / 2, (p["box"][1] + p["box"][3]) / 2
            bj, bd = None, 45.0
            for j, g in enumerate(glist):
                if j in used:
                    continue
                d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
                if d <= bd:
                    bj, bd = j, d
            if bj is not None:
                used.add(bj)
        matched_gt = [glist[j] for j in used]
        df = min(diag_frames, key=lambda d: abs(d["t"] - ft))
        for j, g in enumerate(glist):
            if j in used:
                continue
            gx, gy = float(g["cx"]), float(g["cy"])
            near_m_gt = [h for h in matched_gt if math.hypot(gx - float(h["cx"]), gy - float(h["cy"])) <= 30.0]
            if near_m_gt:
                aggA += 1
                if len(examplesA) < 12:
                    examplesA.append({"t_gt": round(tg, 3), "t_ft": round(ft, 3), "gt_tile": str(g["tile"]),
                                      "gt_center": [round(gx, 1), round(gy, 1)],
                                      "matched_neighbor_gt": (str(near_m_gt[0]["tile"]), round(float(near_m_gt[0]["cx"]), 1), round(float(near_m_gt[0]["cy"]), 1)),
                                      "dist_between_gts_px": round(math.hypot(gx - float(near_m_gt[0]["cx"]), gy - float(near_m_gt[0]["cy"])), 1)})
            else:
                aggB += 1
                code, detail = exact_classify_fn_point(g, ft, df, raw_u)
                causeB[code] += 1
                if len(examplesB) < 30:
                    # 抓该 GT 点 45px 内最近轨迹的完整快照字段
                    trs_near = []
                    for tr in df["tracks"]:
                        b = tr.get("box") or []
                        if len(b) >= 4:
                            d = math.hypot((b[0] + b[2]) / 2 - gx, (b[1] + b[3]) / 2 - gy)
                            if d <= 45.0:
                                trs_near.append((d, tr))
                    trs_near.sort(key=lambda x: x[0])
                    tr0 = trs_near[0][1] if trs_near else None
                    examplesB.append({
                        "t_gt": round(tg, 3), "t_ft": round(ft, 3),
                        "gt_tile": str(g["tile"]), "gt_center": [round(gx, 1), round(gy, 1)],
                        "track_id": tr0["track_id"] if tr0 else None,
                        "track_box": tr0["box"] if tr0 else None,
                        "track_label": tr0["tile"] if tr0 else None,
                        "hits": tr0["hits"] if tr0 else None,
                        "misses": tr0["misses"] if tr0 else None,
                        "confirmed": tr0["confirmed"] if tr0 else None,
                        "pending_assoc": tr0["pending_association"] if tr0 else None,
                        "track_state": tr0["track_state"] if tr0 else None,
                        "dist_px": round(trs_near[0][0], 1) if trs_near else None,
                        "root_cause": code, "detail": detail,
                    })
    return {
        "unmatched_total_check": aggA + aggB,
        "A_within_30px_of_matched_GT": aggA,
        "B_true_cluster_unmatched": aggB,
        "B_cause_counts": dict(causeB.most_common()),
        "B_examples": examplesB,
        "A_examples": examplesA,
    }


def main():
    dense = P.load_cache(P.DENSE_NAME)
    out = {}
    its12 = P.resample_with_phase(dense, 1.2)
    r1 = P.run_p1_replay(its12, strict_lock=True, policy="fast_mix", dt_fast=1.2, recheck_n=0, use_bowl=True, use_stab=True, collect_diagnostics=True)
    raw_u1 = [(t, u) for (t, u) in r1["u_frames"]]
    out["case1_step1.2_prod_v1"] = audit_config(its12, r1["u_frames"], r1["diag_frames"], raw_u1)

    tr = P.simulate_worker_trace(60.0, 100.0, lambda k, rng, fast: max(0.25, rng.gauss(0.62 if fast else 0.90, 0.11)),
                                 poll_gap=0.38, poll_overhead=0.012, loop_overhead_s=0.0, seed=22)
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
        ("trace_strict1_stab1", dict(strict_lock=True, use_stab=True, use_bowl=True), dict(policy="prod_fast_exact", fast1_proxy="cls", det_mode="all")),
        ("trace_strict0_stab0", dict(strict_lock=False, use_stab=False, use_bowl=True), dict(policy="prod_fast_exact", fast1_proxy="cls", det_mode="live_like", wide_proxy="union_in_wroi", roi_on_nofast="time_gap")),
    ):
        r = P.run_p1_replay(sel, recheck_n=0, white_guard=True, collect_diagnostics=True, use_item_fast_flag=True, mem_update_fast=True, hand_skip_on_fast=True, **skw, **pkw)
        u_obs = [(round(wf[i]["run_t"], 4), r["u_frames"][i][1]) for i in obs_sorted]
        out[tag] = audit_config(sel, u_obs, r["diag_frames"], u_obs)

    (HERE / "P1_true_fn_causes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, "A(dup挤占)=", v["A_within_30px_of_matched_GT"], "B(真簇漏)=", v["B_true_cluster_unmatched"], "total=", v["unmatched_total_check"], "B sum=", sum(v["B_cause_counts"].values()))
        for ck, cv in v["B_cause_counts"].items():
            print("   ", ck.split("（")[0], cv)


if __name__ == "__main__":
    main()
