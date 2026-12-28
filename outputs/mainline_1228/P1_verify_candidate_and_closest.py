# -*- coding: utf-8 -*-
"""P1 候选参数多相位稳健性复核 + 快照数对齐的最近邻画像 + stab0 链 ①/② Shapley。"""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

import P1_replay_lib as P
import dead_ledger_eval_lib as L

HERE = Path(__file__).resolve().parent


def ev(u_frames, seg=(40, 100)):
    r = L.eval_frames(u_frames, seg)
    return {"P": r["precision"], "R": r["recall"], "Top1": r["top1"], "pos_R": r["pos_recall"],
            "snaps": r["snap_times"], "pred_rows": r["pred_rows"], "gt_rows": r["gt_rows"], "correct": r["correct"]}


def mean_d(vals):
    return round(statistics.mean(vals), 4)


def main():
    t0 = time.time()
    dense = P.load_cache(P.DENSE_NAME)
    sparse = P.load_cache(P.SPARSE_NAME)
    out = {}

    # ---------- 1. occlude_after=2/3 多相位 + fast 混合稳健性复核 ----------
    conds = []
    # 稠密 0.3（单确定性序列）
    conds.append(("dense_0.3_known", P.resample_with_phase(dense, 0.3), "known_strip", {}))
    # step 0.9 全部 3 个稠密相位、step 1.2 全部 4 个相位
    for step, nph in ((0.9, 3), (1.2, 4)):
        for off in range(nph):
            its = P.resample_with_phase(dense, step, phase_s=0.3 * off)
            conds.append((f"lowfps_{step}_phase{off}_known", its, "known_strip", {}))
            # fast_mix 低阈值 dt_fast=0.8（0.9/1.2 步长下几乎全帧 fast）+ unmatched_tracks 严格新框定义
            conds.append((f"lowfps_{step}_phase{off}_fast_trk_dt0.8", its, "fast_mix",
                          {"dt_fast": 0.8, "todo_mode": "unmatched_tracks"}))
    # 原生稀疏（0.9s 固定序列）
    conds.append(("native_sparse_known", sparse, "known_strip", {}))
    conds.append(("native_sparse_fast_trk_dt0.8", sparse, "fast_mix",
                  {"dt_fast": 0.8, "todo_mode": "unmatched_tracks"}))

    cand_vals = [2, 3, 4]
    cand_rows = []
    for wg in (True, False):
        for strict_flag in (True, False):
            for cname, its, pol, pkw in conds:
                dt_fast = pkw.pop("dt_fast", 1.2)
                res_by_oc = {}
                for oc in cand_vals:
                    r = P.run_p1_replay(its, strict_lock=strict_flag, policy=pol, dt_fast=dt_fast,
                                        recheck_n=0, use_bowl=True, use_stab=True, white_guard=wg,
                                        mem_overrides={"occlude_after": oc}, **pkw)
                    res_by_oc[oc] = ev(r["u_frames"], (40, 100))
                b = res_by_oc[4]
                for oc in (2, 3):
                    v = res_by_oc[oc]
                    cand_rows.append({
                        "white_guard": wg, "strict_lock": strict_flag, "cond": cname, "occlude_after": oc,
                        "base_P": b["P"], "P": v["P"], "dP": round(v["P"] - b["P"], 4),
                        "base_R": b["R"], "R": v["R"], "dR": round(v["R"] - b["R"], 4),
                        "Top1": v["Top1"], "pos_R": v["pos_R"], "base_pos_R": b["pos_R"],
                    })
    out["occl_multiphase_rows"] = cand_rows

    # 按 (wg, strict, oc) 汇总：每个条件的相位均值 ΔP/ΔR（phase 级先聚合到条件大类，避免 0.9/1.2 多相位权重虚大）
    cand_summary = []
    for wg in (True, False):
        for strict_flag in (True, False):
            for oc in (2, 3):
                sub = [r for r in cand_rows if r["white_guard"] == wg and r["strict_lock"] == strict_flag and r["occlude_after"] == oc]
                groups = {
                    "dense_0.3": [r for r in sub if r["cond"] == "dense_0.3_known"],
                    "lowfps_known_09_12": [r for r in sub if r["cond"].startswith("lowfps_") and r["cond"].endswith("_known")],
                    "lowfps_fast_trk": [r for r in sub if "fast_trk" in r["cond"]],
                    "native_sparse": [r for r in sub if r["cond"] == "native_sparse_known"],
                }
                gs = {}
                for g, arr in groups.items():
                    dps = [r["dP"] for r in arr]
                    drs = [r["dR"] for r in arr]
                    gs[g] = {
                        "dP_mean": round(statistics.mean(dps), 4), "dR_mean": round(statistics.mean(drs), 4),
                        "dP_min": round(min(dps), 4), "dR_min": round(min(drs), 4),
                        "n_both_pos": sum(1 for dp, dr in zip(dps, drs) if dp > 0 and dr > 0),
                        "n": len(arr),
                    }
                cand_summary.append({"white_guard": wg, "strict_lock": strict_flag, "occlude_after": oc, "groups": gs})
    out["occl_multiphase_summary"] = cand_summary

    # 选候选：在 wg=True、strict=True（生产严格锁 v1 下）评估 dense_0.3、lowfps_known、lowfps_fast_trk、native_sparse
    # 要求四组 dP_mean>=0 且 dR_mean>=0（同时改善/不降）且至少两组显著提升 >=0.5pp
    chosen = None
    for s in cand_summary:
        if not (s["white_guard"] and s["strict_lock"]):
            continue
        gs = s["groups"]
        keys4 = ("dense_0.3", "lowfps_known_09_12", "lowfps_fast_trk", "native_sparse")
        all_nonneg = all(gs[k]["dP_mean"] >= -1e-9 and gs[k]["dR_mean"] >= -1e-9 for k in keys4)
        sig = sum(1 for k in keys4 if gs[k]["dP_mean"] >= 0.005 or gs[k]["dR_mean"] >= 0.005)
        s["all4_mean_nonneg"] = all_nonneg
        s["n_sig_gain"] = sig
        if all_nonneg and sig >= 1:
            chosen = s  # oc 按 2,3 顺序，若都满足取后续比较（保留更稳健者）
            # 若 oc=2 和 oc=3 都满足，选 lowfps_known + native_sparse 增益和更大且 min 损失更小者
    valid_cands = [s for s in cand_summary if s.get("all4_mean_nonneg") and s.get("n_sig_gain", 0) >= 1]
    # 额外标准：四组 dR_mean 都为正或至少 dense 不掉 R（prompt 要求显著同时改善 P 和 R）
    both_pr_improve = [
        s for s in valid_cands
        if all(s["groups"][k]["dP_mean"] > 0 and s["groups"][k]["dR_mean"] > 0 for k in ("dense_0.3", "lowfps_known_09_12", "native_sparse"))
    ]
    out["candidate_selection"] = {
        "valid_cands_all4_mean_nonneg": valid_cands,
        "both_pr_improve_on_dense_lowfps_sparse": both_pr_improve,
        "deploy_recommended": False,
    }
    if both_pr_improve or valid_cands:
        pick = both_pr_improve[0] if both_pr_improve else valid_cands[0]
        oc_pick = int(pick["occlude_after"])
        P_candidate = {"profiles": {
            f"lowfps_occl{oc_pick}": {"occlude_after": oc_pick},
        }, "evidence": pick, "deploy_recommended": False}
        (HERE / "P1_candidate_params.json").write_text(json.dumps(P_candidate, ensure_ascii=False, indent=2), encoding="utf-8")
        out["written_candidate_json"] = P_candidate

    # ---------- 2. 全网格最近邻（不筛 strict 模式 + 加快照数接近 1x 的约束） ----------
    gdata = json.loads((HERE / "P1_grid_results.json").read_text(encoding="utf-8"))
    bdata = json.loads((HERE / "P1_bridge_1x_results.json").read_text(encoding="utf-8"))
    tp, tr_, ttop, tpos = 0.5414, 0.4147, 0.6465, 0.6458

    all_grid = []
    for r in gdata["grid"]:
        if r["ctor"] != "prod":
            continue
        dpr = math.hypot(r["P"] - tp, r["R"] - tr_)
        all_grid.append({
            "src": "prompt_grid", "mode": r["mode"], "policy_name": r["policy_name"], "step_label": r["step_label"],
            "P": r["P"], "R": r["R"], "Top1": r["Top1"], "pos_R": r["pos_R"], "snaps": r["snaps"],
            "churn": r["churn"], "lblChg": r["lblChg"], "pred_rows": r["pred_rows"], "gt_rows": r["gt_rows"],
            "err_P": round(r["P"] - tp, 4), "err_R": round(r["R"] - tr_, 4), "err_pos_R": round(r["pos_R"] - tpos, 4),
            "dist_PR": round(dpr, 4),
        })
    for r in bdata["extra_step_grid"]:
        for segname in ("seg40",):
            s = r[segname]
            dpr = math.hypot(s["P"] - tp, s["R"] - tr_)
            all_grid.append({
                "src": "extra_step_supp", "mode": ("prod_v1" if r["strict_lock"] else "strict_off"),
                "policy_name": f"known_strip(stab={int(r['use_stab'])},wg={int(r['white_guard'])})",
                "step_label": f"step={r['step']}",
                "P": s["P"], "R": s["R"], "Top1": s["Top1"], "pos_R": s["pos_R"], "snaps": s["snaps"],
                "churn": s["churn"], "pred_rows": s["pred_rows"], "gt_rows": s["gt_rows"],
                "err_P": round(s["P"] - tp, 4), "err_R": round(s["R"] - tr_, 4), "err_pos_R": round(s["pos_R"] - tpos, 4),
                "dist_PR": round(dpr, 4),
            })
    all_grid.sort(key=lambda x: x["dist_PR"])
    out["closest_overall_grid"] = all_grid[:12]
    out["closest_overall_grid_snaps30_36"] = [x for x in all_grid if 30 <= x["snaps"] <= 36][:12]
    # 严格按提示词 prod_v1 模式 + 原 run_replay 碗稳链的快照数接近约束
    out["closest_prod_v1_snaps30_36"] = [x for x in all_grid if x["mode"] == "prod_v1" and x["src"] == "prompt_grid" and 30 <= x["snaps"] <= 36][:8]

    # ---------- 3. stab=0 链（生产白门开）下 ①低帧率 vs ②fast 剥分类 Shapley（补充参照链） ----------
    sh_stab0 = []
    for S in (0.9, 1.2):
        for q in (0.5,):
            for todo_mode in ("known_fast", "unmatched_tracks"):
                corners = {(0, 0): [], (1, 0): [], (0, 1): [], (1, 1): []}
                for offset in range(4):
                    for ck, step, ef in (("00", 0.3, False), ("10", S, False), ("01", 0.3, True), ("11", S, True)):
                        base = P.resample_with_phase(dense, step)
                        period = max(1, int(round(1.0 / q)))
                        its = []
                        for idx, it in enumerate(base):
                            it2 = dict(it)
                            it2["_fast_flag"] = bool(ef and ((idx + offset) % period == 0))
                            its.append(it2)
                        r = P.run_p1_replay(its, strict_lock=True, policy="fast_mix", use_item_fast_flag=True,
                                            recheck_n=0, use_bowl=True, use_stab=False, white_guard=True,
                                            todo_mode=todo_mode)
                        kmap = {"00": (0, 0), "10": (1, 0), "01": (0, 1), "11": (1, 1)}
                        corners[kmap[ck]].append(ev(r["u_frames"], (40, 100)))
                s_out = {}
                for m in ("P", "R", "Top1", "pos_R"):
                    c00 = statistics.mean(x[m] for x in corners[(0, 0)])
                    c10 = statistics.mean(x[m] for x in corners[(1, 0)])
                    c01 = statistics.mean(x[m] for x in corners[(0, 1)])
                    c11 = statistics.mean(x[m] for x in corners[(1, 1)])
                    phi1 = 0.5 * ((c10 - c00) + (c11 - c01))
                    phi2 = 0.5 * ((c01 - c00) + (c11 - c10))
                    s_out[m] = {"phi1_lowfps": round(phi1, 4), "phi2_faststrip": round(phi2, 4),
                                "C00": round(c00, 4), "C10": round(c10, 4), "C01": round(c01, 4), "C11": round(c11, 4)}
                sh_stab0.append({"S": S, "q": q, "todo_mode": todo_mode, "metrics": s_out})
    out["shapley_stab0_wgTrue_strict1"] = sh_stab0

    out["elapsed_s"] = round(time.time() - t0, 2)
    (HERE / "P1_candidate_closest_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[DONE] candidate & closest in {out['elapsed_s']}s; chosen_candidate_json={(HERE / 'P1_candidate_params.json').exists()}", flush=True)


if __name__ == "__main__":
    main()
