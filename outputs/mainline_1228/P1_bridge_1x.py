# -*- coding: utf-8 -*-
"""P1 补充实验：真实链差异（white_guard 生产默认门 / 稳定器）+ 修正相位噪声 + 参数配对网格（纯 pkl）。"""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

import P1_replay_lib as P
import dead_ledger_eval_lib as L

HERE = Path(__file__).resolve().parent
OUT = HERE / "P1_bridge_1x_results.json"
TARGET = {"P": 0.5414, "R": 0.4147, "Top1": 0.6465, "pos_R": 0.6458}


def mstats(vals):
    return {"mean": round(statistics.mean(vals), 4), "sd": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "min": round(min(vals), 4), "max": round(max(vals), 4)}


def ev_row(u_frames, seg=(60, 100)):
    r = L.eval_frames(u_frames, seg)
    return {"P": r["precision"], "R": r["recall"], "Top1": r["top1"], "pos_R": r["pos_recall"],
            "snaps": r["snap_times"], "correct": r["correct"], "pred_rows": r["pred_rows"], "gt_rows": r["gt_rows"],
            "churn": [r["churn"]["removed_events"], r["churn"]["renamed_at_pos_events"], r["churn"]["order_inversions"]],
            "removed_per_100tr": r["churn"]["removed_per_100_transitions"]}


def main():
    t0 = time.time()
    dense = P.load_cache(P.DENSE_NAME)
    sparse = P.load_cache(P.SPARSE_NAME)
    out = {}

    # 1) 修正后的离散相位敏感性（phase_s = 0.3*offset，offset 覆盖每个步长内全部稠密相位类）
    ph_rows = []
    for step in (0.6, 0.9, 1.2, 1.8):
        n_ph = max(1, int(round(step / 0.3)))
        for off in range(n_ph):
            ph_s = round(0.3 * off, 4)
            rs = P.resample_with_phase(dense, step, phase_s=ph_s)
            for start_mode, sub in (("mem_from_40", rs), ("mem_from_60", [it for it in rs if float(it["t"]) >= 59.95])):
                for strict_flag in (True, False):
                    for wg in (False, True):
                        res = P.run_p1_replay(sub, strict_lock=strict_flag, policy="known_strip", recheck_n=0,
                                              use_bowl=True, use_stab=True, white_guard=wg)
                        s = ev_row(res["u_frames"], (60, 100))
                        ph_rows.append({"step": step, "phase_s": ph_s, "offset_dense_idx": off,
                                        "start_mode": start_mode, "strict_lock": strict_flag, "white_guard": wg,
                                        "n_items": len(sub), **s})
    out["phase_fixed_rows"] = ph_rows
    ph_agg = {}
    for step in (0.6, 0.9, 1.2, 1.8):
        for start_mode in ("mem_from_40", "mem_from_60"):
            for strict_flag in (True, False):
                for wg in (False, True):
                    sub = [r for r in ph_rows if r["step"] == step and r["start_mode"] == start_mode
                           and r["strict_lock"] == strict_flag and r["white_guard"] == wg]
                    key = f"step={step}|{start_mode}|strict={strict_flag}|wg={int(wg)}"
                    ph_agg[key] = {k: mstats([r[k] for r in sub]) for k in ("P", "R", "Top1", "pos_R", "snaps", "pred_rows")}
    out["phase_fixed_agg"] = ph_agg

    # 2) 细步长补充（step 0.75 / 1.05 / 1.5 / 2.1）* 锁/稳/白门（补充参考，不替代提示词 5 步长网格）
    extra_grid = []
    for step in (0.75, 1.05, 1.5, 2.1):
        rs = P.resample_with_phase(dense, step)
        for strict_flag in (True, False):
            for stab in (True, False):
                for wg in (True, False):
                    res = P.run_p1_replay(rs, strict_lock=strict_flag, policy="known_strip", recheck_n=0,
                                          use_bowl=True, use_stab=stab, white_guard=wg)
                    s40 = ev_row(res["u_frames"], (40, 100))
                    s60 = ev_row(res["u_frames"], (60, 100))
                    extra_grid.append({"step": step, "strict_lock": strict_flag, "use_stab": stab, "white_guard": wg,
                                       "seg40": s40, "seg60": s60})
    out["extra_step_grid"] = extra_grid

    # 3) 轨迹回放：white_guard=True（对齐生产前处理）下交叉 strict_lock × use_stab × 检测策略
    traces = []
    for S_nf, S_f in ((0.86, 0.58), (0.90, 0.62), (0.98, 0.65)):
        for seed in (11, 22, 33, 44):
            tr = P.simulate_worker_trace(
                60.0, 100.0,
                lambda k, rng, fast, nf=S_nf, f=S_f: max(0.25, rng.gauss(f if fast else nf, 0.11)),
                poll_gap=0.38, poll_overhead=0.012, loop_overhead_s=0.0, seed=seed,
            )
            wf = tr["all_worker_frames"]
            sel = P.select_items_for_trace(dense, [x["run_t"] for x in wf])
            assert len(sel) == len(wf)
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
            traces.append((S_nf, S_f, seed, tr, wf, sel, obs_sorted))

    chain_cfgs = [
        ("strict1_stab1_bowl1 (prod默认全链)", dict(strict_lock=True, use_stab=True, use_bowl=True)),
        ("strict1_stab0_bowl1 (关稳定器)", dict(strict_lock=True, use_stab=False, use_bowl=True)),
        ("strict0_stab1_bowl1 (关严格锁)", dict(strict_lock=False, use_stab=True, use_bowl=True)),
        ("strict0_stab0_bowl1 (锁/稳全关)", dict(strict_lock=False, use_stab=False, use_bowl=True)),
        ("strict1_stab1_bowl0 (关碗门)", dict(strict_lock=True, use_stab=True, use_bowl=False)),
        ("strict1_stab0_bowl0 (仅严格锁无碗稳)", dict(strict_lock=True, use_stab=False, use_bowl=False)),
    ]
    pol_cfgs = [
        ("knownStrip_all", dict(policy="known_strip", det_mode="all", use_item_fast_flag=False, mem_update_fast=False)),
        ("prodExact_cls_all", dict(policy="prod_fast_exact", fast1_proxy="cls", det_mode="all", use_item_fast_flag=True, mem_update_fast=True, hand_skip_on_fast=True)),
        ("prodExact_cls_liveDet", dict(policy="prod_fast_exact", fast1_proxy="cls", det_mode="live_like", roi_on_nofast="time_gap", wide_proxy="union_in_wroi", use_item_fast_flag=True, mem_update_fast=True, hand_skip_on_fast=True)),
    ]

    trace_bridge_rows = []
    for strict_stab_tag, skw in chain_cfgs:
        for pname, pkw in pol_cfgs:
            per_trace = []
            for S_nf, S_f, seed, tr, wf, sel, obs_sorted in traces:
                res = P.run_p1_replay(sel, recheck_n=0, white_guard=True, **skw, **pkw)
                u_obs = [(round(wf[i]["run_t"], 4), res["u_frames"][i][1]) for i in obs_sorted]
                s = ev_row(u_obs, (60.0, 100.0))
                s["dist_PR"] = math.hypot(s["P"] - TARGET["P"], s["R"] - TARGET["R"])
                per_trace.append({"S_nf": S_nf, "seed": seed, **s})
            agg = {k: mstats([x[k] for x in per_trace]) for k in ("P", "R", "Top1", "pos_R", "snaps", "pred_rows", "gt_rows", "dist_PR")}
            row = {"chain": strict_stab_tag, "policy_trace": pname, "agg": agg,
                   "mean_err_PR_to_1x": [round(agg["P"]["mean"] - TARGET["P"], 4), round(agg["R"]["mean"] - TARGET["R"], 4)],
                   "per_trace": per_trace}
            trace_bridge_rows.append(row)
    trace_bridge_rows.sort(key=lambda r: r["agg"]["dist_PR"]["mean"])
    out["trace_bridge_rows"] = trace_bridge_rows

    # 4) 关联参数 (occlude_after x assoc_margin) 配对网格（稠密 step0.3 + 低步长 0.9/1.2 + 原生稀疏；不碰留出）
    pair_rows = []
    occl_vals = (2, 3, 4)
    am_vals = (0.10, 0.15, 0.20, 0.30)
    cond_list = [
        ("dense_0.3", P.resample_with_phase(dense, 0.3)),
        ("lowfps_0.9", P.resample_with_phase(dense, 0.9)),
        ("lowfps_1.2", P.resample_with_phase(dense, 1.2)),
        ("native_sparse", sparse),
    ]
    for strict_flag in (True, False):
        for oc in occl_vals:
            for am in am_vals:
                ov = {"occlude_after": oc, "assoc_margin": am}
                r = {}
                for cname, its in cond_list:
                    res = P.run_p1_replay(its, strict_lock=strict_flag, policy="known_strip", recheck_n=0,
                                          use_bowl=True, use_stab=True, white_guard=True, mem_overrides=ov)
                    r[cname] = ev_row(res["u_frames"], (40, 100))
                pair_rows.append({"strict_lock": strict_flag, "occlude_after": oc, "assoc_margin": am, "res": r})
    out["param_pair_grid_wgTrue"] = pair_rows

    # 筛选检查：是否存在某组合在低帧率(step0.9 或 1.2) + 原生稀疏 + 稠密0.3 上都同时 P、R 不劣于默认且至少一处显著提升(>=1pp)
    pair_verdict = []
    for strict_flag in (True, False):
        base = next(x for x in pair_rows if x["strict_lock"] == strict_flag and x["occlude_after"] == 4 and x["assoc_margin"] == 0.20)["res"]
        for pr in pair_rows:
            if not pr["strict_lock"] == strict_flag or (pr["occlude_after"] == 4 and pr["assoc_margin"] == 0.20):
                continue
            ok_all4 = all(pr["res"][c][k] >= base[c][k] - 1e-9 for c in ("dense_0.3", "lowfps_0.9", "lowfps_1.2", "native_sparse") for k in ("P", "R"))
            ok_low_and_sparse = all(pr["res"][c][k] >= base[c][k] - 1e-9 for c in ("lowfps_0.9", "lowfps_1.2", "native_sparse") for k in ("P", "R")) and any(
                pr["res"][c][k] >= base[c][k] + 0.01 for c in ("lowfps_0.9", "lowfps_1.2", "native_sparse") for k in ("P", "R"))
            pair_verdict.append({"strict_lock": strict_flag, "occlude_after": pr["occlude_after"], "assoc_margin": pr["assoc_margin"],
                                 "all4_PR_not_worse": ok_all4, "lowfps_and_sparse_PR_gain": ok_low_and_sparse})
    out["param_pair_verdict"] = pair_verdict

    out["elapsed_s"] = round(time.time() - t0, 2)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[DONE] bridge_1x -> {OUT} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
