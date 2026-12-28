# -*- coding: utf-8 -*-
"""P1 实验脚本 2：归因拆解（①低帧率 ②fast剥分类 ③关联参数 ④检测/ROI与锁策略口径）+ 模拟调度轨迹回放。

全部纯 pkl / 纯 Python 时钟模拟；不碰 ONNX / 1x / 视频 / cache_dyn_280_320.pkl。
"""
from __future__ import annotations

import itertools
import json
import math
import statistics
import time
from pathlib import Path

import P1_replay_lib as P
import replay_official as R
import dead_ledger_eval_lib as L

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "P1_attribution_results.json"

KEYS = ("P", "R", "Top1", "pos_R", "churn", "lblChg", "snaps", "correct", "pred_rows", "gt_rows")
TARGET_1X = {
    # 主线 A 组（v2 关 = 生产默认严格锁 v1）实测均值与单 pass 值
    "A1": {"P": 0.5549, "R": 0.3646, "Top1": 0.6733, "pos_R": 0.5415, "snaps": 33, "correct": 101, "pred_rows": 182, "gt_rows": 277, "n_raw_frames": 45, "lag": 1.49},
    "A2": {"P": 0.5280, "R": 0.4648, "Top1": 0.6197, "pos_R": 0.7500, "snaps": 35, "correct": 132, "pred_rows": 250, "gt_rows": 284, "n_raw_frames": 51, "lag": 1.33},
    "mean": {"P": 0.5414, "R": 0.4147, "Top1": 0.6465, "pos_R": 0.6458},
}


def mstats(vals):
    return {"mean": round(statistics.mean(vals), 4), "sd": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "min": round(min(vals), 4), "max": round(max(vals), 4)}


def summarize_keys(res, seg=(40, 100)):
    s = P.summarize_p1(res, seg)
    return {k: s[k] for k in KEYS}


def main():
    t0 = time.time()
    dense = P.load_cache(P.DENSE_NAME)
    sparse = P.load_cache(P.SPARSE_NAME)
    out: dict = {"target_1x": TARGET_1X}

    # ---------- A. 从 0.8631 到生产 prod_v1 稠密的精确 Shapley 四因子分解（复用 P1_grid_results.json bridge16） ----------
    gdata = json.loads((HERE / "P1_grid_results.json").read_text(encoding="utf-8"))
    b16 = {(r["recheck_n"], r["strict_lock"], r["use_bowl"], r["use_stab"]): r for r in gdata["bridge16"]}
    # 起点 (4, False, False, False) = 0.8631/0.8287；终点 (0, True, True, True) = prod_v1
    start_state = (4, False, False, False)
    end_state = (0, True, True, True)
    factors = [
        ("recheck_4_to_0", 0, 4, 0),
        ("strict_lock_off_to_on", 1, False, True),
        ("bowl_on", 2, False, True),
        ("stabilizer_on", 3, False, True),
    ]

    def vec_state(s, idxs_on):
        s = list(s)
        for _, pos, _, v_to in factors:
            pass
        return tuple(s)

    shapley_pipeline = {}
    for metric in ("P", "R", "Top1", "pos_R"):
        contrib = {f[0]: [] for f in factors}
        for perm in itertools.permutations(range(len(factors))):
            cur = list(start_state)
            prev_val = b16[tuple(cur)][metric]
            for fi in perm:
                _, pos, _, v_to = factors[fi]
                cur[pos] = v_to
                new_val = b16[tuple(cur)][metric]
                contrib[factors[fi][0]].append(new_val - prev_val)
                prev_val = new_val
        shapley_pipeline[metric] = {
            f[0]: round(statistics.mean(contrib[f[0]]), 4) for f in factors
        }
        shapley_pipeline[metric]["sum_delta"] = round(sum(shapley_pipeline[metric][f[0]] for f in factors), 4)
        shapley_pipeline[metric]["actual_total_delta"] = round(
            b16[end_state][metric] - b16[start_state][metric], 4)
    out["shapley_pipeline_0p8631_to_prod_v1"] = {
        "start": {k: b16[start_state][k] for k in KEYS},
        "end": {k: b16[end_state][k] for k in KEYS},
        "shapley": shapley_pipeline,
    }
    print("[A] pipeline shapley P:", shapley_pipeline["P"], "R:", shapley_pipeline["R"], flush=True)

    # 顺序桥（直观路径）：0.8631 -> recheck0 -> strict v1 -> bowl -> stab 的逐步值（两种顺序）
    for tag, order in (
        ("seq_recheck_then_strict_then_bowl_then_stab", [0, 1, 2, 3]),
        ("seq_strict_then_recheck_then_stab_then_bowl", [1, 0, 3, 2]),
    ):
        cur = list(start_state)
        steps_out = [{"stage": "start_0.8631_OFF", **{k: b16[tuple(cur)][k] for k in KEYS}}]
        for fi in order:
            _, pos, _, v_to = factors[fi]
            cur[pos] = v_to
            steps_out.append({"stage": factors[fi][0], **{k: b16[tuple(cur)][k] for k in KEYS}})
        out.setdefault("sequential_bridges", {})[tag] = steps_out

    # ---------- B. 采样相位敏感性 + 会话起点 40s vs 60s（解释 1x 33~35 snaps 与 pass 间噪声） ----------
    phase_rows = []
    for step in (0.6, 0.9, 1.2, 1.8):
        for j in range(6):
            ph = round(step * j / 6.0, 4)
            rs = P.resample_with_phase(dense, step, phase_s=ph)
            for start_mode, sub in (
                ("mem_from_40", rs),
                ("mem_from_60", [it for it in rs if float(it["t"]) >= 59.95]),
            ):
                for strict_flag in (True, False):
                    res = P.run_p1_replay(sub, strict_lock=strict_flag, policy="known_strip", recheck_n=0,
                                          use_bowl=True, use_stab=True)
                    s60 = P.summarize_p1(res, (60, 100))
                    phase_rows.append({
                        "step": step, "phase_s": ph, "phase_j": j, "start_mode": start_mode,
                        "strict_lock": strict_flag, "n_items": len(sub),
                        **{k: s60[k] for k in KEYS},
                    })
    out["phase_sensitivity_rows"] = phase_rows
    phase_agg = {}
    for step in (0.6, 0.9, 1.2, 1.8):
        for start_mode in ("mem_from_40", "mem_from_60"):
            for strict_flag in (True, False):
                sub = [r for r in phase_rows if r["step"] == step and r["start_mode"] == start_mode and r["strict_lock"] == strict_flag]
                phase_agg[f"step={step}|{start_mode}|strict={strict_flag}"] = {
                    k: mstats([r[k] for r in sub]) for k in ("P", "R", "Top1", "pos_R", "snaps", "pred_rows")
                }
    out["phase_sensitivity_agg"] = phase_agg
    print("[B] phase agg step=0.9 mem60 strict=True P/R/snaps:",
          phase_agg["step=0.9|mem_from_60|strict=True"]["P"],
          phase_agg["step=0.9|mem_from_60|strict=True"]["R"],
          phase_agg["step=0.9|mem_from_60|strict=True"]["snaps"], flush=True)

    # ---------- C. ①低帧率 vs ②fast剥分类 精确二因子 Shapley（固定生产视图链与关联参数，剥离两者交互顺序依赖） ----------
    shapley12 = []
    for strict_flag in (True, False):
        for mem_fast_flag in (False, True):
            for S in (0.9, 1.2, 1.8):
                for q in (0.25, 0.5):
                    for todo_mode in (("known_fast", "unmatched_tracks") if (S == 1.2 and q == 0.5) else ("known_fast",)):
                        def build_items(step, enable_fast, offset=0):
                            base = P.resample_with_phase(dense, step)
                            period = max(1, int(round(1.0 / q)))
                            out_it = []
                            for idx, it in enumerate(base):
                                it2 = dict(it)
                                it2["_fast_flag"] = bool(enable_fast and ((idx + offset) % period == 0))
                                out_it.append(it2)
                            return out_it

                        # 为避免固定相位 q 分配带来的偏差，对 4 个 offset 取均值作为每个角的值
                        corners = {(0, 0): [], (1, 0): [], (0, 1): [], (1, 1): []}
                        for offset in range(4):
                            c00_it = build_items(0.3, False, offset)
                            c10_it = build_items(S, False, offset)
                            c01_it = build_items(0.3, True, offset)
                            c11_it = build_items(S, True, offset)
                            for ckey, its in (("00", c00_it), ("10", c10_it), ("01", c01_it), ("11", c11_it)):
                                kmap = {"00": (0, 0), "10": (1, 0), "01": (0, 1), "11": (1, 1)}
                                res = P.run_p1_replay(
                                    its, strict_lock=strict_flag, policy="fast_mix",
                                    use_item_fast_flag=True, recheck_n=0, use_bowl=True, use_stab=True,
                                    todo_mode=todo_mode, mem_update_fast=mem_fast_flag,
                                )
                                corners[kmap[ckey]].append(summarize_keys(res, (40, 100)))
                        avg = {}
                        for ck, arr in corners.items():
                            avg[ck] = {m: statistics.mean(r[m] for r in arr) for m in ("P", "R", "Top1", "pos_R")}
                        shap = {}
                        for m in ("P", "R", "Top1", "pos_R"):
                            c00, c10, c01, c11 = avg[(0, 0)][m], avg[(1, 0)][m], avg[(0, 1)][m], avg[(1, 1)][m]
                            phi1 = 0.5 * ((c10 - c00) + (c11 - c01))
                            phi2 = 0.5 * ((c01 - c00) + (c11 - c10))
                            shap[m] = {
                                "phi_low_fps": round(phi1, 4), "phi_fast_cls_strip": round(phi2, 4),
                                "sum": round(phi1 + phi2, 4), "total_C11_minus_C00": round(c11 - c00, 4),
                                "interaction": round((c11 - c01) - (c10 - c00), 4),
                                "C00": round(c00, 4), "C10": round(c10, 4), "C01": round(c01, 4), "C11": round(c11, 4),
                            }
                        shapley12.append({
                            "strict_lock": strict_flag, "mem_update_fast": mem_fast_flag, "S": S, "q": q,
                            "todo_mode": todo_mode, "shapley": shap,
                        })
    out["shapley_lowfps_vs_fast"] = shapley12
    print("[C] shapley lowfps vs fast done, n=", len(shapley12), flush=True)

    # ---------- D. ③关联参数敏感性（occlude_after / assoc_margin / lock_min_hits） ----------
    assoc_variants = [
        ("default_4_020_2", None),
        ("prompt_alt_2_040_3", {"occlude_after": 2, "assoc_margin": 0.40, "lock_min_hits": 3}),
        ("occl2_only", {"occlude_after": 2}),
        ("occl3_only", {"occlude_after": 3}),
        ("occl6_only", {"occlude_after": 6}),
        ("m040_only", {"assoc_margin": 0.40}),
        ("m010_only", {"assoc_margin": 0.10}),
        ("h3_only", {"lock_min_hits": 3}),
    ]
    assoc_rows = []
    cond_items = {
        "step0.3_known": (P.resample_with_phase(dense, 0.3), "known_strip", False, {}),
        "step0.9_known": (P.resample_with_phase(dense, 0.9), "known_strip", False, {}),
        "step1.2_known": (P.resample_with_phase(dense, 1.2), "known_strip", False, {}),
        "step0.9_fast_dt1.2": (P.resample_with_phase(dense, 0.9), "fast_mix", True, {"dt_fast": 1.2}),
        "step1.2_fast_dt1.2": (P.resample_with_phase(dense, 1.2), "fast_mix", True, {"dt_fast": 1.2}),
        "native_sparse_known": (sparse, "known_strip", False, {}),
    }
    for strict_flag in (True, False):
        for cond_name, (its, pol, is_fastmix, extra) in cond_items.items():
            for vname, ov in assoc_variants:
                kw = dict(extra)
                dt_fast = kw.pop("dt_fast", 1.2)
                res = P.run_p1_replay(
                    its, strict_lock=strict_flag, policy=pol, dt_fast=dt_fast,
                    recheck_n=0, use_bowl=True, use_stab=True, mem_overrides=ov,
                )
                s = summarize_keys(res, (40, 100))
                assoc_rows.append({"strict_lock": strict_flag, "cond": cond_name, "variant": vname,
                                   "mem_overrides": ov, **s})
    out["assoc_sensitivity_rows"] = assoc_rows

    # ---------- E. 模拟实时 worker 调度轨迹回放（吞吐/滞后校准 → 不校准准确率，直接看 P/R 落点） ----------
    trace_cfgs = [
        # (name, kw overrides on top of base trace run)
        ("1_knownStrip_detAll_memFast0", dict(policy="known_strip", det_mode="all", mem_update_fast=False, use_item_fast_flag=False)),
        ("2_fastMix_flag_detAll_w1", dict(policy="fast_mix", det_mode="all", mem_update_fast=False, use_item_fast_flag=True)),
        ("3_fastMix_flag_detAll_wFast", dict(policy="fast_mix", det_mode="all", mem_update_fast=True, hand_skip_on_fast=True, use_item_fast_flag=True)),
        ("4_prodExact_cls_detAll", dict(policy="prod_fast_exact", fast1_proxy="cls", det_mode="all", mem_update_fast=True, hand_skip_on_fast=True, use_item_fast_flag=True)),
        ("5_prodExact_det_detAll", dict(policy="prod_fast_exact", fast1_proxy="det", det_mode="all", mem_update_fast=True, hand_skip_on_fast=True, use_item_fast_flag=True)),
        ("6_knownStrip_liveDet_tg", dict(policy="known_strip", det_mode="live_like", roi_on_nofast="time_gap", wide_proxy="union_in_wroi", use_item_fast_flag=True)),
        ("7_fastMix_liveDet_tg_wideU", dict(policy="fast_mix", det_mode="live_like", roi_on_nofast="time_gap", wide_proxy="union_in_wroi", use_item_fast_flag=True)),
        ("8_fastMix_liveDet_tg_wideROI", dict(policy="fast_mix", det_mode="live_like", roi_on_nofast="time_gap", wide_proxy="roi_only_in_wroi", use_item_fast_flag=True)),
        ("9_fastMix_liveDet_alwaysROI_wU", dict(policy="fast_mix", det_mode="live_like", roi_on_nofast="always", wide_proxy="union_in_wroi", use_item_fast_flag=True)),
        ("10_prodExact_liveDet_tg_wU_cls", dict(policy="prod_fast_exact", fast1_proxy="cls", det_mode="live_like", roi_on_nofast="time_gap", wide_proxy="union_in_wroi", mem_update_fast=True, hand_skip_on_fast=True, use_item_fast_flag=True)),
        ("11_prodExact_liveDet_tg_wROI_cls", dict(policy="prod_fast_exact", fast1_proxy="cls", det_mode="live_like", roi_on_nofast="time_gap", wide_proxy="roi_only_in_wroi", mem_update_fast=True, hand_skip_on_fast=True, use_item_fast_flag=True)),
    ]

    trace_rows = []
    trace_meta_list = []
    for S_nf, S_f in ((0.86, 0.58), (0.90, 0.62), (0.98, 0.65)):
        for seed in (11, 22, 33, 44):
            tr = P.simulate_worker_trace(
                60.0, 100.0,
                lambda k, rng, fast, nf=S_nf, f=S_f: max(0.25, rng.gauss(f if fast else nf, 0.11)),
                poll_gap=0.38, poll_overhead=0.012, loop_overhead_s=0.0, seed=seed,
            )
            wf = tr["all_worker_frames"]
            run_ts = [x["run_t"] for x in wf]
            sel = P.select_items_for_trace(dense, run_ts)
            assert len(sel) == len(wf), (len(sel), len(wf))
            for it, w in zip(sel, wf):
                it["_fast_flag"] = bool(w["fast"])
                it["_wall_done"] = float(w["wall_done"])
            # 浏览器在轮询时刻实际看到的最新结果 index 集合（复刻 real_1x_abba raw_by_res_t）
            obs_idx = set()
            for wp in tr["poll_wall_times"]:
                last_i = None
                for i, w in enumerate(wf):
                    if w["wall_done"] <= wp + 1e-6:
                        last_i = i
                    else:
                        break
                if last_i is not None:
                    rt = wf[last_i]["run_t"]
                    if 60.0 - 0.5 <= rt <= 100.0 + 1.0:
                        obs_idx.add(last_i)
            obs_idx_sorted = sorted(obs_idx, key=lambda i: wf[i]["run_t"])
            obs_rt_list = [wf[i]["run_t"] for i in obs_idx_sorted]
            obs_fast_flags = [wf[i]["fast"] for i in obs_idx_sorted]
            trace_info = {
                "S_nf": S_nf, "S_f": S_f, "seed": seed,
                "n_worker_frames": len(wf), "n_raw_frames_obs": len(obs_idx_sorted),
                "res_t_range_obs": ([round(min(obs_rt_list), 2), round(max(obs_rt_list), 2)] if obs_rt_list else None),
                "lag_mean_obs": round(sum(p["lag"] for p in tr["polls"]) / max(1, len(tr["polls"])), 3),
                "lag_req_minus_res_mean_real1x": tr["lag_req_minus_res_mean"],
                "fast_frac_obs": round(sum(1 for x in obs_fast_flags if x) / max(1, len(obs_fast_flags)), 4),
            }
            trace_meta_list.append(trace_info)

            for strict_flag in (True, False):
                for cname, ckw in trace_cfgs:
                    # strict_lock=False 时只跑精简子集以控制时间
                    if not strict_flag and cname not in (
                        "1_knownStrip_detAll_memFast0", "2_fastMix_flag_detAll_w1",
                        "7_fastMix_liveDet_tg_wideU", "8_fastMix_liveDet_tg_wideROI", "10_prodExact_liveDet_tg_wU_cls",
                    ):
                        continue
                    base_kw = dict(strict_lock=strict_flag, recheck_n=0, use_bowl=True, use_stab=True)
                    base_kw.update(ckw)
                    res = P.run_p1_replay(sel, **base_kw)
                    # 只取在轮询中被观察到的帧（与 real_1x_abba 的 pairs_res_in 完全一致），时间戳用 auto_result.t (=run_t)
                    u_obs = [(round(wf[i]["run_t"], 4), res["u_frames"][i][1]) for i in obs_idx_sorted]
                    # seq 同步过滤供 summarize 的稳定性指标
                    seq_obs = [res["seq"][i] for i in obs_idx_sorted]
                    r_ev = L.eval_frames(u_obs, (60.0, 100.0))
                    from eval_stable_river import stability_metrics
                    st = stability_metrics(seq_obs)
                    ch = r_ev["churn"]
                    row = {
                        **trace_info, "strict_lock": strict_flag, "trace_cfg": cname,
                        "P": r_ev["precision"], "R": r_ev["recall"], "Top1": r_ev["top1"], "pos_R": r_ev["pos_recall"],
                        "snaps": r_ev["snap_times"], "correct": r_ev["correct"], "pred_rows": r_ev["pred_rows"], "gt_rows": r_ev["gt_rows"],
                        "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
                        "lblChg": st["label_changes"], "over4": res["over4"], "max_tile": res["max_tile"],
                        "ord_viol": res["ord_viol"],
                    }
                    # 与主线 A 均值画像距离（P、R 为主，附 Top1/pos_R 参考）
                    tp, tr_ = TARGET_1X["mean"]["P"], TARGET_1X["mean"]["R"]
                    row["dist_PR"] = round(math.hypot(row["P"] - tp, row["R"] - tr_), 4)
                    row["err_P"] = round(row["P"] - tp, 4)
                    row["err_R"] = round(row["R"] - tr_, 4)
                    trace_rows.append(row)
    out["trace_replay_rows"] = trace_rows

    # 按 strict_lock=True 分组汇总每个 trace_cfg 在 12 条轨迹上的均值与标准差
    agg = {}
    for strict_flag in (True, False):
        for cname, _ in trace_cfgs:
            sub = [r for r in trace_rows if r["strict_lock"] == strict_flag and r["trace_cfg"] == cname]
            if not sub:
                continue
            agg[f"strict={strict_flag}|{cname}"] = {
                "n_traces": len(sub),
                **{k: mstats([r[k] for r in sub]) for k in ("P", "R", "Top1", "pos_R", "snaps", "pred_rows", "gt_rows", "n_raw_frames_obs", "lag_mean_obs", "fast_frac_obs")},
            }
    out["trace_replay_agg"] = agg

    # ---------- F. 最接近 CPU 1x 画像的组合排名（稠密均匀 step 网格 vs 模拟轨迹回放） ----------
    tp, tr_, ttop, tpos = (TARGET_1X["mean"]["P"], TARGET_1X["mean"]["R"],
                           TARGET_1X["mean"]["Top1"], TARGET_1X["mean"]["pos_R"])
    grid_cands = []
    for r in gdata["grid"]:
        if r["strict_lock"] and r["ctor"] == "prod":
            d_pr = math.hypot(r["P"] - tp, r["R"] - tr_)
            d_full = math.sqrt((r["P"] - tp) ** 2 + (r["R"] - tr_) ** 2 + (r["Top1"] - ttop) ** 2 + (r["pos_R"] - tpos) ** 2)
            grid_cands.append({"policy_name": r["policy_name"], "step_label": r["step_label"], "mode": r["mode"],
                               "P": r["P"], "R": r["R"], "Top1": r["Top1"], "pos_R": r["pos_R"], "snaps": r["snaps"],
                               "churn": r["churn"], "lblChg": r["lblChg"],
                               "err_P": round(r["P"] - tp, 4), "err_R": round(r["R"] - tr_, 4),
                               "err_Top1": round(r["Top1"] - ttop, 4), "err_pos_R": round(r["pos_R"] - tpos, 4),
                               "dist_PR": round(d_pr, 4), "dist_4metric": round(d_full, 4)})
    grid_cands.sort(key=lambda x: x["dist_PR"])
    out["closest_grid_by_PR"] = grid_cands[:10]
    out["closest_grid_by_4metric"] = sorted(grid_cands, key=lambda x: x["dist_4metric"])[:10]

    tr_cands = []
    for key, a in out["trace_replay_agg"].items():
        pm, rm = a["P"]["mean"], a["R"]["mean"]
        tm, posm = a["Top1"]["mean"], a["pos_R"]["mean"]
        d_pr = math.hypot(pm - tp, rm - tr_)
        d_full = math.sqrt((pm - tp) ** 2 + (rm - tr_) ** 2 + (tm - ttop) ** 2 + (posm - tpos) ** 2)
        tr_cands.append({"key": key, "P_mean": pm, "R_mean": rm, "Top1_mean": tm, "pos_R_mean": posm,
                         "P_sd": a["P"]["sd"], "R_sd": a["R"]["sd"],
                         "snaps_mean": a["snaps"]["mean"], "pred_rows_mean": a["pred_rows"]["mean"], "gt_rows_mean": a["gt_rows"]["mean"],
                         "err_P": round(pm - tp, 4), "err_R": round(rm - tr_, 4),
                         "err_Top1": round(tm - ttop, 4), "err_pos_R": round(posm - tpos, 4),
                         "dist_PR": round(d_pr, 4), "dist_4metric": round(d_full, 4)})
    tr_cands.sort(key=lambda x: x["dist_PR"])
    out["closest_trace_by_PR"] = tr_cands

    out["elapsed_s"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[DONE] attribution -> {OUT_JSON} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
