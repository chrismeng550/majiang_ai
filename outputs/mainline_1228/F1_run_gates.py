# -*- coding: utf-8 -*-
"""F1 任务 3/4：候选门禁矩阵（baseline vs A1 秒数口径 drop_stale / A2 fp 短窗回补 / A1+A2）。
输入：稠密、0.9×3 相位、1.2×3 相位、原生稀疏、模拟 cpu_river_fast ×8 种子。
验收门（任务书 §4）：boxRe 均值降 ≥25% 且 removed 同步降；dedup/raw m45 双口径
dP/dR/dTop1 均值 ≥ −1.0pp；order_inversions 均值增量 ≤2；稀疏 dR ≥ −1.5。
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import P1_replay_lib as P1  # noqa: E402
import F1_replay as FR  # noqa: E402
import F1_metrics as FM  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402

OUT = HERE / "F1_gates.json"
OUT_SUM = HERE / "F1_gates_summary.json"

A1 = {"drop_stale_unseen_s": 8.0}
A2 = {"reinstate_enabled": True}
ARMS = {
    "baseline": None,
    "A1_unseen8s": A1,
    "A2_reinstate": A2,
    "A1A2": {**A1, **A2},
}


def service_fn(k, rng, fast):
    return max(0.25, rng.gauss(0.62 if fast else 0.90, 0.11))


def build_inputs():
    d = P1.load_cache(P1.DENSE_NAME)
    s = P1.load_cache(P1.SPARSE_NAME)
    seqs = [("dense0.3", d, (40, 100), "known_strip", False),
            ("native_sparse", s, (40, 100), "prod_fast_exact", False)]
    for step, phases in ((0.9, (0.0, 0.3, 0.6)), (1.2, (0.0, 0.3, 0.6))):
        for ph in phases:
            seqs.append((f"step{step}_ph{ph}", P1.resample_with_phase(d, step, ph), (40, 100), "prod_fast_exact", False))
    for seed in range(8):
        tr = P1.simulate_worker_trace(60.0, 100.0, service_fn, poll_gap=0.38, poll_overhead=0.012,
                                      loop_overhead_s=0.0, bucket_fix=True, seed=seed)
        frames = tr["all_worker_frames"]
        items = P1.select_items_for_trace(d, [f["run_t"] for f in frames])
        for it, w in zip(items, frames):
            it["_fast_flag"] = bool(w["fast"])
        seqs.append((f"worker_seed{seed}", items, (60, 100), "prod_fast_exact", True, tr))
    return seqs


def eval_worker_obs(res, trace):
    frames = trace["all_worker_frames"]
    done = [(w["wall_done"], i) for i, w in enumerate(frames)]
    u_obs, seen = [], set()
    for pt in trace["poll_wall_times"]:
        best_i = None
        for wd, i in done:
            if wd <= pt + 1e-9:
                best_i = i
            else:
                break
        if best_i is None:
            continue
        t_u, rows = res["u_frames"][best_i]
        key = round(float(t_u), 3)
        if key in seen:
            continue
        seen.add(key)
        u_obs.append((float(t_u), rows))
    u_obs.sort(key=lambda x: x[0])
    return u_obs


def main():
    gt_map = CE.load_gt_snapshots()
    seqs = build_inputs()
    results = {"arms": ARMS, "inputs": {}, "pairwise": {}}
    flick = {}
    worker_traces = {}
    for sx in seqs:
        if len(sx) == 6:
            tag, items, seg, policy, is_worker, trace = sx
            worker_traces[tag] = trace
        else:
            tag, items, seg, policy, is_worker = sx
            trace = None
        kw = dict(policy=policy, use_item_fast_flag=is_worker, mem_update_fast=True,
                  hand_skip_on_fast=is_worker,
                  det_mode="live_like" if is_worker else "all",
                  wide_proxy="union_in_wroi", use_stab=False, strict_lock=True,
                  white_guard=True, recheck_n=0)
        arm_res = {}
        for arm, fcfg in ARMS.items():
            res = FR.run_f1_replay(items, collect_stages=False, flicker_cfg=fcfg, **kw)
            u = eval_worker_obs(res, worker_traces[tag]) if is_worker else res["u_frames"]
            m = FM.flicker_metrics(u, seg)
            m["n_frames_used"] = len(u)
            arm_res[arm] = {"u_frames": u, "metrics": m}
        flick[tag] = {arm: {k: v for k, v in arm_res[arm]["metrics"].items()
                            if k in ("removed_events", "renamed_at_pos_events", "order_inversions",
                                     "box_reentries", "box_permanent_gone", "tid_reentries",
                                     "P", "R", "Top1", "pos_R", "n_frames_used")}
                      for arm in ARMS}
        pairs = {}
        for arm in ("A1_unseen8s", "A2_reinstate", "A1A2"):
            cmp = CE.compare_arms(arm_res["baseline"]["u_frames"], arm_res[arm]["u_frames"],
                                  gt_map=gt_map, seg=seg)
            pairs[f"{arm} - baseline"] = {
                "dedup_m45": cmp["paired"]["dedup_gt"]["m45"]["delta"],
                "raw_m45": cmp["paired"]["raw_gt"]["m45"]["delta"],
                "n_common": cmp["n_common_snaps"],
                "churn_base": cmp["paired"]["dedup_gt"]["m45"]["baseline"],
                "churn_cand": cmp["paired"]["dedup_gt"]["m45"]["candidate"],
            }
        results["inputs"][tag] = flick[tag]
        results["pairwise"][tag] = pairs
        b = flick[tag]["baseline"]
        print(f"[{tag}] base boxRe={b['box_reentries']} removed={b['removed_events']} P={b['P']} R={b['R']} Top1={b['Top1']}")
        for arm in ("A1_unseen8s", "A2_reinstate", "A1A2"):
            m = flick[tag][arm]
            dd = pairs[f"{arm} - baseline"]["dedup_m45"]
            print(f"   {arm:14s} boxRe={m['box_reentries']} removed={m['removed_events']} P={m['P']} R={m['R']} "
                  f"Top1={m['Top1']} | dP={dd['dP_pp']:+.2f} dR={dd['dR_pp']:+.2f} dTop1={dd['dTop1_pp']:+.2f}", flush=True)

    # —— 门禁聚合 ——
    def agg(group_tags, arm):
        rows = []
        for tag in group_tags:
            if tag not in flick:
                continue
            b = flick[tag]["baseline"]
            c = flick[tag][arm]
            rows.append((b, c))
        out = {}
        for k in ("box_reentries", "removed_events", "renamed_at_pos_events", "order_inversions"):
            bb = [b[k] for b, _c in rows]
            cc = [c[k] for _b, c in rows]
            out[k] = {"base_mean": round(float(np.mean(bb)), 2), "cand_mean": round(float(np.mean(cc)), 2),
                      "reduction_pct": round(100.0 * (np.mean(bb) - np.mean(cc)) / max(1e-9, np.mean(bb)), 1)}
        for k, key in (("dP", "dP_pp"), ("dR", "dR_pp"), ("dTop1", "dTop1_pp")):
            vals = []
            for tag in group_tags:
                cmp = results["pairwise"].get(tag, {}).get(f"{arm} - baseline")
                if cmp:
                    vals.append(cmp["dedup_m45"][key])
            out[k] = {"mean": round(float(np.mean(vals)), 2), "min": round(float(np.min(vals)), 2),
                      "max": round(float(np.max(vals)), 2), "n": len(vals)} if vals else None
        return out

    worker_tags = [f"worker_seed{i}" for i in range(8)]
    ph_tags = [f"step{st}_ph{ph}" for st, phs in ((0.9, (0.0, 0.3, 0.6)), (1.2, (0.0, 0.3, 0.6))) for ph in phs]
    gates = {}
    for arm in ("A1_unseen8s", "A2_reinstate", "A1A2"):
        gates[arm] = {
            "worker8seeds": agg(worker_tags, arm),
            "lowfps_phases": agg(ph_tags, arm),
            "dense": agg(["dense0.3"], arm),
            "sparse": agg(["native_sparse"], arm),
        }
    results["gates"] = gates
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_SUM.write_text(json.dumps(gates, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)
    print(json.dumps(gates, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
