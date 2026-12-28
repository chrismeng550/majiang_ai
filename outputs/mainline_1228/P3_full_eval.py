# -*- coding: utf-8 -*-
"""P3 任务 C/D 完整评测矩阵：dense 0.3 / step 0.9·1.2·1.8 多相位 / 原生稀疏 / worker 多种子 × stab True/False。

主判读统一用 COORD_paired_eval.compare_arms（共同 GT 快照）；绝不读留出缓存。
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import P1_replay_lib as P1  # noqa: E402
import P3_eval as PE  # noqa: E402
from P3_lock_anchor_policy import RECOMMENDED_CONFIG  # noqa: E402

DENSE = PE.DENSE_NAME
SPARSE = PE.SPARSE_NAME


def _delta(p: dict, mode="dedup_gt.m45") -> dict:
    return p["paired"][mode]["delta"]


def _brief(p: dict) -> dict:
    d45 = _delta(p, "dedup_gt.m45")
    r45 = _delta(p, "raw_gt.m45")
    m30 = _delta(p, "dedup_gt.m30")
    b = p["paired"]["dedup_gt.m45"]["baseline"]
    c = p["paired"]["dedup_gt.m45"]["candidate"]
    return {
        "n_common": p["paired"]["n_common_snaps"],
        "base": {"P": b["P"], "R": b["R"], "Top1": b["Top1"], "pos_R": b["pos_R"]},
        "cand": {"P": c["P"], "R": c["R"], "Top1": c["Top1"], "pos_R": c["pos_R"]},
        "dedup_m45": d45, "raw_m45": r45, "dedup_m30": m30,
        "official_base": {k: p["official_baseline"][k] for k in ("P", "R", "Top1", "pos_R", "churn", "snaps")},
        "official_cand": {k: p["official_candidate"][k] for k in ("P", "R", "Top1", "pos_R", "churn", "snaps")},
        "base_meta": {k: p["base_meta"][k] for k in ("over4", "max_tile", "ord_viol", "n_fast", "fixes_after")},
        "cand_meta": {k: p["cand_meta"][k] for k in ("over4", "max_tile", "ord_viol", "n_fast", "fixes_after")},
    }


def _fmt(tag: str, b: dict) -> str:
    d = b["dedup_m45"]
    return (f"{tag:26s} P={b['base']['P']:.4f}->{b['cand']['P']:.4f}({d['dP_pp']:+.2f}) "
            f"R={b['base']['R']:.4f}->{b['cand']['R']:.4f}({d['dR_pp']:+.2f}) "
            f"Top1={b['base']['Top1']:.4f}->{b['cand']['Top1']:.4f}({d['dTop1_pp']:+.2f}) "
            f"m30_dP={b['dedup_m30']['dP_pp']:+.2f} over4={b['base_meta']['over4']}/{b['cand_meta']['over4']} "
            f"fixes={b['base_meta']['fixes_after']}/{b['cand_meta']['fixes_after']}")


def worker_trace_items(dense: list[dict], seed: int) -> tuple[list[dict], dict]:
    S_nf, S_f, sd = 0.90, 0.62, 0.11
    def service_fn(k, rng, fast):
        mu = S_f if fast else S_nf
        return max(0.05, rng.gauss(mu, sd))
    tr = P1.simulate_worker_trace(60.0, 100.0, service_fn, seed=seed, loop_overhead_s=0.0)
    obs = tr["observed_frames"]
    items = P1.select_items_for_trace(dense, [f["run_t"] for f in obs])
    fast_map = {round(float(f["run_t"]), 3): bool(f["fast"]) for f in obs}
    out = []
    for it in items:
        it2 = dict(it)
        it2["_fast_flag"] = bool(fast_map.get(round(float(it.get("_run_t", it["t"])), 3), False))
        out.append(it2)
    return out, {"n_raw_frames": tr["n_raw_frames"], "fast_frac_observed": tr["fast_frac_observed"],
                 "mean_poll_lag": tr["mean_poll_lag"]}


def main() -> None:
    cfg = RECOMMENDED_CONFIG
    dense = PE.load_allowed_cache(DENSE)
    sparse = PE.load_allowed_cache(SPARSE)
    results: dict = {"config": cfg, "matrices": {}}

    # 1) dense 0.3
    for stab in (True, False):
        r = PE.run_pair(dense, cfg, use_stab=stab, seg=(40, 100), collect_drift=True)
        results["matrices"][f"dense0.3_stab{int(stab)}"] = _brief(r)
        print(_fmt(f"dense0.3 stab={int(stab)}", _brief(r)), flush=True)

    # 2) 重采样低帧率多相位
    for step, phases in ((0.9, (0.0, 0.3, 0.6)), (1.2, (0.0, 0.3, 0.6, 0.9)), (1.8, (0.0, 0.3, 0.6))):
        for stab in (False, True):
            br = []
            for ph in phases:
                items = P1.resample_with_phase(dense, step, ph)
                r = PE.run_pair(items, cfg, use_stab=stab, seg=(40, 100))
                br.append(_brief(r))
            ds = [b["dedup_m45"]["dP_pp"] for b in br]
            dr = [b["dedup_m45"]["dR_pp"] for b in br]
            dt = [b["dedup_m45"]["dTop1_pp"] for b in br]
            agg = {
                "phases": list(phases),
                "dP_mean": round(statistics.mean(ds), 2), "dP_sd": round(statistics.pstdev(ds), 2),
                "dP_min": min(ds), "dP_max": max(ds),
                "dR_mean": round(statistics.mean(dr), 2), "dR_sd": round(statistics.pstdev(dr), 2),
                "dR_min": min(dr), "dR_max": max(dr),
                "dTop1_mean": round(statistics.mean(dt), 2), "dTop1_sd": round(statistics.pstdev(dt), 2),
                "per_phase": br,
            }
            results["matrices"][f"step{step}_stab{int(stab)}"] = agg
            print(f"step={step} stab={int(stab):d} dP={agg['dP_mean']:+.2f}±{agg['dP_sd']:.2f} "
                  f"[{agg['dP_min']:+.2f},{agg['dP_max']:+.2f}] dR={agg['dR_mean']:+.2f}±{agg['dR_sd']:.2f} "
                  f"[{agg['dR_min']:+.2f},{agg['dR_max']:+.2f}] dTop1={agg['dTop1_mean']:+.2f}±{agg['dTop1_sd']:.2f}",
                  flush=True)

    # 3) 原生稀疏
    for stab in (False, True):
        r = PE.run_pair(sparse, cfg, use_stab=stab, seg=(40, 100))
        results["matrices"][f"sparse0.9_stab{int(stab)}"] = _brief(r)
        print(_fmt(f"sparse0.9 stab={int(stab)}", _brief(r)), flush=True)

    # 4) 模拟 worker 多种子
    seeds = (0, 1, 2, 3, 4, 5)
    for stab in (False, True):
        br, metas = [], []
        for sd in seeds:
            items, meta = worker_trace_items(dense, sd)
            r = PE.run_pair(items, cfg, use_stab=stab, seg=(60, 100),
                            use_item_fast_flag=True, item_fast_by_run_t=None)
            br.append(_brief(r))
            metas.append(meta)
        ds = [b["dedup_m45"]["dP_pp"] for b in br]
        dr = [b["dedup_m45"]["dR_pp"] for b in br]
        dt = [b["dedup_m45"]["dTop1_pp"] for b in br]
        agg = {
            "seeds": list(seeds),
            "dP_mean": round(statistics.mean(ds), 2), "dP_sd": round(statistics.pstdev(ds), 2),
            "dR_mean": round(statistics.mean(dr), 2), "dR_sd": round(statistics.pstdev(dr), 2),
            "dTop1_mean": round(statistics.mean(dt), 2), "dTop1_sd": round(statistics.pstdev(dt), 2),
            "worker_meta_mean": {k: round(statistics.mean([m[k] for m in metas]), 3) for k in metas[0]},
            "per_seed": br,
        }
        results["matrices"][f"worker_stab{int(stab)}"] = agg
        print(f"worker stab={int(stab)} dP={agg['dP_mean']:+.2f}±{agg['dP_sd']:.2f} "
              f"dR={agg['dR_mean']:+.2f}±{agg['dR_sd']:.2f} dTop1={agg['dTop1_mean']:+.2f}±{agg['dTop1_sd']:.2f} "
              f"n_raw={agg['worker_meta_mean']['n_raw_frames']:.1f}", flush=True)

    (HERE / "P3_grid_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved P3_grid_results.json")


if __name__ == "__main__":
    main()
