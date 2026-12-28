# -*- coding: utf-8 -*-
"""P4 任务 C/D0：严格配对评测矩阵。
臂：base_prod(生产默认含旧稳定器) / base_nostab(强基线：关稳定器) / cand_v4(推荐) /
    cand_v4_nofp / cand_nostab_fp / cand_v4_planb(消融) / cand_v4_nomeldgate(消融)。
输入：稠密 0.3、重采样 0.9×3 相位、1.2×4 相位、1.8×3 相位、原生稀疏、worker 轨迹×5 种子。
判读：COORD.compare_arms 共同快照配对（dedup_gt.m45 主口径）+ 官方 L.eval_frames 参考。
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import P1_replay_lib as P1  # noqa: E402
import P4_replay_snapshots as PS  # noqa: E402
import P4_view_policy as VP  # noqa: E402
import replay_official as R  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402

OUT = HERE / "P4_grid_results.json"
OUT_SUM = HERE / "P4_grid_summary.json"

V4_REC = dict(VP.RECOMMENDED_CONFIG["v4_kwargs"])
FP_REC = {"max_unseen_s": 2.0}

ARMS = {
    "base_prod": {"stab_enabled": True, "v4_enabled": False, "reinstate_untrusted_meld": False},
    "base_nostab": {"stab_enabled": False, "v4_enabled": False, "reinstate_untrusted_meld": False},
    "cand_v4": {"stab_enabled": True, "v4_enabled": True, "v4_kwargs": V4_REC,
                "reinstate_untrusted_meld": True, "fp_overrides": dict(FP_REC)},
    "cand_v4_nofp": {"stab_enabled": True, "v4_enabled": True, "v4_kwargs": V4_REC,
                     "reinstate_untrusted_meld": True},
    "cand_nostab_fp": {"stab_enabled": False, "v4_enabled": False,
                       "reinstate_untrusted_meld": True, "fp_overrides": dict(FP_REC)},
    "cand_v4_planb": {"stab_enabled": True, "v4_enabled": True,
                      "v4_kwargs": {**V4_REC, "revive_label_gate": "retire_new"},
                      "reinstate_untrusted_meld": True, "fp_overrides": dict(FP_REC)},
    "cand_v4_nomeldgate": {"stab_enabled": True, "v4_enabled": True,
                           "v4_kwargs": {**V4_REC, "trusted_meld_gate": False},
                           "reinstate_untrusted_meld": False, "fp_overrides": dict(FP_REC)},
}
ABLATION_ARMS = {"cand_v4_planb", "cand_v4_nomeldgate", "cand_v4_nofp"}


def build_inputs():
    d = P1.load_cache(P1.DENSE_NAME)
    seqs = [("dense0.3", d, (40, 100), False)]
    for step, phases in ((0.9, (0.0, 0.3, 0.6)), (1.2, (0.0, 0.3, 0.6, 0.9)), (1.8, (0.0, 0.3, 0.6))):
        for ph in phases:
            seqs.append((f"step{step}_ph{ph}", P1.resample_with_phase(d, step, ph), (40, 100), False))
    seqs.append(("native_sparse", P1.load_cache(P1.SPARSE_NAME), (40, 100), False))
    return seqs


def service_fn_factory(seed):
    import random

    def service_fn(k, rng, fast):
        base = 0.62 if fast else 0.90
        return max(0.05, rng.gauss(base, 0.11))
    return service_fn


def worker_seed_inputs(dense, seed):
    svc = service_fn_factory(seed)
    trace = P1.simulate_worker_trace(60.0, 100.0, svc, poll_gap=0.38, poll_overhead=0.012,
                                     loop_overhead_s=0.0, seed=seed)
    obs = trace["observed_frames"]
    items = P1.select_items_for_trace(dense, [f["run_t"] for f in obs])
    for it, ob in zip(items, obs):
        it["_fast_flag"] = bool(ob["fast"])
        it["_run_t"] = round(float(ob["run_t"]), 3)
    return items, trace


def run_arm(snaps, cfg, seg):
    stab = VP.make_stabilizer(v4_enabled=bool(cfg.get("stab_enabled", True) and cfg.get("v4_enabled", False)),
                              v4_kwargs=cfg.get("v4_kwargs"),
                              orig_kwargs=cfg.get("orig_stab_kwargs"))
    state = {"stab": stab, "reincluded": 0}
    u_frames, all_frames = [], []
    for sn in snaps:
        out = VP.compute_view_from_snapshot(
            sn["hr"], sn["tracks"], sn["melds"], t=sn["t"], motion=sn["motion"],
            hand_boxes=[], bowl_box=sn["bowl_box"], bowl_gate=BOWL_GATE[0],
            cfg=cfg, state=state, meld_zone_lookup=PS.meld_zone_lookup_default,
        )
        all_frames.append((sn["t"], out))
        u_frames.append((sn["t"], R.unowned_of(out)))
    official = L.eval_frames(u_frames, seg)
    over4, max_c = PS.over4_stats(u_frames)
    metrics = {
        "P": official["precision"], "R": official["recall"], "Top1": official["top1"],
        "pos_R": official["pos_recall"], "correct": official["correct"],
        "pred_rows": official["pred_rows"], "gt_rows": official["gt_rows"], "snaps": official["snap_times"],
        "churn": [official["churn"]["removed_events"], official["churn"]["renamed_at_pos_events"],
                  official["churn"]["order_inversions"]],
        "over4": over4, "max_tile": max_c,
        "ord_viol_slot": PS.slot_order_violations(u_frames),
        "banner_new": PS.banner_new_proxy(u_frames),
        "stab_created": int(getattr(stab, "created_count", 0) or 0),
        "stab_revive": int(getattr(stab, "revive_count", 0) or 0),
        "stab_retire": int(getattr(stab, "retire_count", 0) or 0),
        "rebind_refusals": int(getattr(stab, "rebind_refusals", 0) or 0),
        "revive_refusals": int(getattr(stab, "revive_refusals", 0) or 0),
        "reincluded": int(state.get("reincluded", 0)),
    }
    return {"u_frames": u_frames, "all_frames": all_frames, "metrics": metrics}


def funnel_survival(snaps, all_frames, gt_map):
    """有标签的 track45（GT 45px 内最近轨迹）进入最终输出的比例（经 table_track_id/track_id 对齐）。"""
    tot = hit = 0
    gt_snaps = {t: g for t, g in gt_map.items() if 40 - L.TOL_S <= t <= 100 + L.TOL_S}
    for sn, (_t, rows) in zip(snaps, all_frames):
        glist = None
        best = 1e9
        for tg, gl in gt_snaps.items():
            d = abs(tg - sn["t"])
            if d < best:
                best, glist = d, gl
        if glist is None or best > L.TOL_S:
            continue
        out_ids = set()
        for r in rows:
            for k in ("table_track_id", "track_id"):
                v = r.get(k)
                if v is not None:
                    try:
                        out_ids.add(int(v))
                    except (TypeError, ValueError):
                        pass
        for g in glist:
            best_tr, bd = None, 45.0
            for tr in sn["tracks"]:
                b = getattr(tr, "box", None)
                lb = getattr(tr, "label", None)
                if not b or len(b) < 4 or not lb:
                    continue
                d = ((b[0] + b[2]) / 2 - float(g["cx"])) ** 2 + ((b[1] + b[3]) / 2 - float(g["cy"])) ** 2
                d = d ** 0.5
                if d <= bd:
                    bd, best_tr = d, tr
            if best_tr is None:
                continue
            tot += 1
            if int(getattr(best_tr, "track_id", -1)) in out_ids:
                hit += 1
    return {"track45_total": tot, "reached_output": hit,
            "ratio": round(hit / max(1, tot), 4)}


def main():
    gt_map = CE.load_gt_snapshots()
    gt_dedup, dedup_info = CE.dedup_gt_map(gt_map)
    seqs = build_inputs()
    results = {"arms": {k: v for k, v in ARMS.items()}, "inputs": {}, "compare": {}, "funnel": {}}
    summary = {}

    for tag, items, seg, _flag in seqs:
        snaps = PS.run_upstream_snapshots(
            items,
            policy="full" if tag == "dense0.3" else "prod_fast_exact",
            use_item_fast_flag=("_fast_flag" in items[0]) if items else False,
        )
        arm_res = {}
        for arm, cfg in ARMS.items():
            if tag != "dense0.3" and arm in ABLATION_ARMS:
                continue  # 消融臂只在稠密上跑，控制总规模
            arm_res[arm] = run_arm(snaps, cfg, seg)
        # 官方 + 结构指标
        results["inputs"][tag] = {arm: v["metrics"] for arm, v in arm_res.items()}
        # 配对比较
        cmps = {}
        pairs = [
            ("base_nostab", "base_prod"),     # 离线复现强基线方向（参考）
            ("base_prod", "cand_v4"),
            ("base_nostab", "cand_v4"),       # 强基线门（最重要）
            ("base_nostab", "cand_nostab_fp"),
            ("base_prod", "cand_nostab_fp"),
            ("base_prod", "cand_v4_nofp"),
            ("base_prod", "cand_v4_planb"),
            ("base_prod", "cand_v4_nomeldgate"),
        ]
        for b, c in pairs:
            if b not in arm_res or c not in arm_res:
                continue
            cmps[f"{c} - {b}"] = CE.compare_arms(arm_res[b]["u_frames"], arm_res[c]["u_frames"],
                                                 gt_map=gt_map, seg=seg)
        results["compare"][tag] = cmps
        # 漏斗
        results["funnel"][tag] = {arm: funnel_survival(snaps, v["all_frames"], gt_map)
                                  for arm, v in arm_res.items()}
        # 案例抽取（dense 上 base_prod vs cand_v4）
        if tag == "dense0.3":
            cases = extract_cases(arm_res, gt_map, gt_dedup)
            results["cases_dense"] = cases

        b0 = arm_res["base_prod"]["metrics"]
        s = {arm: {k: v for k, v in v["metrics"].items()} for arm, v in arm_res.items()}
        summary[tag] = s
        print(f"[{tag}] base_prod P={b0['P']} R={b0['R']} Top1={b0['Top1']} churn={b0['churn']} "
              f"banner={b0['banner_new']} created={b0['stab_created']}")
        bn = arm_res["base_nostab"]["metrics"]
        print(f"         base_nostab P={bn['P']} R={bn['R']} Top1={bn['Top1']} churn={bn['churn']} "
              f"banner={bn['banner_new']}")
        cv = arm_res["cand_v4"]["metrics"]
        cmp_key = "cand_v4 - base_nostab"
        dd = cmps[cmp_key]["paired"]["dedup_gt"]["m45"]["delta"]
        print(f"         cand_v4    P={cv['P']} R={cv['R']} Top1={cv['Top1']} churn={cv['churn']} "
              f"banner={cv['banner_new']} | vs nostab dedup dP={dd['dP_pp']:+} dR={dd['dR_pp']:+} "
              f"dTop1={dd['dTop1_pp']:+} (common={cmps[cmp_key]['n_common_snaps']})", flush=True)

    # 多相位 / 多种子聚合
    agg = {}
    for step, nph in (("0.9", 3), ("1.2", 4), ("1.8", 3)):
        for mode in (("cand_v4 - base_nostab"), ("cand_v4 - base_prod"), ("cand_nostab_fp - base_nostab"),
                     ("base_nostab - base_prod")):
            key = (step, mode)
            vals = {"dP": [], "dR": [], "dTop1": [], "dPosR": []}
            for ph in range(nph):
                tag = f"step{step}_ph{ph}"
                cmp = results["compare"].get(tag, {}).get(mode)
                if not cmp:
                    continue
                dd = cmp["paired"]["dedup_gt"]["m45"]["delta"]
                vals["dP"].append(dd["dP_pp"])
                vals["dR"].append(dd["dR_pp"])
                vals["dTop1"].append(dd["dTop1_pp"])
                vals["dPosR"].append(dd["dPosR_pp"])
            if vals["dP"]:
                agg[f"step{step}:{mode}"] = {
                    k: {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v)), 2),
                        "min": round(float(np.min(v)), 2), "max": round(float(np.max(v)), 2), "n": len(v)}
                    for k, v in vals.items()
                }
    # worker 种子聚合
    seed_vals = {"dP": [], "dR": [], "dTop1": [], "dPosR": []}
    for seed in range(5):
        tag = f"worker_seed{seed}"
        cmp = results["compare"].get(tag, {}).get("cand_v4 - base_nostab")
        if not cmp:
            continue
        dd = cmp["paired"]["dedup_gt"]["m45"]["delta"]
        for k, kk in (("dP_pp", "dP"), ("dR_pp", "dR"), ("dTop1_pp", "dTop1"), ("dPosR_pp", "dPosR")):
            seed_vals[kk].append(dd[k])
    if seed_vals["dP"]:
        agg["worker5seeds:cand_v4 - base_nostab"] = {
            k: {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v)), 2),
                "min": round(float(np.min(v)), 2), "max": round(float(np.max(v)), 2), "n": len(v)}
            for k, v in seed_vals.items()
        }
    results["aggregate"] = agg
    summary["aggregate"] = agg

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_SUM.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)
    print(json.dumps(agg, ensure_ascii=False, indent=1))


def extract_cases(arm_res, gt_map, gt_dedup):
    """dense 上 base_prod vs cand_v4 的前后对照案例（成功与残留失败都要）。"""
    base = arm_res["base_prod"]["u_frames"]
    cand = arm_res["cand_v4"]["u_frames"]
    cases = []
    for tg in sorted(gt_map):
        ft_b, rb = min(base, key=lambda x: abs(x[0] - tg))
        ft_c, rc = min(cand, key=lambda x: abs(x[0] - tg))
        if abs(ft_b - tg) > L.TOL_S or abs(ft_c - tg) > L.TOL_S:
            continue
        mb = CE.match_gt_one_to_one(CE.filter_rows_preserve_fields(rb), gt_map[tg])
        mc = CE.match_gt_one_to_one(CE.filter_rows_preserve_fields(rc), gt_map[tg])
        base_ok = {p["gt_index"]: p for p in mb["per_pred"] if p["correct"]}
        cand_ok = {p["gt_index"]: p for p in mc["per_pred"] if p["correct"]}
        for gi, p in cand_ok.items():
            if gi not in base_ok:
                cases.append({"tg": tg, "type": "cand_fixed", "gt_tile": p["gt_tile"],
                              "gt_center": p["gt_center"], "cand_tile": p["pred_tile"],
                              "base_pred_nearby": [
                                  {"tile": w["pred_tile"], "dist": w["dist_px"]}
                                  for w in mb["wrong_pairs"] if w["gt_index"] == gi]})
        for p in mc["per_pred"]:
            if not p["correct"]:
                cases.append({"tg": tg, "type": "still_wrong", "gt_tile": p["gt_tile"],
                              "gt_center": p["gt_center"], "cand_tile": p["pred_tile"],
                              "dist": p["dist_px"]})
        for fg in mc["unmatched_gt"]:
            cases.append({"tg": tg, "type": "still_missing", "gt_tile": fg["tile"],
                          "gt_center": fg["center"]})
        if len([c for c in cases if c["type"] == "cand_fixed"]) >= 8 and \
           len([c for c in cases if c["type"] != "cand_fixed"]) >= 8:
            break
    return cases[:24]


BOWL_GATE = None

if __name__ == "__main__":
    from mahjong.river_ledger import BowlViewGate
    BOWL_GATE = [BowlViewGate()]
    main()
