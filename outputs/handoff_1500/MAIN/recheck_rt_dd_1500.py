# -*- coding: utf-8 -*-
"""主线 r26 独立复算：RT 1500（K3 探针） + DD 1500（候选2 离线闭环）。

不誊写报告：从落盘 JSON 原始数据独立重算分类计数、占比、p50、跨臂算术；
亲验探针阈值与生产 _box_in_known 一致性；git 改动面核验；守卫白名单核验。
禁读 cache_dyn_280_320.pkl。
"""
import json
import os
import statistics
import subprocess
import sys

REPO = r"D:\ai\majiang_ai"
OUT = os.path.join(REPO, r"outputs\handoff_1500\MAIN\recheck_rt_dd_1500_result.json")
res = {}

# ================= RT =================
p = json.load(open(os.path.join(REPO, r"outputs\handoff_1500\RT\probe_known_match.json"), encoding="utf-8"))
stats, pf = p["stats"], p["per_frame"]

# 1) stats 与 per_frame 明细求和互洽（环缓冲只留最近 64 帧，允许缺口）
det = {"tolerance_miss": 0, "truly_new": 0, "no_known": 0}
rows_all_pf = 0
hit_pf = 0
for f in pf:
    rows_all_pf += f["rows_all"]
    hit_pf += f.get("rows_hit", 0)
    for r in f["rows"]:
        det[r["verdict"]] += 1
res["RT_stats"] = {
    "stats_counters": {k: stats[k] for k in ("frames", "rows_all", "rows_hit", "tolerance_miss", "truly_new")},
    "no_known_in_stats": stats.get("no_known"),
    "sum_check_stats": stats["rows_hit"] + stats["tolerance_miss"] + stats["truly_new"] + stats.get("no_known", 0) == stats["rows_all"],
    "per_frame_frames": len(pf),
    "per_frame_sums": {"rows_all": rows_all_pf, "rows_hit": hit_pf, **det},
    "ring_buffer_gap_ok": rows_all_pf <= stats["rows_all"] and det["truly_new"] <= stats["truly_new"],
}
# 2) 报告声称的比例
s = stats
res["RT_claims"] = {
    "hit_rate": round(s["rows_hit"] / s["rows_all"], 4),                # 声称 0.643
    "rows_per_frame": round(s["rows_all"] / s["frames"], 2),            # 声称 12.4
    "miss_total": s["tolerance_miss"] + s["truly_new"] + s.get("no_known", 0),   # 声称 309
    "tol_share": round(s["tolerance_miss"] / (s["rows_all"] - s["rows_hit"]), 3),  # 声称 0.18
    "new_share": round(s["truly_new"] / (s["rows_all"] - s["rows_hit"]), 3),       # 声称 0.78
}
# 3) truly_new 双峰拆分（从 per_frame 明细）：孤立=IoU<=0.01 且 center>=0.9
tn = [r for f in pf for r in f["rows"] if r["verdict"] == "truly_new"]
iso = [r for r in tn if r["iou"] <= 0.01 and r["center"] >= 0.9]
adj = [r for r in tn if not (r["iou"] <= 0.01 and r["center"] >= 0.9)]
res["RT_truly_new_split"] = {
    "n_tn_detail": len(tn),
    "isolated": len(iso), "isolated_share": round(len(iso) / len(tn), 3),      # 声称 ≈56%
    "adjacent": len(adj), "adjacent_share": round(len(adj) / len(tn), 3),      # 声称 ≈44%
    "adj_center_p50": round(statistics.median([r["center"] for r in adj]), 3),  # 声称 0.69
    "adj_iou_p50": round(statistics.median([r["iou"] for r in adj]), 3),        # 声称 0.084
}
tol = [r for f in pf for r in f["rows"] if r["verdict"] == "tolerance_miss"]
res["RT_tol_profile"] = {
    "n": len(tol),
    "iou_p50": round(statistics.median([r["iou"] for r in tol]), 3),   # 声称 0.21
    "iou_max": round(max(r["iou"] for r in tol), 3),                   # 声称 ≤0.30
    "per_frame_mean_rows": round(sum(1 for _ in tol) / max(1, len({(f["rows_all"], i) for i, f in enumerate(pf)})), 3),
}
# 每帧均值（按有未命中行的口径 vs 全帧口径都给出）
tn_per_frame_adj = round(len(adj) / len(pf), 3)
tol_per_frame = round(len(tol) / len(pf), 3)
res["RT_ms_arith"] = {
    "tol_per_frame": tol_per_frame,           # 声称 0.83（全帧口径）
    "adj_per_frame": tn_per_frame_adj,        # 声称 1.56
    "tol_ms": round(tol_per_frame * 10.7, 1),      # 声称 8.9
    "supply_ms_theory": round((tol_per_frame + tn_per_frame_adj) * 10.7, 1),  # 声称 ~25
}
# 4) 探针阈值 vs 生产 _box_in_known（亲验）
vf = open(os.path.join(REPO, "mahjong/vision_features.py"), encoding="utf-8").read()
i0 = vf.index("def _box_in_known")
body = vf[i0:i0 + 1500]
res["RT_prod_thresholds"] = {
    "prod_iou_0.30_in_vision_features": "_iou(box, kb) >= 0.30" in body,
    "prod_center_0.25": "0.25" in body,
    "prod_ratio_0.55_1.8": "0.55" in body and "1.8" in body,
    "docstring_lock_incident_note": "东风→南风" in body or "发财→西风" in body,
}
# 5) 探针纯观测核验：wrapped_refine 返回值透传 orig_refine（源码亲验）+ 默认关空操作
probe_src = open(os.path.join(REPO, "mahjong/rt_known_match_probe.py"), encoding="utf-8").read()
res["RT_probe_purity"] = {
    "passthrough_return": "return orig_refine(frame, table_rows, allowed, known_boxes, *a, **kw)" in probe_src,
    "disabled_returns_before_wrap": "if not enabled:\n        return stats" in probe_src,
    "no_mutation_of_rows": "table_rows" in probe_src and "table_rows.remove" not in probe_src and "sort" not in probe_src,
}
# 6) 守卫白名单 + 开关默认值 + git 改动面
guards = open(os.path.join(REPO, "tests/test_server_arch_guards.py"), encoding="utf-8").read()
res["RT_guard_whitelist"] = {
    "probe_in_default_off_hooks": '"MAHJONG_KNOWN_MATCH_PROBE"' in guards,
    "flag_default_0": '"MAHJONG_KNOWN_MATCH_PROBE": "0"' in open(os.path.join(REPO, "mahjong/flags.py"), encoding="utf-8").read(),
}
d1 = subprocess.run(["git", "-C", REPO, "diff", "--stat", "HEAD", "--", "mahjong/", "tests/"], capture_output=True, text=True)
res["RT_git_uncommitted_scope"] = d1.stdout.splitlines()
d2 = subprocess.run(["git", "-C", REPO, "status", "--short", "--", "mahjong/", "tests/"], capture_output=True, text=True)
res["RT_git_status_mahjong_tests"] = d2.stdout.splitlines()

# ================= DD =================
fa = json.load(open(os.path.join(REPO, r"outputs\handoff_1500\DD\four_arm_1500.json"), encoding="utf-8"))
pr = json.load(open(os.path.join(REPO, r"outputs\handoff_1500\DD\pending_upgrade_replay_1500.json"), encoding="utf-8"))

# 1) 跨臂算术复核
res["DD_verdict_arith"] = {}
for cache in ("dense", "sparse"):
    a = fa["arms"][cache]
    v = fa["verdict"][cache]
    cons = {k: a[k]["cross_phase_consistency"] for k in "ABCD"}
    res["DD_verdict_arith"][cache] = {
        "consistency": cons,
        "D_minus_B_ok": round(cons["D"] - cons["B"], 4) == v["D_minus_B"],
        "D_minus_C_ok": round(cons["D"] - cons["C"], 4) == v["D_minus_C"],
        "B_minus_A_ok": round(cons["B"] - cons["A"], 4) == v["B_minus_A"],
        "C_minus_B_pp": round((cons["C"] - cons["B"]) * 100, 2),   # 声称 +8.9/+6.0
        "A_repro_1390": cons["A"] in (0.5714, 0.5),
        "B_repro_1390": cons["B"] == fa["ref"]["B_1400"][cache],
        "C_repro_1400": cons["C"] == fa["ref"]["C_1400"][cache],
    }
# 2) pair 级独立重算：落盘 pair 值四舍五入到 4 位，穷举分母（Σn==compared）
#    使每对 v*n 为整数且 Σm/Σn == 落盘 consistency——重建"逐对匹配数/配对数"。
res["DD_pair_recon"] = {}
for c in ("dense", "sparse"):
    for k in "ABCD":
        a = fa["arms"][c][k]
        pairs = list(a["pairs"].values())
        compared = a["compared"]
        sols = []
        import itertools
        for ns in itertools.product(range(1, 61), repeat=3):
            if sum(ns) != compared:
                continue
            ok = all(abs(v * n - round(v * n)) <= 6e-5 * n + 1e-12 for v, n in zip(pairs, ns))
            if ok:
                ms = [round(v * n) for v, n in zip(pairs, ns)]
                if abs(sum(ms) / sum(ns) - a["cross_phase_consistency"]) < 6e-5:
                    sols.append((ns, ms))
                    break
        res["DD_pair_recon"][f"{c}_{k}"] = {"compared": compared, "solution": sols[0] if sols else None,
                                            "consistency_from_pairs": round(sum(ms) / sum(ns), 4) if sols else None,
                                            "matches_consistency": bool(sols) and abs(sum(ms) / sum(ns) - a["cross_phase_consistency"]) < 6e-5}
# dense D: 期望 (35,28,27) 分母，与 r24 主线复算一致
dd = fa["arms"]["dense"]["D"]
sol = res["DD_pair_recon"]["dense_D"]["solution"]
res["DD_dense_D_pair_total"] = {"n": sum(sol[0]) if sol else None, "matches": sum(sol[1]) if sol else None,
                                "consistency": fa["arms"]["dense"]["D"]["cross_phase_consistency"],
                                "compared_field": dd["compared"],
                                "denoms_match_r24_35_28_27": sol[0] == (35, 28, 27) if sol else False}
# 3) 锚数与槽率
res["DD_anchor_arith"] = {
    "dense_D_anchors": dd["anchors"],
    "slot_rate_ok": round((15 + 1) / 123, 4) == round(dd["anchors"]["hand_anchor_slot_rate"], 4),
    "B_slot_rate_claim_4.88pct": round(15 / 123, 4),
    "sparse_B_anchors_check": fa["arms"]["sparse"]["B"].get("anchors"),
    "gap_to_22_anchors": 22 - (15 + 1),
}
# 报告声称 50|60 从 0.4815→0.3704（新锚扰动）：核对 B 臂 50|60
res["DD_pair_shift_claim"] = {
    "B_50_60": fa["arms"]["dense"]["B"]["pairs"].get("50.0|60.0"),
    "D_50_60": dd["pairs"].get("50.0|60.0"),
}
# 4) pending 重放计数求和
res["DD_pending_sums"] = {}
for cname, c in pr["caches"].items():
    pp = c["per_phase"]
    pend = sum(v.get("n_pending_events", 0) for v in pp.values())
    elig = sum(v.get("n_eligible_pending", 0) for v in pp.values())
    upg = sum(v.get("n_upgrades", 0) for v in pp.values())
    wrong = sum(v.get("n_wrong_upgrade", 0) for v in pp.values())
    delays = [d for v in pp.values() for d in v.get("confirm_delays", [])]
    res["DD_pending_sums"][cname] = {
        "pending_events_sum": pend, "eligible_sum": elig, "upgrades_sum": upg, "wrong_sum": wrong,
        "upgrades_sum_eq_total": upg == c["total_upgrades"],
        "wrong_sum_eq_total": wrong == c["total_wrong"],
        "total_wrong_rate": c["total_wrong_rate"],
        "confirm_delays": delays,
        "per_phase": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list)} for k, v in pp.items()},
    }
res["DD_claims_check"] = {
    "dense_pending_79": res["DD_pending_sums"]["cache_dyn_40_100_s3.pkl"]["pending_events_sum"],
    "dense_eligible_6": res["DD_pending_sums"]["cache_dyn_40_100_s3.pkl"]["eligible_sum"],
    "sparse_pending_36": res["DD_pending_sums"]["cache_dyn_40_100.pkl"]["pending_events_sum"],
    "sparse_eligible_3": res["DD_pending_sums"]["cache_dyn_40_100.pkl"]["eligible_sum"],
    "dense_upgrades_3": pr["caches"]["cache_dyn_40_100_s3.pkl"]["total_upgrades"],
    "sparse_upgrades_0": pr["caches"]["cache_dyn_40_100.pkl"]["total_upgrades"],
    "wrong_rate_0": all(c["total_wrong_rate"] == 0.0 for c in pr["caches"].values()),
    "dense_delay_2.1s": res["DD_pending_sums"]["cache_dyn_40_100_s3.pkl"]["confirm_delays"],
    "hand_window_5s_and_min_frames_2": (pr["hand_window"], pr["min_pending_frames"]),
}
# 5) DD 零改动核验：报告声称零 commit 零改 mahjong/tests——git 取证（改动面应只有 RT 的文件）
res["DD_zero_change_verify"] = {
    "mahjong_or_tests_changed_beyond_rt": [l for l in res["RT_git_status_mahjong_tests"]
                                           if "rt_known_match_probe" not in l and "flags.py" not in l
                                           and "live_server.py" not in l and "test_server_arch_guards" not in l],
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
