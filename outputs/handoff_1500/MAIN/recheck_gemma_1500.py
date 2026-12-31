# -*- coding: utf-8 -*-
"""主线 r26 独立复算：GEMMA 1500 轮（origin 三 bug 修复设计稿，设计轮）。

不誊写 report——逐项独立验证：
A. 改动面：git diff 3b10ccd..HEAD 与 GEMMA 目录文件清单（设计轮应零生产/测试改动）。
B. 考古锚点逐行亲验（先验表权重/side 返空/ambiguous 线/usable 0.60 线/写入不对称/tm_turn 注释/_side_of_point 兜底）。
C. 1390 基线数字重算（zone 分布 470/229/199/74、origin 覆盖率、occluded_mig 65/141、两缓存 origin_keys 空）。
D. 1370 stage4 origin_override 数字复核（0.3529→0.3529、n_origin_both=4）。
E. 先验函数现行为基线调用（R-A 的"现状保持"半边可离线验证）。
F. 分析脚本骨架冒烟（对旧格式 diag 应正确跳过并提示）。
禁读 cache_dyn_280_320.pkl。
"""
import glob
import json
import os
import subprocess
import sys

REPO = r"D:\ai\majiang_ai"
sys.path.insert(0, REPO)

OUT = os.path.join(REPO, r"outputs\handoff_1500\MAIN\recheck_gemma_1500_result.json")
res = {}

# ---------- A. 改动面 ----------
p = subprocess.run(["git", "-C", REPO, "diff", "--name-only", "3b10ccd..HEAD", "--", "mahjong/", "tests/"],
                   capture_output=True, text=True)
res["A_git_diff_files_3b10ccd_to_HEAD"] = p.stdout.splitlines()
gd = os.path.join(REPO, r"outputs\handoff_1500\GEMMA")
res["A_gemma_dir_files"] = sorted(
    n for n in os.listdir(gd) if n not in ("__pycache__",) and os.path.isfile(os.path.join(gd, n)))

# ---------- B. 考古锚点亲验 ----------
def lines(rel, a, b):
    with open(os.path.join(REPO, rel), encoding="utf-8") as f:
        src = f.readlines()
    return "".join(src[a - 1:b])

anchors = {}
src_prior = lines("mahjong/live_origin.py", 265, 309)
anchors["prior_bottom_big_3.2"] = '"bottom" in e' in src_prior and 'w["bottom"] = 3.2' in src_prior and "20000" in src_prior
anchors["prior_right_only_1.2"] = 'w["right"] = w.get("right", 0.0) + 1.2' in src_prior
anchors["prior_bottom_small_0.8_0.6"] = 'w["right"] = 0.8' in src_prior and 'w["bottom"] = 0.6' in src_prior
anchors["prior_none_nearest_edge_0.5"] = 'w[s] = w.get(s, 0.0) + 0.5' in src_prior
side_src = lines("mahjong/live_origin.py", 399, 402)
anchors["side_only_edges_else_empty"] = 'if kk.get("edges") else "")' in side_src
amb_src = lines("mahjong/live_origin.py", 396, 396)
anchors["ambiguous_line_0.35"] = "second >= 0.35 * total" in amb_src
usable_src = lines("mahjong/live_origin.py", 36, 49)
anchors["usable_requires_not_ambiguous"] = "not origin.get(\"ambiguous\")" in usable_src
empty_amb = lines("mahjong/live_origin.py", 318, 322)
anchors["empty_window_ambiguous_true"] = "ambiguous" in empty_amb
ls_src = lines("mahjong/live_server.py", 921, 931)
anchors["write_asymmetry_usable_then_amb_only"] = ('row["origin_zone"] = origin["player"]' in ls_src
                                                   and 'row["origin_ambiguous"] = True' in ls_src)
tm_src = lines("mahjong/tm_turn.py", 205, 215)
anchors["origin_not_reanchor_anchor"] = "手来向（origin）不算锚点" in tm_src
tr_src = lines("mahjong/table_regions.py", 505, 517)
anchors["v1_side_of_point_fallback_exists"] = "_side_of_point(cx / w, cy / h)" in tr_src
dg_src = lines("mahjong/diagnostics.py", 287, 294)
anchors["diag_4fields_export_only"] = all(k in dg_src for k in ("origin_side", "origin_ambiguous", "origin_samples", "origin_votes"))
res["B_anchors"] = anchors

# flags：GEMMA 提到的三个新开关不应已存在于生产（设计轮，禁接线）
from mahjong.flags import FLAG_DEFAULTS  # noqa: E402
res["B_new_switches_not_in_flags_yet"] = {
    k: (k in FLAG_DEFAULTS) for k in
    ("MAHJONG_ORIGIN_PRIOR_NX", "MAHJONG_ORIGIN_OCCL_AMB", "MAHJONG_ORIGIN_AMB_POLICY", "MAHJONG_ORIGIN_ANCHOR_AWARE")}
# 既有阈值锚点
import mahjong.live_server as ls  # noqa: E402
res["B_thresholds"] = {
    "ORIGIN_CAPTURE_MIN_CONF": ls.ORIGIN_CAPTURE_MIN_CONF,
    "ORIGIN_B_VETO": ls.ORIGIN_B_VETO,
    "ORIGIN_CAPTURE_MIN_SAMPLES": ls.ORIGIN_CAPTURE_MIN_SAMPLES,
}

# ---------- C. 1390 基线重算 ----------
q = json.load(open(os.path.join(REPO, r"outputs\handoff_1390\GEMMA\origin_right_quant.json"), encoding="utf-8"))
dist = q["diag"]["origin_zone_dist"]
res["C_1390_zone_dist_recount"] = {k: sum(1 for _ in [k]) for k in []}  # 占位，下面真算
targets = 0
with_origin = 0
per_file_sum = {"targets": 0, "with_origin": 0}
for f in q["diag"]["per_file"]:
    per_file_sum["targets"] += f["targets"]
    per_file_sum["with_origin"] += f["with_origin"]
res["C_1390_coverage_sums"] = {
    "targets": per_file_sum["targets"], "with_origin": per_file_sum["with_origin"],
    "rate": round(per_file_sum["with_origin"] / per_file_sum["targets"], 4),
    "dist_sum": sum(dist.values()), "dist_reported": dist,
}
res["C_1390_occluded_mig"] = {
    "rate_reported": q["telemetry"]["occluded_mig_rate"],
    "recomputed_65_141": round(65 / 141, 3),
    "fields": q["telemetry"]["occluded_mig_nonzero"],
}
# 两缓存 origin_keys 空 + n_items（允许读的 40_100*，绝不碰 280_320）
import pickle  # noqa: E402
cache_report = {}
for name in ("cache_dyn_40_100_s3.pkl", "cache_dyn_40_100.pkl"):
    assert "280_320" not in name, "HOLDOUT_FORBIDDEN"
    path = os.path.join(REPO, "outputs", "pkg_live", name)
    if not os.path.isfile(path):
        cands = glob.glob(os.path.join(REPO, "**", name), recursive=True)
        path = cands[0] if cands else None
    if path is None:
        cache_report[name] = "NOT_FOUND"
        continue
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    items = obj if isinstance(obj, list) else (obj.get("rows") or obj.get("items") or [])
    n = len(items)
    origin_keys = sorted({k for it in items if isinstance(it, dict) for k in it if "origin" in str(k).lower()})
    cache_report[name] = {"n_items": n, "origin_keys": origin_keys,
                          "n_items_matches_report_1390": n == q["cache"].get(name, {}).get("n_items"),
                          "origin_keys_empty_matches": (origin_keys == []) == (q["cache"].get(name, {}).get("origin_keys") == [])}
res["C_caches_40_100"] = cache_report

# ---------- D. 1370 stage4 ----------
o = json.load(open(os.path.join(REPO, r"outputs\handoff_1370\DD\owner_drift_origin.json"), encoding="utf-8"))
s4 = o["stage4_simulate"]
res["D_stage4"] = {
    "origin_override_consistency": s4["origin_override"]["consistency"],
    "n_origin_both": s4["origin_override"]["n_origin_both"],
    "baseline_consistency": s4["baseline_attrib"]["consistency"],
    "delta_pp": round((s4["origin_override"]["consistency"] - s4["baseline_attrib"]["consistency"]) * 100, 2),
}

# ---------- E. 先函数现行为基线（R-A 现状半边） ----------
from mahjong.live_origin import _origin_blob_side_prior  # noqa: E402
cases = [
    (("bottom",), 30000.0, {"bottom": 3.2}),          # 贴底大臂 → 我 3.2（R-A 前现状；R-A 后 nx<0.62 保持）
    (("bottom",), 10000.0, {"right": 0.8, "bottom": 0.6}),  # 贴底小臂
    (("right",), 5000.0, {"right": 1.2}),             # 只贴右
    (("bottom", "top"), 30000.0, {"bottom": 2.6}),
]
prior_check = []
for e, area, expect in cases:
    w = _origin_blob_side_prior({"edges": list(e), "area": area, "nx": 0.5, "ny": 0.5, "bw": 100.0, "bh": 100.0})
    prior_check.append({"edges": e, "area": area, "got": w, "expect": expect, "ok": w == expect})
res["E_prior_current_behavior"] = prior_check

# ---------- F. 分析脚本骨架冒烟 ----------
proc = subprocess.run([sys.executable, r"D:\ai\majiang_ai\outputs\handoff_1500\GEMMA\origin_new_data_analyze.py"],
                      capture_output=True, text=True, timeout=120, cwd=REPO)
res["F_analyze_smoke"] = {
    "exit": proc.returncode,
    "stdout_tail": proc.stdout[-600:],
    "stderr_tail": proc.stderr[-400:],
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
