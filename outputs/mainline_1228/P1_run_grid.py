# -*- coding: utf-8 -*-
"""P1 实验脚本 1：等价性自检 + 口径因子分解 + 提示词 3.1 二维网格（纯 pkl，禁 ONNX/1x/视频，禁留出缓存）。"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import P1_replay_lib as P
import replay_official as R

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "P1_grid_results.json"

KEYS = ("P", "R", "Top1", "pos_R", "churn", "lblChg", "snaps", "correct", "pred_rows", "gt_rows",
        "over4", "max_tile", "ord_viol")


def brief(s: dict) -> dict:
    return {k: s[k] for k in KEYS}


def main():
    t_start = time.time()
    out: dict = {"meta": {"started": time.strftime("%Y-%m-%d %H:%M:%S")}, "sanity": {}, "bridge16": [], "grid": []}

    dense = P.load_cache(P.DENSE_NAME)
    sparse = P.load_cache(P.SPARSE_NAME)

    # ---------- 0. Sanity ----------
    sanity = {}
    for tag, kw in (("prod_v1", dict(mode="prod_v1")), ("strict_off", dict(strict_lock=False))):
        s_ref = R.summarize(R.run_replay(dense, P.DENSE_NAME, **kw), (40, 100))
        res = P.run_p1_replay(dense, policy="full", **kw)
        s_p1 = P.summarize_p1(res, (40, 100))
        s_all = P.summarize_p1(res, (40, 100), use_all_frames=True)
        sanity[tag] = {
            "p1_equals_replay_official": all(s_ref[k] == s_p1[k] for k in KEYS),
            "u_frames_equals_all_frames_metrics": all(s_p1[k] == s_all[k] for k in KEYS),
            "summary": brief(s_p1),
        }
    s_leg_off = brief(P.summarize_p1(P.run_p1_replay(
        dense, ctor="legacy", strict_lock=False, recheck_n=4, policy="known_strip", use_bowl=False, use_stab=False,
    ), (40, 100)))
    sanity["legacy_off_repro"] = s_leg_off
    sanity["resample_phase0_equals_replay_official"] = (
        [round(float(x["t"]), 6) for x in P.resample_with_phase(dense, 0.9)]
        == [round(float(x["t"]), 6) for x in R.resample_items(dense, 0.9)]
    )
    # 确认 bowl map 修复对原生稀疏的影响（naive run_replay 传 sparse 名会静默关碗门）
    s_sp_naive_bowl = brief(P.summarize_p1(P.run_p1_replay(
        sparse, mode="prod_v1", policy="full", use_bowl_dense_map=False,
    )))
    s_sp_fixed_bowl = brief(P.summarize_p1(P.run_p1_replay(
        sparse, mode="prod_v1", policy="full", use_bowl_dense_map=True,
    )))
    sanity["sparse_bowl_map_check"] = {
        "naive_run_replay_cache_name_misses_bowl": s_sp_naive_bowl,
        "fixed_dense_bowl_lookup": s_sp_fixed_bowl,
        "note": "BOWL_PRE 无 cache_dyn_40_100.pkl 键；统一用 s3 碗框表按 t 查，稀疏碗框与 v5 预计算值逐像素一致。",
    }
    out["sanity"] = sanity
    print("[sanity] done:", json.dumps({k: (v if k != "sparse_bowl_map_check" else "ok") for k, v in sanity.items()}, ensure_ascii=False)[:600], flush=True)

    # ---------- 1. 旧 OFF 0.8631 -> 当前生产默认 prod_v1 的 16 组全因子桥接 ----------
    # 因子: recheck (4 vs 0), strict_lock (False vs True), use_bowl (False vs True), use_stab (False vs True)
    # 固定 ctor="prod"（与 legacy 同参数等价已验证），policy="known_strip"（recheck_n 控制非 fast 已知框复核排除）
    b16 = []
    for rec, st, bowl, stab in itertools.product((4, 0), (False, True), (False, True), (False, True)):
        res = P.run_p1_replay(dense, ctor="prod", strict_lock=st, recheck_n=rec, policy="known_strip",
                              use_bowl=bowl, use_stab=stab)
        s = brief(P.summarize_p1(res, (40, 100)))
        b16.append({"recheck_n": rec, "strict_lock": st, "use_bowl": bowl, "use_stab": stab, **s})
    out["bridge16"] = b16

    def mean_of(sub, k):
        return round(sum(r[k] for r in sub) / max(1, len(sub)), 4)

    main_effects = {}
    factors = ("recheck_n", "strict_lock", "use_bowl", "use_stab")
    for f in factors:
        vals = sorted({r[f] for r in b16}, reverse=True)  # 前者为“降级方向”
        hi = [r for r in b16 if r[f] == vals[0]]
        lo = [r for r in b16 if r[f] == vals[1]]
        main_effects[f] = {
            "levels_compared": [vals[0], vals[1]],
            "dP_avg": round(mean_of(hi, "P") - mean_of(lo, "P"), 4),
            "dR_avg": round(mean_of(hi, "R") - mean_of(lo, "R"), 4),
            "dTop1_avg": round(mean_of(hi, "Top1") - mean_of(lo, "Top1"), 4),
            "dPosR_avg": round(mean_of(hi, "pos_R") - mean_of(lo, "pos_R"), 4),
        }
    out["bridge16_main_effects"] = main_effects
    print("[bridge16] main_effects:", json.dumps(main_effects, ensure_ascii=False), flush=True)

    # ---------- 2. 提示词 3.1 二维网格 ----------
    # 策略定义：严格按提示词 + 参照列 nostrip（无 locked_boxes 剥分类上限）与 fast_mix unmatched_tracks 变体
    policy_specs = [
        ("full", dict(policy="full")),
        ("known_strip", dict(policy="known_strip")),
        ("nostrip_ref", dict(policy="nostrip")),
        ("fast_mix_dt0.8", dict(policy="fast_mix", dt_fast=0.8, todo_mode="known_fast")),
        ("fast_mix_dt1.2", dict(policy="fast_mix", dt_fast=1.2, todo_mode="known_fast")),
        ("fast_mix_dt1.8", dict(policy="fast_mix", dt_fast=1.8, todo_mode="known_fast")),
        ("fast_mix_trk_dt1.2", dict(policy="fast_mix", dt_fast=1.2, todo_mode="unmatched_tracks")),
    ]
    steps = [0.3, 0.6, 0.9, 1.2, 1.8]
    grid = []
    total = len(policy_specs) * (len(steps) + 1) * 2 * 2
    done = 0
    for pname, pkw in policy_specs:
        for step_tag, items in [(f"step={s}", P.resample_with_phase(dense, s)) for s in steps] + [
            ("native_sparse_0.9", sparse)
        ]:
            for strict_flag in (True, False):
                mlabel = "prod_v1" if strict_flag else "strict_off"
                for ctor in ("prod", "legacy"):
                    res = P.run_p1_replay(
                        items, mode=("prod_v1" if strict_flag else "prod_v1"),
                        strict_lock=strict_flag, ctor=ctor, recheck_n=0,
                        use_bowl=True, use_stab=True, **pkw,
                    )
                    s = brief(P.summarize_p1(res, (40, 100)))
                    s60 = P.summarize_p1(res, (60, 100))
                    grid.append({
                        "policy_name": pname, "policy_kw": pkw,
                        "step_label": step_tag, "step": (None if step_tag.startswith("native") else float(step_tag.split("=")[1])),
                        "mode": mlabel, "strict_lock": strict_flag, "recheck_n": 0, "ctor": ctor,
                        "n_items": len(items), "n_fast": res["n_fast"], "fast_frac": res["fast_frac"],
                        "strip_frac": res["strip_frac"],
                        "seg60": {k: s60[k] for k in ("P", "R", "Top1", "pos_R", "snaps", "correct", "pred_rows", "gt_rows")},
                        **s,
                    })
                    done += 1
            print(f"[grid {done}/{total}] {pname} {step_tag} lock_pair done ({time.time()-t_start:.1f}s)", flush=True)

    # 验证同参数下 prod 与 legacy 构造器是否在全网格逐位相等
    ctor_diffs = []
    for i in range(0, len(grid), 2):
        a, b = grid[i], grid[i + 1]
        if a["ctor"] != "prod" or b["ctor"] != "legacy":
            ctor_diffs.append(("order", i))
            continue
        for k in KEYS:
            if a[k] != b[k]:
                ctor_diffs.append((a["policy_name"], a["step_label"], a["mode"], k, a[k], b[k]))
    out["ctor_grid_all_identical"] = (len(ctor_diffs) == 0)
    out["ctor_grid_diffs_sample"] = ctor_diffs[:10]
    out["grid"] = grid
    out["meta"]["elapsed_s"] = round(time.time() - t_start, 2)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[DONE] grid results -> {OUT_JSON} in {out['meta']['elapsed_s']}s; ctor_all_identical={out['ctor_grid_all_identical']}", flush=True)


if __name__ == "__main__":
    main()
