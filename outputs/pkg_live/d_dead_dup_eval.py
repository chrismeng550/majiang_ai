# -*- coding: utf-8 -*-
"""D1：死牌视图一对一身份合并的离线三缓存 A/B 评测。

运行（Windows，仓库根目录，纯 Python 缓存回放，不加载 ONNX）：
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/d_dead_dup_eval.py baseline
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/d_dead_dup_eval.py grid
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/d_dead_dup_eval.py final

回放口径与 a_fp_filter_eval / main_verify_fp_filter_chain.json 完全一致：
  TableMemory 同参 → history_rows → stale(>8) → filter_dead_history_rows(hide_occluded=True)
  → _filter_hand_band_history → apply_fp_filter(FINAL_PARAMS) → 【本任务 merge_duplicate_dead_rows】→ L.eval_frames。
稠密+稀疏用于调参（网格 30-60 组）；280-320 留出仅在参数选定后的 final 中跑 1 次最终验证。
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import a_fp_filter_eval as A  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
from mahjong.dead_dup_merge import merge_duplicate_dead_rows  # noqa: E402

RESULTS_JSON = LIVE / "d_dead_dup_results.json"

# 生产默认视图（apply_fp_filter 之后）基线，来自 main_verify_fp_filter_chain.json
EXPECTED_BASELINE = {
    "dense": {"precision": 0.8645, "recall": 0.8196, "top1": 0.9640},
    "sparse": {"precision": 0.7717, "recall": 0.6514, "top1": 0.8950},
    "holdout": {"precision": 0.9231, "recall": 0.8372, "top1": 1.0000},
}


def _load_results() -> dict[str, Any]:
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}


def _save_results(data: dict[str, Any]) -> None:
    RESULTS_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def merged_frames(
    frames: list[tuple[float, list[dict]]],
    params: dict[str, Any],
) -> list[tuple[float, list[dict]]]:
    return [(t, merge_duplicate_dead_rows(rows, **params)) for t, rows in frames]


def _row_key(r: dict) -> tuple:
    b = r.get("box") or [0, 0, 0, 0]
    return (
        r.get("track_id"), r.get("seq"), str(r.get("tile") or ""),
        tuple(round(float(v), 1) for v in b[:4]),
    )


def _tp_keys(rows: list[dict], glist: list[dict]) -> set[tuple]:
    """按 L.eval_frames 的 45px 一对一贪心口径，返回成功匹配到同牌名 GT 的行键集合。"""
    used: set[int] = set()
    tp: set[tuple] = set()
    for p in rows:
        px, py = (p["box"][0] + p["box"][2]) / 2.0, (p["box"][1] + p["box"][3]) / 2.0
        bj, bd = None, L.MATCH_PX
        for j, g in enumerate(glist):
            if j in used:
                continue
            d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
            if d <= bd:
                bj, bd = j, d
        if bj is not None:
            used.add(bj)
            if str(p["tile"]) == str(glist[bj]["tile"]):
                tp.add(_row_key(p))
    return tp


def merge_stats(
    base_frames: list[tuple[float, list[dict]]],
    params: dict[str, Any],
    seg: tuple[float, float],
) -> dict[str, Any]:
    """统计在全量快照时刻合并了多少条、其中多少条是「有同名牌 GT 支撑的真牌」及 GT 覆盖损失。"""
    merged_pairs = merged_tp_rows = gt_coverage_lost = 0
    for tg, glist in sorted(L.gt_snapshots().items()):
        if not (seg[0] - L.TOL_S <= tg <= seg[1] + L.TOL_S) or not base_frames:
            continue
        ft, rr = min(base_frames, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        before = A._clean_with_meta(rr)
        after = A._clean_with_meta(merge_duplicate_dead_rows(rr, **params))
        dropped = len(before) - len(after)
        if dropped <= 0:
            continue
        merged_pairs += dropped
        tp_b = _tp_keys(before, glist)
        tp_a = _tp_keys(after, glist)
        before_keys = {_row_key(r) for r in before}
        dropped_keys = before_keys - {_row_key(r) for r in after}
        merged_tp_rows += sum(1 for k in dropped_keys if k in tp_b)
        gt_coverage_lost += max(0, len(tp_b) - len(tp_a))
    return {
        "merged_pairs": merged_pairs,
        "merged_tp_rows": merged_tp_rows,
        "false_merge_ratio": round(merged_tp_rows / max(1, merged_pairs), 4),
        "gt_coverage_lost": gt_coverage_lost,
    }


def evaluate(base_frames: list[tuple[float, list[dict]]], seg: tuple[float, float], params: dict[str, Any]) -> dict[str, Any]:
    frames = merged_frames(base_frames, params)
    m = A.brief_metrics(L.eval_frames(frames, seg))
    m["merge"] = merge_stats(base_frames, params, seg)
    return m


def cmd_baseline() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cache_name, seg, tag in (A.CACHE_DENSE, A.CACHE_SPARSE, A.CACHE_HOLDOUT):
        frames = A.filtered_frames(A.replay_cache(cache_name), A.FINAL_PARAMS)
        m = A.brief_metrics(L.eval_frames(frames, seg))
        exp = EXPECTED_BASELINE[tag]
        ok = (
            abs(m["precision"] - exp["precision"]) < 0.002
            and abs(m["recall"] - exp["recall"]) < 0.002
            and abs(m["top1"] - exp["top1"]) < 0.002
        )
        out[tag] = {"metrics": m, "matches_expected": ok}
        print(f"BASELINE {tag:8s} P={m['precision']:.4f} R={m['recall']:.4f} top1={m['top1']:.4f} "
              f"churn={m['churn']['removed_events']}/{m['churn']['renamed_at_pos_events']}/{m['churn']['order_inversions']} "
              f"match={ok}", flush=True)
        if not ok:
            raise SystemExit(f"基线核对失败: {tag} 与任务书偏差 >=0.002")
    return out


def _grid_configs() -> list[dict[str, Any]]:
    """48 组：聚焦「同名 + 明显 first_t 先后 + 被合并方更 stale(misses) + 事件态」的物理区分特征。"""
    cfgs: list[dict[str, Any]] = []
    for same_ratio, same_px, gap, miss_gap, ev_states in itertools.product(
        (0.85, 1.10), (85.0, 110.0), (0.5, 1.2), (0, 2, 3),
        (("reappeared", "moved"), ("collision", "reappeared", "moved")),
    ):
        cfgs.append({
            "same_tile_ratio": same_ratio,
            "same_tile_max_px": same_px,
            "same_tile_require_event": True,
            "min_first_gap_s": gap,
            "allow_stable_stable": False,
            "diff_tile_ratio": 0.0,  # 异名近距合并已证实大幅掉 R，关闭
            "diff_tile_max_px": 42.0,
            "diff_tile_require_event": True,
            "diff_tile_strict_ratio": 0.25,
            "same_event_states": ev_states,
            "min_miss_gap": miss_gap,
        })
    return cfgs


def cmd_grid() -> dict[str, Any]:
    base = {
        tag: A.filtered_frames(A.replay_cache(cache_name), A.FINAL_PARAMS)
        for cache_name, seg, tag in (A.CACHE_DENSE, A.CACHE_SPARSE)
    }
    segs = {"dense": A.CACHE_DENSE[1], "sparse": A.CACHE_SPARSE[1]}
    b_m = {tag: A.brief_metrics(L.eval_frames(base[tag], segs[tag])) for tag in base}
    configs = _grid_configs()
    rows = []
    for idx, cfg in enumerate(configs):
        rec: dict[str, Any] = {"idx": idx, "params": cfg}
        p_d = evaluate(base["dense"], segs["dense"], cfg)
        p_s = evaluate(base["sparse"], segs["sparse"], cfg)
        rec["dense"] = p_d
        rec["sparse"] = p_s
        dp_d = (p_d["precision"] - b_m["dense"]["precision"]) * 100
        dr_d = (p_d["recall"] - b_m["dense"]["recall"]) * 100
        dp_s = (p_s["precision"] - b_m["sparse"]["precision"]) * 100
        dr_s = (p_s["recall"] - b_m["sparse"]["recall"]) * 100
        rec["delta_dense"] = {"dP_pp": round(dp_d, 3), "dR_pp": round(dr_d, 3)}
        rec["delta_sparse"] = {"dP_pp": round(dp_s, 3), "dR_pp": round(dr_s, 3)}
        fm = (p_d["merge"]["false_merge_ratio"] + p_s["merge"]["false_merge_ratio"]) / 2.0
        rec["false_merge_ratio_avg"] = round(fm, 4)
        # 纪律：P 不降、R 降幅 <=0.5pp 才进入候选；打分同时惩罚误合并与 churn 恶化
        eligible = dp_d >= -1e-9 and dp_s >= -1e-9 and dr_d >= -0.5 and dr_s >= -0.5
        rec["eligible"] = eligible
        churn_delta = (
            (p_d["churn"]["removed_events"] + p_d["churn"]["renamed_at_pos_events"] + p_d["churn"]["order_inversions"])
            - (b_m["dense"]["churn"]["removed_events"] + b_m["dense"]["churn"]["renamed_at_pos_events"] + b_m["dense"]["churn"]["order_inversions"])
        )
        rec["score"] = round(dp_d + dp_s - 3.0 * fm - 0.02 * max(0, churn_delta), 4) if eligible else -1e9
        rows.append(rec)
        print(f"GRID {idx:02d} sR={cfg['same_tile_ratio']:.2f} sPx={cfg['same_tile_max_px']:.0f} "
              f"req={int(cfg['same_tile_require_event'])} dR={cfg['diff_tile_ratio']:.2f} | "
              f"D dP={dp_d:+.2f} dR={dr_d:+.2f} merged={p_d['merge']['merged_pairs']:3d} bad={p_d['merge']['false_merge_ratio']:.3f} | "
              f"S dP={dp_s:+.2f} dR={dr_s:+.2f} merged={p_s['merge']['merged_pairs']:3d} bad={p_s['merge']['false_merge_ratio']:.3f} | "
              f"score={rec['score']:.3f} elig={int(eligible)}", flush=True)

    ranked = sorted(rows, key=lambda r: -r["score"])
    best = ranked[0]
    print("BEST:", json.dumps(best["params"], ensure_ascii=False), "score=", best["score"], flush=True)
    return {"baseline": b_m, "n_configs": len(configs), "grid": rows, "selected": best}


def cmd_final() -> dict[str, Any]:
    data = _load_results()
    if "selected" not in data:
        raise SystemExit("请先运行 grid 选定参数")
    params = data["selected"]["params"]
    # 280-320 留出只跑 1 次：既核对基线，也评估选中参数
    h_frames = A.filtered_frames(A.replay_cache(A.CACHE_HOLDOUT[0]), A.FINAL_PARAMS)
    h_base = A.brief_metrics(L.eval_frames(h_frames, A.CACHE_HOLDOUT[1]))
    exp = EXPECTED_BASELINE["holdout"]
    assert abs(h_base["precision"] - exp["precision"]) < 0.002 and abs(h_base["recall"] - exp["recall"]) < 0.002
    h_m = evaluate(h_frames, A.CACHE_HOLDOUT[1], params)
    dp_h = (h_m["precision"] - h_base["precision"]) * 100
    dr_h = (h_m["recall"] - h_base["recall"]) * 100
    print(f"FINAL holdout P={h_m['precision']:.4f} (dP={dp_h:+.2f}pp) R={h_m['recall']:.4f} (dR={dr_h:+.2f}pp) "
          f"top1={h_m['top1']:.4f} churn={h_m['churn']['removed_events']}/{h_m['churn']['renamed_at_pos_events']}/{h_m['churn']['order_inversions']} "
          f"merge={h_m['merge']}", flush=True)

    d = data["selected"]["delta_dense"]
    s = data["selected"]["delta_sparse"]
    # 严格按任务及格线：稠密/稀疏 P 升且 R 降<=0.5pp，且留出 P 必须不降且确有提升或至少不恶化；
    # 任务明确「留出 P 不升 → 如实给不建议上线」，因此留出 P 未提升时给保守结论。
    recommend = (
        d["dP_pp"] > 0 and s["dP_pp"] > 0
        and d["dR_pp"] >= -0.5 and s["dR_pp"] >= -0.5
        and dp_h > 0 and dr_h >= -1.2
    )
    verdict = "建议接入" if recommend else "不建议上线"
    print("VERDICT:", verdict, flush=True)
    data["final"] = {
        "selected_params": params,
        "holdout_baseline": h_base,
        "holdout_selected": h_m,
        "delta_holdout": {"dP_pp": round(dp_h, 3), "dR_pp": round(dr_h, 3)},
        "recommend": recommend,
        "verdict": verdict,
    }
    _save_results(data)
    return data["final"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("baseline", "grid", "final"))
    args = ap.parse_args()
    if args.cmd == "baseline":
        out = cmd_baseline()
    elif args.cmd == "grid":
        data = _load_results()
        data["baseline_verify"] = cmd_baseline()
        data.update(cmd_grid())
        _save_results(data)
    else:
        cmd_final()


if __name__ == "__main__":
    main()
