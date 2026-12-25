# -*- coding: utf-8 -*-
"""模型 A：隐藏 occluded 后残余位置 FP 过滤的离线三缓存评测脚本。

运行方式（Windows，仓库根目录，需先确认 outputs/pkg_live/.cpu_free 存在）：
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/a_fp_filter_eval.py baseline
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/a_fp_filter_eval.py attribute
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/a_fp_filter_eval.py grid
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/a_fp_filter_eval.py final

只读回放已有 pickle 缓存上的 TableMemory（不加载 ONNX、不跑视频推理）。
稠密/稀疏用于归因与调参；280–320 留出仅在 baseline 核对与参数选定后的 final 验证使用。
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
sys.path.insert(0, str(LIVE / "outputs" / "pkg_live"))

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history,
    _filter_hand_band_history,
)
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

CPU_FLAG = LIVE / ".cpu_free"
RESULTS_JSON = LIVE / "a_fp_filter_results.json"

CACHE_DENSE = ("cache_dyn_40_100_s3.pkl", (40, 100), "dense")
CACHE_SPARSE = ("cache_dyn_40_100.pkl", (40, 100), "sparse")
CACHE_HOLDOUT = ("cache_dyn_280_320.pkl", (280, 320), "holdout")

EXPECTED_BASELINE = {
    "dense": {"precision": 0.7688, "recall": 0.8135},
    "sparse": {"precision": 0.6795, "recall": 0.6483},
    "holdout": {"precision": 0.8202, "recall": 0.8488},
}

# 由稠密+稀疏 grid 选出、再经 holdout 单次验证的最终参数（与 fp_filter_cand 默认一致）
FINAL_PARAMS: dict[str, Any] = {
    "hide_unstable": True,
    "low_conf_pair": [0.8, 0.7],
    "low_conf_scope": "unsettled",
    "hide_conflict_mismatch": True,
    "dedup_px": 30.0,
    "dedup_priority": "stable_old",
}


def _require_cpu_free() -> None:
    if not CPU_FLAG.exists():
        raise SystemExit(f"CPU busy: {CPU_FLAG} 不存在，拒绝跑离线回放。")


def replay_cache(cache_name: str) -> list[tuple[float, list[dict], set]]:
    """与 dead_ledger_eval_lib.baseline_frames 完全同参回放，保留完整 history_rows 字段并补充 misses/last_t。"""
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    out = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        tmap = {getattr(tr, "track_id", None): tr for tr in all_tr}
        stale_tids = {
            getattr(tr, "track_id", None) for tr in all_tr
            if getattr(tr, "state", "") == "occluded" and int(getattr(tr, "misses", 0) or 0) > 8
        }
        enriched = []
        for r in h:
            d = dict(r)
            tr = tmap.get(r.get("track_id"))
            if tr is not None:
                d["misses"] = int(getattr(tr, "misses", 0) or 0)
                d["last_t"] = float(getattr(tr, "last_t", t))
            else:
                d["misses"] = 0
                d["last_t"] = float(t)
            enriched.append(d)
        out.append((float(t), enriched, stale_tids))
    return out


def production_default_rows(replay: list[tuple[float, list[dict], set]]) -> list[tuple[float, list[dict]]]:
    """当前生产默认链路：stale(occluded,>8) -> hand_band -> filter_dead_history_rows(hide_occluded=True)。"""
    frames = []
    for t, h, stale_tids in replay:
        hh = [r for r in h if r.get("track_id") not in stale_tids]
        hh = _filter_hand_band_history(hh, [], 1920, 1080)
        hh = filter_dead_history_rows(hh, hide_occluded=True, hide_unnamed=True)
        frames.append((t, hh))
    return frames


def filtered_frames(
    replay: list[tuple[float, list[dict], set]],
    params: dict[str, Any],
) -> list[tuple[float, list[dict]]]:
    base = production_default_rows(replay)
    return [(t, apply_fp_filter(rows, now_t=t, **params)) for t, rows in base]


def brief_metrics(res: dict[str, Any]) -> dict[str, Any]:
    gt_n = max(1, res["gt_rows"])
    pred_n = max(1, res["pred_rows"])
    return {
        "precision": res["precision"],
        "recall": res["recall"],
        "precision_exact": round(res["correct"] / pred_n, 6),
        "recall_exact": round(res["correct"] / gt_n, 6),
        "correct": res["correct"],
        "pos_matched": res["pos_matched"],
        "pred_rows": res["pred_rows"],
        "gt_rows": res["gt_rows"],
        "top1": res["top1"],
        "churn": res["churn"],
    }


def compact_metrics(m: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in m.items() if k not in ("precision_exact", "recall_exact")}


def delta_of(m: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    ch_m, ch_b = m["churn"], b["churn"]
    return {
        "dP_pp": round((m["precision_exact"] - b["precision_exact"]) * 100, 4),
        "dR_pp": round((m["recall_exact"] - b["recall_exact"]) * 100, 4),
        "dTop1_pp": round((m["top1"] - b["top1"]) * 100, 4),
        "removed_events": ch_m["removed_events"] - ch_b["removed_events"],
        "renamed_at_pos_events": ch_m["renamed_at_pos_events"] - ch_b["renamed_at_pos_events"],
        "order_inversions": ch_m["order_inversions"] - ch_b["order_inversions"],
    }


def load_results() -> dict[str, Any]:
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    return {}


def save_results(update: dict[str, Any]) -> None:
    data = load_results()
    data.update(update)
    RESULTS_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def eval_with_frames(frames: list[tuple[float, list[dict]]], seg: tuple[float, float]) -> dict[str, Any]:
    res = L.eval_frames(frames, seg)
    return brief_metrics(res)


# ---------------------------------------------------------------------------
# 归因：对基线残余 FP / TP 按通用物理与统计特征分桶统计
# ---------------------------------------------------------------------------

def _clean_with_meta(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        tname = str(r.get("tile") or "")
        b = r.get("box") or []
        if tname in ("", "?") or len(b) < 4:
            continue
        if meld_zone_of_box(b, 1920, 1080):
            continue
        out.append(r)
    return out


def _label_snapshot_rows(
    cleaned_frames: list[tuple[float, list[dict]]],
    seg: tuple[float, float],
) -> list[tuple[float, dict, str]]:
    """按 L.eval_frames 的 45px 贪心匹配口径，把每个预测位置行标成 TP / FP_wrong_name / FP_extra_pos。"""
    labeled: list[tuple[float, dict, str]] = []
    gt_list = sorted(L.gt_snapshots().items())
    for tg, glist in gt_list:
        if not (seg[0] - L.TOL_S <= tg <= seg[1] + L.TOL_S) or not cleaned_frames:
            continue
        ft, rr = min(cleaned_frames, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        used = set()
        for p in rr:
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
                kind = "TP" if p["tile"] == str(glist[bj]["tile"]) else "FP_wrong_name"
            else:
                kind = "FP_extra_pos"
            labeled.append((tg, p, kind))
    return labeled


def _bucket_num(v: float, edges: list[float]) -> str:
    lo = "-inf"
    for hi in edges:
        if v <= hi:
            return f"({lo},{hi}]"
        lo = hi
    return f"({lo},inf)"


def run_attribution() -> dict[str, Any]:
    _require_cpu_free()
    agg: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    combo: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    per_cache: dict[str, Any] = {}

    for cache_name, seg, tag in (CACHE_DENSE, CACHE_SPARSE):
        replay = replay_cache(cache_name)
        base_frames = production_default_rows(replay)
        m = eval_with_frames(base_frames, seg)
        per_cache[tag] = {"baseline_metrics": m, "baseline_matches_expected": (
            abs(m["precision"] - EXPECTED_BASELINE[tag]["precision"]) < 1e-4
            and abs(m["recall"] - EXPECTED_BASELINE[tag]["recall"]) < 1e-4
        )}
        cleaned = [(t, _clean_with_meta(rows)) for t, rows in base_frames]
        labeled = _label_snapshot_rows(cleaned, seg)

        # 同帧近邻统计（用于重复位置归因）
        by_t_rows: dict[float, list[dict]] = {}
        for tg, p, _ in labeled:
            by_t_rows.setdefault(tg, []).append(p)

        for tg, p, kind in labeled:
            age_unseen = float(tg) - float(p.get("last_t") if p.get("last_t") is not None else tg)
            age_first = float(tg) - float(p.get("first_t") or 0.0)
            state = str(p.get("track_state") or "")
            misses = int(p.get("misses") or 0)
            share = float(p.get("share") if p.get("share") is not None else p.get("conf") or 0.0)
            hits = int(p.get("hits") or 0)
            src = str(p.get("source") or p.get("label_source") or "")
            px, py = (p["box"][0] + p["box"][2]) / 2.0, (p["box"][1] + p["box"][3]) / 2.0
            near_same = near_diff = 0
            for q in by_t_rows.get(tg, []):
                if q is p:
                    continue
                qx, qy = (q["box"][0] + q["box"][2]) / 2.0, (q["box"][1] + q["box"][3]) / 2.0
                if math.hypot(px - qx, py - qy) <= 45.0:
                    if q["tile"] == p["tile"]:
                        near_same += 1
                    else:
                        near_diff += 1

            dims = {
                "track_state": state,
                "misses": str(min(misses, 4)) if misses < 4 else "4+",
                "unseen_s": _bucket_num(age_unseen, [0.15, 0.4, 0.8, 1.5]),
                "first_age_s": _bucket_num(age_first, [0.5, 1.5, 3.0, 8.0]),
                "share": _bucket_num(share, [0.4, 0.55, 0.7, 0.85]),
                "conf": _bucket_num(float(p.get("conf") or 0.0), [0.4, 0.55, 0.7, 0.85]),
                "hits": _bucket_num(hits, [3, 6, 12, 25]),
                "source": src or "(empty)",
                "settled": str(bool(p.get("settled"))),
                "moving": str(bool(p.get("moving"))),
                "collision": str(bool(p.get("collision"))),
                "reappeared": str(bool(p.get("reappeared"))),
                "zone": str(p.get("zone") or ""),
                "zone_source": str(p.get("zone_source") or ""),
                "near_same_45px": str(near_same > 0),
                "near_diff_45px": str(near_diff > 0),
            }
            for k, v in dims.items():
                agg[f"{k}={v}"][kind] += 1
            for combo_key, vals in (
                ("state_x_misses", (state, min(misses, 3))),
                ("state_x_unseen", (state, _bucket_num(age_unseen, [0.15, 0.4, 0.8, 1.5]))),
                ("state_x_share", (state, _bucket_num(share, [0.5, 0.7, 0.85]))),
                ("state_x_src", (state, src)),
                ("misses_x_unseen", (min(misses, 3), _bucket_num(age_unseen, [0.15, 0.4, 0.8, 1.5]))),
            ):
                cname = f"{combo_key}={vals}"
                combo[cname][kind] += 1

    def pack(counter_map: dict[str, collections.Counter]) -> dict[str, Any]:
        out = {}
        for k, c in sorted(counter_map.items(), key=lambda kv: -(kv[1]["FP_wrong_name"] + kv[1]["FP_extra_pos"])):
            fp = c["FP_wrong_name"] + c["FP_extra_pos"]
            tp = c["TP"]
            if fp + tp >= 10:
                out[k] = {
                    "TP": tp, "FP_wrong_name": c["FP_wrong_name"], "FP_extra_pos": c["FP_extra_pos"],
                    "FP_total": fp, "P_of_bucket": round(tp / max(1, tp + fp), 4),
                }
        return out

    total_tp = sum(v["TP"] for k, v in pack(agg).items() if k.startswith("track_state="))
    total_fp = sum(v["FP_total"] for k, v in pack(agg).items() if k.startswith("track_state="))
    return {
        "per_cache": per_cache,
        "by_feature": pack(agg),
        "by_combo": pack(combo),
        "total_labeled": {"TP": total_tp, "FP_total": total_fp},
    }


# ---------------------------------------------------------------------------
# 网格搜索（只跑稠密+稀疏）
# ---------------------------------------------------------------------------

def build_grid() -> list[dict[str, Any]]:
    """正式调参网格：54 组候选（3*3*3*2），仅在稠密+稀疏上运行，全部通用物理/统计阈值。"""
    grid: list[dict[str, Any]] = []
    for dpx in (25.0, 30.0, 35.0):
        for pair in ([0.75, 0.65], [0.8, 0.7], [0.85, 0.75]):
            for scope in ("always", "unsettled", "not_stable"):
                for cdm in (True, False):
                    grid.append({
                        "hide_unstable": True,
                        "dedup_px": dpx,
                        "dedup_priority": "stable_old",
                        "low_conf_pair": pair,
                        "low_conf_scope": scope,
                        "hide_conflict_mismatch": cdm,
                    })
    return grid


def run_grid() -> dict[str, Any]:
    _require_cpu_free()
    datasets = {}
    bases = {}
    for cache_name, seg, tag in (CACHE_DENSE, CACHE_SPARSE):
        rp = replay_cache(cache_name)
        datasets[tag] = (rp, seg)
        bases[tag] = eval_with_frames(production_default_rows(rp), seg)

    grid = build_grid()
    results = []
    for idx, p in enumerate(grid):
        entry = {"idx": idx, "params": {k: list(v) if isinstance(v, tuple) else v for k, v in p.items()}}
        ok = True
        for tag in ("dense", "sparse"):
            rp, seg = datasets[tag]
            m = eval_with_frames(filtered_frames(rp, p), seg)
            d = delta_of(m, bases[tag])
            entry[tag] = compact_metrics(m)
            entry[f"{tag}_delta"] = d
            if d["dR_pp"] < -0.5:
                ok = False
        entry["meets_tuning_recall_guard"] = ok
        entry["mean_dP_pp"] = round((entry["dense_delta"]["dP_pp"] + entry["sparse_delta"]["dP_pp"]) / 2.0, 4)
        results.append(entry)
        print(f"[{idx+1}/{len(grid)}] mean_dP={entry['mean_dP_pp']:+.3f}pp "
              f"dP=({entry['dense_delta']['dP_pp']:+.3f},{entry['sparse_delta']['dP_pp']:+.3f}) "
              f"dR=({entry['dense_delta']['dR_pp']:+.3f},{entry['sparse_delta']['dR_pp']:+.3f}) "
              f"dRem=({entry['dense_delta']['removed_events']:+d},{entry['sparse_delta']['removed_events']:+d})",
              flush=True)

    def _churn_ok(e: dict[str, Any]) -> bool:
        d, s = e["dense_delta"], e["sparse_delta"]
        return (
            d["removed_events"] <= 0 and s["removed_events"] <= 0
            and d["order_inversions"] <= 0 and s["order_inversions"] <= 0
            and d["renamed_at_pos_events"] <= 0 and s["renamed_at_pos_events"] <= 0
        )

    for e in results:
        e["meets_churn_guard"] = _churn_ok(e)

    results.sort(key=lambda e: (e["meets_tuning_recall_guard"], e["mean_dP_pp"]), reverse=True)
    churn_safe = [r for r in results if r["meets_tuning_recall_guard"] and r["meets_churn_guard"]]
    return {
        "baseline": {tag: bases[tag] for tag in bases},
        "grid_size": len(grid),
        "top_results": results[:20],
        "top_churn_safe_results": churn_safe[:15],
        "all_summary": results,
    }


def run_baseline() -> dict[str, Any]:
    _require_cpu_free()
    out = {}
    for cache_name, seg, tag in (CACHE_DENSE, CACHE_SPARSE, CACHE_HOLDOUT):
        rp = replay_cache(cache_name)
        m = eval_with_frames(production_default_rows(rp), seg)
        m["baseline_matches_expected"] = (
            abs(m["precision"] - EXPECTED_BASELINE[tag]["precision"]) < 1e-4
            and abs(m["recall"] - EXPECTED_BASELINE[tag]["recall"]) < 1e-4
        )
        out[tag] = m
        print(tag, json.dumps({k: m[k] for k in ("precision", "recall", "correct", "pred_rows", "gt_rows", "top1", "churn", "baseline_matches_expected")}, ensure_ascii=False), flush=True)
    return out


def residual_fp_stats(frames: list[tuple[float, list[dict]]], seg: tuple[float, float]) -> dict[str, Any]:
    cleaned = [(t, _clean_with_meta(rows)) for t, rows in frames]
    labeled = _label_snapshot_rows(cleaned, seg)
    fp_by_state: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    fp_by_source: dict[str, int] = collections.Counter()
    fp_by_misses: dict[str, int] = collections.Counter()
    tot = {"TP": 0, "FP_wrong_name": 0, "FP_extra_pos": 0}
    for _, p, kind in labeled:
        tot[kind] = tot.get(kind, 0) + 1
        if kind != "TP":
            st = str(p.get("track_state") or "")
            fp_by_state[st]["total"] += 1
            fp_by_state[st][kind] += 1
            fp_by_source[str(p.get("source") or "(empty)")] += 1
            m = int(p.get("misses") or 0)
            fp_by_misses[str(m) if m < 3 else "3+"] += 1
    total_fp = max(1, tot["FP_wrong_name"] + tot["FP_extra_pos"])
    return {
        **tot,
        "fp_wrong_name_share": round(tot["FP_wrong_name"] / total_fp, 4),
        "fp_extra_pos_share": round(tot["FP_extra_pos"] / total_fp, 4),
        "fp_by_track_state": {k: dict(v) for k, v in sorted(fp_by_state.items(), key=lambda kv: -kv[1]["total"])},
        "fp_by_source": dict(sorted(fp_by_source.items(), key=lambda kv: -kv[1])),
        "fp_by_misses": dict(sorted(fp_by_misses.items())),
    }


def run_final(params: dict[str, Any] | None = None, *, include_holdout: bool = True) -> dict[str, Any]:
    _require_cpu_free()
    p = params or FINAL_PARAMS
    specs = (CACHE_DENSE, CACHE_SPARSE, CACHE_HOLDOUT) if include_holdout else (CACHE_DENSE, CACHE_SPARSE)
    out = {"params": p, "caches": {}}
    for cache_name, seg, tag in specs:
        rp = replay_cache(cache_name)
        b_frames = production_default_rows(rp)
        f_frames = filtered_frames(rp, p)
        b = eval_with_frames(b_frames, seg)
        f = eval_with_frames(f_frames, seg)
        out["caches"][tag] = {
            "baseline": b, "filtered": f, "delta": delta_of(f, b),
            "residual_fp_baseline": residual_fp_stats(b_frames, seg),
            "residual_fp_filtered": residual_fp_stats(f_frames, seg),
            "baseline_matches_expected": (
                abs(b["precision"] - EXPECTED_BASELINE[tag]["precision"]) < 1e-4
                and abs(b["recall"] - EXPECTED_BASELINE[tag]["recall"]) < 1e-4
            ),
        }
        print(tag, "baseline", b["precision"], b["recall"], "-> filtered", f["precision"], f["recall"],
              "delta", out["caches"][tag]["delta"], flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("baseline", "attribute", "grid", "final"))
    ap.add_argument("--params-json", default="", help="JSON 字符串参数，覆盖 FINAL_PARAMS")
    args = ap.parse_args()
    if args.mode == "baseline":
        save_results({"baseline_default_view": run_baseline()})
    elif args.mode == "attribute":
        save_results({"attribution": run_attribution()})
    elif args.mode == "grid":
        save_results({"grid": run_grid()})
    elif args.mode == "final":
        p = json.loads(args.params_json) if args.params_json else FINAL_PARAMS
        save_results({"final": run_final(p)})


if __name__ == "__main__":
    main()
