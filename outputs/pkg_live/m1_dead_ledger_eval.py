# -*- coding: utf-8 -*-
"""M1 增量死牌账本离线缓存基准与参数调优（纯 Python 回放，禁止加载 ONNX / 跑 1x 推理）。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/m1_dead_ledger_eval.py
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/m1_dead_ledger_eval.py --run-holdout

默认不读 280-320 留出集；仅 --run-holdout 在参数选定后跑一次最终验收。
只新增 outputs/pkg_live/m1_dead_ledger_results.json，不改任何既有文件。
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L  # noqa: E402
from mahjong.dead_ledger import DeadLedger, DeadLedgerConfig  # noqa: E402

CACHE_DENSE = ("cache_dyn_40_100_s3.pkl", (40.0, 100.0), "40-100 dense")
CACHE_SPARSE = ("cache_dyn_40_100.pkl", (40.0, 100.0), "40-100 sparse")
CACHE_HOLDOUT = ("cache_dyn_280_320.pkl", (280.0, 320.0), "280-320 holdout")
BASELINE_REF = LIVE / "dead_ledger_baseline_ref.json"
RESULTS_PATH = LIVE / "m1_dead_ledger_results.json"


def load_cache(name: str) -> list[dict]:
    return pickle.loads((LIVE / name).read_bytes())


def compact_eval(r: dict) -> dict:
    out = {k: v for k, v in r.items() if k != "per_snapshot"}
    return out


def replay(cfg: DeadLedgerConfig, items: list[dict], seg: tuple[float, float],
           keep_frames: bool = False) -> dict:
    dl = DeadLedger(cfg)
    frames = []
    timings = []
    n_rows_total = 0
    for it in items:
        t = float(it["t"])
        rows = it["rows"]
        n_rows_total += len(rows)
        t0 = time.perf_counter()
        dl.update(t, rows, motion=it["motion"], hand_boxes=[])
        timings.append((time.perf_counter() - t0) * 1000.0)
        frames.append((t, [{"tile": r["tile"], "box": r["box"]} for r in dl.snapshot()]))
    ev = L.eval_frames(frames, seg)
    stats = dl.stats()
    s_tim = sorted(timings)
    return {
        "eval": compact_eval(ev),
        "per_snapshot": ev.get("per_snapshot", []),
        "stats": stats,
        "speed_ms": {
            "mean": round(statistics.mean(timings), 4),
            "p95": round(s_tim[int(0.95 * (len(s_tim) - 1))], 4),
            "max": round(max(timings), 4),
        },
        "classification_savings": {
            "input_rows_total": n_rows_total,
            "dead_anchor_matches": stats["dead_obs_matched"],
            "new_rows_to_classify": max(0, n_rows_total - stats["dead_obs_matched"]),
            "skip_share": round(stats["dead_obs_matched"] / max(1, n_rows_total), 4),
        },
        "dl": dl,
        "frames": frames if keep_frames else None,
    }


FIXED_BASE = {
    "cand_match_px": 50.0,
    "settle_dist_px": 20.0,
    "min_top_score": 1.0,
    "min_sharpness_vote": 100.0,
    "enable_claim": True,
    "claim_policy": "keep",
}


def grid_configs() -> list[dict]:
    """54 组通用物理/统计参数网格（覆盖采样密度、票数共识、检测-分类一致性）。"""
    out = []
    for min_hits in (2, 3, 4):
        for window_s in (2.4, 3.0, 4.5):
            for min_vote_share in (0.7, 0.85, 0.95):
                for min_det_agree in (0.0, 0.5):
                    out.append({
                        **FIXED_BASE,
                        "min_hits": min_hits, "window_s": window_s,
                        "min_vote_share": min_vote_share, "min_det_agree": min_det_agree,
                    })
    return out


def f1(r: dict) -> float:
    p, rc = r["precision"], r["recall"]
    return 2 * p * rc / max(1e-9, p + rc)


def score_pair(rd: dict, rs: dict) -> float:
    return 0.5 * (f1(rd) + f1(rs))


def admission_errors(dl: DeadLedger, seg: tuple[float, float], limit: int = 40) -> list[dict]:
    """已入帐 DEAD 但确认时刻 ±0.45s 全量 GT 45px 内无同名牌支撑的误锁明细。"""
    snaps = L.gt_snapshots()
    rows = []
    for d in dl._dead:
        r = d.row
        ct = float(r["confirmed_t"])
        if not (seg[0] - 0.45 <= ct <= seg[1] + 0.45):
            continue
        bx, by = ((r["box"][0] + r["box"][2]) / 2.0, (r["box"][1] + r["box"][3]) / 2.0)
        near = []
        same_tile = False
        for tg, gl in snaps.items():
            if abs(tg - ct) > 0.45:
                continue
            for g in gl:
                dd = math.hypot(bx - float(g["cx"]), by - float(g["cy"]))
                if dd <= 45.0:
                    near.append((round(dd, 1), str(g["tile"]), round(tg, 2)))
                    if str(g["tile"]) == r["tile"]:
                        same_tile = True
        if same_tile:
            continue
        near.sort()
        dbg = dl._admission_debug.get(r["ledger_id"], {})
        rows.append({
            "ledger_id": r["ledger_id"], "tile": r["tile"],
            "confirmed_t": r["confirmed_t"], "first_t": r["first_t"],
            "box": [round(float(v), 1) for v in r["box"]],
            "votes": dbg.get("votes", {}), "share": dbg.get("share"),
            "avg_score": dbg.get("avg_score"), "top_det_tile": dbg.get("top_det_tile"),
            "quality": dbg.get("quality"), "sharpness": dbg.get("sharpness"),
            "nearby_gt_tiles": [f"{t}@{tg}(d={d})" for d, t, tg in near[:4]],
            "category": ("no_gt_at_pos" if not near else "wrong_name_vs_gt"),
        })
    rows.sort(key=lambda x: x["confirmed_t"])
    return rows[:limit]


def classify_error_category(e: dict) -> str:
    """通用物理/统计归因（不含任何时间/坐标→牌名硬编码）。"""
    sharp = float(e.get("sharpness") or 0.0)
    qual = float(e.get("quality") or 0.0)
    det = e.get("top_det_tile")
    votes = e.get("votes") or {}
    share = float(e.get("share") or 0.0)
    if e.get("category") == "no_gt_at_pos":
        if sharp < 150.0 or qual < 0.5:
            return "low_texture_or_quality"
        return "spurious_detection_or_drift"
    if det and votes.get(det, 0.0) > 0 and det != e["tile"]:
        return "cls_relabel_vs_det"
    if share < 0.8:
        return "ambiguous_vote"
    return "classification_true_error"


def structural_diagnosis(frames: list, seg: tuple[float, float], dl: DeadLedger) -> dict:
    """量化「只增不减账本」与「全量可见快照 GT」之间的结构性口径差。"""
    snaps = {float(t): L.filter_output_rows(rows) for t, rows in frames}
    gt = L.gt_snapshots()
    tot_pred = tot_gt = tot_extra = tot_pos = 0
    n_times = 0
    for tg, gl in gt.items():
        if not (seg[0] - 0.45 <= tg <= seg[1] + 0.45):
            continue
        ft = min(snaps, key=lambda t: abs(t - tg))
        if abs(ft - tg) > 0.45:
            continue
        n_times += 1
        rr = snaps[ft]
        tot_pred += len(rr)
        tot_gt += len(gl)
        for p in rr:
            px, py = (p["box"][0] + p["box"][2]) / 2.0, (p["box"][1] + p["box"][3]) / 2.0
            if any(math.hypot(px - float(g["cx"]), py - float(g["cy"])) <= 45.0 for g in gl):
                tot_pos += 1
            else:
                tot_extra += 1
    first_gt = min((t for t in gt if seg[0] <= t <= seg[1]), default=None)
    early = [r for r in dl._dead if first_gt is not None and r.row["confirmed_t"] < first_gt]
    return {
        "matched_gt_snapshot_times": n_times,
        "first_gt_snapshot_t": first_gt,
        "gt_rows_total": tot_gt,
        "pred_rows_total": tot_pred,
        "pred_rows_with_gt_position": tot_pos,
        "pred_rows_no_gt_position": tot_extra,
        "extra_rows_per_snapshot": round(tot_extra / max(1, n_times), 2),
        "gt_rows_per_snapshot": round(tot_gt / max(1, n_times), 2),
        "admitted_before_first_gt_snapshot": len(early),
        "dead_rows_final": len(dl._dead),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-holdout", action="store_true", default=False)
    args = ap.parse_args()

    ref = json.loads(BASELINE_REF.read_text(encoding="utf-8"))
    dense_items = load_cache(CACHE_DENSE[0])
    sparse_items = load_cache(CACHE_SPARSE[0])

    grid = []
    for gi, kw in enumerate(grid_configs()):
        cfg = DeadLedgerConfig(**kw)
        rd = replay(cfg, dense_items, CACHE_DENSE[1])
        rs = replay(cfg, sparse_items, CACHE_SPARSE[1])
        row = {
            "grid_id": gi, "params": kw,
            "dense": rd["eval"], "sparse": rs["eval"],
            "score": round(score_pair(rd["eval"], rs["eval"]), 4),
            "dense_f1": round(f1(rd["eval"]), 4), "sparse_f1": round(f1(rs["eval"]), 4),
        }
        grid.append(row)
        print(              f"grid {gi:02d} hits={kw['min_hits']} win={kw['window_s']} share={kw['min_vote_share']} "
              f"agree={kw['min_det_agree']} | dense P={row['dense']['precision']} R={row['dense']['recall']} "
              f"| sparse P={row['sparse']['precision']} R={row['sparse']['recall']} "
              f"score={row['score']}", flush=True)

    grid.sort(key=lambda x: -x["score"])
    best_kw = dict(grid[0]["params"])
    best_cfg = DeadLedgerConfig(**best_kw)
    conservative_kw = {**FIXED_BASE, "min_hits": 4, "window_s": 2.4,
                       "min_vote_share": 0.95, "min_det_agree": 0.5}
    aggressive_kw = {**FIXED_BASE, "min_hits": 2, "window_s": 4.5,
                     "min_vote_share": 0.7, "min_det_agree": 0.0}

    extra = {}
    for name, kw in (("best", best_kw), ("conservative", conservative_kw),
                     ("aggressive", aggressive_kw),
                     ("best_no_claim", {**best_kw, "enable_claim": False}),
                     ("best_hide_river", {**best_kw, "claim_policy": "hide_river_keep_pool"})):
        cfg = DeadLedgerConfig(**kw)
        rd = replay(cfg, dense_items, CACHE_DENSE[1], keep_frames=(name == "best"))
        rs = replay(cfg, sparse_items, CACHE_SPARSE[1], keep_frames=(name == "best"))
        extra[name] = {"params": kw, "dense": rd["eval"], "sparse": rs["eval"],
                       "dense_stats": rd["stats"], "sparse_stats": rs["stats"],
                       "speed_ms": {"dense": rd["speed_ms"], "sparse": rs["speed_ms"]},
                       "classification_savings": {"dense": rd["classification_savings"],
                                                  "sparse": rs["classification_savings"]}}
        if name == "best":
            extra[name]["dense_per_snapshot"] = rd["per_snapshot"]
            extra[name]["structural_diagnosis"] = {
                "dense": structural_diagnosis(rd["frames"], CACHE_DENSE[1], rd["dl"]),
                "sparse": structural_diagnosis(rs["frames"], CACHE_SPARSE[1], rs["dl"]),
            }
            errs = admission_errors(rd["dl"], CACHE_DENSE[1])
            extra[name]["admission_errors"] = errs
            extra[name]["admission_error_categories"] = dict(Counter(
                classify_error_category(e) for e in errs))
            extra[name]["dl_stats"] = rd["stats"]

    results = {
        "config_best": best_kw,
        "tuning_grid": grid,
        "tuning_summary": {
            "dense": {"baseline": compact_eval(ref["40-100 dense"]),
                      "input_ceiling_no_memory": compact_eval(ref["40-100 dense"]["input_ceiling_no_memory"]),
                      "history_rows_only": compact_eval(ref["40-100 dense"]["history_rows_only"]),
                      "best": extra["best"]["dense"],
                      "conservative": extra["conservative"]["dense"],
                      "aggressive": extra["aggressive"]["dense"]},
            "sparse": {"baseline": compact_eval(ref["40-100 sparse"]),
                       "input_ceiling_no_memory": compact_eval(ref["40-100 sparse"]["input_ceiling_no_memory"]),
                       "history_rows_only": compact_eval(ref["40-100 sparse"]["history_rows_only"]),
                       "best": extra["best"]["sparse"],
                       "conservative": extra["conservative"]["sparse"],
                       "aggressive": extra["aggressive"]["sparse"]},
        },
        "churn_summary": {
            tag: {k: extra[n][tag]["churn"] for n, k in (
                ("best", "dead_ledger_best"), ("conservative", "conservative"),
                ("aggressive", "aggressive"), ("best_no_claim", "best_no_claim"))}
            for tag in ("dense", "sparse")
        },
        "admission_errors": extra["best"]["admission_errors"],
        "admission_error_categories": extra["best"]["admission_error_categories"],
        "speed_ms": {
            "dense": extra["best"]["speed_ms"]["dense"],
            "sparse": extra["best"]["speed_ms"]["sparse"],
        },
        "classification_savings": extra["best"]["classification_savings"],
        "extra_configs": extra,
        "holdout_final": None,
    }

    if args.run_holdout:
        hold_items = load_cache(CACHE_HOLDOUT[0])
        rh = replay(best_cfg, hold_items, CACHE_HOLDOUT[1])
        results["holdout_final"] = {
            "params": best_kw,
            "dead_ledger": compact_eval(rh["eval"]),
            "baseline": compact_eval(ref["280-320 holdout"]),
            "input_ceiling_no_memory": compact_eval(ref["280-320 holdout"]["input_ceiling_no_memory"]),
            "history_rows_only": compact_eval(ref["280-320 holdout"]["history_rows_only"]),
            "speed_ms": rh["speed_ms"],
            "stats": rh["stats"],
            "classification_savings": rh["classification_savings"],
            "best_no_claim": compact_eval(replay(DeadLedgerConfig(**{**best_kw, "enable_claim": False}),
                                                 hold_items, CACHE_HOLDOUT[1])["eval"]),
        }
        print("HOLDOUT", json.dumps(results["holdout_final"]["dead_ledger"], ensure_ascii=False), flush=True)

    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("BEST", best_kw, "score", grid[0]["score"], flush=True)
    for tag in ("dense", "sparse"):
        b = results["tuning_summary"][tag]["baseline"]
        c = results["tuning_summary"][tag]["best"]
        print(f"{tag}: baseline P={b['precision']} R={b['recall']} | "
              f"best P={c['precision']} R={c['recall']} top1={c['top1']} "
              f"churn={c['churn']['removed_events']}/{c['churn']['renamed_at_pos_events']}/"
              f"{c['churn']['order_inversions']}", flush=True)


if __name__ == "__main__":
    main()
