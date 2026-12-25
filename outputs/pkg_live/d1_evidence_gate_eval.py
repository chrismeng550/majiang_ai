# -*- coding: utf-8 -*-
"""D1-R2：行内证据维准入门的离线三缓存 A/B 评测。

运行（Windows，仓库根目录，纯 Python 缓存回放，不加载 ONNX）：
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/d1_evidence_gate_eval.py baseline
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/d1_evidence_gate_eval.py grid
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/d1_evidence_gate_eval.py final

基线管线只读复用上一轮 d_dead_dup_eval.py 的同参复刻（A.filtered_frames + A.FINAL_PARAMS），
Δ=0.0000 已核对；本函数接在 apply_fp_filter 之后。稠密+稀疏调参（网格 30-50 组），
280-320 留出仅在参数选定后跑 1 次 final（加上 baseline 核对共 2 次读留出）。
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import a_fp_filter_eval as A  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
from mahjong.fp_evidence_gate import apply_evidence_gate  # noqa: E402

RESULTS_JSON = LIVE / "d1_evidence_gate_results.json"

EXPECTED_BASELINE = {
    "dense": {"precision": 0.8645, "recall": 0.8196, "top1": 0.9640},
    "sparse": {"precision": 0.7717, "recall": 0.6514, "top1": 0.8950},
    "holdout": {"precision": 0.9231, "recall": 0.8372, "top1": 1.0000},
}


def _load() -> dict[str, Any]:
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}


def _save(data: dict[str, Any]) -> None:
    RESULTS_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _churn_sum(m: dict[str, Any]) -> int:
    ch = m["churn"]
    return ch["removed_events"] + ch["renamed_at_pos_events"] + ch["order_inversions"]


def evaluate(base_frames: list[tuple[float, list[dict]]], seg: tuple[float, float], params: dict[str, Any]) -> dict[str, Any]:
    frames = [(t, apply_evidence_gate(rows, **params)) for t, rows in base_frames]
    return A.brief_metrics(L.eval_frames(frames, seg))


def _deltas(m: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {
        "dP_pp": round((m["precision"] - b["precision"]) * 100, 4),
        "dR_pp": round((m["recall"] - b["recall"]) * 100, 4),
        "dTop1_pp": round((m["top1"] - b["top1"]) * 100, 4),
        "d_churn_total": _churn_sum(m) - _churn_sum(b),
        "churn_pct": round(100.0 * (_churn_sum(m) - _churn_sum(b)) / max(1, _churn_sum(b)), 2),
    }


def cmd_baseline() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cache_name, seg, tag in (A.CACHE_DENSE, A.CACHE_SPARSE, A.CACHE_HOLDOUT):
        frames = A.filtered_frames(A.replay_cache(cache_name), A.FINAL_PARAMS)
        m = A.brief_metrics(L.eval_frames(frames, seg))
        exp = EXPECTED_BASELINE[tag]
        ok = (abs(m["precision"] - exp["precision"]) < 0.002
              and abs(m["recall"] - exp["recall"]) < 0.002
              and abs(m["top1"] - exp["top1"]) < 0.002)
        out[tag] = {"metrics": m, "matches_expected": ok}
        print(f"BASELINE {tag:8s} P={m['precision']:.4f} R={m['recall']:.4f} top1={m['top1']:.4f} "
              f"churn={m['churn']['removed_events']}/{m['churn']['renamed_at_pos_events']}/{m['churn']['order_inversions']} "
              f"match={ok}", flush=True)
        if not ok:
            raise SystemExit(f"基线核对失败: {tag}")
    return out


def _grid_configs() -> list[dict[str, Any]]:
    """48 组：综合证据分门（主）+ 交叉特征组合。"""
    def mk(**kw):
        d = dict(class_conf_min=0.0, low_det_class_pair=None, low_share_class_pair=None,
                 reappeared_class_max=0.0, uncertain_hits_max=0, min_candidates_hide=0,
                 assoc_score_min=0.0, score_min=0.0, compete_px=0.0, compete_min_gap=0.20)
        d.update(kw)
        return d

    cfgs: list[dict[str, Any]] = []
    # 1) 综合证据分门单维（8 组）
    for sm in (0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.30):
        cfgs.append(mk(score_min=sm))
    # 2) 证据分门 + 低 det/class 交叉（8 组）
    for sm, dc in itertools.product((0.90, 1.00), ((0.35, 0.85), (0.40, 0.80), (0.50, 0.90), (0.25, 0.70))):
        cfgs.append(mk(score_min=sm, low_det_class_pair=dc))
    # 3) 证据分门 + reappeared/uncertain/candidates 交叉（12 组）
    for sm, rc, unc, cand in itertools.product(
        (0.90, 1.00), (0.0, 0.85), (0, 5), (0, 3),
    ):
        cfgs.append(mk(score_min=sm, reappeared_class_max=rc, uncertain_hits_max=unc, min_candidates_hide=cand))
    # 4) 证据分门 + 竞争（6 组）
    for sm, px in itertools.product((0.90, 1.00), (35.0, 45.0, 60.0)):
        cfgs.append(mk(score_min=sm, compete_px=px, compete_min_gap=0.20))
    # 5) 纯交叉特征（6 组，用于对照上轮单维结论）
    for cc, dc, rc in ((0.35, None, 0.0), (0.55, None, 0.0), (0.0, (0.50, 0.90), 0.0),
                       (0.0, None, 0.90), (0.55, None, 0.85), (0.45, (0.40, 0.80), 0.85)):
        cfgs.append(mk(class_conf_min=cc, low_det_class_pair=dc, reappeared_class_max=rc,
                       uncertain_hits_max=5, min_candidates_hide=3))
    # 6) 更严证据分门 + 交叉（8 组）
    for sm, cc, rc in itertools.product((1.05, 1.15), (0.0, 0.55), (0.0, 0.85)):
        cfgs.append(mk(score_min=sm, class_conf_min=cc, reappeared_class_max=rc,
                       uncertain_hits_max=5, min_candidates_hide=3))
    return cfgs[:48]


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
        p_d = evaluate(base["dense"], segs["dense"], cfg)
        p_s = evaluate(base["sparse"], segs["sparse"], cfg)
        dd = _deltas(p_d, b_m["dense"])
        ds = _deltas(p_s, b_m["sparse"])
        # 及格线：稠密 P>=0.89、稀疏 P>=0.80、两缓存 R 降<=0.5pp、churn 涨幅<=10%
        elig = (
            p_d["precision"] >= 0.89 and p_s["precision"] >= 0.80
            and dd["dR_pp"] >= -0.5 and ds["dR_pp"] >= -0.5
            and dd["churn_pct"] <= 10.0 and ds["churn_pct"] <= 10.0
        )
        score = round(dd["dP_pp"] + ds["dP_pp"] - 0.5 * (max(0, -dd["dR_pp"]) + max(0, -ds["dR_pp"])), 4) if elig else -1e9
        # 保守档（R 降<=0.5pp、churn 涨幅<=10%）用于无全及格配置时的推荐
        safe = (dd["dR_pp"] >= -0.5 and ds["dR_pp"] >= -0.5
                and dd["churn_pct"] <= 10.0 and ds["churn_pct"] <= 10.0)
        safe_score = round(dd["dP_pp"] + ds["dP_pp"], 4) if safe else -1e9
        rec = {"idx": idx, "params": cfg, "dense": p_d, "sparse": p_s,
               "delta_dense": dd, "delta_sparse": ds, "eligible": elig, "score": score,
               "safe": safe, "safe_score": safe_score}
        rows.append(rec)
        print(f"G{idx:02d} sm={cfg['score_min']:.2f} cc={cfg['class_conf_min']:.2f} dc={cfg['low_det_class_pair']} rc={cfg['reappeared_class_max']:.2f} "
              f"comp={cfg['compete_px']:.0f} unc={cfg['uncertain_hits_max']} cand={cfg['min_candidates_hide']} | "
              f"D P={p_d['precision']:.4f}({dd['dP_pp']:+.2f}) R={p_d['recall']:.4f}({dd['dR_pp']:+.2f}) ch={dd['churn_pct']:+.1f}% | "
              f"S P={p_s['precision']:.4f}({ds['dP_pp']:+.2f}) R={p_s['recall']:.4f}({ds['dR_pp']:+.2f}) ch={ds['churn_pct']:+.1f}% "
              f"| e={int(elig)} safe={int(safe)} ss={safe_score:.2f}", flush=True)
    ranked = sorted(rows, key=lambda r: -r["score"])
    best = ranked[0]
    if not best["eligible"]:
        best = sorted(rows, key=lambda r: -r["safe_score"])[0]
    print("BEST:", json.dumps(best["params"], ensure_ascii=False), "score=", best["score"],
          "eligible=", best["eligible"], "safe=", best["safe"], flush=True)
    return {"baseline": b_m, "n_configs": len(configs), "grid": rows, "selected": best}


def cmd_final() -> dict[str, Any]:
    data = _load()
    if "selected" not in data:
        raise SystemExit("请先运行 grid")
    params = data["selected"]["params"]
    h_frames = A.filtered_frames(A.replay_cache(A.CACHE_HOLDOUT[0]), A.FINAL_PARAMS)
    h_base = A.brief_metrics(L.eval_frames(h_frames, A.CACHE_HOLDOUT[1]))
    exp = EXPECTED_BASELINE["holdout"]
    assert abs(h_base["precision"] - exp["precision"]) < 0.002 and abs(h_base["recall"] - exp["recall"]) < 0.002
    h_m = evaluate(h_frames, A.CACHE_HOLDOUT[1], params)
    dh = _deltas(h_m, h_base)
    print(f"FINAL holdout P={h_m['precision']:.4f}({dh['dP_pp']:+.2f}) R={h_m['recall']:.4f}({dh['dR_pp']:+.2f}) "
          f"top1={h_m['top1']:.4f} churn={h_m['churn']['removed_events']}/{h_m['churn']['renamed_at_pos_events']}/{h_m['churn']['order_inversions']} "
          f"churn_pct={dh['churn_pct']:+.1f}%", flush=True)
    dd, ds = data["selected"]["delta_dense"], data["selected"]["delta_sparse"]
    recommend = (
        data["selected"]["eligible"]
        and h_m["precision"] >= 0.9231 and dh["dR_pp"] >= -1.2 and dh["churn_pct"] <= 10.0
    )
    verdict = "建议接入" if recommend else ("建议默认关" if data["selected"]["eligible"] else "不建议上线")
    print("VERDICT:", verdict, flush=True)
    data["final"] = {"selected_params": params, "holdout_baseline": h_base, "holdout_selected": h_m,
                     "delta_holdout": dh, "recommend": recommend, "verdict": verdict}
    _save(data)
    return data["final"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("baseline", "grid", "final"))
    args = ap.parse_args()
    if args.cmd == "baseline":
        cmd_baseline()
    elif args.cmd == "grid":
        data = _load()
        data["baseline_verify"] = cmd_baseline()
        data.update(cmd_grid())
        _save(data)
    else:
        cmd_final()


if __name__ == "__main__":
    main()
