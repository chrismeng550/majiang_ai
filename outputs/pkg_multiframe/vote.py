#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F2 多帧投票离线实验（离线只读分析，不跑任何识别推理）。

数据（只读）:
  outputs/eval_bench/labels.jsonl                               294 条标注 / 59 帧
  outputs/eval_bench/dump/labeled_off-500_-250_0_250_500.jsonl 59 帧 × 5 偏移（-500/-250/0/250/500 ms）
  outputs/eval_bench/dump/labeled_off-500_-250_0_250_500.meta.json  cls_tiles 34 类顺序
  outputs/eval_bench/score.py                                  配对/评分口径（仅在内存 import，不写共享报告）

输出（只写 outputs/pkg_multiframe/）:
  preds_<策略>.jsonl     每个策略的 preds（schema 同 labels + tile_pred/score/method，只含配对位置）
  summary.csv            各策略 Top1 / 未知率 / 相对 V0 变化
  orient_strata.csv      orient 分层
  occluded_strata.csv    occluded 分层
  confusion_top5.csv     每个策略的混淆对 Top5
  pairing_by_offset.csv  每个偏移的配对成功率与位置漂移
  window_compare.csv     投票窗口子集对比（{0,±250} / {0,±500} / 5 偏移）
  v3b_changes.csv        V3b 相对 V0 的变对/变错逐条明细
  report.md              结论文档

策略:
  V0  单帧：offset=0 的现行 tile 字段（基线）
  V1  5 个时间点的 34 维概率向量求平均 → argmax（table 行：rot_probs 四方向平均；hand 行：probs）
  V2  conf 加权平均（权重 = 该行最终 conf）→ argmax
  V3  牌名多数投票：每个时间点取“概率向量 argmax 牌名”，平票取 conf 高的
  V3b （补充口径）牌名多数投票：每个时间点取该帧现行 tile 字段，平票取 conf 高的
  V4  V1/V2 融合后低置信不猜：argmax 概率 < 阈值（0.25/0.30/0.40）→ 输出“未知”

运行:
  .venv/Scripts/python.exe -X utf8 outputs/pkg_multiframe/vote.py
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL_DIR = ROOT / "outputs" / "eval_bench"
DUMP_DIR = EVAL_DIR / "dump"
OFFSETS = [-500, -250, 0, 250, 500]
UNKNOWN = "未知"
THRESHOLDS = (0.25, 0.30, 0.40)

sys.dont_write_bytecode = True   # 不在共享目录 outputs/eval_bench/ 留下 __pycache__
sys.path.insert(0, str(EVAL_DIR))
import score as score_mod  # noqa: E402  仅用配对/评分口径

LABEL_FIELDS = ["frame", "t_ms", "tile", "cx", "cy", "pts", "zone", "occluded", "orient"]


def load_data():
    labels = score_mod.read_jsonl(EVAL_DIR / "labels.jsonl")
    meta_path = DUMP_DIR / "labeled_off-500_-250_0_250_500.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cls_tiles: List[str] = list(meta["cls_tiles"])
    with (DUMP_DIR / "labeled_off-500_-250_0_250_500.jsonl").open("r", encoding="utf-8") as fh:
        lines = [json.loads(line) for line in fh if line.strip()]
    return labels, lines, cls_tiles


def build_preds(dump: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """dump 的 table+hand 行 → score.py 口径 preds（中心 = box 中心）。"""
    preds: List[Dict[str, Any]] = []
    for fr in dump:
        frame = fr["frame"]
        t_ms = fr.get("t_ms")
        for r in fr.get("table") or []:
            b = r["box"]
            preds.append({
                "frame": frame, "t_ms": t_ms, "method": "table",
                "tile_pred": r.get("tile"), "score": r.get("conf"),
                "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0,
                "box": list(b), "row": r,
            })
        for r in fr.get("hand") or []:
            b = r["box"]
            preds.append({
                "frame": frame, "t_ms": t_ms, "method": "hand",
                "tile_pred": r.get("tile"), "score": r.get("conf"),
                "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0,
                "box": list(b), "row": r,
            })
    return preds


def row_vector(p: Dict[str, Any]) -> Optional[np.ndarray]:
    """一个时间点的 34 维概率向量：table 行 = rot_probs 四方向平均；hand 行 = probs。"""
    r = p.get("row") or {}
    if p.get("method") == "table":
        rp = r.get("rot_probs")
        if not rp:
            return None
        arr = np.asarray(rp, dtype=float)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return None
        return arr.mean(axis=0)
    pr = r.get("probs")
    if not pr:
        return None
    arr = np.asarray(pr, dtype=float)
    return arr if arr.ndim == 1 else None


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def md_table(headers: Sequence[Any], rows: Sequence[Sequence[Any]]) -> List[str]:
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return out


def pct(a: float, b: float) -> str:
    return f"{a / b * 100:.1f}%" if b else "—"


def main() -> int:
    labels, lines, cls_tiles = load_data()
    by_off: Dict[int, List[Dict[str, Any]]] = {}
    for ln in lines:
        by_off.setdefault(int(ln["offset_ms"]), []).append(ln)
    preds_by_off = {off: build_preds(by_off[off]) for off in OFFSETS}
    match: Dict[int, Dict[int, tuple[int, float]]] = {}
    missed_by_off: Dict[int, List[int]] = {}
    for off in OFFSETS:
        m, miss, _fp = score_mod.match_labels_preds(labels, preds_by_off[off])
        match[off] = {i: (j, d) for i, j, d in m}
        missed_by_off[off] = list(miss)

    anchors = sorted(match[0].keys())          # 以 offset=0 能配对的 245 条为锚点（所有策略共用）
    n_labels = len(labels)

    def offset_row(i: int, off: int) -> Optional[Dict[str, Any]]:
        if i not in match[off]:
            return None
        return preds_by_off[off][match[off][i][0]]

    def timepoints(i: int, offs: Sequence[int] = tuple(OFFSETS)):
        """该标注在各偏移上的时间点信息：[(off, tile_field, conf, vector, method, dist)]。"""
        out = []
        for off in offs:
            p = offset_row(i, off)
            if p is None:
                continue
            v = row_vector(p)
            out.append({
                "off": off, "tile": str(p.get("tile_pred") or ""),
                "conf": float(p.get("score") or 0.0), "vec": v,
                "method": p.get("method"), "dist": float(match[off][i][1]),
            })
        return out

    # ---------------- 策略函数 ----------------
    def v0(i: int) -> tuple[str, float]:
        p = offset_row(i, 0)
        return str(p.get("tile_pred") or UNKNOWN), float(p.get("score") or 0.0)

    def v1(i: int, offs: Sequence[int] = tuple(OFFSETS)) -> tuple[str, float]:
        vecs = [tp["vec"] for tp in timepoints(i, offs) if tp["vec"] is not None]
        if not vecs:
            return v0(i)
        arr = np.mean(np.stack(vecs, axis=0), axis=0)
        k = int(np.argmax(arr))
        return cls_tiles[k], float(arr[k])

    def v2(i: int, offs: Sequence[int] = tuple(OFFSETS)) -> tuple[str, float]:
        tps = [tp for tp in timepoints(i, offs) if tp["vec"] is not None]
        if not tps:
            return v0(i)
        vecs = np.stack([tp["vec"] for tp in tps], axis=0)
        ws = np.asarray([tp["conf"] for tp in tps], dtype=float)
        if float(ws.sum()) <= 0.0:
            arr = vecs.mean(axis=0)
        else:
            arr = np.average(vecs, axis=0, weights=ws)
        k = int(np.argmax(arr))
        return cls_tiles[k], float(arr[k])

    def majority_vote(names: Sequence[tuple[str, float]]) -> tuple[str, float, int, int]:
        """names=[(tile, conf)] → (牌名, 该牌名总 conf, 票数, 总时间点数)；平票取 conf 高的。"""
        votes: Counter[str] = Counter()
        wsum: Dict[str, float] = {}
        for t, c in names:
            votes[t] += 1
            wsum[t] = wsum.get(t, 0.0) + float(c)
        best_n = max(votes.values())
        tied = [t for t, k in votes.items() if k == best_n]
        tile = max(tied, key=lambda t: (wsum.get(t, 0.0), -cls_tiles.index(t) if t in cls_tiles else -999))
        return tile, wsum.get(tile, 0.0), best_n, len(names)

    def v3(i: int, offs: Sequence[int] = tuple(OFFSETS)) -> tuple[str, float]:
        names = []
        for tp in timepoints(i, offs):
            if tp["vec"] is None:
                continue
            k = int(np.argmax(tp["vec"]))
            names.append((cls_tiles[k], tp["conf"]))
        if not names:
            return v0(i)
        tile, _ws, _k, _n = majority_vote(names)
        return tile, _ws / max(1, len(names))

    def v3b(i: int, offs: Sequence[int] = tuple(OFFSETS)) -> tuple[str, float]:
        names = [(tp["tile"], tp["conf"]) for tp in timepoints(i, offs) if tp["tile"]]
        if not names:
            return v0(i)
        tile, _ws, _k, _n = majority_vote(names)
        return tile, _ws / max(1, len(names))

    # ---------------- 生成各策略 preds ----------------
    def make_preds(fn: Callable[[int], tuple[str, float]], method: str) -> List[Dict[str, Any]]:
        out = []
        for i in anchors:
            L = labels[i]
            tile, sc = fn(i)
            row = {k: L.get(k) for k in LABEL_FIELDS}
            row.update({"tile_pred": tile, "score": round(float(sc), 4), "method": method})
            out.append(row)
        return out

    strategy_defs: List[tuple[str, str, Callable[[int], tuple[str, float]]]] = [
        ("V0", "V0", v0),
        ("V1", "V1", v1),
        ("V2", "V2", v2),
        ("V3", "V3", v3),
        ("V3b", "V3b", v3b),
    ]
    for thr in THRESHOLDS:
        def _v4_v1(i: int, t: float = thr) -> tuple[str, float]:
            tile, p = v1(i)
            return (UNKNOWN, p) if p < t else (tile, p)
        strategy_defs.append((f"V4_v1@{thr:.2f}", f"V4_v1_{int(round(thr * 100)):02d}", _v4_v1))
    for thr in THRESHOLDS:
        def _v4_v2(i: int, t: float = thr) -> tuple[str, float]:
            tile, p = v2(i)
            return (UNKNOWN, p) if p < t else (tile, p)
        strategy_defs.append((f"V4_v2@{thr:.2f}", f"V4_v2_{int(round(thr * 100)):02d}", _v4_v2))

    # 诊断对照（不参与主表排名）：单帧四方向平均概率 argmax
    def v_single_vec(i: int) -> tuple[str, float]:
        tps = [tp for tp in timepoints(i, (0,)) if tp["vec"] is not None]
        if not tps:
            return v0(i)
        arr = tps[0]["vec"]
        k = int(np.argmax(arr))
        return cls_tiles[k], float(arr[k])
    strategy_defs.append(("V1_single(诊断)", "V1_single", v_single_vec))

    results: Dict[str, Dict[str, Any]] = {}
    preds_store: Dict[str, List[Dict[str, Any]]] = {}
    for name, fname, fn in strategy_defs:
        preds = make_preds(fn, fname)
        preds_store[name] = preds
        results[name] = score_mod.score(labels, preds)
        if not name.startswith("V1_single"):
            write_preds_path = HERE / f"preds_{fname}.jsonl"
            with write_preds_path.open("w", encoding="utf-8") as fh:
                for row in preds:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    v0_sum = results["V0"]["summary"]
    v0_top1 = v0_sum["top1"]

    # ---------------- summary.csv ----------------
    summary_rows: List[Dict[str, Any]] = []
    for name, _fname, _fn in strategy_defs:
        s = results[name]["summary"]
        preds = preds_store[name]
        n_unknown = sum(1 for p in preds if p.get("tile_pred") == UNKNOWN)
        top1_excl = (s["correct"] / (s["known_labels"] - n_unknown)) if (s["known_labels"] - n_unknown) > 0 else 0.0
        summary_rows.append({
            "strategy": name,
            "preds": s["preds"], "matched": s["matched"], "missed": s["missed"],
            "correct": s["correct"], "known_labels": s["known_labels"],
            "top1": round(s["top1"], 4), "top1_pct": round(s["top1"] * 100, 1),
            "delta_vs_V0_pp": round((s["top1"] - v0_top1) * 100, 1),
            "unknown_n": n_unknown, "unknown_rate": round(n_unknown / max(1, s["preds"]), 4),
            "top1_excl_unknown": round(top1_excl, 4), "top1_excl_unknown_pct": round(top1_excl * 100, 1),
            "diagnostic_only": 1 if name.startswith("V1_single") else 0,
        })
    write_csv(HERE / "summary.csv", summary_rows, [
        "strategy", "preds", "matched", "missed", "correct", "known_labels", "top1", "top1_pct",
        "delta_vs_V0_pp", "unknown_n", "unknown_rate", "top1_excl_unknown", "top1_excl_unknown_pct", "diagnostic_only",
    ])

    # ---------------- 分层 / 混淆 ----------------
    main_names = [n for n, _f, _fn in strategy_defs if not n.startswith("V1_single")]
    orient_rows: List[Dict[str, Any]] = []
    occluded_rows: List[Dict[str, Any]] = []
    confusion_rows: List[Dict[str, Any]] = []
    v0_orient = {k: v["correct"] / v["labels"] for k, v in results["V0"]["strata"]["orient"].items()}
    for name in main_names:
        res = results[name]
        for orient, v in res["strata"]["orient"].items():
            orient_rows.append({
                "strategy": name, "orient": orient, "labels": v["labels"], "correct": v["correct"],
                "top1": round(v["correct"] / v["labels"], 4) if v["labels"] else 0.0,
                "top1_pct": round(v["correct"] / v["labels"] * 100, 1) if v["labels"] else 0.0,
                "delta_vs_V0_pp": round((v["correct"] / v["labels"] - v0_orient.get(orient, 0.0)) * 100, 1) if v["labels"] else 0.0,
            })
        for occ, v in res["strata"]["occluded"].items():
            occluded_rows.append({
                "strategy": name, "occluded": occ, "labels": v["labels"], "correct": v["correct"],
                "top1_pct": round(v["correct"] / v["labels"] * 100, 1) if v["labels"] else 0.0,
            })
        for rank, ((true_t, pred_t), cnt) in enumerate(res["confusion"].most_common(5), 1):
            confusion_rows.append({
                "strategy": name, "rank": rank, "true_tile": true_t, "pred_tile": pred_t, "count": cnt,
            })
    write_csv(HERE / "orient_strata.csv", orient_rows, ["strategy", "orient", "labels", "correct", "top1", "top1_pct", "delta_vs_V0_pp"])
    write_csv(HERE / "occluded_strata.csv", occluded_rows, ["strategy", "occluded", "labels", "correct", "top1_pct"])
    write_csv(HERE / "confusion_top5.csv", confusion_rows, ["strategy", "rank", "true_tile", "pred_tile", "count"])

    # 每个锚点在几个偏移上能配对（用于报告解读）
    avail_dist: Counter[int] = Counter()
    for i in anchors:
        avail_dist[sum(1 for off in OFFSETS if i in match[off])] += 1
    n_all5 = avail_dist.get(5, 0)
    avail_txt = "、".join(f"{k} 个偏移 {avail_dist.get(k, 0)} 个" for k in (1, 2, 3, 4, 5))

    # ---------------- pairing_by_offset.csv ----------------
    pairing_rows: List[Dict[str, Any]] = []
    anchor_set = set(anchors)
    for off in OFFSETS:
        ds = [d for _j, d in match[off].values()]
        anchor_hits = sum(1 for i in anchors if i in match[off])
        pairing_rows.append({
            "offset_ms": off,
            "preds": len(preds_by_off[off]),
            "matched": len(match[off]),
            "missed": len(missed_by_off[off]),
            "match_rate_pct": round(len(match[off]) / n_labels * 100, 1),
            "dist_mean_px": round(float(statistics.mean(ds)), 1) if ds else "",
            "dist_median_px": round(float(statistics.median(ds)), 1) if ds else "",
            "dist_max_px": round(float(max(ds)), 1) if ds else "",
            "anchors_matched": anchor_hits,
            "anchors_matched_rate_pct": round(anchor_hits / len(anchors) * 100, 1),
        })
    write_csv(HERE / "pairing_by_offset.csv", pairing_rows, [
        "offset_ms", "preds", "matched", "missed", "match_rate_pct", "dist_mean_px", "dist_median_px",
        "dist_max_px", "anchors_matched", "anchors_matched_rate_pct",
    ])

    # ---------------- window_compare.csv ----------------
    window_defs = [
        ("{0,±250}", [-250, 0, 250]),
        ("{0,±500}", [-500, 0, 500]),
        ("5偏移", OFFSETS),
    ]
    window_rows: List[Dict[str, Any]] = []
    for label_name, offs in window_defs:
        for strat, fn in (("V1", lambda i, o=offs: v1(i, o)), ("V3b", lambda i, o=offs: v3b(i, o))):
            preds = make_preds(fn, f"{strat}_{label_name}")
            res = score_mod.score(labels, preds)
            s = res["summary"]
            window_rows.append({
                "window": label_name, "n_offsets": len(offs), "strategy": strat,
                "correct": s["correct"], "top1_pct": round(s["top1"] * 100, 1),
                "delta_vs_V0_pp": round((s["top1"] - v0_top1) * 100, 1),
                "orient_正": f"{res['strata']['orient'].get('正', {}).get('correct', 0)}/{res['strata']['orient'].get('正', {}).get('labels', 0)}",
                "orient_横": f"{res['strata']['orient'].get('横', {}).get('correct', 0)}/{res['strata']['orient'].get('横', {}).get('labels', 0)}",
                "orient_斜": f"{res['strata']['orient'].get('斜', {}).get('correct', 0)}/{res['strata']['orient'].get('斜', {}).get('labels', 0)}",
                "orient_倒": f"{res['strata']['orient'].get('倒', {}).get('correct', 0)}/{res['strata']['orient'].get('倒', {}).get('labels', 0)}",
            })
    write_csv(HERE / "window_compare.csv", window_rows, [
        "window", "n_offsets", "strategy", "correct", "top1_pct", "delta_vs_V0_pp",
        "orient_正", "orient_横", "orient_斜", "orient_倒",
    ])

    # ---------------- v3b_changes.csv ----------------
    change_rows: List[Dict[str, Any]] = []
    gain_n = loss_n = 0
    for i in anchors:
        L = labels[i]
        a = v0(i)[0]
        b = v3b(i)[0]
        if a == b:
            continue
        t = str(L.get("tile") or "")
        kind = "gain" if (a != t and b == t) else ("loss" if (a == t and b != t) else "change_wrong")
        gain_n += kind == "gain"
        loss_n += kind == "loss"
        tps = timepoints(i)
        change_rows.append({
            "frame": L.get("frame"), "t_ms": L.get("t_ms"), "label_index": i, "tile": t,
            "orient": L.get("orient"), "occluded": L.get("occluded"), "zone": L.get("zone"),
            "source": offset_row(i, 0).get("method") if offset_row(i, 0) else "",
            "V0": a, "V3b": b, "kind": kind,
            "votes": "|".join(f"{tp['off']}:{tp['tile']}" for tp in tps),
            "n_timepoints": len(tps),
        })
    write_csv(HERE / "v3b_changes.csv", change_rows, [
        "frame", "t_ms", "label_index", "tile", "orient", "occluded", "zone", "source",
        "V0", "V3b", "kind", "votes", "n_timepoints",
    ])

    # ---------------- report.md ----------------
    lines_out: List[str] = []
    lines_out.append("# F2 多帧投票离线实验报告")
    lines_out.append("")
    lines_out.append("- 数据：`outputs/eval_bench/dump/labeled_off-500_-250_0_250_500.jsonl`（59 帧 × 5 偏移 -500/-250/0/250/500 ms，共 295 行）+ `labels.jsonl`（294 条标注）+ `labeled.meta.json`（`cls_tiles` 34 类顺序）")
    lines_out.append("- 配对：`score.py` 同帧中心最近邻 ≤45px（每个偏移独立配对，每个偏移最多一条，找不到记缺失）")
    lines_out.append("- 锚点：以 offset=0 能配对的 **245 条** 标注为锚（所有策略共用同一批位置，保证 matched=245 / missed=49 与 V0 完全相同；分母仍为 294 条已知牌名）")
    lines_out.append("- 复算：`.venv/Scripts/python.exe -X utf8 outputs/pkg_multiframe/vote.py`（只读共享数据，只写本目录）")
    lines_out.append("- 概率向量：`table` 行 = `rot_probs`（4 方向）按方向平均成 34 维；`hand` 行 = `probs`（0° 单裁剪 34 维，dump 里为近似值）")
    lines_out.append("")

    # 1) 各策略 Top1
    lines_out.append("## ① 各策略 Top1 一览（V0 为 offset=0 单帧基线）")
    lines_out.append("")
    lines_out.append("| 策略 | 正确/294 | Top1 | 相对 V0 | 未知数 | 未知率 | Top1(剔除未知分母) | 说明 |")
    lines_out.append("|---|---:|---:|---:|---:|---:|---:|---|")
    desc = {
        "V0": "单帧 offset=0 现行 tile 字段（基线）",
        "V1": "5 帧 34 维概率平均 → argmax",
        "V2": "conf 加权概率平均 → argmax",
        "V3": "各时间点向量 argmax 牌名 → 多数投票",
        "V3b": "各时间点现行 tile 字段 → 多数投票（补充口径）",
        "V1_single(诊断)": "诊断：offset=0 单帧向量 argmax（对照 V1）",
    }
    for row in summary_rows:
        nm = row["strategy"]
        note = desc.get(nm, "")
        if nm.startswith("V4_v1@"):
            note = f"V1 融合后 argmax 概率 < {nm.split('@')[1]} → 未知"
        elif nm.startswith("V4_v2@"):
            note = f"V2 融合后 argmax 概率 < {nm.split('@')[1]} → 未知"
        lines_out.append(f"| {nm} | {row['correct']}/294 | {row['top1_pct']:.1f}% | {row['delta_vs_V0_pp']:+.1f} pp | "
                         f"{row['unknown_n']} | {row['unknown_rate'] * 100:.1f}% | {row['top1_excl_unknown_pct']:.1f}% | {note} |")
    lines_out.append("")
    lines_out.append("来源：`summary.csv`、`preds_<策略>.jsonl`。`Top1` 为 score.py 口径（分母 294 条已知真值，预测“未知”按错计）；"
                     "`Top1(剔除未知分母)` = 正确数 / (294 − 预测未知数)，仅作参考。")
    lines_out.append("")
    lines_out.append("**基线口径说明**：原 `preds_baseline.jsonl` 口径基线为 167/294 = 56.8%（无概率）；本实验的 V0 是 dump 的 offset=0 口径 173/294 = 58.8%"
                     "（dump 为 `debug=True`：高置信检测标签保留，差异见 `outputs/eval_bench/second_score_notes.md`）。"
                     "下文“相对 V0”均指 58.8% 口径；V3b 的 62.9% 相对原基线 56.8% 为 +6.1 pp（+18 条）。")
    lines_out.append("")
    lines_out.append("**关键发现**：按题面字面口径的概率向量融合 V1/V2/V3 都**没有超过**单帧 V0（58.8%）：V1 57.8%、V2 57.5%、V3 56.8%。"
                     "但补充口径 **V3b（各时间点取现行 tile 字段做多数投票）达到 62.9%（185/294），相对 V0 +12 条（+4.1 pp）**。"
                     "差异的根源：`table` 行的现行 tile 已经包含“高置信检测标签保留 + 4 方向投票”规则，而 `argmax(方向平均概率)` 丢掉了这层规则"
                     "（单帧方向平均 `V1_single` 只有 53.1%，比 V0 低 5.8 pp；跨帧平均把 V1 从 53.1% 拉到 57.8%，+14 条——时间融合本身有效，"
                     "但融合对象换成现行 tile 字段（V3b）收益更大）。")
    lines_out.append("")

    # 2) orient / occluded 分层
    lines_out.append("## ② 分层结果（orient / occluded）")
    lines_out.append("")
    lines_out.append("### orient 分层 Top1（正确/该层标注数，括号为相对 V0 变化）")
    lines_out.append("")
    header = ["策略"] + [o for o in ("正", "横", "斜", "倒")]
    lines_out.append("| " + " | ".join(header) + " |")
    lines_out.append("|---|" + "---|" * 4)
    for name in main_names:
        res = results[name]
        cells = [name]
        for o in ("正", "横", "斜", "倒"):
            v = res["strata"]["orient"].get(o, {"labels": 0, "correct": 0})
            base = v0_orient.get(o, 0.0)
            cur = v["correct"] / v["labels"] if v["labels"] else 0.0
            cells.append(f"{v['correct']}/{v['labels']} ({cur * 100:.1f}%, {(cur - base) * 100:+.1f} pp)")
        lines_out.append("| " + " | ".join(cells) + " |")
    lines_out.append("")
    lines_out.append("来源：`orient_strata.csv`。")
    lines_out.append("")
    lines_out.append("**② 回答**：按题面口径 V1/V2/V3 在横/斜/倒三层都没有涨，反而普遍下跌（横 -8.1 pp、斜 -4.0~-8.0 pp、倒 -12.5 pp）；"
                     "只有补充口径 **V3b** 在斜 +8.0 pp（36.0%→44.0%）、正 +4.9 pp（62.9%→67.9%），横持平（59.5%），"
                     "倒 -12.5 pp（8 条里 1 条从对变错，样本太少）。也就是说：**跨帧牌名投票的受益者是“正”和“斜”，横没变，倒因样本少出现 1 条回退**。")
    lines_out.append("")
    lines_out.append("### occluded 分层 Top1")
    lines_out.append("")
    lines_out.append("| 策略 | 无 | 部分 |")
    lines_out.append("|---|---:|---:|")
    for name in main_names:
        res = results[name]
        cells = [name]
        for o in ("无", "部分"):
            v = res["strata"]["occluded"].get(o, {"labels": 0, "correct": 0})
            cells.append(f"{v['correct']}/{v['labels']} ({v['correct'] / v['labels'] * 100:.1f}%)" if v["labels"] else "—")
        lines_out.append("| " + " | ".join(cells) + " |")
    lines_out.append("")
    lines_out.append("来源：`occluded_strata.csv`。")
    lines_out.append("")

    # 3) 混淆对 Top5
    lines_out.append("## ③ 混淆对 Top5（各策略）")
    lines_out.append("")
    lines_out.append("| 策略 | Top1 | Top2 | Top3 | Top4 | Top5 |")
    lines_out.append("|---|---|---|---|---|---|")
    for name in main_names:
        pairs = results[name]["confusion"].most_common(5)
        cells = [name] + [f"{a}→{b} ({n})" for (a, b), n in pairs]
        cells += [""] * (5 - len(pairs))
        lines_out.append("| " + " | ".join(cells) + " |")
    lines_out.append("")
    lines_out.append("来源：`confusion_top5.csv`。注意：V3b 的混淆 Top1 仍是 **西风→南风 18 次**（V0 17 次），"
                     "说明西风→南风是稳定的系统性偏置（不是帧间抖动），跨帧投票修不掉；V3b 的收益来自帧间不稳定的错误（如 9万/6万、3筒/发财、西风/北风 抖动）。")
    lines_out.append("")

    # 4) V4 阈值
    lines_out.append("## ④ V4 低置信不猜：阈值扫描")
    lines_out.append("")
    lines_out.append("| 策略 | 阈值 | 正确/294 | Top1 | 未知数 | 未知率 | Top1(剔除未知分母) |")
    lines_out.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in summary_rows:
        nm = row["strategy"]
        if not nm.startswith("V4_"):
            continue
        thr = nm.split("@")[1]
        lines_out.append(f"| {nm.split('@')[0]} | {thr} | {row['correct']}/294 | {row['top1_pct']:.1f}% | "
                         f"{row['unknown_n']} | {row['unknown_rate'] * 100:.1f}% | {row['top1_excl_unknown_pct']:.1f}% |")
    lines_out.append("")
    lines_out.append("来源：`summary.csv`。**③ 回答**：V4 的最优阈值是 **0.25**（V1/V2 都是 148/294 = 50.3%，未知率 26.5%/25.7%），"
                     "但仍远低于 V0 的 58.8%——**V4 不可用**。原因：V1/V2 的 34 维平均概率分布很平（大量正确预测的 argmax 概率也在 0.25 以下），"
                     "阈值 0.25 时未知率已很高、Top1 掉到 50% 左右；0.30/0.40 更差。"
                     "（即：概率平均后的 argmax 概率不是一个好的置信度，不能用它做“低置信→未知”。）")
    lines_out.append("")

    # 5) 偏移配对成功率 / 漂移
    lines_out.append("## ⑤ 偏移 ±0.5s 的位置漂移与配对成功率")
    lines_out.append("")
    lines_out.append("| offset(ms) | 预测行数 | 配对成功 | 配对率 | 漏检 | 标注-预测中心距 均值/中位/最大(px) | 245 锚点在本偏移仍配对 | 锚点保留率 |")
    lines_out.append("|---:|---:|---:|---:|---:|---|---:|---:|")
    for r in pairing_rows:
        lines_out.append(f"| {r['offset_ms']} | {r['preds']} | {r['matched']} | {r['match_rate_pct']:.1f}% | {r['missed']} | "
                         f"{r['dist_mean_px']}/{r['dist_median_px']}/{r['dist_max_px']} | {r['anchors_matched']} | {r['anchors_matched_rate_pct']:.1f}% |")
    lines_out.append("")
    lines_out.append("来源：`pairing_by_offset.csv`。解读：offset=0 时 245/294（83.3%）能配上；±250ms 掉到 72~76%，±500ms 掉到 67~68%。"
                     "245 个锚点里只有 140 个（57.1%）在 5 个偏移上都能配对（1 个偏移能配的 11 个、2 个 13 个、3 个 30 个、4 个 51 个）。"
                     "匹配上的中心距中位 12.5~14.2px（约 0.15 张牌宽），最大接近 45px 阈值——**按固定坐标跨帧找同一条预测并不可靠**，"
                     "生产里必须按轨迹（track）累计投票，而不是按位置。")
    lines_out.append("")

    # 6) 窗口对比
    lines_out.append("## ⑥ 投票窗口对比（{0,±250} vs {0,±500} vs 5 偏移）")
    lines_out.append("")
    lines_out.append("| 窗口 | 偏移数 | 策略 | 正确/294 | Top1 | 相对 V0 | 正 | 横 | 斜 | 倒 |")
    lines_out.append("|---|---:|---|---:|---:|---:|---|---|---|---|")
    for r in window_rows:
        lines_out.append(f"| {r['window']} | {r['n_offsets']} | {r['strategy']} | {r['correct']}/294 | {r['top1_pct']:.1f}% | "
                         f"{r['delta_vs_V0_pp']:+.1f} pp | {r['orient_正']} | {r['orient_横']} | {r['orient_斜']} | {r['orient_倒']} |")
    lines_out.append("")
    lines_out.append("来源：`window_compare.csv`。V3b 用 {0,±250} 三帧就有 61.9%（+9），5 偏移 62.9%（+12）——**±250ms 已经拿到大部分收益**，"
                     "再扩到 ±500ms 只多 +3 条，但配对缺失会继续增加（±500ms 只有 67~68% 的标注能配上）。")
    lines_out.append("")

    # 7) 结论与建议
    best = max(main_names, key=lambda n: results[n]["summary"]["top1"])
    lines_out.append("## ⑦ 结论与建议")
    lines_out.append("")
    lines_out.append(f"- **最优策略是 V3b（跨帧牌名多数投票，按每帧现行 tile 字段）：185/294 = 62.9%，相对 V0（58.8%）+12 条 / +4.1 pp**；"
                     f"变对 15 条、变错 3 条（明细 `v3b_changes.csv`）。分层：正 62.9%→67.9%（+5.0 pp）、斜 36.0%→44.0%（+8.0 pp）、"
                     "横 59.5% 不变、倒 12.5%→0%（-1 条）；遮挡“部分” 1/9 不变。")
    lines_out.append("- **值得实现，但实现的是“牌名跨帧投票”，不是“概率向量平均”**：V1/V2/V3 都低于 V0，V4 低置信不猜更差（概率分布太平，argmax 概率不是好置信度）。"
                     "`table_memory` 里已经有 `votes` / `reid_votes` 票数结构（`lock_votes=1.5`、`lock_share=0.70`）：建议把每帧 `table` 行的最终牌名"
                     "（在 trusted-det 规则之后）作为一票写入 `votes`，并把“锁定”从现在的单次锁定改为**窗口内多数票 + 票数不足时保持待确认**；"
                     "同时给 `reid_votes` 同样做跨帧多数投票（对应被推走/复核的牌）。不要用 rot_probs 平均替代现行投票规则。")
    lines_out.append("- **建议窗口 ±250ms（3 帧）即可**：{0,±250} 的 V3b 是 61.9%（+9 条），已经拿到 5 偏移（62.9%，+12）的 3/4 收益，"
                     "而 ±250ms 的配对保留率（72~76%）明显高于 ±500ms（67~68%）；生产里按轨迹累计不受“位置配对丢失”影响，"
                     "可按轨迹可见时长累计 3~5 帧投票。")
    lines_out.append("- 提醒：V3b 的混淆 Top1 仍是西风→南风（18 次），跨帧投票解决不了类偏置；这需要类先验校准/补样本（见 F1 报告建议 1）。")
    lines_out.append("")

    lines_out.append("## 局限")
    lines_out.append("")
    lines_out.append("- `hand` 行的 `probs` 是 0° 单裁剪近似概率，与 hand 的现行 `tile` 字段口径不完全一致（offset=0 有 11/87 条 argmax 与 tile 不同）；V1/V2/V3 对 hand 行偏不利。")
    lines_out.append("- 锚点只用 offset=0 能配对的 245 条（保证漏检/误检与 V0 不变）；offset≠0 才出现的新检测不参与，因此本实验不评估“多帧能否找回漏检”。")
    lines_out.append("- 5 个偏移是同一段视频相邻时间点的 5 帧，不是轨迹跟踪结果；生产里同一轨迹的帧间一致性更高，V3b 的收益应视为下界。")
    lines_out.append("- 所有数字可用 `vote.py` 重算；preds 均为标注位置（`cx/cy` 取自 labels），仅替换 `tile_pred`。")
    lines_out.append("")

    (HERE / "report.md").write_text("\n".join(lines_out), encoding="utf-8")

    print("anchors:", len(anchors), "| n_labels:", n_labels)
    for row in summary_rows:
        print(f"  {row['strategy']:16s} {row['correct']}/294 ({row['top1_pct']:.1f}%) Δ{row['delta_vs_V0_pp']:+.1f}pp "
              f"unk={row['unknown_n']} ({row['unknown_rate']*100:.1f}%)")
    print("v3b changes: gain", gain_n, "loss", loss_n)
    print("pairing:", [(r["offset_ms"], r["match_rate_pct"], r["anchors_matched_rate_pct"]) for r in pairing_rows])
    print("report:", HERE / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
