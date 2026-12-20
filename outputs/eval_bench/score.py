#!/usr/bin/env python3
"""麻将评测集评分脚本：标准库 + numpy。"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_REPORT = HERE / "report.md"
DEFAULT_PER_CLASS = HERE / "per_class.csv"
DIST_THRESHOLD = 45.0  # 0.5 张牌宽，约 45px
SCHEMA_FIELDS = ["frame", "t_ms", "tile", "cx", "cy", "pts", "zone", "occluded", "orient"]
STRATA = ["orient", "occluded", "zone", "场景类别"]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSON 解析失败: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no} 不是 JSON 对象")
            rows.append(obj)
    return rows


def as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        return None
    return out


def center_of(row: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    x = as_float(row.get("cx"))
    y = as_float(row.get("cy"))
    if x is None or y is None:
        return None
    return x, y


def scene_of(frame: Any) -> str:
    name = str(frame or "")
    stem = Path(name).stem
    parts = stem.split("_")
    return parts[-1] if len(parts) >= 3 else ""


def cell(value: Any) -> str:
    return "" if value is None else str(value)


def pct(numerator: int, denominator: int) -> str:
    if denominator <= 0:
        return "—"
    return f"{numerator / denominator * 100:.1f}%"


def match_labels_preds(
    labels: Sequence[Dict[str, Any]], preds: Sequence[Dict[str, Any]]
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """同帧中心最近邻配对，返回 (matched, 漏检 label 索引, 误检 pred 索引)。"""
    label_frames: Dict[str, List[int]] = defaultdict(list)
    pred_frames: Dict[str, List[int]] = defaultdict(list)
    for i, row in enumerate(labels):
        label_frames[str(row.get("frame") or "")].append(i)
    for j, row in enumerate(preds):
        pred_frames[str(row.get("frame") or "")].append(j)

    matched: List[Tuple[int, int, float]] = []
    used_l: set[int] = set()
    used_p: set[int] = set()

    for frame in sorted(set(label_frames) | set(pred_frames)):
        li = [i for i in label_frames.get(frame, []) if center_of(labels[i]) is not None]
        pj = [j for j in pred_frames.get(frame, []) if center_of(preds[j]) is not None]
        if not li or not pj:
            continue
        lc = np.asarray([center_of(labels[i]) for i in li], dtype=float)
        pc = np.asarray([center_of(preds[j]) for j in pj], dtype=float)
        dist = np.linalg.norm(lc[:, None, :] - pc[None, :, :], axis=2)
        pairs = sorted(
            ((float(dist[a, b]), li[a], pj[b]) for a in range(len(li)) for b in range(len(pj))),
            key=lambda x: (x[0], x[1], x[2]),
        )
        for d, i, j in pairs:
            if d > DIST_THRESHOLD:
                break
            if i in used_l or j in used_p:
                continue
            used_l.add(i)
            used_p.add(j)
            matched.append((i, j, d))

    missed = [i for i in range(len(labels)) if i not in used_l]
    false_pos = [j for j in range(len(preds)) if j not in used_p]
    return matched, missed, false_pos


def stratum_value(row: Dict[str, Any], kind: str) -> str:
    if kind == "场景类别":
        return scene_of(row.get("frame")) or "(空)"
    value = cell(row.get(kind)).strip()
    return value or "(空)"


def score(labels: Sequence[Dict[str, Any]], preds: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    matched, missed, false_pos = match_labels_preds(labels, preds)
    pred_by_label = {i: j for i, j, _ in matched}
    dist_by_label = {i: d for i, _, d in matched}
    known = [i for i, row in enumerate(labels) if cell(row.get("tile")) != "未知"]
    correct = [i for i in known if i in pred_by_label and cell(labels[i].get("tile")) == cell(preds[pred_by_label[i]].get("tile_pred"))]

    summary = {
        "labels": len(labels),
        "preds": len(preds),
        "matched": len(matched),
        "missed": len(missed),
        "false_pos": len(false_pos),
        "known_labels": len(known),
        "correct": len(correct),
        "top1": len(correct) / len(known) if known else 0.0,
        "miss_rate": len(missed) / len(labels) if labels else 0.0,
        "fp_rate": len(false_pos) / len(preds) if preds else 0.0,
    }

    # 分层 Top1：分母为该层全部已知牌名 label（未匹配按错计），与总 Top1 口径一致。
    strata: Dict[str, Dict[str, Dict[str, int]]] = {}
    for kind in STRATA:
        buckets: Dict[str, Dict[str, int]] = defaultdict(lambda: {"labels": 0, "correct": 0})
        for i in known:
            key = stratum_value(labels[i], kind)
            buckets[key]["labels"] += 1
            if i in correct:
                buckets[key]["correct"] += 1
        strata[kind] = {k: dict(v) for k, v in sorted(buckets.items())}

    confusion: Counter[Tuple[str, str]] = Counter()
    for i, j, _ in matched:
        true_tile = cell(labels[i].get("tile"))
        pred_tile = cell(preds[j].get("tile_pred"))
        if true_tile == "未知" or true_tile == pred_tile:
            continue
        confusion[(true_tile, pred_tile)] += 1

    # per_class：precision 预测为该类的正确数/该类预测数；recall 正确数/该类真实数；top1 正确数/该类已匹配真实数。
    label_counts = Counter(cell(row.get("tile")) for row in labels if cell(row.get("tile")) != "未知")
    pred_counts = Counter(cell(row.get("tile_pred")) for row in preds if cell(row.get("tile_pred")))
    matched_counts = Counter(cell(labels[i].get("tile")) for i in known if i in pred_by_label)
    correct_counts = Counter(cell(labels[i].get("tile")) for i in correct)
    per_class: List[Dict[str, Any]] = []
    for tile in sorted(set(label_counts) | set(pred_counts)):
        per_class.append({
            "tile": tile,
            "labels": label_counts[tile],
            "preds": pred_counts[tile],
            "matched": matched_counts[tile],
            "correct": correct_counts[tile],
            "precision": correct_counts[tile] / pred_counts[tile] if pred_counts[tile] else 0.0,
            "recall": correct_counts[tile] / label_counts[tile] if label_counts[tile] else 0.0,
            "top1": correct_counts[tile] / matched_counts[tile] if matched_counts[tile] else 0.0,
        })

    return {
        "summary": summary,
        "strata": strata,
        "confusion": confusion,
        "per_class": per_class,
        "matched": matched,
        "dist_by_label": dist_by_label,
    }


def selftest_data() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    base = [
        {"frame": "f0001_0004100ms_rot.jpg", "t_ms": 4100, "tile": "北风", "cx": 100, "cy": 100, "pts": None, "zone": "上家副露带", "occluded": "无", "orient": "正"},
        {"frame": "f0001_0004100ms_rot.jpg", "t_ms": 4100, "tile": "5筒", "cx": 300, "cy": 200, "pts": None, "zone": "中间出牌区", "occluded": "部分", "orient": "斜"},
        {"frame": "f0002_0004500ms_occ.jpg", "t_ms": 4500, "tile": "东风", "cx": 500, "cy": 300, "pts": None, "zone": "牌墙", "occluded": "无", "orient": "正"},
        {"frame": "f0003_0005000ms_crowd.jpg", "t_ms": 5000, "tile": "未知", "cx": 700, "cy": 400, "pts": None, "zone": "中间出牌区", "occluded": "无", "orient": "横"},
        {"frame": "f0004_0006000ms_meld.jpg", "t_ms": 6000, "tile": "白板", "cx": 900, "cy": 500, "pts": None, "zone": "下家副露带", "occluded": "无", "orient": "倒"},
    ]
    def pred(row: Dict[str, Any], tile_pred: str) -> Dict[str, Any]:
        return {**row, "tile_pred": tile_pred, "score": 0.9, "method": "selftest"}
    baseline = [
        pred(base[0], "北风"),
        pred(base[1], "6筒"),
        pred(base[3], "9万"),
        pred(base[4], "发财"),
    ]
    candidate = [
        pred(base[0], "北风"),
        pred(base[1], "5筒"),
        pred(base[2], "东风"),
        pred(base[3], "9万"),
        pred(base[4], "白板"),
    ]
    return base, baseline, candidate


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    out = ["| " + " | ".join(cell(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(cell(c) for c in row) + " |")
    return out


def score_lines(result: Dict[str, Any], title: str) -> List[str]:
    s = result["summary"]
    lines = [f"### {title}", ""]
    lines.extend(md_table(
        ["labels", "preds", "matched", "漏检", "误检", "已知牌名", "Top1 正确", "Top1", "漏检率", "误检率"],
        [[s["labels"], s["preds"], s["matched"], s["missed"], s["false_pos"], s["known_labels"], s["correct"],
          pct(s["correct"], s["known_labels"]), pct(s["missed"], s["labels"]), pct(s["false_pos"], s["preds"])]],
    ))
    lines.append("")
    for kind in STRATA:
        lines.append(f"#### {kind} 分层 Top1")
        lines.append("")
        rows = []
        for key, v in result["strata"][kind].items():
            rows.append([key, v["labels"], v["correct"], pct(v["correct"], v["labels"])])
        lines.extend(md_table(["分层", "labels", "correct", "Top1"], rows or [["(无)", 0, 0, "—"]]))
        lines.append("")
    lines.append("#### 混淆对 Top10")
    lines.append("")
    pairs = result["confusion"].most_common(10)
    lines.extend(md_table(["predicted → corrected", "次数"], [[f"{a} → {b}", n] for (a, b), n in pairs] or [["(无)", 0]]))
    lines.append("")
    return lines


def delta_lines(base: Dict[str, Any], cand: Dict[str, Any]) -> List[str]:
    b, c = base["summary"], cand["summary"]
    lines = ["## Baseline → Candidate 对比", ""]
    lines.extend(md_table(
        ["指标", "baseline", "candidate", "变化"],
        [
            ["Top1", pct(b["correct"], b["known_labels"]), pct(c["correct"], c["known_labels"]),
             f"{(c['top1']-b['top1'])*100:+.1f} pp"],
            ["漏检率", pct(b["missed"], b["labels"]), pct(c["missed"], c["labels"]),
             f"{(c['miss_rate']-b['miss_rate'])*100:+.1f} pp"],
            ["误检率", pct(b["false_pos"], b["preds"]), pct(c["false_pos"], c["preds"]),
             f"{(c['fp_rate']-b['fp_rate'])*100:+.1f} pp"],
        ],
    ))
    lines.append("")
    for kind in STRATA:
        rows = []
        for key in sorted(set(base["strata"][kind]) | set(cand["strata"][kind])):
            bv = base["strata"][kind].get(key, {"labels": 0, "correct": 0})
            cv = cand["strata"][kind].get(key, {"labels": 0, "correct": 0})
            br = bv["correct"] / bv["labels"] if bv["labels"] else 0.0
            cr = cv["correct"] / cv["labels"] if cv["labels"] else 0.0
            rows.append([key, pct(bv["correct"], bv["labels"]), pct(cv["correct"], cv["labels"]), f"{(cr-br)*100:+.1f} pp"])
        lines.append(f"### {kind} Top1 变化")
        lines.append("")
        lines.extend(md_table(["分层", "baseline", "candidate", "变化"], rows or [["(无)", "—", "—", "—"]]))
        lines.append("")
    return lines


def write_per_class(path: Path, result: Optional[Dict[str, Any]]) -> None:
    fields = ["tile", "labels", "preds", "matched", "correct", "precision", "recall", "top1"]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        if not result:
            return
        for row in result["per_class"]:
            out = dict(row)
            for k in ("precision", "recall", "top1"):
                out[k] = f"{out[k]:.4f}"
            writer.writerow(out)


def write_report(
    path: Path,
    real_result: Optional[Dict[str, Any]],
    baseline_result: Optional[Dict[str, Any]] = None,
    candidate_result: Optional[Dict[str, Any]] = None,
    selftest_summary: Optional[str] = None,
) -> None:
    lines = ["# 麻将识别评测评分报告", ""]
    if selftest_summary:
        lines.extend(["## 自测", "", selftest_summary, ""])
    if real_result is None:
        lines.extend([
            "## 真实数据评分",
            "",
            "尚未提供真实 `labels.jsonl` / `preds.jsonl`。`per_class.csv` 目前只有表头；请按下方命令运行后重新生成。",
            "",
        ])
    else:
        lines.extend(["## 总体与分层", ""])
        lines.extend(score_lines(real_result, "当前预测"))
    if baseline_result and candidate_result:
        lines.extend(delta_lines(baseline_result, candidate_result))
    lines.extend([
        "## 命令行用法",
        "",
        "```bash",
        "# 单版预测评分",
        "python outputs/eval_bench/score.py --labels outputs/eval_bench/labels.jsonl --preds outputs/eval_bench/preds.jsonl",
        "",
        "# baseline / candidate 对比",
        "python outputs/eval_bench/score.py --labels outputs/eval_bench/labels.jsonl \\",
        "  --baseline outputs/eval_bench/a.jsonl --candidate outputs/eval_bench/b.jsonl",
        "",
        "# 仅运行自测并重写报告",
        "python outputs/eval_bench/score.py --selftest",
        "```",
        "",
        "口径：同帧中心最近邻配对，阈值 45px；未匹配 label 计漏检，未匹配 pred 计误检；`tile=未知` 不计入 Top1 分母；分层 Top1 按该层全部已知牌名 label 计，未匹配按错。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def run_selftest() -> str:
    labels, baseline, candidate = selftest_data()
    b = score(labels, baseline)
    c = score(labels, candidate)
    bs, cs = b["summary"], c["summary"]
    summary = (
        "造 5 条假 labels 与 2 版假 preds（baseline 4 条、candidate 5 条），全部在内存中运行，未写入假数据文件。\n\n"
        + "\n".join(md_table(
            ["版本", "labels", "preds", "matched", "漏检", "误检", "Top1", "漏检率", "误检率"],
            [
                ["baseline", bs["labels"], bs["preds"], bs["matched"], bs["missed"], bs["false_pos"],
                 pct(bs["correct"], bs["known_labels"]), pct(bs["missed"], bs["labels"]), pct(bs["false_pos"], bs["preds"])],
                ["candidate", cs["labels"], cs["preds"], cs["matched"], cs["missed"], cs["false_pos"],
                 pct(cs["correct"], cs["known_labels"]), pct(cs["missed"], cs["labels"]), pct(cs["false_pos"], cs["preds"])],
            ],
        ))
        + "\n\n"
        + "\n".join(delta_lines(b, c))
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="麻将评测集评分：labels/preds 配对、分层 Top1、混淆矩阵、baseline 对比")
    parser.add_argument("--labels", type=Path, help="labels.jsonl")
    parser.add_argument("--preds", type=Path, help="preds.jsonl（单版评分）")
    parser.add_argument("--baseline", type=Path, help="baseline preds.jsonl（对比模式）")
    parser.add_argument("--candidate", type=Path, help="candidate preds.jsonl（对比模式）")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="报告输出路径")
    parser.add_argument("--per-class", type=Path, default=DEFAULT_PER_CLASS, help="per_class.csv 输出路径")
    parser.add_argument("--selftest", action="store_true", help="运行内置自测并写入报告开头")
    args = parser.parse_args(argv)

    selftest_summary = run_selftest() if args.selftest else None
    labels: Optional[List[Dict[str, Any]]] = None
    real_result: Optional[Dict[str, Any]] = None
    baseline_result: Optional[Dict[str, Any]] = None
    candidate_result: Optional[Dict[str, Any]] = None

    if args.labels:
        labels = read_jsonl(args.labels)
    if args.preds:
        if labels is None:
            parser.error("--preds 需要同时提供 --labels")
        real_result = score(labels, read_jsonl(args.preds))
    if args.baseline or args.candidate:
        if labels is None or args.baseline is None or args.candidate is None:
            parser.error("对比模式需要 --labels 且同时提供 --baseline 与 --candidate")
        baseline_result = score(labels, read_jsonl(args.baseline))
        candidate_result = score(labels, read_jsonl(args.candidate))
        if real_result is None:
            real_result = candidate_result

    if not args.selftest and real_result is None:
        parser.error("请提供 --preds 或 --baseline/--candidate，或使用 --selftest")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.per_class.parent.mkdir(parents=True, exist_ok=True)
    write_report(args.report, real_result, baseline_result, candidate_result, selftest_summary)
    write_per_class(args.per_class, real_result if real_result is not None else None)
    print(f"report: {args.report}")
    print(f"per_class: {args.per_class}")
    if real_result:
        s = real_result["summary"]
        print(f"Top1={s['correct']}/{s['known_labels']} ({s['top1']*100:.1f}%) 漏检={s['missed']} 误检={s['false_pos']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
