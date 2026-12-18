# -*- coding: utf-8 -*-
"""自动识别离线评测：在人工标注的真实视频关键帧上量化 ``GlassesVision`` 的效果。

标注文件：``config/vision_eval.json``
- ``hand``：画面下方立着的手牌（从左到右，不含副露），用于手牌准确率；
- ``melds``：亮出的副露/花牌（仅记录，不参与手牌评分）；
- ``table_tiles``：桌面中央牌河正面朝上的牌（多重集，可为 null 表示该帧不评桌面牌）。

指标
----
- 手牌：整手完全一致（exact）、牌名多重集召回/精确率（recall/precision）、张数差；
- 桌面牌：张数、牌名多重集召回/精确率（只统计带 ``table_tiles`` 的帧）；
- 耗时：预热时间、单帧平均耗时。

用法::

    python -m mahjong.vision_eval                     # 跑全部标注帧
    python -m mahjong.vision_eval --frames 90,200     # 只跑指定秒
    python -m mahjong.vision_eval --overlay data/frames/eval/overlay
    python -m mahjong.vision_eval --json data/frames/eval/report.json
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GT = PROJECT_ROOT / "config" / "vision_eval.json"
DEFAULT_FRAME_CACHE = PROJECT_ROOT / "data" / "frames" / "eval"
DEFAULT_UPLOADS = PROJECT_ROOT / "data" / "uploads"


# ---------------------------------------------------------------------------
# 打分
# ---------------------------------------------------------------------------
def score_hand(gt_tiles: Sequence[str], pred_tiles: Sequence[str]) -> dict[str, Any]:
    """手牌打分：多重集匹配（允许顺序不同），同时给出张数与顺序信息。"""
    gt = Counter(str(x) for x in gt_tiles)
    pred = Counter(str(x) for x in pred_tiles)
    hit = sum((gt & pred).values())
    n_gt, n_pred = sum(gt.values()), sum(pred.values())
    positional = sum(1 for a, b in zip(gt_tiles, pred_tiles) if a == b)
    return {
        "gt": list(gt_tiles),
        "pred": list(pred_tiles),
        "exact": gt == pred,
        "gt_n": n_gt,
        "pred_n": n_pred,
        "count_diff": n_pred - n_gt,
        "hit": hit,
        "recall": round(hit / n_gt, 3) if n_gt else 1.0,
        "precision": round(hit / n_pred, 3) if n_pred else (1.0 if n_gt == 0 else 0.0),
        "positional_hit": positional,
    }


def score_table(
    gt_tiles: Optional[Sequence[str]],
    pred_rows: Sequence[Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    """桌面可见牌打分：把检测行按牌名做多重集匹配；``gt_tiles`` 为 None 时不评分。"""
    if gt_tiles is None:
        return None
    gt = Counter(str(x) for x in gt_tiles)
    pred = Counter(str(r.get("tile")) for r in pred_rows if r.get("tile"))
    hit = sum((gt & pred).values())
    n_gt, n_pred = sum(gt.values()), sum(pred.values())
    return {
        "gt_n": n_gt,
        "pred_n": n_pred,
        "hit": hit,
        "recall": round(hit / n_gt, 3) if n_gt else 1.0,
        "precision": round(hit / n_pred, 3) if n_pred else (1.0 if n_gt == 0 else 0.0),
        "gt": dict(gt),
        "pred": dict(pred),
    }


# ---------------------------------------------------------------------------
# 帧读取
# ---------------------------------------------------------------------------
def frame_cache_path(cache_dir: str | Path, t: float) -> Path:
    return Path(cache_dir) / f"t{int(round(t)):04d}.jpg"


def load_frame(
    video_path: str | Path,
    t: float,
    cache_dir: Optional[str | Path] = DEFAULT_FRAME_CACHE,
) -> Any:
    """取视频 t 秒处的帧：优先读缓存 jpg，没有再用 OpenCV 按时间定位。"""
    import cv2  # type: ignore

    if cache_dir is not None:
        cached = frame_cache_path(cache_dir, t)
        if cached.exists():
            img = cv2.imread(str(cached))
            if img is not None:
                return img
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"读取视频 {t}s 处的帧失败：{video_path}")
    if cache_dir is not None:
        out = frame_cache_path(cache_dir, t)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return frame


# ---------------------------------------------------------------------------
# 评测主流程
# ---------------------------------------------------------------------------
def load_gt(path: str | Path = DEFAULT_GT) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_video(gt: Mapping[str, Any], video_path: Optional[str | Path] = None) -> Path:
    if video_path:
        return Path(video_path)
    name = str(gt.get("video") or "")
    cand = DEFAULT_UPLOADS / name
    return cand


def draw_overlay(frame: Any, result: Mapping[str, Any]) -> Any:
    """把识别结果画到帧上：绿色=本家手牌，红色=桌面牌（附区域与置信度）。"""
    import cv2  # type: ignore

    vis = frame.copy()
    for row in result.get("hand") or []:
        box = row.get("box") or [0, 0, 0, 0]
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(vis, f"{row.get('tile')} {float(row.get('conf') or 0):.2f}", (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 160, 0), 2)
    for row in result.get("table") or []:
        box = row.get("box") or [0, 0, 0, 0]
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 230), 2)
        label = f"{row.get('tile')} {row.get('zone', '')} {float(row.get('conf') or 0):.2f}"
        cv2.putText(vis, label, (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 230), 2)
    return vis


def evaluate_frames(
    engine: Any,
    rules: Mapping[str, Any],
    frames_gt: Iterable[Mapping[str, Any]],
    frame_loader: Callable[[float], Any],
    overlay_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """对给定帧逐帧调用 ``engine.analyze_frame`` 并汇总指标。"""
    rows: list[dict[str, Any]] = []
    for item in frames_gt:
        t = float(item["t"])
        frame = frame_loader(t)
        t0 = time.perf_counter()
        res = engine.analyze_frame(frame, rules)
        elapsed = time.perf_counter() - t0
        hand = score_hand(item.get("hand") or [], res.get("hand_tiles") or [])
        table = score_table(item.get("table_tiles"), res.get("table") or [])
        row = {
            "t": t,
            "elapsed": round(elapsed, 3),
            "hand": hand,
            "table": table,
            "n_dets": int(res.get("n_dets") or 0),
            "hand_conf": float(res.get("hand_conf") or 0.0),
            "table_by_zone": res.get("table_by_zone") or {},
            "melds_gt": item.get("melds") or [],
        }
        rows.append(row)
        if overlay_dir is not None:
            import cv2  # type: ignore

            out_dir = Path(overlay_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / f"t{int(round(t)):04d}_pred.jpg"), draw_overlay(frame, res))

    hand_rows = [r["hand"] for r in rows]
    table_rows = [r["table"] for r in rows if r["table"] is not None]
    elapsed = [r["elapsed"] for r in rows]
    summary = {
        "n_frames": len(rows),
        "hand_exact": sum(1 for h in hand_rows if h["exact"]),
        "hand_exact_rate": round(sum(1 for h in hand_rows if h["exact"]) / len(hand_rows), 3) if hand_rows else 0.0,
        "hand_recall": round(sum(h["recall"] for h in hand_rows) / len(hand_rows), 3) if hand_rows else 0.0,
        "hand_precision": round(sum(h["precision"] for h in hand_rows) / len(hand_rows), 3) if hand_rows else 0.0,
        "table_frames": len(table_rows),
        "table_recall": round(sum(t["recall"] for t in table_rows) / len(table_rows), 3) if table_rows else None,
        "table_precision": round(sum(t["precision"] for t in table_rows) / len(table_rows), 3) if table_rows else None,
        "avg_elapsed": round(sum(elapsed) / len(elapsed), 3) if elapsed else 0.0,
        "max_elapsed": round(max(elapsed), 3) if elapsed else 0.0,
    }
    return {"summary": summary, "frames": rows}


def format_report(report: Mapping[str, Any], warmup_s: Optional[float] = None) -> str:
    """把评测结果排版成可读文本表。"""
    lines: list[str] = []
    s = report["summary"]
    if warmup_s is not None:
        lines.append(f"预热: {warmup_s:.2f}s")
    lines.append(
        "手牌: 完全一致 {}/{} ({:.0%})  牌名召回 {:.1%}  牌名精确 {:.1%}".format(
            s["hand_exact"], s["n_frames"], s["hand_exact_rate"], s["hand_recall"], s["hand_precision"]
        )
    )
    if s["table_frames"]:
        lines.append(
            "桌面牌: 已标注 {} 帧  牌名召回 {:.1%}  牌名精确 {:.1%}".format(
                s["table_frames"], s["table_recall"] or 0.0, s["table_precision"] or 0.0
            )
        )
    lines.append(f"耗时: 平均 {s['avg_elapsed']:.2f}s/帧  最大 {s['max_elapsed']:.2f}s")
    lines.append("")
    for r in report["frames"]:
        h = r["hand"]
        line = f"t={int(r['t']):>4}s  {r['elapsed']:.2f}s  手牌 {h['hit']}/{h['gt_n']} (pred {h['pred_n']}, {'完全一致' if h['exact'] else '不一致'})"
        if h["pred"] != h["gt"]:
            line += f"\n         GT  : {' '.join(h['gt'])}\n         PRED: {' '.join(h['pred'])}"
        if r["table"] is not None:
            tb = r["table"]
            line += f"\n         桌面牌 {tb['hit']}/{tb['gt_n']} (pred {tb['pred_n']}, 召回 {tb['recall']:.0%}, 精确 {tb['precision']:.0%})"
        lines.append(line)
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="自动识别离线评测（真实视频关键帧）")
    parser.add_argument("--gt", default=str(DEFAULT_GT), help="标注文件路径")
    parser.add_argument("--video", default=None, help="视频路径（默认按标注文件里的文件名到 data/uploads 查找）")
    parser.add_argument("--frames", default=None, help="只评测这些时间点（秒，逗号分隔）")
    parser.add_argument("--overlay", default=None, help="把检测框叠加图保存到该目录")
    parser.add_argument("--json", dest="json_out", default=None, help="把完整评测结果写入 JSON 文件")
    parser.add_argument("--ruleset", default=None, help="玩法 id（默认用标注文件里的 ruleset）")
    args = parser.parse_args(argv)

    from .glasses import load_ruleset_config
    from .vision_auto import get_vision_engine

    gt = load_gt(args.gt)
    rules = load_ruleset_config(args.ruleset or gt.get("ruleset") or "hainan_mahjong")
    video = resolve_video(gt, args.video)
    frames = list(gt.get("frames") or [])
    if args.frames:
        wanted = {int(x) for x in args.frames.split(",") if x.strip()}
        frames = [f for f in frames if int(f["t"]) in wanted]

    engine = get_vision_engine()
    if not engine.available:
        print("自动识别引擎不可用：请确认 models/ 下存在 ONNX 模型（见 models/README.md）")
        return 2
    t0 = time.perf_counter()
    ok = engine.warmup()
    warmup_s = time.perf_counter() - t0
    if not ok:
        print(f"模型预热失败：{engine.load_error}")
        return 2

    cache_dir = DEFAULT_FRAME_CACHE if video.exists() else None
    report = evaluate_frames(
        engine, rules, frames,
        frame_loader=lambda t: load_frame(video, t, cache_dir),
        overlay_dir=args.overlay,
    )
    report["warmup_s"] = round(warmup_s, 3)
    print(format_report(report, warmup_s=warmup_s))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
