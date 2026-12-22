# -*- coding: utf-8 -*-
"""A3: 动态密标注评估片段准备包（零推理，可重跑）。

只读：
  data/uploads/沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4
  outputs/pkg_live/bench_p0b.json
  outputs/pkg_annot/labels_v3.jsonl

输出（全部在 outputs/pkg_live_audit/dense_clip_52_72s/）：
  frames/dyn_0052000ms.jpg ... dyn_0071000ms.jpg （20 帧，JPEG 质量 92）
  frames.txt
  preannot.jsonl
  existing_gt_overlap.csv
  README_标注说明.md
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "pkg_live_audit" / "dense_clip_52_72s"
FRAMES = OUT / "frames"
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
BENCH = ROOT / "outputs" / "pkg_live" / "bench_p0b.json"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"

T_MS_LIST = [52000 + 1000 * i for i in range(20)]
JPEG_QUALITY = 92
MATCH_TOL = 0.50
GT_TOL_MS = 450


def fname(t_ms: int) -> str:
    return f"dyn_{t_ms:07d}ms.jpg"


def extract_frames():
    FRAMES.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频：{VIDEO}")
    ok_count = 0
    for t_ms in T_MS_LIST:
        out_path = FRAMES / fname(t_ms)
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t_ms))
        ok, img = cap.read()
        if not ok or img is None:
            raise SystemExit(f"抽帧失败：t={t_ms}ms")
        if img.shape[0] != 1080 or img.shape[1] != 1920:
            raise SystemExit(f"抽帧尺寸异常：t={t_ms}ms shape={img.shape}")
        data = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])[1]
        data.tofile(str(out_path))   # 中文路径安全写法
        ok_count += 1
    cap.release()
    # frames.txt
    (OUT / "frames.txt").write_text(
        "\n".join(fname(t) for t in T_MS_LIST) + "\n", encoding="utf-8")
    return ok_count


def nearest_dump(rd, t_ms):
    target = t_ms / 1000.0
    best = min(rd, key=lambda s: abs(float(s["t"]) - target))
    dt = abs(float(best["t"]) - target)
    return (best, dt) if dt <= MATCH_TOL else (None, dt)


def build_preannot():
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    rd = bench["segments"][0]["results_dump"]
    lines = []
    coverage = []
    for t_ms in T_MS_LIST:
        snap, dt = nearest_dump(rd, t_ms)
        if snap is None:
            coverage.append((t_ms, None, 0))
            continue
        n = 0
        for r in snap["rows"]:
            cx, cy = r.get("cx"), r.get("cy")
            if cx is None or cy is None:
                continue
            det = str(r.get("det") or "")
            tile = str(r.get("tile") or "")
            tile_pred = det or tile
            cc = float(r.get("cc") or 0.0)
            dc = float(r.get("dc") or 0.0)
            score = cc if cc > 0 else (dc if dc > 0 else 0.5)
            score = round(score, 3)
            zone = str(r.get("zone") or "") or "中间出牌区"
            lines.append({
                "frame": fname(t_ms), "t_ms": t_ms,
                "cx": round(float(cx), 1), "cy": round(float(cy), 1),
                "tile_pred": tile_pred, "score": score, "zone": zone,
                "method": "table", "tier": "high" if score >= 0.75 else "mid",
            })
            n += 1
        coverage.append((t_ms, round(float(snap["t"]), 3), n))
    (OUT / "preannot.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n",
        encoding="utf-8")
    return lines, coverage


def build_gt_overlap():
    gt_by_t = {}
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        gt_by_t.setdefault(int(r["t_ms"]), []).append(r)
    rows = []
    for t_ms in T_MS_LIST:
        hits = [(t, v) for t, v in gt_by_t.items() if abs(t - t_ms) <= GT_TOL_MS]
        cnt = sum(len(v) for _, v in hits)
        rows.append({
            "frame": fname(t_ms), "t_ms": t_ms, "gt_count": cnt,
            "gt_t_ms_list": "/".join(str(t) for t, _ in sorted(hits)) or "(none)",
            "gt_tiles": "/".join(str(x.get("tile") or "") for _, v in sorted(hits) for x in v) or "(none)",
        })
    path = OUT / "existing_gt_overlap.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "t_ms", "gt_count", "gt_t_ms_list", "gt_tiles"])
        w.writeheader()
        w.writerows(rows)
    return rows


def write_readme(lines, coverage, overlap):
    L = []
    A = L.append
    A("# 动态密标注片段（52–72s）标注说明")
    A("")
    A("## 内容")
    A("")
    A("- `frames/`：20 张帧图，每 1 秒 1 帧，`dyn_0052000ms.jpg` 到 `dyn_0071000ms.jpg`，"
      "1920×1080，JPEG 质量 92。")
    A("- `frames.txt`：20 行文件名清单（时间升序）。")
    A("- `preannot.jsonl`：零推理预标注，字段与 `outputs/pkg_annot/review/batch2_train/preannot.jsonl` 一致；"
      "`tile_pred` 取 `bench_p0b.json` 当前帧 `det`（为空则 `tile`），`score` 取 `cc`/`dc`，"
      "`tier=high` 当 `score>=0.75`，否则 `mid`。")
    A("- `existing_gt_overlap.csv`：这 20 帧 ±0.45s 内已有的 `labels_v3` 旧标注，便于合并去重。")
    A("")
    A("## 如何用标注工具加载")
    A("")
    A("1. 用浏览器打开 `outputs/pkg_annot/review_tool/index.html`。")
    A("2. 点 **选择 frames 文件夹**，选中本目录下的 `frames/` 文件夹（或把 20 张图直接拖进窗口）；"
      "帧会按文件名时间升序排列。")
    A("3. 点 **导入预标注**，选择本目录下的 `preannot.jsonl`，工具会按 frame 分组显示预标注框。")
    A("4. 如需对照旧标注，可点 **导入 labels.jsonl** 载入 `existing_gt_overlap.csv` 里命中的旧标注"
      "（或直接从 `outputs/pkg_annot/labels_v3.jsonl` 合并）。")
    A("")
    A("## 标注重点")
    A("")
    A("- **补齐每帧桌面全部可见牌**：`labels_v3` 在 52–71s 多为 1–3 张/帧，而模型每帧给 3–7 条；"
      "请逐帧把桌面中央、四家出牌区里肉眼可见的牌全部标上，手牌带（`cy>650`）可略过。")
    A("- **重点核对风牌**：本片段覆盖 `西风→南风` 锁死高发区（first_t≈51.8s 的轨迹在 "
      "58.2–60.0s `det=西风` 却输出 `南风`，77–83s `det=北风` 仍输出 `南风`）。"
      "请逐帧确认风牌真实牌名，尤其是西风/南风/北风。")
    A("- 预标注只是提示，务必以画面为准；改牌名会打开 34 类选择器，确认后采纳。")
    A("")
    A("## 导出")
    A("")
    A("标注完成后点导出（labels），建议命名 **`dense_52_72s_labels.jsonl`**，"
      "放到本目录并提交给主工程合并。导出 schema 与 `labels_v3.jsonl` 一致。")
    A("")
    n_cov = sum(1 for _, dt, _ in coverage if dt is not None)
    n_over = sum(1 for x in overlap if x["gt_count"] > 0)
    A(f"## 本次生成自检")
    A("")
    A(f"- 抽帧覆盖：{n_cov}/20；预标注行数：{len(lines)}；"
      f"已有旧标注重叠帧：{n_over}/20。")
    A("")
    (OUT / "README_标注说明.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = extract_frames()
    lines, coverage = build_preannot()
    overlap = build_gt_overlap()
    write_readme(lines, coverage, overlap)
    print("== A3 自检 ==")
    print("frames extracted:", n, "/ 20")
    print("frames.txt lines:", len(T_MS_LIST))
    print("preannot lines:", len(lines))
    print("gt overlap frames:", sum(1 for x in overlap if x["gt_count"] > 0), "/ 20")
    print("output dir:", OUT)


if __name__ == "__main__":
    main()
