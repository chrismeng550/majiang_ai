# -*- coding: utf-8 -*-
"""检测侧召回实验：对 17 条漏检所在帧，比较不同推理侧策略能否把漏检找回来。

策略（都不改生产代码，只用 easydetect 直接跑 D-FINE）：
- base      : 整帧 conf=0.22（生产阈值）
- lowconf   : 整帧 conf=0.10
- flip      : 水平翻转 TTA（框镜像回原坐标）
- tile2x    : 4 个重叠分块（左上/右上/左下/右下，各占画面 60%×60%）分别检测再映射回原坐标
             —— 相当于局部 2x 有效分辨率，针对小牌/挤牌/边缘牌

判定：任一策略的检测框中心距标注点 ≤ 45px 即算“找回”（不看牌名，牌名交给分类器）。
输出：outputs/pkg_detect/recall_experiment.csv、recall_experiment.md

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_detect/probe_detect_recall.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / "outputs" / "eval_bench"
DET_MODEL = ROOT / "models" / "mahjong-detect-ed-s-640.onnx"
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(ROOT))

import score as score_mod  # noqa: E402
from mahjong.vision_auto import DETECT_CONF  # noqa: E402

PAIR_PX = 45.0


def load_jsonl(p: Path):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def imread_u(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def run_det(det, img, conf):
    """返回 [(cx, cy, tile, conf)]。"""
    res = det(img, conf=conf)[0]
    out = []
    for item in res.summary():
        b = item.get("box") or {}
        try:
            x1, y1, x2, y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
        except Exception:
            continue
        out.append(((x1 + x2) / 2, (y1 + y2) / 2, str(item.get("name") or ""), float(item.get("confidence") or 0.0)))
    return out


def flip_dets(dets, w):
    return [(w - cx, cy, t, c) for cx, cy, t, c in dets]


def tile_dets(det, frame, conf, frac=0.6, n=2):
    """n×n 重叠分块检测，坐标映射回原图。"""
    H, W = frame.shape[:2]
    out = []
    for iy in range(n):
        for ix in range(n):
            x0 = int(round((W - frac * W) * ix / max(1, n - 1)))
            y0 = int(round((H - frac * H) * iy / max(1, n - 1)))
            x1, y1 = x0 + int(round(frac * W)), y0 + int(round(frac * H))
            crop = frame[y0:y1, x0:x1]
            for cx, cy, t, c in run_det(det, crop, conf):
                out.append((cx + x0, cy + y0, t, c))
    return out


def main():
    from easydetect import Detector
    labels = load_jsonl(EVAL / "labels.jsonl")
    dump = load_jsonl(ROOT / "outputs" / "pkg_finetune" / "dump_probe_off-500_-250_0_250_500.jsonl")
    f0 = {str(x["frame"]): x for x in dump if str(x.get("offset_ms")) in ("0", "0.0")}
    preds = []
    for f, fr in f0.items():
        for kind in ("table", "hand"):
            for r in fr.get(kind) or []:
                b = r["box"]
                preds.append({"frame": f, "cx": (b[0] + b[2]) / 2, "cy": (b[1] + b[3]) / 2})
    _, missed, _ = score_mod.match_labels_preds(labels, preds)
    miss_labels = [labels[i] for i in missed]
    frames = sorted({l["frame"] for l in miss_labels})
    print(f"missed={len(miss_labels)} frames={len(frames)}")

    det = Detector(str(DET_MODEL), verbose=False)
    variants = ("base", "lowconf", "flip", "tile2x")
    cache = {}
    t0 = time.time()
    for f in frames:
        img = imread_u(EVAL / "frames" / f)
        H, W = img.shape[:2]
        d = {}
        d["base"] = run_det(det, img, DETECT_CONF)
        d["lowconf"] = run_det(det, img, 0.10)
        d["flip"] = flip_dets(run_det(det, np.ascontiguousarray(img[:, ::-1]), DETECT_CONF), W)
        d["tile2x"] = tile_dets(det, img, DETECT_CONF)
        cache[f] = d
        print(f"  {f}: " + " ".join(f"{k}={len(v)}" for k, v in d.items()), flush=True)
    elapsed = time.time() - t0
    print(f"detector runs done in {elapsed:.1f}s")

    rows = []
    hit_count = {v: 0 for v in variants}
    for lab in miss_labels:
        d = cache[lab["frame"]]
        row = {"frame": lab["frame"], "tile": lab["tile"], "orient": lab.get("orient"), "zone": lab.get("zone"),
               "occluded": lab.get("occluded"), "cx": lab["cx"], "cy": lab["cy"]}
        for v in variants:
            best = None
            for cx, cy, t, c in d[v]:
                dist = float(np.hypot(cx - lab["cx"], cy - lab["cy"]))
                if best is None or dist < best[0]:
                    best = (dist, t, c)
            hit = best is not None and best[0] <= PAIR_PX
            row[f"{v}_hit"] = int(hit)
            row[f"{v}_dist"] = round(best[0], 1) if best else ""
            row[f"{v}_tile"] = best[1] if best else ""
            row[f"{v}_conf"] = round(best[2], 2) if best else ""
            if hit:
                hit_count[v] += 1
        rows.append(row)

    with open(HERE / "recall_experiment.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    n = len(miss_labels)
    any_hit = sum(1 for r in rows if any(r[f"{v}_hit"] for v in variants))
    lines = [
        "# 检测侧召回实验（17 条漏检 × 4 种推理策略）", "",
        f"- 漏检 {n} 条 / {len(frames)} 帧；判定：任一策略的检测框中心距标注点 ≤ {PAIR_PX:.0f}px（不看牌名）。",
        f"- 检测耗时：{len(frames)} 帧 × {len(variants)} 策略 = {elapsed:.0f}s（约 {elapsed/(len(frames)*len(variants)):.2f}s/次，含 base/lowconf/flip/4 分块）。", "",
        "| 策略 | 找回条数 | 占 17 条 | 说明 |", "|---|---:|---:|---|",
        f"| base（整帧 conf={DETECT_CONF}） | {hit_count['base']} | {hit_count['base']/n*100:.0f}% | 生产现状，漏检定义上为 0 才算漏 |",
        f"| lowconf（整帧 conf=0.10） | {hit_count['lowconf']} | {hit_count['lowconf']/n*100:.0f}% | 只降阈值，不加耗时 |",
        f"| flip（水平翻转 TTA） | {hit_count['flip']} | {hit_count['flip']/n*100:.0f}% | 2 倍检测耗时 |",
        f"| tile2x（4 重叠分块 60%×60%） | {hit_count['tile2x']} | {hit_count['tile2x']/n*100:.0f}% | 5 倍检测耗时，局部 2x 分辨率 |",
        f"| **任一策略** | **{any_hit}** | **{any_hit/n*100:.0f}%** | 上限 |", "",
        "## 逐条结果", "",
        "| frame | tile | orient | zone | base | lowconf | flip | tile2x |", "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        def cell(v):
            return f"{r[f'{v}_tile']} {r[f'{v}_dist']}px" if r[f"{v}_hit"] else f"—({r[f'{v}_dist']})"
        lines.append(f"| {r['frame']} | {r['tile']} | {r['orient']} | {r['zone']} | {cell('base')} | {cell('lowconf')} | {cell('flip')} | {cell('tile2x')} |")
    lines += ["", "## 结论", ""]
    best_single = max(("lowconf", "flip", "tile2x"), key=lambda v: hit_count[v])
    lines += [
        f"- 单策略最好的是 **{best_single}**（找回 {hit_count[best_single]}/{n}）；全部策略合起来最多找回 {any_hit}/{n}。",
        "- 如果某条漏检在 4 种策略下都没有 ≤45px 的框，说明是检测器对该目标的彻底漏检（遮挡/边缘/粘连），只能靠微调模型或补数据。",
        "- 分块策略耗时约 5 倍，是否值得接入需按找回条数权衡（见上表）。",
    ]
    (HERE / "recall_experiment.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("hits:", hit_count, "any:", any_hit)


if __name__ == "__main__":
    main()
