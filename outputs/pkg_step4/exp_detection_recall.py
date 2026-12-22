# -*- coding: utf-8 -*-
"""Step 4 第二阶段：检测召回小规模对比实验（只读推理，不改核心代码）。

同一批 labels_v3 标注帧上比较：
  A  当前配置：整帧 D-FINE，conf=0.10（与生产一致）
  D1 低阈值：整帧 D-FINE，conf=0.05
  D2 高阈值：整帧 D-FINE，conf=0.15
  C1 桌面 ROI 裁片检测（TABLE_ROI 放大到 640 输入），conf=0.10
  C2 桌面 ROI 2×2 切片检测（4 次），conf=0.10
  B  更高输入分辨率：模型 ONNX 输入固定 640×640，不重导出无法测试 → 报告中说明
  E  旋转框/四角点：labels_v3 无 pts（全 null），无法计算真旋转 IoU → 只按 orient 分层报告

指标（类别无关一对一贪心匹配，中心距离 <=45px；另报 30/60px 阈值）：
  recall / precision / duplicates / merged / top1（检测标签与 GT 牌名一致）/ 耗时。

输出：outputs/pkg_step4/detection_exp_results.csv、detection_exp_detail.json
用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_step4/exp_detection_recall.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.vision_auto import TABLE_ROI, class_to_tile, get_vision_engine  # noqa: E402

LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
FRAMES = ROOT / "outputs" / "eval_bench" / "frames"
OUT = ROOT / "outputs" / "pkg_step4"
OUT.mkdir(parents=True, exist_ok=True)


def read_img(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def raw_dets(eng, img, conf):
    out = []
    res = eng._detector(img, conf=conf)[0]
    for item in res.summary():
        b = item.get("box") or {}
        try:
            x1, y1, x2, y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        tile = class_to_tile(str(item.get("name") or ""))
        if tile is None:
            continue
        out.append({"tile": tile, "conf": float(item.get("confidence") or 0.0),
                    "box": [x1, y1, x2, y2],
                    "cx": (x1 + x2) / 2.0, "cy": (y1 + y2) / 2.0})
    return out


def roi_dets(eng, img, conf, roi=TABLE_ROI, offset=(0.0, 0.0)):
    h, w = img.shape[:2]
    x1 = int(w * roi[0]) + int(offset[0])
    y1 = int(h * roi[1]) + int(offset[1])
    x2 = int(w * roi[2]) + int(offset[0])
    y2 = int(h * roi[3]) + int(offset[1])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return []
    crop = img[y1:y2, x1:x2]
    out = raw_dets(eng, crop, conf)
    for d in out:
        d["box"] = [d["box"][0] + x1, d["box"][1] + y1, d["box"][2] + x1, d["box"][3] + y1]
        d["cx"] += x1
        d["cy"] += y1
    return out


def roi_2x2_dets(eng, img, conf, roi=TABLE_ROI):
    h, w = img.shape[:2]
    rx1, ry1 = int(w * roi[0]), int(h * roi[1])
    rx2, ry2 = int(w * roi[2]), int(h * roi[3])
    mx, my = (rx1 + rx2) // 2, (ry1 + ry2) // 2
    out = []
    for (ax1, ay1, ax2, ay2) in ((rx1, ry1, mx, my), (mx, ry1, rx2, my),
                                 (rx1, my, mx, ry2), (mx, my, rx2, ry2)):
        crop = img[ay1:ay2, ax1:ax2]
        if crop.size == 0:
            continue
        for d in raw_dets(eng, crop, conf):
            d["box"] = [d["box"][0] + ax1, d["box"][1] + ay1, d["box"][2] + ax1, d["box"][3] + ay1]
            d["cx"] += ax1
            d["cy"] += ay1
            out.append(d)
    return out


def match(gt_rows, dets, max_px=45.0):
    """类别无关 1:1 贪心最近匹配（按距离升序）。返回 pairs、unmatched_gt、duplicates、merged。"""
    cand = []
    for i, g in enumerate(gt_rows):
        for j, d in enumerate(dets):
            dist = math.hypot(float(g["cx"]) - d["cx"], float(g["cy"]) - d["cy"])
            if dist <= max_px:
                cand.append((dist, i, j))
    cand.sort()
    used_g, used_d, pairs = set(), set(), []
    for dist, i, j in cand:
        if i in used_g or j in used_d:
            continue
        used_g.add(i)
        used_d.add(j)
        pairs.append((i, j, dist))
    # 最高置信度口径 Top1：每个 GT 取 45px 内 conf 最高的检测，牌名一致记命中（避免贪心配到低置信重复框）
    best_ok = 0
    for g in gt_rows:
        cands = [d for d in dets if math.hypot(float(g["cx"]) - d["cx"], float(g["cy"]) - d["cy"]) <= max_px]
        if cands:
            best = max(cands, key=lambda d: d["conf"])
            if str(g["tile"]) == best["tile"]:
                best_ok += 1
    # 重复检测：同一 GT 45px 内还有未配对的检测框
    dups = 0
    for i, g in enumerate(gt_rows):
        n = sum(1 for d in dets if math.hypot(float(g["cx"]) - d["cx"], float(g["cy"]) - d["cy"]) <= max_px)
        dups += max(0, n - 1)
    # 合并框：一个检测框 45px 内覆盖 >=2 个 GT
    merged = 0
    for d in dets:
        n = sum(1 for g in gt_rows if math.hypot(float(g["cx"]) - d["cx"], float(g["cy"]) - d["cy"]) <= max_px)
        merged += max(0, n - 1)
    return pairs, dups, merged, best_ok


def evaluate(gt_rows, dets, max_px=45.0):
    pairs, dups, merged, best_ok = match(gt_rows, dets, max_px)
    ok = sum(1 for i, j, _ in pairs if str(gt_rows[i]["tile"]) == dets[j]["tile"])
    return {
        "gt": len(gt_rows), "det": len(dets), "matched": len(pairs),
        "recall": round(len(pairs) / max(1, len(gt_rows)), 4),
        "precision": round(len(pairs) / max(1, len(dets)), 4),
        "top1": round(ok / max(1, len(pairs)), 4),
        "top1_best": best_ok,
        "duplicates": dups, "merged": merged,
        "pairs": pairs,
    }


def main():
    labels = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    by_frame = defaultdict(list)
    for r in labels:
        if str(r.get("zone") or "") == "我手牌":
            continue   # 手牌走独立分支，这里只评桌面
        by_frame[r["frame"]].append(r)
    frames = sorted(by_frame)
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")

    # 预读图片，避免重复 IO
    imgs = {}
    for f in frames:
        p = FRAMES / f
        if p.exists():
            imgs[f] = read_img(p)
    frames = [f for f in frames if f in imgs]
    print(f"frames={len(frames)} table_gt={sum(len(by_frame[f]) for f in frames)}", flush=True)

    configs = [
        ("A_conf0.10", lambda img: raw_dets(eng, img, 0.10)),
        ("D1_conf0.05", lambda img: raw_dets(eng, img, 0.05)),
        ("D2_conf0.15", lambda img: raw_dets(eng, img, 0.15)),
        ("C1_roi_conf0.10", lambda img: roi_dets(eng, img, 0.10)),
        ("C2_roi2x2_conf0.10", lambda img: roi_2x2_dets(eng, img, 0.10)),
    ]
    results = {}
    detail = {}
    for name, fn in configs:
        rows_total = dets_total = ok_total = dup_total = merged_total = 0
        roi_best_total = 0
        roi_gt_total = roi_match_total = roi_ok_total = 0
        top1_best_total = 0
        lat = []
        per_orient = defaultdict(lambda: [0, 0])
        per_tile = defaultdict(lambda: [0, 0])
        for f in frames:
            gt_all = by_frame[f]
            h, w = imgs[f].shape[:2]
            rx1, ry1 = w * TABLE_ROI[0], h * TABLE_ROI[1]
            rx2, ry2 = w * TABLE_ROI[2], h * TABLE_ROI[3]
            gt_roi = [g for g in gt_all if rx1 <= float(g["cx"]) <= rx2 and ry1 <= float(g["cy"]) <= ry2]
            t0 = time.time()
            dets = fn(imgs[f])
            lat.append(time.time() - t0)
            ev = evaluate(gt_all, dets, 45.0)
            rows_total += ev["gt"]
            dets_total += ev["det"]
            ok_total += sum(1 for i, j, _ in ev["pairs"] if str(gt_all[i]["tile"]) == dets[j]["tile"])
            top1_best_total += ev["top1_best"]
            dup_total += ev["duplicates"]
            merged_total += ev["merged"]
            matched_gt = {i for i, _, _ in ev["pairs"]}
            for i, g in enumerate(gt_all):
                o = str(g.get("orient") or "?")
                per_orient[o][1] += 1
                per_tile[str(g.get("tile"))][1] += 1
                if i in matched_gt:
                    per_orient[o][0] += 1
                    per_tile[str(g.get("tile"))][0] += 1
            # ROI 子集同口径（C 类与 A 公平对比）
            ev_roi = evaluate(gt_roi, dets, 45.0)
            roi_gt_total += ev_roi["gt"]
            roi_match_total += ev_roi["matched"]
            roi_ok_total += sum(1 for i, j, _ in ev_roi["pairs"] if str(gt_roi[i]["tile"]) == dets[j]["tile"])
            roi_best_total += ev_roi["top1_best"]
        matched_all = sum(per_orient[o][0] for o in per_orient)
        results[name] = {
            "gt": rows_total, "det": dets_total,
            "recall": round(matched_all / max(1, rows_total), 4),
            "precision": round(matched_all / max(1, dets_total), 4),
            "top1": round(ok_total / max(1, matched_all), 4),
            "top1_best": round(top1_best_total / max(1, rows_total), 4),
            "roi_gt": roi_gt_total,
            "roi_recall": round(roi_match_total / max(1, roi_gt_total), 4),
            "roi_precision": round(roi_match_total / max(1, dets_total), 4),
            "roi_top1": round(roi_ok_total / max(1, roi_match_total), 4),
            "roi_top1_best": round(roi_best_total / max(1, roi_gt_total), 4),
            "duplicates": dup_total, "merged": merged_total,
            "ms_mean": round(1000.0 * sum(lat) / max(1, len(lat)), 1),
            "per_orient": {o: [v[0], v[1], round(v[0] / max(1, v[1]), 3)] for o, v in per_orient.items()},
            "worst_classes": sorted(
                ((t, v[1], round(v[0] / max(1, v[1]), 2)) for t, v in per_tile.items() if v[1] >= 5),
                key=lambda x: x[2])[:8],
        }
        detail[name] = results[name]
        print(name, json.dumps(results[name], ensure_ascii=False), flush=True)

    # 落盘
    import csv
    cols = ["config", "gt", "det", "recall", "precision", "top1", "roi_gt", "roi_recall", "roi_precision", "roi_top1", "duplicates", "merged", "ms_mean"]
    with (OUT / "detection_exp_results.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for name, r in results.items():
            w.writerow({"config": name, **{k: r[k] for k in cols[1:]}})
    (OUT / "detection_exp_detail.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT / "detection_exp_results.csv")


if __name__ == "__main__":
    main()
