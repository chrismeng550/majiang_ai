# -*- coding: utf-8 -*-
"""R5 专项A标定：glyph_ratio（牌面内非米白图案像素占比）在三类样本上的分布。

样本：
  real_face  : labels_v3/batch3 中间出牌区 行（人工标注过的真实牌面）
  wall_side  : 待开局帧(t=20~45)里通过检测的立牌/牌墙框（现系统 kept+rejected 的框都取）
  dial       : 骰子盘固定区 (770,350)-(990,450) 附近被检出的框
输出各组分布分位数，判断轻量门是否可行。
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"


def glyph_and_cream(frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    ix1, iy1 = max(0, int(x1 + bw * 0.08)), max(0, int(y1 + bh * 0.08))
    ix2, iy2 = min(w, int(x2 - bw * 0.08)), min(h, int(y2 - bh * 0.08))
    crop = frame[iy1:iy2, ix1:ix2]
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.int32)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    cream = (v >= 125) & (s <= 80)
    glyph = ((s > 100) & (v < 200)) | (v < 95)          # 饱和彩色图案 或 深色笔画/字
    n = float(cream.size)
    return float(cream.mean()), float(glyph.mean())


def main():
    labels = []
    for p in (ROOT / "outputs/pkg_annot/labels_v3.jsonl", ROOT / "outputs/pkg_annot/review/batch3_labels.jsonl"):
        if p.exists():
            labels += [json.loads(l) for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    reader = VideoFrameReader(str(VIDEO))
    groups = {"real_face": [], "wall_side": [], "hand_face": []}

    # 1) 真实牌面（牌河标注，box 由 cx,cy 估 90x60）
    seen = set()
    for r in labels:
        if r.get("zone") != "中间出牌区":
            continue
        key = (r["frame"], r["tile"], round(float(r["cx"]) / 20))
        if key in seen:
            continue
        seen.add(key)
        t = int(r["t_ms"]) / 1000.0
        f = reader.read_at(t)
        if f is None:
            continue
        cx, cy = float(r["cx"]), float(r["cy"])
        v = glyph_and_cream(f, [cx - 45, cy - 30, cx + 45, cy + 30])
        if v:
            groups["real_face"].append(v)
        if len(groups["real_face"]) >= 160:
            break

    # 2) 立牌/牌墙：待开局帧整幅按网格采样（覆盖白色侧面与绿背）
    for t in (22.0, 26.0, 30.0, 34.0, 38.0, 42.0):
        f = reader.read_at(t)
        if f is None:
            continue
        h, w = f.shape[:2]
        for gy in range(0, h, 120):
            for gx in range(0, w, 160):
                v = glyph_and_cream(f, [gx, gy, gx + 110, gy + 90])
                if v and v[0] > 0.5:      # 只看米白占优的窗（白侧面/白牌面类）
                    groups["wall_side"].append(v)
    # 3) 我的手牌正面（下方横带，正面朝我）
    for t in (46.0, 60.0, 74.0):
        f = reader.read_at(t)
        if f is None:
            continue
        h, w = f.shape[:2]
        for gx in range(120, w - 120, 120):
            v = glyph_and_cream(f, [gx, int(h * 0.62), gx + 110, int(h * 0.80)])
            if v and v[0] > 0.4:
                groups["hand_face"].append(v)
    reader.close()

    for name, arr in groups.items():
        if not arr:
            print(name, "no samples")
            continue
        g = np.array([a[1] for a in arr])
        c = np.array([a[0] for a in arr])
        q = lambda a: [round(float(x), 3) for x in np.percentile(a, [5, 25, 50, 75, 95])]
        print(f"{name:10s} n={len(g):4d} glyph_ratio p5/25/50/75/95={q(g)} cream p50={q(c)[2]}")
    # 骰子盘区样本
    f = reader.read_at(40.6) if False else None


if __name__ == "__main__":
    main()
