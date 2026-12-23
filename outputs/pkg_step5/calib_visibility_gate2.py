# -*- coding: utf-8 -*-
"""R5 专项A标定 v2：更强的“牌面 vs 立牌/牌背/侧面”判别特征。

关键区别：真牌面有红/蓝/绿的“图案笔画”（筒的圆圈、万的汉字、条的竹节），
白色侧面/牌背是“均匀白”或“均匀绿”，没有彩色笔画结构。
特征：
  colored_glyph = 饱和且非纯绿的彩色像素占比（红/蓝笔画，白侧面≈0）
  edge_density  = Canny 边缘密度（有图案>纯白/纯绿）
  green_dominant= 绿占优（牌背/牌墙特征）
样本来源：
  face   : labels_v3/batch3 中间出牌区（真牌面，人工确认）
  back   : 待开局 t=22~42 检测器实际输出的 kept 框（多为立牌/牌背/侧面）
"""
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402
from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.vision_auto import get_vision_engine  # noqa: E402

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"


def feats(frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    ix1, iy1 = max(0, int(x1 + bw * 0.1)), max(0, int(y1 + bh * 0.1))
    ix2, iy2 = min(w, int(x2 - bw * 0.1)), min(h, int(y2 - bh * 0.1))
    crop = frame[iy1:iy2, ix1:ix2]
    if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.int32)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # 彩色笔画：饱和高，且色相偏红(<20 或 >160)或偏蓝(90~140)，排除纯绿(40~85)
    red = ((hh < 20) | (hh > 160)) & (ss > 90) & (vv > 60)
    blue = (hh >= 95) & (hh <= 140) & (ss > 90) & (vv > 60)
    colored = (red | blue).mean()
    green = ((hh >= 40) & (hh <= 85) & (ss > 80)).mean()
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = (cv2.Canny(gray, 60, 140) > 0).mean()
    return colored, green, edges


def main():
    labels = []
    for p in (ROOT / "outputs/pkg_annot/labels_v3.jsonl", ROOT / "outputs/pkg_annot/review/batch3_labels.jsonl"):
        if p.exists():
            labels += [json.loads(l) for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    reader = VideoFrameReader(str(VIDEO))
    face, back = [], []
    seen = set()
    for r in labels:
        if r.get("zone") != "中间出牌区":
            continue
        key = (r["frame"], r["tile"], round(float(r["cx"]) / 20))
        if key in seen:
            continue
        seen.add(key)
        f = reader.read_at(int(r["t_ms"]) / 1000.0)
        if f is None:
            continue
        cx, cy = float(r["cx"]), float(r["cy"])
        v = feats(f, [cx - 40, cy - 28, cx + 40, cy + 28])
        if v:
            face.append(v)
        if len(face) >= 180:
            break
    # back：待开局帧检测器实际 kept 的桌面框（立牌/牌背/侧面）
    for t in (24.0, 30.0, 36.0, 42.0):
        f = reader.read_at(t)
        if f is None:
            continue
        res = eng.analyze_frame(f, rules, fast=False)
        for r in res.get("table") or []:
            if r.get("non_tile") or not r.get("box"):
                continue
            v = feats(f, r["box"])
            if v:
                back.append(v)
    reader.close()
    q = lambda a, i: round(float(np.percentile(np.array(a)[:, i], [5, 25, 50, 75, 95]).mean()), 0)
    for name, arr in (("face", face), ("back/standing", back)):
        if not arr:
            print(name, "no samples"); continue
        A = np.array(arr)
        for j, lbl in enumerate(["colored_glyph", "green_dom", "edge_density"]):
            p = np.percentile(A[:, j], [5, 25, 50, 75, 95])
            print(f"{name:14s} {lbl:14s} n={len(A):3d} p5/25/50/75/95={[round(float(x),3) for x in p]}")
        print()


if __name__ == "__main__":
    main()
