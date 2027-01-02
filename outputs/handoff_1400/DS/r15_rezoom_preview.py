# -*- coding: utf-8 -*-
"""DS R15#4：离线验收画面——单帧三联图（原框裁剪 / 放大裁剪 / 投票结果叠加）。

用法（argparse 防呆）：
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r15_rezoom_preview.py \
      --video data/uploads/麻将素材1.mp4 --t 76.0
产物：outputs/handoff_1400/DS/r15_rezoom_preview_t<时刻>.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from mahjong.rezoom_vote import CentralRezoomVoter, rezoom_classify_once
from mahjong.vision_auto import get_vision_engine
from mahjong.video import VideoFrameReader

OUT_TPL = "r15_rezoom_preview_t{t}.jpg"


def main() -> None:
    ap = argparse.ArgumentParser(description="R15#4 二次识别验收三联图（--t 必填 20-270 段内）")
    ap.add_argument("--video", default=str(ROOT / "data" / "uploads" / "麻将素材1.mp4"))
    ap.add_argument("--t", type=float, required=True, help="帧时刻（秒）")
    ap.add_argument("--zoom", type=float, default=2.0)
    args = ap.parse_args()
    assert not (280.0 <= args.t <= 320.0), "留出段封存"
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    reader = VideoFrameReader(args.video)
    frame = reader.read_at(args.t)
    reader.close()
    if frame is None:
        raise SystemExit("读帧失败")
    # 中央 ROI 检测一遍取框（与生产 _table_roi_box 同区）
    from mahjong.vision_features import _table_roi_box

    h, w = frame.shape[:2]
    roi = _table_roi_box(w, h, None)
    with eng._lock:
        dets = eng._detect(frame[roi[1]:roi[3], roi[0]:roi[2]]) if roi else eng._detect(frame)
    ox, oy = (roi[0], roi[1]) if roi else (0, 0)
    boxes = [[d["box"][0] + ox, d["box"][1] + oy, d["box"][2] + ox, d["box"][3] + oy]
             for d in dets if float(d.get("conf") or 0) >= 0.3][:40]
    if not boxes:
        raise SystemExit("该帧中央区无检测框")

    # 三联：原裁剪 | 放大裁剪 | 叠加标注（第一二联合并为"放大+标注条"列）
    tiles = []
    voter = CentralRezoomVoter(agree_need=1)
    canvas_parts = []
    for b in boxes[:12]:
        x1, y1, x2, y2 = (int(v) for v in b)
        crop0 = frame[y1:y2, x1:x2]
        tile, conf = rezoom_classify_once(eng, frame, b, zoom=args.zoom)
        tiles.append((b, tile, conf))
        ch = 96
        cw = max(64, int(crop0.shape[1] * ch / max(1, crop0.shape[0])))
        big = cv2.resize(crop0, (cw * 2, ch * 2), interpolation=cv2.INTER_LINEAR) if crop0.size else np.zeros((ch * 2, 64, 3), np.uint8)
        lab = np.zeros((26, max(64, big.shape[1]), 3), np.uint8)
        cv2.putText(lab, f"{tile} {conf:.2f}", (2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        canvas_parts.append(np.vstack([big, lab]))
    row1 = np.hstack([p if p.shape[0] == canvas_parts[0].shape[0] else
                      cv2.copyMakeBorder(p, 0, canvas_parts[0].shape[0] - p.shape[0], 0, 0,
                                         cv2.BORDER_CONSTANT) for p in canvas_parts])
    # 第三联：整帧叠加框与二次识别结果
    frame2 = frame.copy()
    for (b, tile, conf) in tiles:
        x1, y1, x2, y2 = (int(v) for v in b)
        color = (0, 255, 0) if tile else (0, 0, 255)
        cv2.rectangle(frame2, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame2, f"{tile} {conf:.2f}", (x1, max(14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    scale = 1280.0 / max(1, frame2.shape[1])
    frame2 = cv2.resize(frame2, (1280, int(frame2.shape[0] * scale)))
    if row1.shape[1] < 1280:
        row1 = cv2.copyMakeBorder(row1, 0, 0, 0, 1280 - row1.shape[1], cv2.BORDER_CONSTANT)
    row1 = cv2.resize(row1, (1280, int(row1.shape[0] * 1280.0 / row1.shape[1])))
    out = np.vstack([row1, frame2])
    out_path = HERE / OUT_TPL.format(t=f"{args.t:g}")
    cv2.imwrite(str(out_path), out)
    print("落盘:", out_path)
    for (b, tile, conf) in tiles:
        print(f"  box={[round(v) for v in b]} -> {tile} {conf:.3f}")


if __name__ == "__main__":
    main()
