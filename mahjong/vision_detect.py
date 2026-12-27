"""感知层检测 Mixin（PERC_arch 第四步）。

从 mahjong/vision_auto.GlassesVision 逐字搬入检测器调用方法；
共享 self 状态（_detector/_hand_detector/_ensure_loaded）由宿主 GlassesVision 提供。
共享常量与辅助在 Mixin 定义之后从 vision_auto 单一来源导入，避免循环导入。
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class GlassesVisionDetectMixin:
    """D-FINE / YOLO 检测调用方法集合；不定义 __init__，共享宿主实例状态。"""

    # ------------------------------------------------------------------ 基础推理
    def _detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        self._ensure_loaded()
        with _muted_stdout():
            result = self._detector(frame, conf=DETECT_CONF)[0]
        dets: list[dict[str, Any]] = []
        for item in result.summary():
            box = item.get("box") or {}
            try:
                x1, y1, x2, y2 = float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])
            except (KeyError, TypeError, ValueError):
                continue
            tile = class_to_tile(str(item.get("name") or ""))
            if tile is None:
                continue
            dets.append({
                "tile": tile,
                "raw_name": str(item.get("name") or ""),
                "conf": float(item.get("confidence") or 0.0),
                "box": [x1, y1, x2, y2],
            })
        return dets

    def _detect_hand_yolo(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """用 YOLO 手牌模型补充检测画面下方的手牌（对完整手牌覆盖更好）。"""
        if self._hand_detector is None:
            return []
        h, w = frame.shape[:2]
        imgsz = 640
        r = min(imgsz / h, imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(frame, (nw, nh))
        x = np.transpose(canvas[:, :, ::-1].astype(np.float32) / 255.0, (2, 0, 1))[None].copy()
        out = self._hand_detector.run(None, {"images": x})[0][0]
        cx, cy, bw, bh = out[0].copy(), out[1].copy(), out[2].copy(), out[3].copy()
        scores = out[4:].T.copy()
        cls = scores.argmax(1)
        confs = scores.max(1)
        keep = confs > 0.25
        cx, cy, bw, bh, cls, confs = cx[keep], cy[keep], bw[keep], bh[keep], cls[keep], confs[keep]
        if len(cx) == 0:
            return []
        xywh = [[float((a - c / 2) / r), float((b - d / 2) / r), float(c / r), float(d / r)]
                for a, b, c, d in zip(cx, cy, bw, bh)]
        idxs = cv2.dnn.NMSBoxes(xywh, confs.tolist(), 0.25, 0.40)
        rows: list[dict[str, Any]] = []
        for i in (np.array(idxs).flatten() if len(idxs) else []):
            tile = _yolo_name_to_tile(_YOLO_NAMES[int(cls[i])])
            if tile is None:
                continue
            bx, by, bw_, bh_ = xywh[i]
            ccx, ccy = bx + bw_ / 2, by + bh_ / 2
            if ccy < HAND_ZONE_Y * h:
                continue
            if bw_ < 0.025 * w or bw_ > 0.18 * w or bh_ < 0.10 * h or bh_ > 0.25 * h:
                continue
            if not (HAND_RATIO[0] <= bw_ / max(1.0, bh_) <= HAND_RATIO[1] + 0.07):
                continue
            rows.append({
                "tile": tile,
                "raw_name": tile,
                "conf": float(confs[i]),
                "box": [float(bx), float(by), float(bx + bw_), float(by + bh_)],
                "src": "yolo",
            })
        return rows


# 共享常量/辅助由 vision_auto 单一来源提供；放在 Mixin 之后导入，两种导入顺序均无循环。
from mahjong.vision_auto import (  # noqa: E402
    DETECT_CONF,
    HAND_RATIO,
    HAND_ZONE_Y,
    _YOLO_NAMES,
    _muted_stdout,
    _yolo_name_to_tile,
    class_to_tile,
)
