# -*- coding: utf-8 -*-
"""桌面斜摆牌的透视四点校正与单牌裁剪（纯图像几何，不看牌名）。

只提供纯函数，默认不接入生产；由调用方显式开启（如 ``use_perspective_crop=True``）或离线 A/B。
约束：
  - 透视校正后直接 warp 到 ``size×size``（保持与现有 ``stretch`` 分类输入分布一致，不补灰边）；
  - 四边形不可信时**必须回退**到调用方给的普通裁剪函数，绝不丢框、绝不抛异常；
  - 旋转方向集合由参数传入（默认 0/90/180），不做任意角度旋转。
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

__all__ = ["find_quad", "warp_to_square", "crop_tensor_perspective"]

# 四边形几何门控（纯几何阈值，固定）
MIN_ASPECT = 1.25
MAX_ASPECT = 3.2
MIN_AREA_RATIO = 0.45
MAX_CENTER_SHIFT_RATIO = 0.40


def _order_quad(pts: np.ndarray) -> list[list[float]]:
    """把 4 个顶点排成 [左上, 右上, 右下, 左下]（几何顺序，与牌名无关）。"""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts[:, 0] + pts[:, 1]
    diff = pts[:, 0] - pts[:, 1]
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmax(diff))]
    bl = pts[int(np.argmin(diff))]
    return [[float(p[0]), float(p[1])] for p in (tl, tr, br, bl)]


def find_quad(
    frame: Any,
    box: Sequence[float],
    *,
    min_aspect: float = MIN_ASPECT,
    max_aspect: float = MAX_ASPECT,
    min_area_ratio: float = MIN_AREA_RATIO,
) -> Optional[list[list[float]]]:
    """在检测框内寻找牌面四边形；不可信返回 None（纯几何）。"""
    if frame is None or box is None or len(box) < 4:
        return None
    try:
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            return None
        # 向内略缩 2% 避免把相邻牌边缘/框外背景纳进来
        bw, bh = x2 - x1, y2 - y1
        ix1 = max(0, int(round(x1 + bw * 0.02)))
        iy1 = max(0, int(round(y1 + bh * 0.02)))
        ix2 = min(w_img, int(round(x2 - bw * 0.02)))
        iy2 = min(h_img, int(round(y2 - bh * 0.02)))
        if ix2 - ix1 < 12 or iy2 - iy1 < 12:
            return None
        crop = frame[iy1:iy2, ix1:ix2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 2] >= 125) & (hsv[:, :, 1] <= 80)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        # 用实心填充后的轮廓面积评估（刻字黑洞不影响面积）
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [c], -1, 255, thickness=-1)
        area = float(cv2.countNonZero(filled))
        box_area = float((ix2 - ix1) * (iy2 - iy1))
        if area < min_area_ratio * box_area or area <= 0:
            return None
        # 优先用凸包多边形逼近真实四边形（透视梯形非平行四边形，minAreaRect 四角会有系统偏差）
        hull = cv2.convexHull(c)
        peri = float(cv2.arcLength(hull, True))
        raw_quad = None
        for eps in (0.015, 0.02, 0.025, 0.03, 0.04, 0.05):
            poly = cv2.approxPolyDP(hull, eps * peri, True)
            if len(poly) == 4:
                raw_quad = poly.reshape(4, 2).astype(np.float32)
                break
        if raw_quad is not None:
            # 四边长度检验：长边均值/短边均值比
            pts = raw_quad + np.array([ix1, iy1], dtype=np.float32)
            d_lens = [float(np.hypot(*(pts[(k + 1) % 4] - pts[k]))) for k in range(4)]
            pair_a = 0.5 * (d_lens[0] + d_lens[2])
            pair_b = 0.5 * (d_lens[1] + d_lens[3])
            short_s, long_s = min(pair_a, pair_b), max(pair_a, pair_b)
        else:
            rect = cv2.minAreaRect(c)
            (_rcx, _rcy), (rw, rh), _ang = rect
            if rw <= 1 or rh <= 1:
                return None
            short_s, long_s = min(rw, rh), max(rw, rh)
            pts = cv2.boxPoints(rect) + np.array([ix1, iy1], dtype=np.float32)
        aspect = float(long_s) / max(1.0, float(short_s))
        if not (min_aspect <= aspect <= max_aspect):
            return None
        quad = _order_quad(pts)
        qarea = abs(float(cv2.contourArea(np.asarray(quad, dtype=np.float32))))
        # 中心偏移门控（相对框长边）
        qcx = sum(p[0] for p in quad) / 4.0
        qcy = sum(p[1] for p in quad) / 4.0
        bcx, bcy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        diag = math.hypot(bw, bh)
        if math.hypot(qcx - bcx, qcy - bcy) > MAX_CENTER_SHIFT_RATIO * diag:
            return None
        # 四边形面积与原框面积一致性
        full_box_area = bw * bh
        if qarea < 0.40 * full_box_area or qarea > 1.35 * full_box_area:
            return None
        return [[round(p[0], 2), round(p[1], 2)] for p in quad]
    except Exception:
        return None


def warp_to_square(frame: Any, quad: Sequence[Sequence[float]], size: int = 224) -> Optional[np.ndarray]:
    """把四边形透视变换到 ``size×size``（直接拉伸到正方形，不补灰边）。"""
    if frame is None or quad is None or len(quad) != 4 or size <= 1:
        return None
    src = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    dst = np.asarray(
        [[0.0, 0.0], [float(size - 1), 0.0], [float(size - 1), float(size - 1)], [0.0, float(size - 1)]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src, dst)
    if M is None or not np.all(np.isfinite(M)):
        return None
    out = cv2.warpPerspective(frame, M, (int(size), int(size)), flags=cv2.INTER_LINEAR)
    return out


def crop_tensor_perspective(
    frame: Any,
    box: Sequence[float],
    rotations: Sequence[int] = (0, 90, 180),
    *,
    fallback_fn: Callable[[Any, Sequence[float], Sequence[int]], list[np.ndarray]],
    size: int = 224,
    min_aspect: float = MIN_ASPECT,
    max_aspect: float = MAX_ASPECT,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """透视校正后按 ``rotations`` 生成 CHW 张量；失败回退 ``fallback_fn``。

    返回 ``(tensors, info)``，``info`` 含 ``fallback``（是否回退）、``angle_deg``（四边形长边方向角）。
    """
    quad = find_quad(frame, box, min_aspect=min_aspect, max_aspect=max_aspect)
    tensors: list[np.ndarray] = []
    angle_deg = 0.0
    if quad is not None:
        warped = warp_to_square(frame, quad, size=size)
        if warped is not None and warped.size > 0:
            q = np.asarray(quad, dtype=np.float64)
            # 长边方向：TL-TR 与 BL-BR（索引 0-1、3-2）与 TR-BR（1-2）
            d01 = q[1] - q[0]
            d12 = q[2] - q[1]
            long_vec = d01 if float(np.hypot(*d01)) >= float(np.hypot(*d12)) else d12
            angle_deg = round(float(math.degrees(math.atan2(long_vec[1], long_vec[0]))), 2)
            for rot in rotations:
                k = int(rot) // 90 % 4
                crop = np.ascontiguousarray(np.rot90(warped, k)) if k else warped
                rgb = crop[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
                tensors.append(np.transpose(rgb, (2, 0, 1)).copy())
    if tensors:
        return tensors, {"fallback": False, "angle_deg": angle_deg}
    fb = fallback_fn(frame, box, rotations)
    return list(fb), {"fallback": True, "angle_deg": 0.0}
