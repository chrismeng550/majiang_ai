# -*- coding: utf-8 -*-
"""透视 / 旋转矫正原型（离线，只读共享数据）。

思路：
1. 在检测框（略外扩）内按亮度把“米白牌面”分割出来，取包含框中心的连通域；
   轮廓计算时把掩码裁回检测框内，避免相邻手牌粘连成一个连通域；
2. 对轮廓求 minAreaRect：只有“明显倾斜”（与坐标轴夹角 > min_tilt_deg）才做矫正，
   水平/竖直摆正的牌直接返回 skip_axis（保持生产原裁剪，避免无谓失真）；
3. 倾斜牌优先 approxPolyDP 四点做透视矫正（四点面积须 ≥ 最小外接矩形面积的 quad_min_ratio），
   否则退回 minAreaRect 旋转矫正；
4. 把拉正后的牌面按生产同一套 ``_to_cls_tensor`` 预处理（桌面 stretch / 手牌 letter）。

不修改任何现有模块；仅供 eval_rectify.py 与离线实验调用。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np


@dataclass
class RectifyInfo:
    ok: bool = False
    method: str = "none"          # quad / rect / skip_axis / none
    angle: float = 0.0            # 相对坐标轴的倾斜角（度，0~45）
    raw_angle: float = 0.0        # minAreaRect 原始角度
    box_wh: tuple[float, float] = (0.0, 0.0)
    rect_wh: tuple[float, float] = (0.0, 0.0)
    area_frac: float = 0.0        # 牌面连通域占检测框面积比例
    reason: str = ""


def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    out = np.zeros((4, 2), dtype=np.float32)
    out[0] = pts[np.argmin(s)]
    out[2] = pts[np.argmax(s)]
    out[1] = pts[np.argmin(d)]
    out[3] = pts[np.argmax(d)]
    return out


def _face_mask(crop: np.ndarray) -> np.ndarray:
    """米白牌面掩码：灰度 Otsu 阈值 + 去掉高饱和绿色（牌背/桌垫）。"""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(thr), 90.0)
    mask = (gray >= thr).astype(np.uint8) * 255
    sat = hsv[:, :, 1]
    greenish = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) & (sat > 70)
    mask[greenish] = 0
    k = max(1, int(round(min(crop.shape[:2]) / 40.0)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k * 2 + 1, k * 2 + 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _tilt_of(angle: float) -> float:
    """minAreaRect 角度 → 相对坐标轴的倾斜角（0~45°）。"""
    a = float(angle) % 90.0
    return min(a, 90.0 - a)


def rectify_tile(
    frame: np.ndarray,
    box: Sequence[float],
    pad_frac: float = 0.12,
    min_area_frac: float = 0.15,
    min_tilt_deg: float = 10.0,
    quad_min_ratio: float = 0.75,
    shrink: float = 0.03,
) -> tuple[Optional[np.ndarray], RectifyInfo]:
    """把明显倾斜的牌面拉正，返回 (BGR 裁剪图, 信息)。不需要/失败时返回 (None, info)。"""
    info = RectifyInfo()
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    info.box_wh = (bw, bh)
    px, py = bw * pad_frac, bh * pad_frac
    rx1, ry1 = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
    rx2, ry2 = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
    if rx2 - rx1 < 8 or ry2 - ry1 < 8:
        info.reason = "region_too_small"
        return None, info
    region = frame[ry1:ry2, rx1:rx2]
    mask = _face_mask(region)

    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        info.reason = "no_face"
        return None, info
    bcx, bcy = (x1 + x2) / 2 - rx1, (y1 + y2) / 2 - ry1
    best_i, best_score = -1, -1e9
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < 0.05 * bw * bh:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        d = ((cx - bcx) ** 2 + (cy - bcy) ** 2) ** 0.5 / max(1.0, (bw + bh) / 2)
        score = area / max(1.0, bw * bh) - 0.5 * d
        if score > best_score:
            best_score, best_i = score, i
    if best_i < 0:
        info.reason = "no_component"
        return None, info

    # 把连通域裁回检测框内（允许 4% 余量），避免相邻手牌粘连影响外接矩形
    ex1, ey1 = int(round(x1 - rx1 - bw * 0.04)), int(round(y1 - ry1 - bh * 0.04))
    ex2, ey2 = int(round(x2 - rx1 + bw * 0.04)), int(round(y2 - ry1 + bh * 0.04))
    ex1, ey1 = max(0, ex1), max(0, ey1)
    ex2, ey2 = min(region.shape[1], ex2), min(region.shape[0], ey2)
    comp = (labels == best_i).astype(np.uint8) * 255
    clip = np.zeros_like(comp)
    clip[ey1:ey2, ex1:ex2] = 255
    comp = cv2.bitwise_and(comp, clip)
    area = float(np.count_nonzero(comp))
    info.area_frac = area / max(1.0, bw * bh)
    if info.area_frac < min_area_frac:
        info.reason = "area_too_small"
        return None, info

    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        info.reason = "no_contour"
        return None, info
    cnt = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    (rcx, rcy), (rw_, rh_), ang = rect
    if rw_ < 4 or rh_ < 4:
        info.reason = "rect_too_small"
        return None, info
    info.raw_angle = float(ang)
    info.rect_wh = (float(rw_), float(rh_))
    if min(rw_, rh_) / max(rw_, rh_) < 0.20:
        info.reason = "rect_too_thin"
        return None, info
    tilt = _tilt_of(ang)
    info.angle = round(tilt, 1)
    if tilt < min_tilt_deg:
        info.method = "skip_axis"
        info.reason = "axis_aligned"
        return None, info

    rect_area = max(1.0, rw_ * rh_)
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.03 * peri, True).reshape(-1, 2)
    quad: Optional[np.ndarray] = None
    if len(approx) == 4 and cv2.isContourConvex(approx.reshape(-1, 1, 2)):
        q = _order_quad(approx)
        q_area = float(cv2.contourArea(q.reshape(-1, 1, 2)))
        w_top = float(np.linalg.norm(q[1] - q[0]))
        w_bot = float(np.linalg.norm(q[2] - q[3]))
        h_left = float(np.linalg.norm(q[3] - q[0]))
        h_right = float(np.linalg.norm(q[2] - q[1]))
        qw, qh = (w_top + w_bot) / 2, (h_left + h_right) / 2
        if (q_area >= quad_min_ratio * rect_area and qw > 4 and qh > 4
                and min(qw, qh) / max(qw, qh) >= 0.20):
            quad = q

    if quad is not None:
        pts = quad
        info.method = "quad"
        w_top = float(np.linalg.norm(pts[1] - pts[0]))
        w_bot = float(np.linalg.norm(pts[2] - pts[3]))
        h_left = float(np.linalg.norm(pts[3] - pts[0]))
        h_right = float(np.linalg.norm(pts[2] - pts[1]))
        rw_, rh_ = (w_top + w_bot) / 2, (h_left + h_right) / 2
        info.rect_wh = (float(rw_), float(rh_))
    else:
        pts = _order_quad(cv2.boxPoints(rect))
        info.method = "rect"

    out_w = max(8, int(round(rw_ * (1 - 2 * shrink))))
    out_h = max(8, int(round(rh_ * (1 - 2 * shrink))))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts.astype(np.float32), dst)
    warped = cv2.warpPerspective(region, M, (out_w, out_h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    info.ok = True
    return warped, info


def canonical_orient(crop: np.ndarray, vertical: bool) -> np.ndarray:
    """拉正后按“长边方向”规范化：桌面牌长边横放（vertical=False），手牌长边竖放。"""
    h, w = crop.shape[:2]
    if vertical:
        if w > h:
            crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    else:
        if h > w:
            crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    return np.ascontiguousarray(crop)
