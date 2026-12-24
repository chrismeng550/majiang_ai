# -*- coding: utf-8 -*-
"""mahjong.perspective_crop 单测。"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mahjong.perspective_crop import find_quad, warp_to_square, crop_tensor_perspective


def _fallback(frame, box, rotations):
    out = []
    for _ in rotations:
        arr = np.zeros((3, 224, 224), dtype=np.float32)
        arr[:] = -0.5
        out.append(arr)
    return out


def _synthetic_perspective_card(rot_deg=25.0, persp=0.0006):
    """生成 640x480 背景上一张经已知透视变换 H 的米白牌面，返回 (img, quad_true, H)。"""
    src_card = np.zeros((224, 448, 3), np.uint8)
    src_card[:] = (210, 232, 238)  # BGR 米白
    # 画深色几何符号（不依赖牌名）
    cv2.rectangle(src_card, (180, 70), (268, 154), (20, 20, 20), -1)
    cv2.circle(src_card, (224, 112), 22, (200, 40, 40), -1)
    canvas = np.zeros((480, 640, 3), np.uint8)
    canvas[:] = (45, 75, 55)
    # 先摆放到 (x0=90,y0=120) 再施加旋转 + 透视 H
    M_pre = np.float32([[1, 0, 150], [0, 1, 160]])
    card_canvas = cv2.warpAffine(src_card, M_pre, (640, 480))
    cx, cy = 224 + 150, 112 + 160
    rad = math.radians(rot_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    A = np.float32([[ca, -sa, cx - ca * cx + sa * cy], [sa, ca, cy - sa * cx - ca * cy]])
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [persp, persp * 0.3, 1.0]], dtype=np.float32)
    M_full = H @ np.vstack([A, [0, 0, 1]]) @ np.vstack([M_pre, [0, 0, 1]])
    card_layer = cv2.warpPerspective(src_card, M_full.astype(np.float64), (640, 480))
    white_src = np.full(src_card.shape[:2], 255, np.uint8)
    mask_layer = cv2.warpPerspective(white_src, M_full.astype(np.float64), (640, 480)) > 127
    img = canvas.copy()
    img[mask_layer] = card_layer[mask_layer]
    # 牌面四角真值：src_card 四角 (0,0),(448,0),(448,224),(0,224)
    corners_src = np.float32([[0, 0], [448, 0], [448, 224], [0, 224]]).reshape(-1, 1, 2)
    corners_dst = cv2.perspectiveTransform(corners_src, M_full.astype(np.float64)).reshape(-1, 2)
    xs, ys = corners_dst[:, 0], corners_dst[:, 1]
    bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
    return img, corners_dst, bbox, M_full.astype(np.float64)


def test_01_find_quad_recovers_perspective_corners():
    img, true_corners, bbox, _ = _synthetic_perspective_card(rot_deg=22.0, persp=0.0005)
    quad = find_quad(img, bbox)
    assert quad is not None
    q = np.array(quad, dtype=float)
    # 四点排序匹配：真值四点取无序，最小匹配误差应很小
    import itertools
    best = 1e9
    for perm in itertools.permutations(range(4)):
        p = np.array([true_corners[i] for i in perm])
        d = float(np.mean(np.hypot(p[:, 0] - q[:, 0], p[:, 1] - q[:, 1])))
        best = min(best, d)
    assert best < 8.0, f"quad mean corner error too large: {best:.2f}"


def test_02_warp_to_square_marker_positional_consistency():
    img, _corners, bbox, _M = _synthetic_perspective_card(rot_deg=30.0, persp=0.0004)
    quad = find_quad(img, bbox)
    assert quad is not None
    warped = warp_to_square(img, quad, size=224)
    assert warped is not None and warped.shape == (224, 224, 3)
    # 中心区域应有大块深色标记（说明牌面被摆正）
    center = warped[80:144, 80:144]
    dark = (center.mean(axis=2) < 120).sum()
    assert dark > 200


def test_03_flat_upright_box_no_degradation():
    img = np.full((200, 200, 3), (40, 70, 50), np.uint8)
    img[50:104, 30:150] = (210, 232, 238)
    cv2.rectangle(img, (70, 62), (105, 92), (20, 20, 20), -1)
    quad = find_quad(img, [30, 50, 150, 104])
    assert quad is not None
    warped = warp_to_square(img, quad, 224)
    dark = (warped[80:144, 80:144].mean(axis=2) < 120).sum()
    assert dark > 150


def test_04_empty_or_non_tile_returns_none():
    img = np.full((300, 300, 3), (40, 80, 40), np.uint8)
    assert find_quad(img, [20, 20, 160, 100]) is None
    assert find_quad(None, [0, 0, 10, 10]) is None
    assert find_quad(img, [10, 10, 5, 5]) is None


def test_05_thin_sliver_rejected():
    img = np.full((300, 400, 3), (40, 80, 40), np.uint8)
    img[100:130, 20:340] = (215, 235, 240)  # 细长条 10:1
    assert find_quad(img, [20, 100, 340, 130]) is None


def test_06_fallback_invoked_on_bad_quad():
    img = np.full((300, 300, 3), (40, 80, 40), np.uint8)
    ts, info = crop_tensor_perspective(img, [20, 20, 160, 100], (0, 90, 180), fallback_fn=_fallback)
    assert info["fallback"] is True and len(ts) == 3


def test_07_output_tensor_format_and_count():
    img, _c, bbox, _M = _synthetic_perspective_card(rot_deg=12.0)
    ts, info = crop_tensor_perspective(img, bbox, (0, 90, 180), fallback_fn=_fallback)
    assert info["fallback"] is False
    assert len(ts) == 3
    for t in ts:
        assert t.shape == (3, 224, 224) and t.dtype == np.float32
        assert float(t.min()) >= -1.01 and float(t.max()) <= 1.01
    # 仅 2 个方向时只出 2 张（不含任意角）
    ts2, _ = crop_tensor_perspective(img, bbox, (0, 180), fallback_fn=_fallback)
    assert len(ts2) == 2


def test_08_deterministic():
    img, _c, bbox, _M = _synthetic_perspective_card(rot_deg=-17.0)
    a = find_quad(img, bbox)
    b = find_quad(img, bbox)
    assert a == b
    t1, _ = crop_tensor_perspective(img, bbox, (0, 90, 180), fallback_fn=_fallback)
    t2, _ = crop_tensor_perspective(img, bbox, (0, 90, 180), fallback_fn=_fallback)
    assert all(np.array_equal(x, y) for x, y in zip(t1, t2))


def test_09_warp_box_quad_corners_numeric():
    img = np.zeros((100, 100, 3), np.uint8)
    quad = [[10, 20], [50, 20], [50, 60], [10, 60]]
    out = warp_to_square(img, quad, size=50)
    assert out.shape == (50, 50, 3)
    assert warp_to_square(img, None, 50) is None
