# -*- coding: utf-8 -*-
"""mahjong.realign_matrix 单测（≥9 例，纯几何、确定性）。"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mahjong.realign_matrix import estimate_realign_matrix, warp_box, warp_points

W, H = 113.0, 54.0
SCREEN_W = 1920.0


def _box(cx, cy, w=W, h=H):
    return [float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2)]


def _grid(cols=4, rows=2, x0=400.0, y0=300.0, gap=150.0, vgap=90.0):
    return [_box(x0 + c * gap, y0 + r * vgap) for r in range(rows) for c in range(cols)]


def _affine_apply(boxes, a, b, tx, ty):
    out = []
    for bx in boxes:
        x1, y1, x2, y2 = bx
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        pts = [(a * x - b * y + tx, b * x + a * y + ty) for x, y in corners]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        out.append([min(xs), min(ys), max(xs), max(ys)])
    return out


def _sim_boxes(boxes, scale, deg, tx, ty):
    rad = math.radians(deg)
    a = scale * math.cos(rad)
    b = scale * math.sin(rad)
    return _affine_apply(boxes, a, b, tx, ty)


def test_01_pure_translation_030_screen_width():
    """纯平移 ±0.3 屏宽，恢复矩阵误差 <0.1 张牌。"""
    old = _grid()
    for dx, dy in [(0.3 * SCREEN_W, -0.18 * SCREEN_W), (-0.3 * SCREEN_W, 0.22 * SCREEN_W)]:
        new = _affine_apply(old, 1.0, 0.0, dx, dy)
        r = estimate_realign_matrix(old, new)
        assert r["ok"], r
        m = r["matrix"]
        assert abs(m[0][2] - dx) < 0.1 * W
        assert abs(m[1][2] - dy) < 0.1 * W
        assert abs(m[0][0] - 1.0) < 0.05 and abs(m[0][1]) < 0.05
        assert r["n_inliers"] >= len(old) - 1


def test_02_translation_scale_rotation_inlier_ratio():
    """平移+缩放+旋转，内点比例 >=0.9。"""
    old = _grid(cols=5, rows=3)
    new = _sim_boxes(old, 1.12, 7.0, 260.0, -180.0)
    r = estimate_realign_matrix(old, new)
    assert r["ok"], r
    assert r["inlier_ratio"] >= 0.9
    assert r["n_inliers"] >= 0.9 * len(old)


def test_03_half_new_boxes_ransac_only_matches_old():
    """混入 50% 新出牌/新框，RANSAC 只配旧框，不误并新框。"""
    old = _grid(cols=4, rows=2)
    shift = _affine_apply(old, 1.0, 0.0, 320.0, -140.0)
    new_boxes = list(shift)
    # 新框不规则散布在远离旧轨迹映射的位置（避免构成与旧框同构的第二套规整网格）
    for cx, cy in [(1320, 720), (1520, 690), (1690, 760), (1460, 830),
                   (1780, 660), (1580, 880), (1360, 910), (1810, 840)]:
        new_boxes.append(_box(float(cx), float(cy)))
    r = estimate_realign_matrix(old, new_boxes)
    assert r["ok"], r
    assert max(r["inlier_new_idx"]) < len(old)
    assert len(r["inlier_old_idx"]) >= 0.9 * len(old)


def test_04_only_two_correspondences_fail():
    """只有 2 个对应点（< min_inliers=4）-> ok=False。"""
    old = _grid(cols=2, rows=1)
    new = _affine_apply(old, 1.0, 0.0, 100.0, 50.0)
    r = estimate_realign_matrix(old, new, min_inliers=4)
    assert r["ok"] is False


def test_05_no_correspondence_random_fail():
    """完全无对应（两堆随机位置）-> ok=False。"""
    rng = np.random.default_rng(7)
    old = [_box(float(x), float(y)) for x, y in rng.uniform(200, 900, size=(8, 2))]
    new = [_box(float(x), float(y)) for x, y in rng.uniform(1100, 1800, size=(8, 2))]
    r = estimate_realign_matrix(old, new)
    assert r["ok"] is False


def test_06_empty_lists_safe():
    """空列表 -> 安全 ok=False，不抛异常。"""
    r = estimate_realign_matrix([], [])
    assert r["ok"] is False and r["matrix"] is None
    assert estimate_realign_matrix(_grid(), [])["ok"] is False
    assert estimate_realign_matrix([], _grid())["ok"] is False


def test_07_deterministic():
    """同输入两次结果完全一致。"""
    old = _grid(cols=5, rows=2)
    new = _sim_boxes(old, 1.08, -5.0, 210.0, 130.0)
    a = estimate_realign_matrix(old, new)
    b = estimate_realign_matrix(old, new)
    assert a == b


def test_08_local_cluster_insufficient_coverage_fail():
    """只配到局部一簇（空间覆盖不足）-> ok=False。"""
    # 旧框横跨宽 1800px，其中左侧 4 个为一小簇；新框只含该小簇的平移
    old = [_box(200.0 + i * 130.0, 300.0) for i in range(4)] + \
          [_box(1200.0 + i * 130.0, 300.0) for i in range(4)]
    local = old[:4]
    new = _affine_apply(local, 1.0, 0.0, 60.0, 0.0)
    r = estimate_realign_matrix(old, new, min_inliers=4)
    assert r["ok"] is False


def test_09_warp_box_matrix_consistency():
    """warp_box 与矩阵数值一致（纯平移/缩放旋转）。"""
    old = _grid(cols=2, rows=2)
    new = _affine_apply(old, 1.0, 0.0, 400.0, -250.0)
    r = estimate_realign_matrix(old, new)
    assert r["ok"]
    m = r["matrix"]
    b = old[2]
    wb = warp_box(b, m)
    assert all(abs(wb[k] - new[2][k]) < 0.1 * W for k in range(4))
    pts = warp_points([[b[0], b[1]], [b[2], b[3]]], m)
    assert all(abs(pts[0][k] - (b[k] + (400.0 if k == 0 else -250.0))) < 1e-6 for k in range(2))


def test_10_scores_ignored_interface_compat():
    """old_scores 仅接口兼容，不影响几何结果。"""
    old = _grid()
    new = _affine_apply(old, 1.0, 0.0, 300.0, 100.0)
    a = estimate_realign_matrix(old, new)
    b = estimate_realign_matrix(old, new, old_scores=[0.9] * len(old))
    assert a == b
