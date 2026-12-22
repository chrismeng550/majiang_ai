# -*- coding: utf-8 -*-
"""Step 2/3 辅助函数测试：画面质量评估 + 桌面 ROI 变化门控。"""
from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from mahjong.live_server import KEYFRAME_DIFF, _desk_diff, _desk_small_gray
from mahjong.vision_auto import _crop_quality


def test_desk_diff_static_vs_changed():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    g1 = _desk_small_gray(base)
    g2 = _desk_small_gray(base.copy())
    assert g1 is not None and g1.shape == (110, 240)
    assert _desk_diff(g1, g2) == 0.0
    changed = base.copy()
    changed[200:400, 400:800] = 255
    g3 = _desk_small_gray(changed)
    d = _desk_diff(g1, g3)
    assert d is not None and d > KEYFRAME_DIFF


def test_desk_diff_handles_invalid_inputs():
    assert _desk_small_gray(None) is None
    assert _desk_diff(None, None) is None
    g = np.zeros((110, 240), dtype=np.uint8)
    assert _desk_diff(g, np.zeros((100, 200), dtype=np.uint8)) is None


def test_crop_quality_sharp_vs_blur():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, size=(200, 300, 3), dtype=np.uint8)
    box = [50, 50, 150, 170]
    sharp = _crop_quality(img, box)
    blur = _crop_quality(cv2.GaussianBlur(img, (31, 31), 0), box)
    assert sharp["sharpness"] > blur["sharpness"]
    assert sharp["brightness"] > 0
    assert 0.0 <= blur["quality"] <= 1.0
    assert _crop_quality(img, [])["sharpness"] == 0.0
