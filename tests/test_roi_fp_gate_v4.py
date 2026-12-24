# -*- coding: utf-8 -*-
"""mahjong.roi_fp_gate_v4 单测（纯函数，合成框）。"""
from __future__ import annotations

from mahjong.roi_fp_gate_v4 import RoiGateConfig, gate_extra_boxes


def _row(box, tile="1万", conf=0.9, face=0.8):
    return {"box": [float(v) for v in box], "tile": tile, "conf": conf, "face": face}


def _base():
    return [_row([100, 100, 220, 160]), _row([240, 100, 360, 160])]


def test_high_conf_clean_far_box_accepted():
    base = _base()
    extra = {1.2: [_row([500, 100, 620, 160], tile="白板", conf=0.72, face=0.85)]}
    acc, rej = gate_extra_boxes(base, extra, median_w=120, median_h=60)
    assert len(acc) == 1 and acc[0]["tile"] == "白板" and acc[0]["roi_gate"] == "multiscale_v4"
    assert rej == []


def test_low_conf_rejected():
    extra = {1.2: [_row([500, 100, 620, 160], conf=0.30, face=0.85)]}
    acc, rej = gate_extra_boxes(_base(), extra, median_w=120, median_h=60)
    assert acc == [] and rej[0]["reason"] == "low_conf"


def test_low_face_rejected():
    extra = {0.8: [_row([500, 100, 620, 160], conf=0.70, face=0.15)]}
    acc, rej = gate_extra_boxes(_base(), extra, median_w=120, median_h=60)
    assert acc == [] and rej[0]["reason"] == "low_face"


def test_near_existing_box_rejected():
    # 与 base[1] 中心距很近 → 拒绝
    extra = {1.2: [_row([245, 105, 365, 165], conf=0.80, face=0.9)]}
    acc, rej = gate_extra_boxes(_base(), extra, median_w=120, median_h=60)
    assert acc == [] and rej[0]["reason"] == "near_existing"


def test_bad_size_rejected():
    # 宽 400 > 1.5×120=180 → 拒绝
    extra = {1.2: [_row([500, 100, 900, 160], conf=0.80, face=0.9)]}
    acc, rej = gate_extra_boxes(_base(), extra, median_w=120, median_h=60)
    assert acc == [] and rej[0]["reason"] == "bad_size"


def test_multiscale_agreement_requirement():
    cfg = RoiGateConfig(require_multiscale=True)
    # 只有 1.2× 有 → 拒绝
    extra1 = {1.2: [_row([500, 100, 620, 160], conf=0.80, face=0.9)]}
    acc, rej = gate_extra_boxes(_base(), extra1, median_w=120, median_h=60, cfg=cfg)
    assert acc == [] and rej[0]["reason"] == "no_multiscale_agree"
    # 0.8× 与 1.2× 同位置同牌名 → 接受
    extra2 = {0.8: [_row([502, 102, 618, 158], tile="白板", conf=0.75, face=0.9)],
              1.2: [_row([500, 100, 620, 160], tile="白板", conf=0.80, face=0.9)]}
    acc, rej = gate_extra_boxes(_base(), extra2, median_w=120, median_h=60, cfg=cfg)
    assert len(acc) == 1 and acc[0]["tile"] == "白板"


def test_empty_and_zero_median_safe():
    assert gate_extra_boxes([], {}, median_w=120, median_h=60) == ([], [])
    assert gate_extra_boxes(_base(), {1.2: [_row([500, 100, 620, 160])]}, median_w=0, median_h=60) == ([], [])
