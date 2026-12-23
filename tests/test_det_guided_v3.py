# -*- coding: utf-8 -*-
"""mahjong.det_guided_v3 单测（纯函数，合成框/假分类器）。"""
from __future__ import annotations

from mahjong.det_guided_v3 import guide_dets, roi_multiscale, scale_box


def _det(box, tile="1万", conf=0.9):
    return {"box": [float(v) for v in box], "tile": tile, "conf": conf}


def _cls(tile, conf=0.9):
    return lambda frame, box: (tile, conf)


def test_no_box_is_recovered():
    prev = [_det([100, 100, 200, 160], "白板")]
    cur = [_det([400, 100, 500, 160], "3筒")]
    out, ev = guide_dets(prev, cur, _cls("白板", 0.92))
    assert len(ev) == 1 and len(out) == 2
    assert out[-1]["tile"] == "白板" and out[-1]["cls_source"] == "track_guided_v3"
    assert len(prev) == 1 and len(cur) == 1  # 入参未改


def test_nms_swallowed_box_is_recovered():
    prev = [_det([100, 100, 200, 160], "北风")]
    cur = [_det([600, 100, 700, 160], "西风")]
    out, ev = guide_dets(prev, cur, _cls("北风", 0.88))
    assert len(ev) == 1 and out[-1]["tile"] == "北风"


def test_matched_box_is_not_duplicated():
    prev = [_det([100, 100, 200, 160], "白板")]
    cur = [_det([103, 102, 203, 162], "白板", 0.7)]  # 当前已有几乎重合的框
    out, ev = guide_dets(prev, cur, _cls("白板", 0.95))
    assert ev == [] and len(out) == 1


def test_low_confidence_is_not_added():
    prev = [_det([100, 100, 200, 160], "白板")]
    cur = [_det([400, 100, 500, 160], "3筒")]
    out, ev = guide_dets(prev, cur, _cls("白板", 0.40), min_conf=0.55)
    assert ev == [] and len(out) == 1


def test_multiscale_does_not_over_add():
    prev = [_det([100, 100, 200, 160], "白板"), _det([300, 100, 400, 160], "北风")]
    cur = [_det([600, 100, 700, 160], "3筒")]
    out, ev = guide_dets(prev, cur, _cls("白板", 0.90), scales=(0.8, 1.0, 1.2, 1.4), max_add=1)
    assert len(ev) <= 1 and len(out) <= 2


def test_require_agree_rejects_single_scale_hit():
    prev = [_det([100, 100, 200, 160], "白板")]
    cur = [_det([400, 100, 500, 160], "3筒")]
    calls = {"n": 0}
    def flaky(frame, box):
        calls["n"] += 1
        return ("白板", 0.95) if calls["n"] == 1 else ("发财", 0.20)
    out, ev = guide_dets(prev, cur, flaky, require_agree=2)
    assert ev == [] and len(out) == 1


def test_empty_inputs_are_safe():
    assert guide_dets([], [], _cls("白板")) == ([], [])
    assert guide_dets([_det([100, 100, 200, 160])], [], None) == ([], [])  # 无分类器则不补，返回当前帧
    assert guide_dets([{"box": [0, 0, 10]}], [{"tile": "x"}], _cls("白板"))[1] == []


def test_scale_box_and_roi_multiscale_are_geometry_only():
    sb = scale_box([100, 100, 200, 160], 1.2)
    assert abs((sb[0] + sb[2]) / 2 - 150) < 1e-6
    assert abs((sb[2] - sb[0]) - 120) < 1e-6
    rois = roi_multiscale([100, 100, 300, 300], (0.8, 1.0, 1.2))
    assert len(rois) == 3
    assert rois[1] == [100.0, 100.0, 300.0, 300.0]
