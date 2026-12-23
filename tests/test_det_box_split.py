# -*- coding: utf-8 -*-
"""mahjong.det_box_split 单测（纯合成帧，不依赖模型/视频）。"""
from __future__ import annotations

import numpy as np
import pytest

from mahjong.det_box_split import (
    SplitConfig, find_seam, frame_medians, split_axis, split_rows,
)

BG = 50
FACE = 200


def _frame(h=300, w=400, tiles=(), glyphs=()):
    """合成牌桌帧：背景暗灰，tiles 为亮牌面矩形，glyphs 为牌面上的暗色花纹（不贯穿）。"""
    img = np.full((h, w, 3), BG, dtype=np.uint8)
    for x1, y1, x2, y2 in tiles:
        img[y1:y2, x1:x2] = FACE
    for x1, y1, x2, y2 in glyphs:
        img[y1:y2, x1:x2] = 80
    return img


def _row(box, tile="1万", conf=0.8):
    return {"tile": tile, "conf": conf, "box": [float(v) for v in box], "det_tile": tile, "det_conf": conf}


def _fake_cls(frame, box):
    cx = (box[0] + box[2]) / 2.0
    return ("1万" if cx < 140 else "2万"), 0.92


def test_wide_merged_box_splits_into_two_tiles():
    # 两张并排平放牌：左 [40,100,135,160]，右 [145,100,240,160]，中间 10px 暗缝
    frame = _frame(tiles=[(40,100,135,160), (145,100,240,160)])
    rows = [_row([40,100,240,160]), _row([40,200,140,255]), _row([150,200,250,255])]
    out, events = split_rows(rows, frame=frame, classify=_fake_cls)
    assert len(events) == 1
    ev = events[0]
    assert ev["axis"] == "x"
    assert ev["parent_box"] == [40.0, 100.0, 240.0, 160.0]
    assert len(out) == 4  # 父框被 2 个子框替换
    kids = [r for r in out if r.get("split_from")]
    assert len(kids) == 2
    assert {k["tile"] for k in kids} == {"1万", "2万"}
    assert all(k["cls_source"] == "det_box_split" for k in kids)
    xs = sorted((k["box"][0], k["box"][2]) for k in kids)
    assert abs(xs[0][1] - 140.0) <= 1.0 and abs(xs[1][0] - 140.0) <= 1.0
    # 入参不被修改
    assert len(rows) == 3 and rows[0]["box"] == [40.0, 100.0, 240.0, 160.0]


def test_normal_single_tile_not_split():
    frame = _frame(tiles=[(40,100,140,155)])
    rows = [_row([40,100,140,155]), _row([150,100,250,155])]
    out, events = split_rows(rows, frame=frame, classify=_fake_cls)
    assert events == []
    assert len(out) == 2 and all("split_from" not in r for r in out)


def test_adjacent_independent_boxes_not_split():
    frame = _frame(tiles=[(40,100,135,155), (145,100,240,155)])
    rows = [_row([40,100,135,155]), _row([145,100,240,155])]
    mw, mh = frame_medians(rows)
    assert mw == 95.0 and mh == 55.0
    out, events = split_rows(rows, frame=frame, classify=_fake_cls)
    assert events == [] and out == rows


def test_standing_tile_with_glyph_not_split():
    # 竖放牌：框 60x110（高 >= 1.7×中位牌高 55），牌面中间有暗花纹但不贯穿全宽
    frame = _frame(tiles=[(100,50,160,160)], glyphs=[(124,95,136,115)])
    rows = [_row([100,50,160,160]), _row([200,100,300,155]), _row([200,200,300,255])]
    mw, mh = frame_medians(rows)
    assert split_axis(rows[0], mw, mh) == "y"
    assert find_seam(frame, rows[0]["box"], "y") is None
    out, events = split_rows(rows, frame=frame, classify=_fake_cls)
    assert events == [] and len(out) == 3


def test_subbox_size_out_of_range_falls_back():
    # 框 400 宽（4×中位牌宽），即便有暗缝，子框宽 200 > 1.45×100 → 回退不拆
    frame = _frame(h=300, w=500, tiles=[(10,100,195,155), (205,100,395,155)])
    rows = [_row([10,100,395,155]), _row([10,200,110,255]), _row([120,200,220,255])]
    mw, mh = frame_medians(rows)
    assert mw == 100.0
    out, events = split_rows(rows, frame=frame, classify=_fake_cls)
    assert events == [] and out[0]["box"] == [10.0, 100.0, 395.0, 155.0]


def test_stacked_merged_box_splits_vertically():
    frame = _frame(h=400, tiles=[(40,60,140,115), (40,125,140,180)])
    rows = [_row([40,60,140,180]), _row([200,60,300,115]), _row([200,200,300,255])]
    out, events = split_rows(rows, frame=frame, classify=_fake_cls)
    assert len(events) == 1 and events[0]["axis"] == "y"
    kids = [r for r in out if r.get("split_from")]
    assert len(kids) == 2
    ys = sorted((k["box"][1], k["box"][3]) for k in kids)
    assert abs(ys[0][1] - 120.0) <= 1.0 and abs(ys[1][0] - 120.0) <= 1.0


def test_empty_and_no_frame_inputs_are_safe():
    assert split_rows([], frame=None) == ([], [])
    assert split_rows([], frame=_frame()) == ([], [])
    rows = [_row([40,100,240,160])]
    out, events = split_rows(rows, frame=None, classify=_fake_cls)
    assert events == [] and len(out) == 1 and out[0]["box"] == rows[0]["box"]
    # 缺 box 的行不崩溃
    out2, ev2 = split_rows([{"tile": "1万"}, {"box": [0, 0, 10]}], frame=_frame())
    assert ev2 == [] and len(out2) == 2


def test_low_conf_child_or_missing_classifier_falls_back():
    frame = _frame(tiles=[(40,100,135,160), (145,100,240,160)])
    rows = [_row([40,100,240,160]), _row([40,200,140,255]), _row([150,200,250,255])]
    out, events = split_rows(rows, frame=frame, classify=lambda f, b: ("1万", 0.10))
    assert events == [] and len(out) == 3
    out2, events2 = split_rows(rows, frame=frame, classify=None)
    assert len(events2) == 1
    kids = [r for r in out2 if r.get("split_from")]
    assert len(kids) == 2 and all(k.get("split_inferred") for k in kids)
    assert all(k["tile"] == "1万" for k in kids)


def test_child_duplicating_existing_row_is_not_split():
    frame = _frame(tiles=[(40,100,135,160), (145,100,240,160)])
    rows = [_row([40,100,240,160]), _row([140,100,240,160], tile="9筒"), _row([40,200,140,255])]
    out, events = split_rows(rows, frame=frame, classify=_fake_cls)
    assert events == []
    assert out[0]["box"] == [40.0, 100.0, 240.0, 160.0]


def test_config_override_can_disable_split():
    frame = _frame(tiles=[(40,100,135,160), (145,100,240,160)])
    rows = [_row([40,100,240,160]), _row([40,200,140,255]), _row([150,200,250,255])]
    cfg = SplitConfig(width_ratio=3.0)
    out, events = split_rows(rows, frame=frame, classify=_fake_cls, cfg=cfg)
    assert events == [] and len(out) == 3
