# -*- coding: utf-8 -*-
"""HY4 单帧分类复核增强的单元测试（纯函数、不依赖模型）。"""
from __future__ import annotations

import copy

from mahjong.tile_cls_enhance import enhance_row, enhance_table_rows, tile_group


def _row(tile, det_tile, det_conf, top1, c1, top2=None, c2=0.0):
    top3 = [{"tile": top1, "p": c1}]
    if top2:
        top3.append({"tile": top2, "p": c2})
    return {"tile": tile, "conf": det_conf, "det_tile": det_tile,
            "det_conf": det_conf, "class_top3": top3,
            "cls_conf": c1, "cls_tile": top1, "box": [0, 0, 60, 80]}


def test_tile_group():
    assert tile_group("9万") == "万"
    assert tile_group("3筒") == "筒"
    assert tile_group("8条") == "条"
    assert tile_group("西风") == "字" and tile_group("白板") == "字"
    assert tile_group("") == ""


def test_honor_cls_overrides_low_conf_numeric_det():
    """低 det_conf + 字牌 Top1 明显更高 → 采用字牌（西风→9万 类）。"""
    r = _row("9万", "9万", 0.168, "西风", 0.386, "北风", 0.29)
    old = copy.deepcopy(r)
    nr, rule = enhance_row(r)
    assert rule == "hy4_honor_cls_honor_han"
    assert nr["tile"] == "西风" and abs(nr["conf"] - 0.386) < 1e-6
    assert r == old  # 不原地修改


def test_low_conf_single_group_override():
    """同组高置信分类覆盖低置信检测（9万→5万、北风→东风 类）。"""
    r = _row("5万", "5万", 0.651, "9万", 0.848, "5万", 0.119)
    nr, rule = enhance_row(r)
    assert rule == "hy4_same_group_cls_override"
    assert nr["tile"] == "9万"
    r2 = _row("东风", "东风", 0.664, "北风", 0.771, "南风", 0.135)
    nr2, rule2 = enhance_row(r2)
    assert rule2 == "hy4_same_group_cls_override" and nr2["tile"] == "北风"


def test_no_override_when_cross_group_high_conf_cls():
    """跨组且分类置信度未达字牌优先门槛时不覆盖（避免把 3条 改成 白板）。"""
    r = _row("3条", "3条", 0.15, "白板", 0.927)
    nr, rule = enhance_row(r)
    assert rule == "" and nr["tile"] == "3条"


def test_no_override_when_det_conf_high_and_cls_weak():
    """检测已可信且分类弱支持时不覆盖。"""
    r = _row("7万", "7万", 0.431, "8万", 0.189)
    nr, rule = enhance_row(r)
    assert rule == "" and nr["tile"] == "7万"


def test_no_override_when_top1_equals_final_or_det():
    r = _row("白板", "9筒", 0.188, "白板", 0.842)
    nr, rule = enhance_row(r)
    assert rule == "" and nr["tile"] == "白板"


def test_rows_without_class_top3_passthrough():
    rows = [{"tile": "9万", "conf": 0.9, "det_tile": "9万", "det_conf": 0.9, "box": [0, 0, 60, 80]}]
    nr, changes = enhance_table_rows(rows)
    assert nr == rows and changes == []


def test_enhance_table_rows_returns_changes():
    rows = [_row("9万", "9万", 0.168, "西风", 0.386),
            _row("白板", "9筒", 0.188, "白板", 0.842)]
    nr, changes = enhance_table_rows(rows)
    assert len(changes) == 1 and changes[0]["new_tile"] == "西风"
    assert nr[0]["tile"] == "西风" and nr[1]["tile"] == "白板"
