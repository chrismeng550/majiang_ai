# -*- coding: utf-8 -*-
"""P2 类先验校准模块单测：参数生效、开关关闭直通、配置缺文件直通。"""
from __future__ import annotations

import numpy as np

from mahjong import label_calibration as lc

CLASSES = ["1条", "2条", "3条", "4条", "5条", "6条", "7条", "8条", "9条",
           "1万", "2万", "3万", "4万", "5万", "6万", "7万", "8万", "9万",
           "1筒", "2筒", "3筒", "4筒", "5筒", "6筒", "7筒", "8筒", "9筒",
           "东风", "发财", "北风", "红中", "南风", "西风", "白板"]


def _probs(top="南风", top_p=0.5):
    p = np.full(34, 0.5 / 34, dtype=float)
    if top in CLASSES:
        p[CLASSES.index(top)] = top_p
    return p


def test_bias_applied_when_enabled():
    """开启后：给西风正偏置、南风负偏置，把南风首选取改为西风。"""
    cfg = {"enabled": True, "bias": {"南风": -3.0, "西风": 3.0}}
    p = _probs("南风", 0.5)
    tile, conf = lc.calibrate("南风", 0.5, p, CLASSES, config=cfg)
    assert tile == "西风", f"偏置应把选择改为西风，实际 {tile}"
    assert 0.0 < conf <= 1.0


def test_disabled_is_passthrough():
    """开关关闭：完全直通，输入什么返回什么。"""
    cfg = {"enabled": False, "bias": {"南风": -1.5, "西风": 1.5}}
    p = _probs("南风", 0.5)
    tile, conf = lc.calibrate("南风", 0.5, p, CLASSES, config=cfg)
    assert (tile, conf) == ("南风", 0.5)


def test_missing_config_file_is_passthrough(tmp_path):
    """配置文件缺失：直通，不抛异常。"""
    lc.reset_cache()
    cfg = lc.load_config(tmp_path / "not_exist.json")
    assert cfg["enabled"] is False
    tile, conf = lc.calibrate("南风", 0.5, _probs(), CLASSES, config=cfg)
    assert (tile, conf) == ("南风", 0.5)


def test_empty_bias_is_passthrough():
    """空偏置表：直通。"""
    cfg = {"enabled": True, "bias": {}}
    tile, conf = lc.calibrate("南风", 0.5, _probs(), CLASSES, config=cfg)
    assert (tile, conf) == ("南风", 0.5)


def test_default_config_disabled():
    """仓库默认配置必须 enabled=false（默认零风险）。"""
    cfg = lc.load_config()
    assert cfg.get("enabled") is False
