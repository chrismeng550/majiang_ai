# -*- coding: utf-8 -*-
"""可信检测标签定向混淆校正（label_calibration.remap_trusted_det）单测。"""
from __future__ import annotations

from mahjong import label_calibration as lc


CFG = {
    "enabled": False,
    "det_remap": {
        "enabled": True,
        "rules": [
            {"from": "南风", "to": "西风", "min_det_conf": 0.65,
             "keep_if": {"tile": "南风", "min_votes": 2, "min_conf": 0.55, "single_vote_conf": 0.85}},
        ],
    },
}


def test_trusted_nanfeng_with_weak_classifier_remaps_to_xifeng():
    # f0052 实拍：det=南风 0.885，分类器 2万 4 票 0.573（top 不是南风）→ 西风
    tile, conf = lc.remap_trusted_det("南风", 0.885, "2万", 4, 0.573, config=CFG)
    assert tile == "西风" and conf == 0.885
    # f0070：分类器 top 南风但置信只有 0.418 < 0.55 → 仍改西风
    tile, conf = lc.remap_trusted_det("南风", 0.914, "南风", 3, 0.418, config=CFG)
    assert tile == "西风"


def test_strong_nanfeng_support_is_kept():
    # f0287 实拍：真南风，分类器 top 南风 3 票 0.721 → 保留南风
    tile, conf = lc.remap_trusted_det("南风", 0.804, "南风", 3, 0.721, config=CFG)
    assert tile == "南风" and conf == 0.804
    # 票数不足（1 票）也保留
    tile, _ = lc.remap_trusted_det("南风", 0.80, "南风", 1, 0.90, config=CFG)
    assert tile == "南风"


def test_below_min_det_conf_and_other_tiles_passthrough():
    assert lc.remap_trusted_det("南风", 0.60, "2万", 4, 0.50, config=CFG) == ("南风", 0.60)
    assert lc.remap_trusted_det("北风", 0.90, "2万", 4, 0.50, config=CFG) == ("北风", 0.90)
    assert lc.remap_trusted_det("西风", 0.90, "2万", 4, 0.50, config=CFG) == ("西风", 0.90)


def test_disabled_or_missing_section_passthrough():
    assert lc.remap_trusted_det("南风", 0.9, "2万", 4, 0.5, config={"enabled": False}) == ("南风", 0.9)
    off = {"det_remap": {"enabled": False, "rules": CFG["det_remap"]["rules"]}}
    assert lc.remap_trusted_det("南风", 0.9, "2万", 4, 0.5, config=off) == ("南风", 0.9)
    assert lc.remap_trusted_det("南风", 0.9, "2万", 4, 0.5, config={"det_remap": {}}) == ("南风", 0.9)


def test_default_config_keeps_bias_off_and_remap_on():
    lc.reset_cache()
    cfg = lc.load_config()
    assert cfg.get("enabled") is False          # P2 logit bias 仍默认关闭
    assert (cfg.get("det_remap") or {}).get("enabled") is True
    assert cfg["det_remap"]["rules"][0]["from"] == "南风"
