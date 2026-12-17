# -*- coding: utf-8 -*-
"""pytest 公共夹具：规则配置与示例牌局。"""
from pathlib import Path

import pytest

from mahjong.demo import build_demo_document
from mahjong.rules import load_rules

ROOT = Path(__file__).resolve().parents[1]
RULES_PATH = ROOT / "config" / "hainan_rules.json"


@pytest.fixture(scope="session")
def rules_path() -> Path:
    return RULES_PATH


@pytest.fixture(scope="session")
def rules() -> dict:
    return load_rules(RULES_PATH)


@pytest.fixture(scope="session")
def rules_144(rules: dict) -> dict:
    """启用 8 张花牌的 144 张牌配置（仅用于测试花牌路径）。"""
    cfg = dict(rules)
    cfg["tile_set"] = "basic_136_plus_flowers_144"
    cfg["flowers"] = dict(rules["flowers"], enabled=True)
    return cfg


@pytest.fixture
def demo_doc():
    return build_demo_document(RULES_PATH)
