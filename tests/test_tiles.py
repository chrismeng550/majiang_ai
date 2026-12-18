# -*- coding: utf-8 -*-
"""牌张模型测试。"""
from collections import Counter

import pytest

from mahjong.tiles import (
    ALL_TILE_NAMES,
    BASIC_TILE_NAMES,
    FLOWER_TILE_NAMES,
    HONOR_TILES,
    NUMBER_TILES,
    TILE_NAMES,
    TILE_SETS,
    build_tile_pool,
    format_tiles,
    get_tile_set,
    is_flower_tile,
    is_honor_tile,
    is_number_tile,
    normalize_tile_name,
    parse_tile,
    parse_tiles,
    sort_tiles,
    tile_counts,
    tile_rank,
    tile_suit,
)


def test_tile_name_sets():
    assert len(NUMBER_TILES) == 27
    assert len(HONOR_TILES) == 7
    assert len(BASIC_TILE_NAMES) == 34
    assert len(FLOWER_TILE_NAMES) == 8
    assert len(ALL_TILE_NAMES) == 42
    assert TILE_NAMES == BASIC_TILE_NAMES


def test_tile_set_totals():
    basic = get_tile_set("basic_136")
    flowers = get_tile_set("basic_136_plus_flowers_144")
    assert basic.total == 136
    assert flowers.total == 144
    assert len(build_tile_pool("basic_136")) == 136
    pool_144 = Counter(build_tile_pool("basic_136_plus_flowers_144"))
    assert len(pool_144) == 42
    assert pool_144["1万"] == 4
    assert pool_144["春"] == 1
    assert sum(pool_144.values()) == 144


def test_unknown_tile_set_raises():
    with pytest.raises(ValueError, match="未知牌张集合"):
        get_tile_set("not_a_set")


def test_parse_tile_aliases_and_whitespace():
    assert parse_tile("一万") == "1万"
    assert parse_tile(" 九筒 ") == "9筒"
    assert parse_tile("三条") == "3条"
    assert parse_tile("东") == "东风"
    assert parse_tile("中") == "红中"
    assert parse_tiles(["一万", "发财"]) == ["1万", "发财"]


def test_parse_tile_invalid():
    with pytest.raises(ValueError):
        parse_tile("")
    with pytest.raises(ValueError):
        parse_tile("10万")
    with pytest.raises(ValueError):
        parse_tile("花牌")
    with pytest.raises(ValueError):
        parse_tile(123)  # type: ignore[arg-type]


def test_parse_tile_respects_allowed_tiles():
    assert parse_tile("春", allowed_tiles=ALL_TILE_NAMES) == "春"
    with pytest.raises(ValueError, match="不在当前规则允许"):
        parse_tile("春", allowed_tiles=BASIC_TILE_NAMES)


def test_tile_properties():
    assert is_number_tile("5万") and is_number_tile("9条")
    assert is_honor_tile("东风") and is_honor_tile("白板")
    assert is_flower_tile("春") and not is_flower_tile("东风")
    assert tile_suit("1万") == "万"
    assert tile_suit("2筒") == "筒"
    assert tile_suit("3条") == "条"
    assert tile_suit("南风") == "风"
    assert tile_suit("红中") == "箭"
    assert tile_suit("梅") == "花"
    assert tile_rank("7筒") == 7
    assert tile_rank("东风") is None
    assert tile_rank("春") is None


def test_sorting_and_formatting():
    tiles = ["春", "红中", "9条", "1万", "东风", "1筒"]
    assert sort_tiles(tiles) == ["1万", "1筒", "9条", "东风", "红中", "春"]
    assert format_tiles(["9条", "1万"]) == "1万 9条"
    assert tile_counts(["1万", "1万", "东风"]) == Counter({"1万": 2, "东风": 1})


def test_normalize_tile_name_errors():
    with pytest.raises(ValueError):
        normalize_tile_name("不存在")
    with pytest.raises(ValueError):
        normalize_tile_name("   ")


def test_tile_sets_mapping_contains_expected_ids():
    assert set(TILE_SETS) == {
        "basic_136",
        "basic_136_plus_flowers_144",
        "basic_108_plus_zhong_112",
    }


def test_qiqihar_112_tile_set():
    spec = get_tile_set("basic_108_plus_zhong_112")
    assert spec.total == 112
    assert len(spec.tiles) == 28
    assert spec.flowers == ()
    pool = Counter(build_tile_pool("basic_108_plus_zhong_112"))
    assert sum(pool.values()) == 112
    assert pool["1万"] == 4 and pool["红中"] == 4
    assert pool["东风"] == 0 and pool["发财"] == 0 and pool["春"] == 0
