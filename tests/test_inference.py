# -*- coding: utf-8 -*-
"""剩余牌池与约束随机抽样测试。"""
import pytest

from mahjong.errors import TileConservationError
from mahjong.events import Event
from mahjong.inference import (
    remaining_tile_counts,
    sample_unknown_hands,
    summarize_unknown_pool,
    unknown_pool_counts,
)
from mahjong.state import GameState


def test_remaining_tile_counts_full_pool(rules):
    counts = remaining_tile_counts([], rules)
    assert len(counts) == 34
    assert all(v == 4 for v in counts.values())
    assert sum(counts.values()) == 136


def test_remaining_tile_counts_subtracts(rules):
    counts = remaining_tile_counts(["1万", "1万", "东风"], rules)
    assert counts["1万"] == 2
    assert counts["东风"] == 3
    assert counts["2万"] == 4
    assert sum(counts.values()) == 133


def test_remaining_tile_counts_strict_overflow(rules):
    with pytest.raises(TileConservationError, match="超过规则张数"):
        remaining_tile_counts(["1万"] * 5, rules)
    with pytest.raises(TileConservationError, match="不在当前牌集合"):
        remaining_tile_counts(["春"], rules)


def test_remaining_tile_counts_non_strict_clamps(rules):
    counts = remaining_tile_counts(["1万"] * 6, rules, strict=False)
    assert counts["1万"] == 0
    counts = remaining_tile_counts(["春"], rules, strict=False)
    assert "春" not in counts


def test_remaining_tile_counts_flowers(rules_144):
    counts = remaining_tile_counts(["春"], rules_144)
    assert counts["春"] == 0
    assert counts["1万"] == 4
    assert len(counts) == 42
    assert sum(counts.values()) == 143
    # 每种花牌只有 1 张，出现 2 张属于超限
    with pytest.raises(TileConservationError):
        remaining_tile_counts(["春", "春"], rules_144)
    clamped = remaining_tile_counts(["春", "春"], rules_144, strict=False)
    assert clamped["春"] == 0


def test_unknown_pool_counts_subtracts_own_hand(rules):
    state = GameState(rules)
    state.apply_event(Event(1, "下家", "discard", "1万"))
    counts = unknown_pool_counts(state, rules, own_hand=["1万", "东风"])
    assert counts["1万"] == 2
    assert counts["东风"] == 3
    assert counts["2万"] == 4
    assert sum(counts.values()) == 133


def test_unknown_pool_counts_overflow_own_hand(rules):
    state = GameState(rules)
    state.apply_event(Event(1, "下家", "discard", "1万"))
    with pytest.raises(TileConservationError):
        unknown_pool_counts(state, rules, own_hand=["1万"] * 4)


def test_sampler_respects_hand_sizes_and_pool(rules):
    counts = remaining_tile_counts([], rules)
    samples = sample_unknown_hands(counts, {"下家": 13, "对家": 13, "上家": 13}, 5, seed=42)
    assert len(samples) == 5
    for sample in samples:
        assert set(sample) == {"下家", "对家", "上家"}
        assert [len(sample[p]) for p in ("下家", "对家", "上家")] == [13, 13, 13]
        all_tiles = sample["下家"] + sample["对家"] + sample["上家"]
        # 同一样本内每种牌不超过 4 张
        for tile in set(all_tiles):
            assert all_tiles.count(tile) <= 4


def test_sampler_is_deterministic_with_seed(rules):
    counts = remaining_tile_counts([], rules)
    sizes = {"下家": 13, "对家": 13}
    a = sample_unknown_hands(counts, sizes, 3, seed=123)
    b = sample_unknown_hands(counts, sizes, 3, seed=123)
    c = sample_unknown_hands(counts, sizes, 3, seed=124)
    assert a == b
    assert a != c


def test_sampler_wall_reservation(rules):
    counts = remaining_tile_counts([], rules)
    sizes = {"下家": 13, "对家": 13, "上家": 13}
    # 136 - 39 = 97，恰好可以留 97 张牌墙
    assert len(sample_unknown_hands(counts, sizes, 2, seed=1, wall_size=97)) == 2
    # 留 98 张则不可行
    assert sample_unknown_hands(counts, sizes, 2, seed=1, wall_size=98) == []


def test_sampler_insufficient_pool_returns_empty(rules):
    counts = remaining_tile_counts([], rules)
    assert sample_unknown_hands(counts, {"下家": 100, "对家": 50}, 2) == []


def test_sampler_zero_samples_and_zero_need(rules):
    counts = remaining_tile_counts([], rules)
    assert sample_unknown_hands(counts, {"下家": 13}, 0) == []
    samples = sample_unknown_hands(counts, {"下家": 0}, 3)
    assert samples == [{}, {}, {}]


@pytest.mark.parametrize("kwargs, expected", [
    ({"n_samples": -1}, "n_samples"),
    ({"wall_size": -1}, "wall_size"),
    ({"hand_sizes": {"下家": -1}}, "非负整数"),
    ({"counts": {"1万": -1}}, "非负整数"),
])
def test_sampler_invalid_arguments(rules, kwargs, expected):
    params = {
        "counts": remaining_tile_counts([], rules),
        "hand_sizes": {"下家": 13},
        "n_samples": 2,
    }
    params.update(kwargs)
    with pytest.raises(ValueError, match=expected):
        sample_unknown_hands(**params)


def test_summarize_unknown_pool(rules):
    counts = remaining_tile_counts([], rules)
    summary = summarize_unknown_pool(counts, {"下家": 13, "对家": 13, "上家": 13}, wall_size=97)
    assert summary["pool_size"] == 136
    assert summary["hand_need"] == 39
    assert summary["feasible"] is True
    summary_bad = summarize_unknown_pool(counts, {"下家": 13}, wall_size=200)
    assert summary_bad["feasible"] is False
