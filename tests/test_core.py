# -*- coding: utf-8 -*-
"""v1.0 既有核心测试（保留并改为绝对路径，避免工作目录变化导致失败）。"""
from pathlib import Path

from mahjong.events import Event, EventLog
from mahjong.inference import remaining_tile_counts, sample_unknown_hands
from mahjong.rules import load_rules, validate_event
from mahjong.state import GameState
from mahjong.tiles import TILE_NAMES

RULES = load_rules(Path(__file__).resolve().parents[1] / "config" / "hainan_rules.json")


def test_event_validation():
    e = Event(1.0, "下家", "discard", "1万", 0.9)
    assert validate_event(e, RULES) is None


def test_event_log_sorts_by_timestamp():
    log = EventLog()
    log.add(Event(5, "我", "discard", "1万"))
    log.add(Event(2, "下家", "discard", "2万"))
    assert [e.timestamp for e in log.events] == [2, 5]


def test_remaining_counts_subtract_visible_tiles():
    counts = remaining_tile_counts(["1万", "1万", "东风"], RULES)
    assert counts["1万"] == 2
    assert counts["东风"] == 3
    assert counts["2万"] == 4


def test_state_tracks_public_discards():
    state = GameState(RULES)
    state.apply_events([Event(1, "对家", "discard", "9筒")])
    assert state.discards["对家"] == ["9筒"]
    assert state.visible_tiles == ["9筒"]


def test_sampler_respects_hand_sizes():
    counts = {t: 4 for t in TILE_NAMES}
    samples = sample_unknown_hands(counts, {"下家": 13, "对家": 13, "上家": 13}, 3)
    assert len(samples) == 3
    assert len(samples[0]["下家"]) == 13
    assert len(samples[0]["对家"]) == 13
    assert len(samples[0]["上家"]) == 13
