# -*- coding: utf-8 -*-
"""VIEW_arch V2 回归：记牌器/统计纯函数搬家后符号身份与行为不变。"""
from __future__ import annotations

from mahjong import glasses as G
from mahjong import view_counter as VC
from mahjong.events import Event
from mahjong.glasses import load_ruleset_config


def test_counter_symbols_are_same_objects():
    for name in ("compute_tile_counter", "group_tile_counter", "_suit_group", "_hand_counts",
                 "hainan_hand_facts", "qiqihar_ting_checks", "find_mark_issues", "marks_before_deal",
                 "GROUP_ORDER", "VISIBLE_ACTIONS", "MELD_ACTIONS"):
        assert getattr(G, name) is getattr(VC, name), name


def test_counter_and_group_smoke():
    rules = load_ruleset_config("hainan_mahjong")
    events = [Event(timestamp=1.0, player="我", action="discard", tile="5万", seq=1)]
    counter = VC.compute_tile_counter(rules, events, own_hand=["1万", "红中"])
    by_tile = {r["tile"]: r for r in counter}
    assert by_tile["1万"]["remaining"] == 3 and by_tile["5万"]["remaining"] == 3
    groups = VC.group_tile_counter(counter)
    assert groups and groups[0]["group"] == "万"
    assert VC._suit_group("东风") == "字"


def test_hand_facts_and_mark_issues_smoke():
    events = [
        Event(timestamp=1.0, player="我", action="discard", tile="5万", seq=1),
        Event(timestamp=1.2, player="我", action="discard", tile="5万", seq=2),
    ]
    issues = VC.find_mark_issues(events)
    assert len(issues) == 1 and issues[0]["type"] == "duplicate"
    assert VC.hainan_hand_facts(["1万", "1万", "2万"])
    assert VC.qiqihar_ting_checks([]) == []
    assert VC.marks_before_deal(events, None) == []
