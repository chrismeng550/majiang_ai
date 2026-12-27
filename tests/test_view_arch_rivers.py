# -*- coding: utf-8 -*-
"""VIEW_arch V1 回归：牌河/归属/轮转视图纯函数搬家后符号身份与行为不变。"""
from __future__ import annotations

from mahjong import glasses as G
from mahjong import view_rivers as VR
from mahjong.events import Event


def test_river_symbols_are_same_objects():
    for name in ("build_rivers", "_turn_notes", "_turn_for_view", "_latest_event_for_view"):
        assert getattr(G, name) is getattr(VR, name), name


def test_build_rivers_smoke():
    events = [
        Event(timestamp=2.0, player="我", action="discard", tile="5万", seq=3),
        Event(timestamp=1.0, player="我", action="discard", tile="1筒", seq=1),
    ]
    auto = [{
        "tile": "7筒", "zone": "我", "zone_source": "origin", "zone_uncertain": False,
        "ev_origin": True, "first_t": 1.5, "track_id": 9, "seq": 2,
    }, {
        "tile": "西风", "zone": "下家", "zone_source": "turn", "zone_uncertain": False,
        "first_t": 3.0, "track_id": 10, "seq": 10,
    }]
    rivers, pending = VR.build_rivers(events, auto)
    assert [(x["t"], x["tile"], x["source"]) for x in rivers["我"]["ordered"]] == [
        (1.0, "1筒", "marked"), (1.5, "7筒", "auto"), (2.0, "5万", "marked"),
    ]
    assert len(pending) == 1 and pending[0]["reason"] == "action_unverified"


def test_view_owner_off_helpers():
    turn = {"last_placed": {"player": "上家", "tile": "北风", "t": 63.5},
            "next_player": "对家", "turn_certain": True}
    v = VR._turn_for_view(turn, False)
    assert v["last_placed"]["player"] == "" and "next_player" not in v
    assert VR._turn_for_view(turn, True) == turn
    latest = {"player": "上家", "tile": "北风", "timestamp": 63.499, "text": "63.50s 上家 已打 北风"}
    le = VR._latest_event_for_view(latest, False)
    assert le["player"] == "" and "上家" not in le["text"]
    assert VR._latest_event_for_view(latest, True) == latest
    notes = VR._turn_notes({"conflict": 1}, [])
    assert any("冲突" in n for n in notes)
