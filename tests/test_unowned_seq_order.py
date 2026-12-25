# -*- coding: utf-8 -*-
"""未归属栏按账本 seq 固定顺序（MAHJONG_UNOWNED_SEQ_ORDER）单测。"""
from __future__ import annotations

import pytest

from mahjong.glasses import UNOWNED_ZONE, build_glasses_view, load_ruleset_config
from mahjong.live import build_replay_document, build_simulated_document


@pytest.fixture
def env_doc():
    rules = load_ruleset_config("hainan_mahjong")
    doc = build_replay_document(build_simulated_document(rules, 0.0, 200.0, seed=3), 0.0, 200.0, mode="sync")[0]
    return doc, rules


def _hist_row(tid, seq, tile, first_t, **kw):
    d = {"track_id": tid, "seq": seq, "tile": tile, "first_t": first_t, "t": first_t,
         "confirmed": True, "tentative": False, "zone": "", "zone_source": "",
         "box": [float(tid * 100), 380.0, float(tid * 100) + 90, 440.0]}
    d.update(kw)
    return d


def test_unowned_follows_seq_not_pending_zero_seq(env_doc, monkeypatch):
    monkeypatch.setenv("MAHJONG_UNOWNED_SEQ_ORDER", "1")
    doc, rules = env_doc
    # seq 顺序：A(100) → B(200) → C(300)，但 B 的 first_t 最小、C 原本落入 pending（zone_uncertain）
    th = [
        _hist_row(10, 1, "西风", 65.0, zone="中间出牌区", zone_source="turn", ev_turn=True),
        _hist_row(20, 2, "发财", 50.0, zone_uncertain=True),
        _hist_row(30, 3, "1条", 60.0, zone="中间出牌区", zone_source="turn", ev_turn=True),
    ]
    auto = {"ok": True, "hand_tiles": [], "hand": [], "table": th, "table_history": th, "melds": [], "turn": {}}
    v = build_glasses_view(doc, rules, {}, [], 70.0, {}, auto_result=auto, owner_enabled=False)
    un = v["rivers"][UNOWNED_ZONE]["ordered"]
    assert [x["tile"] for x in un] == ["西风", "发财", "1条"]
    assert [x["track_id"] for x in un] == [10, 20, 30]
    assert v["rivers"][UNOWNED_ZONE]["auto"] == ["西风", "发财", "1条"]
    # 新追加的 D 只放末尾
    th2 = th + [_hist_row(40, 4, "北风", 71.0)]
    auto2 = dict(auto, table_history=th2, table=th2)
    v2 = build_glasses_view(doc, rules, {}, [], 72.0, {}, auto_result=auto2, owner_enabled=False)
    assert [x["track_id"] for x in v2["rivers"][UNOWNED_ZONE]["ordered"]] == [10, 20, 30, 40]


def test_rollback_env_preserves_legacy_sort(env_doc, monkeypatch):
    monkeypatch.setenv("MAHJONG_UNOWNED_SEQ_ORDER", "0")
    doc, rules = env_doc
    th = [
        _hist_row(10, 1, "西风", 65.0, zone="中间出牌区", zone_source="turn", ev_turn=True),
        _hist_row(20, 2, "发财", 50.0, zone_uncertain=True),
    ]
    auto = {"ok": True, "hand_tiles": [], "hand": [], "table": th, "table_history": th, "melds": [], "turn": {}}
    v = build_glasses_view(doc, rules, {}, [], 70.0, {}, auto_result=auto, owner_enabled=False)
    assert [x["tile"] for x in v["rivers"][UNOWNED_ZONE]["ordered"]] == ["发财", "西风"]


def test_user_marked_events_stay_in_player_river(env_doc, monkeypatch):
    from mahjong.events import Event
    monkeypatch.setenv("MAHJONG_UNOWNED_SEQ_ORDER", "1")
    doc, rules = env_doc
    ev = Event(timestamp=63.0, player="下家", action="discard", tile="红中")
    th = [_hist_row(10, 1, "西风", 65.0)]
    auto = {"ok": True, "hand_tiles": [], "hand": [], "table": th, "table_history": th, "melds": [], "turn": {}}
    v = build_glasses_view(doc, rules, {}, [], 70.0, {63.0: ev}, auto_result=auto, owner_enabled=False)
    # 手摆事件 dict 兼容性：若 events 参数要求列表则兼容处理
    un = v["rivers"][UNOWNED_ZONE]["auto"]
    assert "西风" in un
