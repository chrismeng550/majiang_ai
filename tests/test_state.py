# -*- coding: utf-8 -*-
"""公开牌局状态机与牌张数量守恒测试。"""
import json

import pytest

from mahjong.errors import StateTransitionError, TileConservationError
from mahjong.events import Event, EventLog
from mahjong.state import GameState


def ev(t, player, action, tile=None, **kwargs):
    return Event(t, player, action, tile, **kwargs)


def test_initial_state_conservation(rules):
    state = GameState(rules)
    report = state.conservation_report()
    assert report["ok"] is True
    assert report["total_tiles"] == 136
    assert report["wall_remaining"] == 136 - 4 * 13
    assert state.hand_counts == {"我": 13, "下家": 13, "对家": 13, "上家": 13}
    assert state.public_tiles == []
    assert state.current_player == "我"
    assert state.status == "active"


def test_dealer_extra_tile_option(rules):
    cfg = dict(rules)
    cfg["dealer"] = dict(rules["dealer"], initial_extra_tile=True)
    state = GameState(cfg)
    assert state.hand_counts["我"] == 14
    assert state.wall_remaining == 136 - 53
    assert state.conservation_report()["ok"] is True


def test_draw_and_discard_update_counts_and_river(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "我", "draw", "东风"),
        ev(2, "我", "discard", "东风"),
    ])
    assert state.hand_counts["我"] == 13
    assert state.discards["我"] == ["东风"]
    assert state.public_tiles == ["东风"]
    assert state.wall_remaining == 83
    assert state.current_player == "下家"
    assert state.draw_count == 1 and state.discard_count == 1
    assert state.conservation_report()["ok"] is True


def test_peng_removes_claimed_discard_from_river(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "下家", "discard", "9条"),
        ev(2, "对家", "peng", "9条", tiles=["9条"] * 3, from_player="下家"),
    ])
    assert state.discards["下家"] == []
    assert state.melds["对家"][0]["type"] == "peng"
    assert state.melds["对家"][0]["tiles"] == ["9条"] * 3
    assert state.melds["对家"][0]["from_player"] == "下家"
    assert state.hand_counts["对家"] == 11
    assert state.hand_counts["下家"] == 12
    # 公开牌只有副露 3 张，不能把被鸣走的弃牌重复计算成 4 张
    assert state.public_tiles.count("9条") == 3
    assert state.claimed_discards[0]["from_player"] == "下家"
    assert state.current_player == "对家"
    assert state.conservation_report()["ok"] is True


def test_chi_from_previous_player(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "我", "discard", "1万"),
        ev(2, "下家", "chi", "1万", tiles=["1万", "2万", "3万"], from_player="我"),
    ])
    assert state.discards["我"] == []
    assert state.melds["下家"][0]["type"] == "chi"
    assert state.melds["下家"][0]["tiles"] == ["1万", "2万", "3万"]
    assert state.hand_counts["下家"] == 11
    assert state.public_tiles == ["1万", "2万", "3万"]
    assert state.conservation_report()["ok"] is True


def test_chi_from_non_previous_player_warns_but_applies(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "对家", "discard", "1万"),
        ev(2, "下家", "chi", "1万", tiles=["1万", "2万", "3万"], from_player="对家"),
    ])
    assert any(w["code"] == "CHI_SOURCE" for w in state.warnings)
    assert state.discards["对家"] == []
    assert state.conservation_report()["ok"] is True


def test_ming_gang(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "我", "discard", "5筒"),
        ev(2, "下家", "ming_gang", "5筒", tiles=["5筒"] * 4, from_player="我"),
    ])
    assert state.discards["我"] == []
    assert state.melds["下家"][0]["type"] == "ming_gang"
    assert len(state.melds["下家"][0]["tiles"]) == 4
    assert state.hand_counts["下家"] == 10
    assert state.public_tiles.count("5筒") == 4
    assert state.conservation_report()["ok"] is True


def test_an_gang_not_public_but_identified(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "对家", "an_gang", "5筒", tiles=["5筒"] * 4),
    ])
    assert state.hand_counts["对家"] == 9
    meld = state.melds["对家"][0]
    assert meld["type"] == "an_gang" and meld["concealed"] is True
    assert "5筒" not in state.public_tiles
    assert state.identified_tiles.count("5筒") == 4
    assert state.wall_remaining == 84
    assert state.conservation_report()["ok"] is True
    # 快照可 JSON 序列化
    json.dumps(state.snapshot(), ensure_ascii=False)


def test_bu_gang_upgrades_existing_peng(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "下家", "discard", "9条"),
        ev(2, "对家", "peng", "9条", tiles=["9条"] * 3, from_player="下家"),
        ev(3, "对家", "bu_gang", "9条", tiles=["9条"] * 4),
    ])
    meld = state.melds["对家"][0]
    assert meld["type"] == "bu_gang"
    assert meld["tiles"] == ["9条"] * 4
    assert meld["upgraded_from"] == "peng"
    assert state.hand_counts["对家"] == 10
    assert len(state.melds["对家"]) == 1
    assert state.public_tiles.count("9条") == 4
    assert state.conservation_report()["ok"] is True


def test_bu_gang_without_peng_is_skipped(rules):
    state = GameState(rules)
    state.apply_events([ev(1, "对家", "bu_gang", "9条", tiles=["9条"] * 4)])
    assert state.melds["对家"] == []
    assert state.hand_counts["对家"] == 13
    assert any(w["code"] == "BU_GANG_NO_PENG" for w in state.warnings)
    assert state.skipped_events
    assert state.conservation_report()["ok"] is True


def test_legacy_gang_split_into_ming_and_an(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "我", "discard", "5筒"),
        ev(2, "下家", "gang", "5筒", tiles=["5筒"] * 4, from_player="我"),
        ev(3, "对家", "gang", "8条", tiles=["8条"] * 4),
    ])
    assert state.melds["下家"][0]["type"] == "ming_gang"
    assert state.melds["对家"][0]["type"] == "an_gang"
    assert any(w["code"] == "LEGACY_GANG" for w in state.warnings)
    assert state.conservation_report()["ok"] is True


def test_flower_with_144_tiles(rules_144):
    state = GameState(rules_144)
    assert state.total_tiles == 144
    assert state.wall_remaining == 144 - 52
    state.apply_events([ev(1, "我", "flower", "春")])
    assert state.flowers["我"] == ["春"]
    assert state.hand_counts["我"] == 13
    assert state.wall_remaining == 144 - 52 - 1
    assert "春" in state.public_tiles
    assert state.conservation_report()["ok"] is True


def test_flower_rejected_when_disabled(rules):
    state = GameState(rules)
    state.apply_events([ev(1, "我", "flower", "春")])
    assert state.flowers["我"] == []
    assert state.wall_remaining == 84
    assert state.skipped_events


def test_dianpao_moves_tile_from_river_to_winner_hand(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "下家", "discard", "9筒"),
        ev(2, "我", "dianpao", "9筒", from_player="下家"),
    ])
    assert state.discards["下家"] == []
    assert state.hand_counts["我"] == 14
    assert state.status == "finished"
    assert state.result["winner"] == "我"
    assert state.result["from_player"] == "下家"
    assert state.result["type"] == "dianpao"
    assert state.claimed_discards[-1]["reason"] == "dianpao"
    assert state.wall_remaining == 84
    assert state.conservation_report()["ok"] is True


def test_generic_hu_resolves_dianpao_from_last_discard(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "上家", "discard", "白板"),
        ev(2, "我", "hu", "白板"),
    ])
    assert state.result["type"] == "dianpao"
    assert state.result["from_player"] == "上家"
    assert state.status == "finished"
    assert state.conservation_report()["ok"] is True


def test_zimo_after_matching_draw(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "我", "draw", "东风"),
        ev(2, "我", "zimo", "东风"),
    ])
    assert state.status == "finished"
    assert state.result["type"] == "zimo"
    assert state.result["from_player"] is None
    assert state.hand_counts["我"] == 14
    assert state.wall_remaining == 83
    assert state.conservation_report()["ok"] is True


def test_zimo_without_draw_warns_and_compensates(rules):
    state = GameState(rules)
    state.apply_events([ev(1, "我", "zimo", "东风")])
    assert state.status == "finished"
    assert any(w["code"] == "ZIMO_WITHOUT_DRAW" for w in state.warnings)
    assert state.hand_counts["我"] == 14
    assert state.wall_remaining == 83
    assert state.conservation_report()["ok"] is True


def test_strict_mode_rolls_back_on_zimo_without_draw(rules):
    state = GameState(rules, strict=True)
    state.apply_event(ev(1, "我", "draw", "1万"))
    with pytest.raises(StateTransitionError, match="自摸前缺少"):
        state.apply_event(ev(2, "我", "zimo", "东风"))
    # 回滚：仍处于进行中，摸牌状态保留
    assert state.status == "active"
    assert state.result is None
    assert state.hand_counts["我"] == 14
    assert state.wall_remaining == 83
    assert state.conservation_report()["ok"] is True


def test_events_after_game_finished_are_skipped(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "我", "draw", "东风"),
        ev(2, "我", "zimo", "东风"),
        ev(3, "下家", "discard", "1万"),
    ])
    assert state.status == "finished"
    assert state.discards["下家"] == []
    assert any(w["code"] == "GAME_FINISHED" for w in state.warnings)
    assert state.conservation_report()["ok"] is True


def test_unconfirmed_event_skipped_by_default(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "我", "discard", "1万", confirmed=False),
        ev(2, "下家", "discard", "2万", confirmed=True),
    ])
    assert state.discards["我"] == []
    assert state.discards["下家"] == ["2万"]
    assert state.skipped_unconfirmed == 1
    assert len(state.applied_event_ids) == 1
    state.apply_events([ev(1, "我", "discard", "1万", confirmed=False)], include_unconfirmed=True)
    assert state.discards["我"] == ["1万"]
    assert state.skipped_unconfirmed == 0


def test_invalid_event_skipped_non_strict_and_raises_strict(rules):
    state = GameState(rules)
    state.apply_event(ev(1, "下家", "chi", "1万"))  # 不完整吃牌
    assert state.discards == {"我": [], "下家": [], "对家": [], "上家": []}
    assert state.skipped_events
    assert state.conservation_report()["ok"] is True
    strict_state = GameState(rules, strict=True)
    with pytest.raises(StateTransitionError, match="事件校验失败"):
        strict_state.apply_event(ev(1, "下家", "chi", "1万"))


def test_five_copies_overflow_detected(rules):
    state = GameState(rules)
    events = [ev(i, player, "discard", "1万") for i, player in enumerate(["我", "下家", "对家", "上家", "我"], start=1)]
    state.apply_events(events)
    report = state.conservation_report()
    assert report["ok"] is False
    assert report["tile_overflows"] == {"1万": 5}
    with pytest.raises(TileConservationError):
        state.assert_conserved()


def test_hand_over_limit_detected(rules):
    state = GameState(rules)
    state.apply_events([
        ev(1, "我", "draw", "1万"),
        ev(2, "我", "draw", "2万"),
    ])
    report = state.conservation_report()
    assert report["ok"] is False
    assert report["hand_over"] == {"我": 15}
    assert report["wall_remaining"] == 82


def test_discard_with_no_hand_tile_is_rejected(rules):
    state = GameState(rules)
    state.hand_counts["我"] = 0
    state.apply_event(ev(1, "我", "discard", "1万"))
    assert state.discards["我"] == []
    assert any(w["code"] == "NO_HAND_TILE" for w in state.warnings)


def test_wall_empty_rejected(rules):
    state = GameState(rules)
    state.wall_remaining  # 属性只读，通过大量 draw 让牌墙接近耗尽不现实；直接设置暗手张数模拟
    # 将四家暗手都设为 34 张，使已定位牌达到 136
    for p in state.players:
        state.hand_counts[p] = 34
    assert state.wall_remaining == 0
    state.apply_event(ev(1, "我", "draw", "1万"))
    assert state.hand_counts["我"] == 34
    assert any(w["code"] == "WALL_EMPTY" for w in state.warnings)


def test_claim_without_discard_warns_but_conserves(rules):
    state = GameState(rules)
    state.apply_events([ev(1, "对家", "peng", "9条", tiles=["9条"] * 3)])
    assert any(w["code"] == "CLAIM_DISCARD_NOT_FOUND" for w in state.warnings)
    # 没有牌河可移除，副露 +3、暗手 -2，牌墙相应 -1，总数仍守恒
    assert state.hand_counts["对家"] == 11
    assert state.wall_remaining == 83
    assert state.conservation_report()["ok"] is True


def test_turn_order_warning_only_when_enabled(rules):
    state = GameState(rules, check_turn_order=True)
    state.apply_event(ev(1, "下家", "draw", "1万"))
    assert any(w["code"] == "TURN_ORDER" for w in state.warnings)
    normal = GameState(rules)
    normal.apply_event(ev(1, "下家", "draw", "1万"))
    assert not any(w["code"] == "TURN_ORDER" for w in normal.warnings)


def test_demo_game_replays_without_warnings(demo_doc):
    diag = demo_doc.diagnostics()
    assert diag["errors"] == []
    state = diag["state"]
    assert len(state.applied_event_ids) == 60
    assert state.warnings == []
    assert state.status == "finished"
    assert state.result["winner"] == "我"
    assert state.result["type"] == "zimo"
    assert state.result["tile"] == "东风"
    assert state.wall_remaining == 55
    assert state.hand_counts == {"我": 14, "下家": 13, "对家": 7, "上家": 13}
    assert state.conservation_report()["ok"] is True
    # 对家碰了 9条：牌河里不应再有被碰走的那张
    assert state.discards["下家"].count("9条") == 0
    assert state.melds["对家"][0]["type"] == "peng"
    assert state.melds["对家"][1]["type"] == "an_gang"
    assert state.melds["对家"][1]["concealed"] is True


def test_replay_is_deterministic_and_resets(rules):
    events = [ev(1, "我", "discard", "1万"), ev(2, "下家", "draw", "2万")]
    state = GameState(rules)
    state.apply_events(events)
    snap1 = state.snapshot()
    state.apply_events(events)
    snap2 = state.snapshot()
    assert snap1 == snap2
    # 修改事件后重新回放，状态随之变化
    changed = [ev(1, "我", "discard", "9万"), ev(2, "下家", "draw", "2万")]
    state.apply_events(changed)
    assert state.discards["我"] == ["9万"]


def test_from_events_and_event_log_input(rules):
    log = EventLog([ev(2, "下家", "draw", "2万"), ev(1, "我", "discard", "1万")])
    state = GameState.from_events(log, rules)
    assert state.discards["我"] == ["1万"]
    assert state.hand_counts["下家"] == 14
    assert state.conservation_report()["ok"] is True


def test_pass_and_unknown_actions(rules):
    state = GameState(rules)
    state.apply_events([ev(1, "我", "pass"), ev(2, "我", "unknown")])
    assert state.applied_event_ids.__len__() == 2
    assert any(w["code"] == "UNKNOWN_ACTION" for w in state.warnings)
    assert state.conservation_report()["ok"] is True


def test_next_previous_player(rules):
    state = GameState(rules)
    assert state.next_player("我") == "下家"
    assert state.next_player("上家") == "我"
    assert state.previous_player("我") == "上家"
    assert state.previous_player("下家") == "我"


def test_apply_event_type_error(rules):
    state = GameState(rules)
    with pytest.raises(TypeError):
        state.apply_event("not an event")  # type: ignore[arg-type]
