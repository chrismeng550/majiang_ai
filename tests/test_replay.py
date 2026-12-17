# -*- coding: utf-8 -*-
"""实时模拟回放（防未来泄漏）与纠错测试。"""
import pytest

from mahjong.events import Event
from mahjong.game_io import GameDocument
from mahjong.replay import ReplaySession


def test_replay_session_validation():
    with pytest.raises(ValueError):
        ReplaySession(None, start_time=-1, end_time=10)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ReplaySession(None, start_time=10, end_time=5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ReplaySession(None, start_time=0, end_time=10, speed=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ReplaySession(None, start_time=0, end_time=10, step_seconds=0)  # type: ignore[arg-type]


def test_replay_clock_controls(demo_doc):
    session = ReplaySession(demo_doc, start_time=0, end_time=120, current_time=0, speed=2.0, step_seconds=5.0)
    assert session.duration == 120
    assert session.progress == 0.0
    assert session.events_up_to() == []
    # 步进
    assert session.step() == 5.0
    assert session.step(-2.0) == 3.0
    # seek 并夹紧范围
    assert session.seek(30) == 30
    assert session.seek(999) == 120
    assert session.seek(-5) == 0
    # 播放与按真实时间推进
    session.seek(10)
    session.play()
    assert session.playing is True
    assert session.advance(real_seconds=1.0) == 12.0  # speed=2
    assert session.advance(real_seconds=2.0) == 16.0
    session.pause()
    assert session.advance(real_seconds=5.0) == 16.0  # 暂停时不推进
    # 到达结尾自动停止
    session.seek(118)
    session.play()
    assert session.advance(real_seconds=5.0) == 120.0
    assert session.playing is False
    assert session.at_end is True
    # 在结尾再次 play 会从头开始
    session.play()
    assert session.current_time == 0.0 and session.playing is True
    session.reset()
    assert session.current_time == 0.0 and session.playing is False


def test_replay_hides_future_events(demo_doc):
    session = ReplaySession(demo_doc, start_time=0, end_time=120, current_time=10)
    visible = session.events_up_to()
    assert len(visible) == 5
    assert [e.timestamp for e in visible] == [2.0, 4.0, 6.0, 8.0, 10.0]
    assert session.future_events_count() == 55
    state = session.state_at_current()
    assert len(state.applied_event_ids) == 5
    assert state.wall_remaining == 82
    assert state.hand_counts == {"我": 13, "下家": 13, "对家": 11, "上家": 13}
    assert state.discards["下家"] == []
    assert state.melds["对家"][0]["type"] == "peng"
    assert state.conservation_report()["ok"] is True
    # 推进到结尾后看到全部事件
    session.seek(120)
    assert len(session.events_up_to()) == 60
    assert session.future_events_count() == 0
    final_state = session.state_at_current()
    assert final_state.status == "finished"
    assert final_state.wall_remaining == 55


def test_replay_boundary_inclusive(demo_doc):
    session = ReplaySession(demo_doc, start_time=0, end_time=120, current_time=2.0)
    assert len(session.events_up_to()) == 1
    session.seek(1.999)
    assert len(session.events_up_to()) == 0


def test_replay_skips_unconfirmed_events_in_state(demo_doc):
    doc = GameDocument.create_new(demo_doc.rules_snapshot)
    doc.add_event(Event(5.0, "我", "discard", "1万", confirmed=False))
    doc.add_event(Event(10.0, "下家", "discard", "2万", confirmed=True))
    session = ReplaySession(doc, start_time=0, end_time=20, current_time=7.0)
    assert len(session.events_up_to()) == 1  # 未确认事件仍在时间线上可见
    state = session.state_at_current()
    assert state.discards["我"] == []  # 但不进入状态
    assert state.skipped_unconfirmed == 1
    session.seek(12.0)
    state = session.state_at_current()
    assert state.discards["下家"] == ["2万"]


def test_replay_correction_changes_future_state(demo_doc):
    session = ReplaySession(demo_doc, start_time=0, end_time=30, current_time=5.0)
    before = session.state_at_current()
    assert before.discards["我"] == ["东风"]
    first_discard = [e for e in session.events_up_to() if e.action == "discard" and e.player == "我"][0]
    # 把第一次出牌从东风改成西风，并写明纠错原因
    updated = session.correct_event(first_discard.event_id, reason="画面看错，应为西风", tile="西风")
    assert updated.tile == "西风"
    assert len(demo_doc.corrections) == 1
    record = demo_doc.corrections[0]
    assert record["before"]["tile"] == "东风"
    assert record["after"]["tile"] == "西风"
    assert record["reason"] == "画面看错，应为西风"
    assert record["frame_index"] == first_discard.frame_index
    after = session.state_at_current()
    assert after.discards["我"] == ["西风"]
    assert after.conservation_report()["ok"] is True
    # 纠错记录按时间切片可见
    assert len(session.corrections_up_to()) == 1
    assert session.corrections_up_to(timestamp=1.0) == []


def test_replay_delete_event_with_correction(demo_doc):
    session = ReplaySession(demo_doc, start_time=0, end_time=30, current_time=5.0)
    event = session.events_up_to()[0]
    assert session.delete_event(event.event_id, reason="重复录入") is True
    assert len(demo_doc.events) == 59
    assert len(demo_doc.corrections) == 1
    assert demo_doc.corrections[0]["action"] == "delete"
    assert demo_doc.corrections[0]["after"] is None
    state = session.state_at_current()
    # 删除了“我摸东风”，但保留了“我出东风”，因此暗手少 1 张、牌河多 1 张，总数仍守恒
    assert state.hand_counts["我"] == 12
    assert state.discards["我"] == ["东风"]
    assert state.conservation_report()["ok"] is True
    assert session.delete_event("not-exist") is False


def test_replay_summary_is_json_serializable(demo_doc):
    import json

    session = ReplaySession(demo_doc, start_time=0, end_time=120, current_time=10)
    summary = session.summary()
    json.dumps(summary, ensure_ascii=False)
    assert summary["visible_events"] == 5
    assert summary["future_events_hidden"] == 55
    assert summary["state"]["conservation"]["ok"] is True


def test_replay_invalid_seek(demo_doc):
    session = ReplaySession(demo_doc, start_time=0, end_time=10)
    with pytest.raises(ValueError):
        session.seek("abc")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        session.seek(float("nan"))
