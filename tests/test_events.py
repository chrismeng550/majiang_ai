# -*- coding: utf-8 -*-
"""事件数据模型与事件日志测试。"""
import json

import pytest

from mahjong.events import ACTIONS, Event, EventLog


def test_legacy_positional_constructor():
    e = Event(1.0, "下家", "discard", "1万", 0.9)
    assert e.timestamp == 1.0
    assert e.player == "下家"
    assert e.action == "discard"
    assert e.tile == "1万"
    assert e.confidence == 0.9
    assert e.tiles == ["1万"]
    assert e.confirmed is True
    assert e.source == "manual"
    assert e.event_id and e.seq is None


def test_tiles_normalization_and_aliases():
    e = Event(1, "下家", "chi", "一万", tiles=["一万", "二万", "三万"])
    assert e.tile == "1万"
    assert e.tiles == ["1万", "2万", "3万"]
    e2 = Event(1, "下家", "peng", "九条", tiles=["九条"] * 3)
    assert e2.tiles == ["9条", "9条", "9条"]


def test_tile_must_be_in_tiles():
    with pytest.raises(ValueError, match="必须包含在 tiles"):
        Event(1, "下家", "chi", "4万", tiles=["1万", "2万", "3万"])


def test_single_tile_action_rejects_multiple_tiles():
    with pytest.raises(ValueError, match="只能涉及一张牌"):
        Event(1, "下家", "discard", "1万", tiles=["1万", "2万"])


def test_meld_requires_tiles():
    with pytest.raises(ValueError, match="需要填写牌张"):
        Event(1, "下家", "peng", None, tiles=[])


def test_single_tile_action_requires_tile():
    with pytest.raises(ValueError, match="需要填写一张牌"):
        Event(1, "下家", "discard", None)


def test_pass_and_unknown_allow_no_tile():
    assert Event(1, "我", "pass").tile is None
    assert Event(1, "我", "unknown").tile is None
    assert Event(1, "我", "pass", "东风").tiles == ["东风"]


@pytest.mark.parametrize("kwargs, expected", [
    ({"timestamp": -1}, "非负"),
    ({"timestamp": float("nan")}, "非负有限"),
    ({"timestamp": float("inf")}, "非负有限"),
    ({"player": "上上家"}, "未知玩家"),
    ({"action": "fly"}, "未知动作"),
    ({"confidence": 1.1}, "置信度"),
    ({"confidence": -0.1}, "置信度"),
    ({"confidence": float("nan")}, "置信度"),
    ({"source": "magic"}, "未知事件来源"),
    ({"bbox": [1, 2, 3]}, "bbox"),
    ({"bbox": [1, 2, 3, float("nan")]}, "bbox"),
    ({"frame_index": -1}, "frame_index"),
    ({"hand_index": 0}, "hand_index"),
    ({"seq": -1}, "seq"),
])
def test_event_validation_errors(kwargs, expected):
    base = dict(timestamp=1, player="我", action="discard", tile="1万")
    base.update(kwargs)
    with pytest.raises(ValueError, match=expected):
        Event(**base)


def test_from_player_validation():
    with pytest.raises(ValueError, match="来源玩家未知"):
        Event(1, "下家", "peng", "9条", tiles=["9条"] * 3, from_player="旁家")
    with pytest.raises(ValueError, match="不能与动作执行者相同"):
        Event(1, "下家", "peng", "9条", tiles=["9条"] * 3, from_player="下家")
    e = Event(1, "下家", "peng", "9条", tiles=["9条"] * 3, from_player="我")
    assert e.from_player == "我"


def test_tiles_cannot_be_string():
    with pytest.raises(ValueError, match="必须是牌名列表"):
        Event(1, "下家", "chi", "1万", tiles="1万2万3万")


def test_to_dict_and_roundtrip():
    e = Event(
        timestamp=12.5, player="对家", action="peng", tile="9条",
        tiles=["9条", "9条", "9条"], confidence=0.88, note="测试",
        frame_index=42, frame_path="data/frames/a.jpg", bbox=[1, 2, 3, 4],
        source="vision", confirmed=False, from_player="下家", hand_index=2, seq=7,
    )
    data = e.to_dict()
    assert data["action_label"] == "碰"
    assert data["tiles"] == ["9条", "9条", "9条"]
    restored = Event.from_dict(data)
    assert restored.to_dict() == data
    json.dumps(data, ensure_ascii=False)


def test_from_dict_legacy_missing_fields():
    legacy = {"timestamp": 3, "player": "我", "action": "discard", "tile": "1万", "confidence": 0.7, "note": "旧数据"}
    e = Event.from_dict(legacy)
    assert e.tiles == ["1万"]
    assert e.confirmed is True
    assert e.source == "manual"
    assert e.event_id


def test_from_dict_errors():
    with pytest.raises(ValueError, match="JSON 对象"):
        Event.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="缺少必需字段"):
        Event.from_dict({"timestamp": 1, "player": "我"})
    with pytest.raises(ValueError):
        Event.from_dict({"timestamp": 1, "player": "我", "action": "discard", "tile": "不存在"})


def test_with_updates_preserves_id():
    e = Event(1, "下家", "discard", "1万", seq=3)
    updated = e.with_updates(tile="2万", confirmed=False)
    assert updated.event_id == e.event_id
    assert updated.tile == "2万"
    assert updated.tiles == ["2万"]
    assert updated.seq == 3
    assert e.tile == "1万"  # 原对象不变
    with pytest.raises(ValueError, match="不允许修改事件 ID"):
        e.with_updates(event_id="another")


def test_describe_and_action_label():
    e = Event(1.25, "对家", "peng", "9条", tiles=["9条"] * 3, from_player="下家")
    text = e.describe()
    assert "对家" in text and "碰" in text and "来自下家" in text
    assert e.is_meld and not e.is_win and e.is_public
    an_gang = Event(1, "对家", "an_gang", "5筒", tiles=["5筒"] * 4)
    assert an_gang.is_meld and not an_gang.is_public


def test_actions_constant_includes_legacy_and_new():
    for action in ("draw", "discard", "chi", "peng", "ming_gang", "an_gang", "bu_gang",
                   "gang", "flower", "hu", "zimo", "dianpao", "pass", "unknown"):
        assert action in ACTIONS


# ---------------------------------------------------------------------------
# EventLog
# ---------------------------------------------------------------------------

def test_event_log_sorts_by_timestamp_then_seq():
    log = EventLog()
    log.add(Event(5, "我", "discard", "1万"))
    log.add(Event(2, "下家", "discard", "2万"))
    log.add(Event(2, "对家", "discard", "3万"))
    assert [(e.timestamp, e.player) for e in log.events] == [(2, "下家"), (2, "对家"), (5, "我")]
    # seq 记录的是录入顺序：t=5 的事件先录入，所以 seq=1，但在时间线上排最后
    assert [e.seq for e in log.events] == [2, 3, 1]


def test_event_log_duplicate_id_rejected():
    log = EventLog()
    e = Event(1, "我", "discard", "1万", event_id="fixed")
    log.add(e)
    with pytest.raises(ValueError, match="事件 ID 重复"):
        log.add(Event(2, "下家", "discard", "2万", event_id="fixed"))


def test_event_log_update_remove_undo():
    log = EventLog()
    e1 = log.add(Event(1, "我", "discard", "1万"))
    e2 = log.add(Event(2, "下家", "discard", "2万"))
    e3 = log.add(Event(0.5, "对家", "discard", "3万"))  # 时间更早，但最后录入
    assert [e.tile for e in log.events] == ["3万", "1万", "2万"]
    updated = log.update(e1.event_id, tile="9万")
    assert updated.tile == "9万"
    assert log.get(e1.event_id).tile == "9万"
    assert log.remove(e2.event_id) is True
    assert log.remove("not-exist") is False
    # undo 撤销最后录入的 e3（seq 最大），即使它的时间最早
    removed = log.undo()
    assert removed is not None and removed.event_id == e3.event_id
    assert len(log) == 1
    assert log.undo() is not None
    assert log.undo() is None
    with pytest.raises(KeyError):
        log.update("missing", tile="1万")


def test_event_log_json_roundtrip():
    log = EventLog([
        Event(3, "对家", "peng", "9条", tiles=["9条"] * 3, from_player="下家", seq=2),
        Event(1, "我", "discard", "1万", seq=1, confirmed=False),
    ])
    text = log.to_json()
    restored = EventLog.from_json(text)
    assert restored.to_dicts() == log.to_dicts()
    assert len(restored.confirmed_events()) == 1
    assert len(restored.pending_events()) == 1


def test_event_log_from_dicts_repairs_missing_or_duplicate_seq():
    items = [
        {"timestamp": 2, "player": "我", "action": "discard", "tile": "1万", "seq": 1},
        {"timestamp": 1, "player": "下家", "action": "discard", "tile": "2万", "seq": 1},
        {"timestamp": 3, "player": "对家", "action": "discard", "tile": "3万"},
    ]
    log = EventLog.from_dicts(items)
    seqs = [e.seq for e in log.events]
    assert len(seqs) == len(set(seqs))
    assert [e.timestamp for e in log.events] == [1, 2, 3]


def test_event_log_from_json_errors():
    with pytest.raises(ValueError, match="顶层必须是数组"):
        EventLog.from_json('{"a": 1}')
    with pytest.raises(json.JSONDecodeError):
        EventLog.from_json("not json")


def test_event_log_clear_and_iteration():
    log = EventLog([Event(1, "我", "discard", "1万")])
    assert len(list(iter(log))) == 1
    log.clear()
    assert len(log) == 0
    assert "EventLog" in repr(log)
