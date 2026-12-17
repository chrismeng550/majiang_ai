# -*- coding: utf-8 -*-
"""标准牌局 JSON（mahjong_game/v1）读写与校验测试。"""
import json

import pytest

from mahjong.errors import GameFormatError
from mahjong.events import Event
from mahjong.game_io import FORMAT_VERSION, GAME_SCHEMA, GameDocument


def test_demo_document_valid(demo_doc):
    assert demo_doc.schema == GAME_SCHEMA
    assert demo_doc.validate() == []
    summary = demo_doc.summary()
    assert summary["events_total"] == 60
    assert summary["events_applied"] == 60
    assert summary["status"] == "finished"
    assert summary["wall_remaining"] == 55
    assert summary["conservation_ok"] is True
    assert summary["errors"] == []


def test_document_roundtrip_save_load(tmp_path, demo_doc):
    path = tmp_path / "demo.json"
    demo_doc.save(path, touch=False)
    loaded = GameDocument.load(path)
    assert loaded.to_dict() == demo_doc.to_dict()
    assert loaded.game_id == "demo_game_001"
    assert len(loaded.events) == 60
    assert loaded.validate() == []


def test_document_json_roundtrip(demo_doc):
    text = demo_doc.to_json()
    data = json.loads(text)
    assert data["schema"] == GAME_SCHEMA
    assert data["format_version"] == FORMAT_VERSION
    loaded = GameDocument.from_json(text)
    assert loaded.to_dict() == demo_doc.to_dict()


def test_create_new_defaults(rules):
    doc = GameDocument.create_new(rules)
    assert doc.schema == GAME_SCHEMA
    assert doc.events == []
    assert doc.setup["dealer"] == "我"
    assert doc.setup["initial_hand_size"] == 13
    assert doc.video["rotation"] == 0
    assert doc.validate() == []
    assert doc.summary()["wall_remaining"] == 84


def test_from_dict_rejects_bad_format():
    with pytest.raises(GameFormatError, match="顶层必须是对象"):
        GameDocument.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(GameFormatError, match="不支持的牌局格式"):
        GameDocument.from_dict({"schema": "other/v1"})
    with pytest.raises(GameFormatError, match="缺少 rules_snapshot"):
        GameDocument.from_dict({"schema": GAME_SCHEMA})
    with pytest.raises(GameFormatError, match="events 必须是数组"):
        GameDocument.from_dict({"schema": GAME_SCHEMA, "rules_snapshot": {}, "events": {}})
    with pytest.raises(GameFormatError, match="事件数据格式错误"):
        GameDocument.from_dict({
            "schema": GAME_SCHEMA,
            "rules_snapshot": {},
            "events": [{"timestamp": 1, "player": "我", "action": "fly"}],
        })
    with pytest.raises(GameFormatError, match="rules_snapshot 无效"):
        GameDocument.from_dict({
            "schema": GAME_SCHEMA,
            "rules_snapshot": {"name": "不完整规则"},
            "events": [],
        })


def test_from_json_and_load_errors(tmp_path):
    with pytest.raises(GameFormatError, match="解析失败"):
        GameDocument.from_json("{bad json")
    with pytest.raises(GameFormatError, match="不存在"):
        GameDocument.load(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(GameFormatError):
        GameDocument.load(bad)


def test_validate_catches_invalid_event(rules):
    doc = GameDocument.create_new(rules)
    # 结构上 Event 允许单张吃牌，但规则校验应报错
    doc.add_event(Event(1, "下家", "chi", "1万"))
    errors = doc.validate()
    assert any("完整 3 张" in err for err in errors)
    assert doc.summary()["errors"]


def test_validate_catches_conservation_overflow(rules):
    doc = GameDocument.create_new(rules)
    for idx, player in enumerate(["我", "下家", "对家", "上家", "我"], start=1):
        doc.add_event(Event(idx, player, "discard", "1万"))
    errors = doc.validate()
    assert any("牌张数量不守恒" in err for err in errors)
    diag = doc.diagnostics()
    assert diag["conservation"]["ok"] is False
    assert diag["conservation"]["tile_overflows"] == {"1万": 5}


def test_unconfirmed_event_is_valid_but_skipped_in_state(rules):
    doc = GameDocument.create_new(rules)
    doc.add_event(Event(1, "我", "discard", "1万", confirmed=False))
    assert doc.validate() == []
    diag = doc.diagnostics()
    assert diag["skipped_unconfirmed"] == 1
    assert diag["state"].discards["我"] == []
    assert diag["conservation"]["ok"] is True


def test_event_management_methods(rules):
    doc = GameDocument.create_new(rules)
    e1 = doc.add_event(Event(5, "我", "discard", "1万"))
    e2 = doc.add_event(Event(2, "下家", "discard", "2万"))
    e3 = doc.add_event(Event(3, "对家", "discard", "3万"))
    assert [e.timestamp for e in doc.events] == [2, 3, 5]
    assert doc.get_event(e1.event_id).tile == "1万"
    updated = doc.update_event(e1.event_id, tile="9万")
    assert updated.tile == "9万" and updated.tiles == ["9万"]
    with pytest.raises(KeyError):
        doc.update_event("missing", tile="1万")
    with pytest.raises(ValueError, match="事件 ID 重复"):
        doc.add_event(Event(6, "上家", "discard", "4万", event_id=e2.event_id))
    # undo 撤销最后录入（seq 最大）的 e3
    removed = doc.undo_last_added()
    assert removed is not None and removed.event_id == e3.event_id
    assert doc.remove_event(e2.event_id) is True
    assert doc.remove_event("missing") is False
    assert len(doc.events) == 1
    doc.undo_last_added()
    assert doc.undo_last_added() is None


def test_csv_export(demo_doc):
    text = demo_doc.to_csv_text()
    lines = text.strip().splitlines()
    assert lines[0].startswith("event_id,seq,timestamp,player,action,action_label")
    assert len(lines) == 61
    assert "peng" in text and "an_gang" in text and "zimo" in text
    data = demo_doc.to_csv_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    assert demo_doc.to_csv_bytes(with_bom=False)[:4] == b"even"


def test_setup_override_dealer_extra_tile(rules):
    doc = GameDocument.create_new(rules, setup={"dealer": "对家", "dealer_initial_extra_tile": True})
    state = doc.replay_state()
    assert state.dealer == "对家"
    assert state.hand_counts["对家"] == 14
    assert state.wall_remaining == 136 - 53
    assert doc.validate() == []


def test_replay_state_with_rules_override(rules, rules_144):
    doc = GameDocument.create_new(rules)
    state = doc.replay_state(rules=rules_144)
    assert state.total_tiles == 144
    assert state.wall_remaining == 144 - 52


def test_metadata_and_notes_roundtrip(tmp_path, rules):
    doc = GameDocument.create_new(rules, notes="测试备注", video={"path": "a.mp4", "fps": 30.0})
    doc.metadata = {"operator": "tester", "synthetic": False}
    path = tmp_path / "game.json"
    doc.save(path, touch=False)
    loaded = GameDocument.load(path)
    assert loaded.notes == "测试备注"
    assert loaded.metadata == {"operator": "tester", "synthetic": False}
    assert loaded.video["path"] == "a.mp4"


def test_correction_log_roundtrip(tmp_path, rules):
    doc = GameDocument.create_new(rules)
    event = doc.add_event(Event(5.0, "下家", "discard", "1万", note="原始"))
    corrected = doc.correct_event(event.event_id, reason="牌面应为 2万", tile="2万", note="已纠错")
    assert corrected.tile == "2万" and corrected.tiles == ["2万"]
    assert len(doc.corrections) == 1
    record = doc.corrections[0]
    assert record["event_id"] == event.event_id
    assert record["action"] == "update"
    assert record["before"]["tile"] == "1万"
    assert record["after"]["tile"] == "2万"
    assert record["reason"] == "牌面应为 2万"
    assert doc.summary()["corrections_total"] == 1

    path = tmp_path / "corrected.json"
    doc.save(path, touch=False)
    loaded = GameDocument.load(path)
    assert loaded.corrections == doc.corrections
    assert loaded.get_event(event.event_id).tile == "2万"
    assert loaded.validate() == []

    # 删除事件也进入纠错日志
    assert loaded.delete_event(event.event_id, reason="重复事件") is True
    assert loaded.events == []
    assert loaded.corrections[-1]["action"] == "delete"
    assert loaded.corrections[-1]["after"] is None
    assert loaded.delete_event("missing") is False


def test_from_dict_rejects_bad_corrections(rules):
    data = GameDocument.create_new(rules).to_dict()
    data["corrections"] = {"bad": "not list"}
    with pytest.raises(GameFormatError, match="corrections 必须是数组"):
        GameDocument.from_dict(data)
    data["corrections"] = ["not object"]
    with pytest.raises(GameFormatError, match="corrections\\[0\\] 必须是对象"):
        GameDocument.from_dict(data)
    # 旧文档没有 corrections 字段时应兼容
    data = GameDocument.create_new(rules).to_dict()
    data.pop("corrections")
    loaded = GameDocument.from_dict(data)
    assert loaded.corrections == []
