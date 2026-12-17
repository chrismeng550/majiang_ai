# -*- coding: utf-8 -*-
"""人工标注辅助函数测试。"""
import pytest

from mahjong.annotation import (
    annotation_checklist,
    build_manual_event,
    check_event_draft,
    frame_event_fields,
    frames_in_range,
    nearest_frame,
)

MANIFEST = {
    "frames": [
        {"frame_index": 0, "timestamp": 0.0, "path": "frames/a.jpg", "filename": "a.jpg"},
        {"frame_index": 30, "timestamp": 1.0, "path": "frames/b.jpg", "filename": "b.jpg"},
        {"frame_index": 60, "timestamp": 2.0, "path": "frames/c.jpg", "filename": "c.jpg"},
    ]
}


def test_nearest_frame():
    assert nearest_frame(MANIFEST, 1.2)["filename"] == "b.jpg"
    assert nearest_frame(MANIFEST, 0.1)["filename"] == "a.jpg"
    assert nearest_frame({"frames": []}, 1.0) is None
    with pytest.raises(ValueError):
        nearest_frame(MANIFEST, "abc")  # type: ignore[arg-type]


def test_frames_in_range():
    assert [f["filename"] for f in frames_in_range(MANIFEST, 0.5, 2.0)] == ["b.jpg", "c.jpg"]
    assert frames_in_range(MANIFEST, 3.0, 4.0) == []
    with pytest.raises(ValueError):
        frames_in_range(MANIFEST, 2.0, 1.0)


def test_frame_event_fields():
    fields = frame_event_fields(MANIFEST["frames"][1])
    assert fields == {"timestamp": 1.0, "frame_index": 30, "frame_path": "frames/b.jpg"}


def test_build_manual_event_with_frame():
    event = build_manual_event(
        player="下家", action="discard", tile="1万",
        frame=MANIFEST["frames"][1], note="测试",
    )
    assert event.timestamp == 1.0
    assert event.frame_index == 30
    assert event.frame_path == "frames/b.jpg"
    assert event.source == "manual"
    assert event.confirmed is True


def test_build_manual_event_without_frame():
    event = build_manual_event(player="我", action="draw", tile="东风", timestamp=3.5)
    assert event.timestamp == 3.5
    assert event.frame_index is None
    assert event.frame_path == ""


def test_build_manual_event_meld():
    event = build_manual_event(
        player="对家", action="peng", tile="9条", tiles=["9条"] * 3,
        from_player="下家", confidence=0.8, confirmed=False,
    )
    assert event.tiles == ["9条"] * 3
    assert event.from_player == "下家"
    assert event.confirmed is False


def test_check_event_draft(rules):
    ok = build_manual_event(player="下家", action="discard", tile="1万")
    result = check_event_draft(ok, rules)
    assert result["ok"] is True and result["errors"] == []
    bad = build_manual_event(player="下家", action="chi", tile="1万")
    result = check_event_draft(bad, rules)
    assert result["ok"] is False
    assert any("完整 3 张" in e for e in result["errors"])
    low = build_manual_event(player="下家", action="discard", tile="1万", confidence=0.3, confirmed=False)
    result = check_event_draft(low, rules)
    assert result["ok"] is True
    assert any("尚未人工确认" in w for w in result["warnings"])


def test_annotation_checklist():
    items = annotation_checklist()
    assert len(items) >= 5
    assert any("完整副露" in item for item in items)
