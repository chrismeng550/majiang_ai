# -*- coding: utf-8 -*-
"""防造假铁律单测：实时识别默认零预存注入；库里有历史 marks/corrections/回放结果也不进当前视图。"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import pytest

from mahjong import learning
from mahjong.live_server import LiveServer, _ensure_table_memory, _history_preload_enabled, _saved_effective_at


FLAGS = [
    "MAHJONG_ALLOW_HISTORY_PRELOAD",
    "MAHJONG_REPLAY_HISTORY_MARKS",
    "MAHJONG_LIVE_CORRECTIONS",
    "MAHJONG_TRACK_FIX_MEMORY",
    "MAHJONG_SAVED_MODE",
    "MAHJONG_ANNOTATION_OVERRIDE",
    "MAHJONG_TILE_LEARNER_FILTER",
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in FLAGS:
        monkeypatch.delenv(k, raising=False)


def test_all_history_flags_default_off_and_master_blocks_subflags(monkeypatch):
    for k in FLAGS:
        assert _history_preload_enabled(k) is False
    # 只开分开关、不开总开关：必须仍然拒绝
    for k in FLAGS[1:]:
        monkeypatch.setenv(k, "1")
        assert _history_preload_enabled(k) is False
    monkeypatch.setenv("MAHJONG_ALLOW_HISTORY_PRELOAD", "1")
    assert _history_preload_enabled("MAHJONG_SAVED_MODE") is True


def test_history_marks_corrections_and_saved_rows_never_enter_live_session(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    video = uploads / "tiny.mp4"
    video.write_bytes(b"0" * 1024)  # 只测会话与视图逻辑，不开识别线程
    ldir = tmp_path / "learning"
    # 预置历史污染数据：未来时刻的手标、手牌纠正、已保存识别事件与手牌快照
    learning.add_mark(str(video), 5.0, "上家", "discard", tile="北风", learning_dir=ldir)
    learning.record_hand_correction(str(video), 1.0, predicted=["1万"], corrected=["9万", "9万"], learning_dir=ldir)
    monkeypatch.setenv("MAHJONG_LEARNING_DIR", str(ldir))
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games",
                        learning_dir=str(ldir))
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=10.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        # 1) 历史标记没有进文档，record.marks 为空
        assert not rec.doc.events
        assert rec.marks == ()
        # 2) auto_ignore 默认关，memory_lookup 默认 None
        assert rec.auto_ignore is False
        _ensure_table_memory(rec)
        assert rec.table_memory is not None
        assert rec.table_memory.memory_lookup is None
        # 3) 手动强行把 saved_mode 置 True 且库里有未来记录，_saved_effective_at 也必须 False
        learning.save_recognition_rows(str(video), [{"tile": "西风", "box": [100, 100, 160, 180], "confirmed": True, "zone": "对家", "first_t": 2.0}],
                                       learning_dir=ldir)
        rec.saved_mode = True
        assert _saved_effective_at(rec, 2.0) is False
        # 4) POST 开 saved_mode 被拒绝
        req = urllib.request.Request(
            f"{server.base_url}/api/glasses/{sid}/saved_mode",
            data=json.dumps({"t": 2.0, "on": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert rec.saved_mode is False
        assert body["view"]["saved_mode"] is False
        # 5) 历史手牌纠正在同秒（t=1.0）也不套到当前自动识别结果上
        rec.auto_enabled = True
        rec.auto_status = "running"
        rec.auto_result = {
            "ok": True, "t": 1.0, "status": "running",
            "hand_tiles": [], "hand": [], "hand_conf": 0.0,
            "table": [], "table_by_zone": {}, "melds": [], "n_dets": 0,
            "frame_w": 1920, "frame_h": 1080,
        }
        req2 = urllib.request.urlopen(f"{server.base_url}/api/glasses/{sid}?t=1.0", timeout=10)
        view = json.loads(req2.read().decode("utf-8"))
        assert view["own_hand"] == []
        assert view["saved_mode"] is False
    finally:
        server.stop()
