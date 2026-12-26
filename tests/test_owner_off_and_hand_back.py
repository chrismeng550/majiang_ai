# -*- coding: utf-8 -*-
"""主线 r8 回归：归属关闭未归属丢标记行 / 横幅假归属文案 / 手牌绿背门。"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.glasses import UNOWNED_ZONE, build_glasses_view, load_ruleset_config  # noqa: E402
from mahjong.live import LiveAnalysisSession, SYNC_MODE  # noqa: E402
import mahjong.vision_auto as V  # noqa: E402
from mahjong.game_io import GameDocument  # noqa: E402
from mahjong.events import Event  # noqa: E402


def _row(tile, i, marked=False):
    return {
        "tile": tile, "conf": 0.95, "share": 1.0, "uncertain": False,
        "box": [100 + 60 * i, 300, 170 + 60 * i, 410], "zone": "", "zone_source": "mark" if marked else "det",
        "zone_uncertain": False, "owner_unknown": True, "confirmed": True,
        "marked": marked, "predeal": False, "claimed": False, "meld": False, "meld_id": None,
        "first_t": 1.0 + i, "seq": i + 1, "track_id": i + 1, "locked": True, "settled": True,
        "tentative": False, "occluded": False, "user": False, "corrected": False,
        "event_id": None, "owner_conf": 0.0, "event_status": "pending",
    }


def _view(rows, owner_enabled, t=10.0, doc=None):
    rules = load_ruleset_config("hainan_mahjong")
    if doc is None:
        doc = GameDocument.create_new(rules, notes="test")
        doc.add_event(Event(5.0, "上家", "discard", "北风", confirmed=True))
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="tiny.mp4")
    meta = {
        "session_id": "s", "video_name": "tiny.mp4", "start_time": 0.0, "end_time": 60.0,
        "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136, "tile_set": "basic_136",
                 "tiles": list(rules.get("tiles") or [])},
    }
    auto = {"ok": True, "t": t, "hand_tiles": [], "hand": [], "table": rows,
            "table_history": rows, "turn": {}, "melds": [], "table_tracks": rows}
    return build_glasses_view(doc, rules, sess.analysis_at(t), [], t, meta,
                              auto_result=auto, owner_enabled=owner_enabled)


def test_owner_off_unowned_includes_marked_rows(monkeypatch):
    monkeypatch.delenv("MAHJONG_UNOWNED_INCLUDE_MARKED", raising=False)
    rows = [_row("西风", 0, marked=True), _row("北风", 1, marked=False), _row("1条", 2, marked=True)]
    v = _view(rows, owner_enabled=False)
    assert v["rivers"][UNOWNED_ZONE]["auto"] == ["西风", "北风", "1条"]
    assert len(v["rivers"][UNOWNED_ZONE]["ordered"]) == 3
    # 回退开关
    monkeypatch.setenv("MAHJONG_UNOWNED_INCLUDE_MARKED", "0")
    v0 = _view(rows, owner_enabled=False)
    assert v0["rivers"][UNOWNED_ZONE]["auto"] == ["北风"]


def test_owner_off_latest_event_has_no_player():
    rows = [_row("西风", 0)]
    v = _view(rows, owner_enabled=False, t=10.0)
    le = v["latest_event"]
    assert le is not None and le["player"] == "" and "上家" not in le["text"]
    # 归属开启时保持原样
    v1 = _view(rows, owner_enabled=True, t=10.0)
    assert v1["latest_event"]["player"] == "上家"


def test_hand_back_reject_drops_green_back_keeps_face():
    # 合成两张图：一张纯绿色背，一张米白牌面
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    frame[:, :200] = (30, 150, 30)      # BGR 绿
    frame[:, 200:] = (210, 215, 220)    # 米白
    rows = [{"tile": "白板", "conf": 0.99, "box": [10, 10, 190, 190]},
            {"tile": "白板", "conf": 0.95, "box": [20, 20, 180, 180], "repaired": True},
            {"tile": "5筒", "conf": 0.99, "box": [210, 10, 390, 190]}]
    kept, rej = V._hand_back_reject(frame, rows)
    # 缺口补漏（repaired=True）补出的绿背框同样丢弃，不误杀牌面行
    assert rej == 2 and [r["tile"] for r in kept] == ["5筒"]


def test_hand_back_gate_default_on(monkeypatch):
    monkeypatch.delenv("MAHJONG_HAND_BACK_GATE", raising=False)
    assert V._hand_back_gate_enabled() is True
    monkeypatch.setenv("MAHJONG_HAND_BACK_GATE", "0")
    assert V._hand_back_gate_enabled() is False
