# -*- coding: utf-8 -*-
"""死牌视图稳定性修复单测：空账本不突然换源；横幅/toast 不再把旧末尾牌冒充新识别。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mahjong.glasses import build_glasses_view  # noqa: E402
import mahjong.glasses_page as GP  # noqa: E402


from tests.test_glasses import _session_with_rules, _meta


def _view_with(table_rows, hist_rows):
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)
    auto = {
        "ok": True, "t": 10.0, "status": "running",
        "hand_tiles": [], "hand": [], "hand_conf": 0.0,
        "table": table_rows, "table_history": hist_rows,
        "table_by_zone": {}, "melds": [], "n_dets": len(table_rows),
        "frame_w": 1920, "frame_h": 1080, "turn": {},
    }
    return build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(10.0), [], 10.0, meta,
        auto_result=auto, owner_enabled=False,
    )

def test_empty_table_history_does_not_switch_to_auto_table(monkeypatch):
    monkeypatch.delenv("MAHJONG_RIVER_SRC_NO_EMPTY_FALLBACK", raising=False)
    t_rows = [{"tile": "9筒", "box": [900, 340, 1000, 410], "track_id": 7, "confirmed": True}]
    v = _view_with(t_rows, [])
    assert v["rivers"]["未归属"]["ordered"] == [], "table_history 存在但为空时不得退回当前可见帧 auto_table"


def test_empty_fallback_can_be_restored_by_env(monkeypatch):
    monkeypatch.setenv("MAHJONG_RIVER_SRC_NO_EMPTY_FALLBACK", "0")
    t_rows = [{"tile": "9筒", "box": [900, 340, 1000, 410], "track_id": 7, "confirmed": True}]
    v = _view_with(t_rows, [])
    assert [x["tile"] for x in v["rivers"]["未归属"]["ordered"]] == ["9筒"]


def test_banner_and_toast_only_claim_new_track(monkeypatch):
    src = GP.render_glasses_page("sid_test", {})
    assert "function trackUnownedNew(unOrd, riverEpoch)" in src
    assert "无新增" in src
    # 旧的“每帧取末尾牌写识别到”模板已移除
    assert "latest = '识别到 ' + (ul.tile || '?')" not in src
    assert "title = '识别到 <b>' + esc(unLast.tile || '?')" not in src
