# -*- coding: utf-8 -*-
"""主线 r7：hist_dedup 实时稳定保护（不合并两条都在画面且稳定的同名轨迹）单测。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.table_memory import ACTIVE, OCCLUDED, TableMemory, TileTrack  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402


def _mem(env_val=None):
    saved = os.environ.get("MAHJONG_HIST_DEDUP_LIVE_GUARD")
    if env_val is None:
        os.environ.pop("MAHJONG_HIST_DEDUP_LIVE_GUARD", None)
    else:
        os.environ["MAHJONG_HIST_DEDUP_LIVE_GUARD"] = env_val
    try:
        return TableMemory({str(t): 4 for t in BASIC_TILE_NAMES},
                           turn_order=("我", "下家", "对家", "上家"), ownership=False)
    finally:
        if saved is None:
            os.environ.pop("MAHJONG_HIST_DEDUP_LIVE_GUARD", None)
        else:
            os.environ["MAHJONG_HIST_DEDUP_LIVE_GUARD"] = saved


def _tr(tid, label, x, y=300.0, seq=1, state=ACTIVE, misses=0, hits=8, collision=False, moving=False):
    w = 100.0
    box = [x, y, x + w, y + 55.0]
    tr = TileTrack(tid, seq, box, "下家", 10.0, box, 10.5)
    tr.label = label
    tr.label_source = "auto"
    tr.confirmed = True
    tr.decided = True
    tr.state = state
    tr.hits = hits
    tr.misses = misses
    tr.collision = collision
    tr.moving = moving
    return tr


def test_guard_default_on_and_env_off():
    assert _mem(None).hist_dedup_live_guard is True
    assert _mem("1").hist_dedup_live_guard is True
    assert _mem("0").hist_dedup_live_guard is False
    assert _mem("false").hist_dedup_live_guard is False


def test_two_live_stable_same_tile_are_not_merged():
    m = _mem("1")
    a = _tr(1, "西风", 900.0, seq=1)
    b = _tr(2, "西风", 940.0, seq=2)   # 中心距 40px < 0.72*100 → 旧逻辑会合并
    kept = m._dedup_history_positions([a, b])
    assert {t.track_id for t in kept} == {1, 2}


def test_env_off_restores_old_merge():
    m = _mem("0")
    a = _tr(1, "西风", 900.0, seq=1)
    b = _tr(2, "西风", 940.0, seq=2)
    kept = m._dedup_history_positions([a, b])
    assert len(kept) == 1


def test_active_and_occluded_same_tile_still_merged():
    m = _mem("1")
    a = _tr(1, "北风", 900.0, seq=1, misses=0)
    b = _tr(2, "北风", 945.0, seq=2, state=OCCLUDED, misses=6)  # 遮挡幽灵 → 仍合并
    kept = m._dedup_history_positions([a, b])
    assert len(kept) == 1 and kept[0].track_id == 1


def test_active_and_collision_same_tile_still_merged():
    m = _mem("1")
    a = _tr(1, "北风", 900.0, seq=1)
    b = _tr(2, "北风", 940.0, seq=2, collision=True)  # 碰撞拆出的重复 → 仍合并
    kept = m._dedup_history_positions([a, b])
    assert len(kept) == 1 and kept[0].track_id == 1


def test_different_labels_never_merged():
    m = _mem("1")
    a = _tr(1, "西风", 900.0, seq=1)
    b = _tr(2, "北风", 940.0, seq=2)
    kept = m._dedup_history_positions([a, b])
    assert len(kept) == 2


def test_history_rows_keeps_both_live_tiles():
    m = _mem("1")
    m._mark_deal(9.0, sticky=False)
    a = _tr(1, "西风", 900.0, seq=1)
    b = _tr(2, "西风", 940.0, seq=2)
    for tr in (a, b):
        m._tracks[tr.track_id] = tr
        m._last_t = 10.5
    rows = m.history_rows()
    assert sorted(r["track_id"] for r in rows) == [1, 2]


if __name__ == "__main__":  # pragma: no cover
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
