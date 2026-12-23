# -*- coding: utf-8 -*-
"""实时识别三项体验修复的回归测试（碰撞重复计牌去重、HandLock 无观测保持、重锁张数自适应）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.table_memory import HandLock, TableMemory  # noqa: E402

HAND13 = ["1筒", "2筒", "5筒", "5筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "发财"]


def _rows(tiles, conf=0.95):
    return [{"tile": t, "conf": conf, "box": [100 + i * 110, 640, 220 + i * 110, 850]}
            for i, t in enumerate(tiles)]


def _mem(**kw):
    copies = {"西风": 4, "9万": 4, "发财": 4}
    m = TableMemory(copies, live_tracking=True, min_hits=2, lock_min_hits=2, **kw)
    m._deal_t = 0.5  # 标记已发牌，否则 _is_predeal 把轨迹都当“开局旧物”过滤出 history_rows
    return m


def _put_track(mem, tile, x, y, *, collision=False, seq=None):
    tr = mem._new_track(1.0, {"tile": tile, "box": [x, y, x + 100, y + 50], "conf": 0.9})
    tr.predeal = False
    tr.label = tile
    tr.confirmed = True
    tr.hits = 5
    tr.collision = collision
    if seq is not None:
        tr.seq = seq
    return tr


# ---------------------------------------------------------------- 历史去重（碰撞重复计牌）

def test_history_rows_merges_duplicate_near_tracks():
    m = _mem()
    a = _put_track(m, "西风", 400, 400)
    b = _put_track(m, "西风", 440, 410, collision=True, seq=a.seq + 1)   # 中心距约0.3~0.4张，碰撞中
    m._last_t = 2.0
    rows = m.history_rows()
    assert len(rows) == 1, rows
    assert rows[0]["track_id"] == a.track_id, "应保留非碰撞的那条"


def test_history_rows_keeps_distinct_far_discards():
    """两张真的同名出牌、位置分开且不处于碰撞 → 都要保留。"""
    m = _mem()
    _put_track(m, "西风", 300, 300)
    _put_track(m, "西风", 800, 300)
    _put_track(m, "西风", 300, 700)
    m._last_t = 2.0
    assert len(m.history_rows()) == 3


def test_history_rows_keeps_two_stable_close_discards():
    """两条都稳定（非碰撞/未移动）且位置不重叠的同名牌：阈值内才合并，间距正常时不合并。"""
    m = _mem()
    a = _put_track(m, "9万", 300, 300)                    # w=100,h=50
    b = _put_track(m, "9万", 470, 300, seq=a.seq + 1)      # 中心距 170px = 1.7 倍框宽 → tile_distance>1
    m._last_t = 2.0
    rows = m.history_rows()
    assert len(rows) == 2, [r["track_id"] for r in rows]


def test_history_dedup_can_be_disabled():
    m = _mem(hist_dedup=False)
    a = _put_track(m, "西风", 400, 400)
    _put_track(m, "西风", 410, 405, seq=a.seq + 1)
    m._last_t = 2.0
    assert len(m.history_rows()) == 2


# ---------------------------------------------------------------- HandLock 无观测与自适应重锁

def test_hand_lock_none_observation_keeps_relock_streak():
    """skip_hand 帧（rows=None）保持重锁计数；插入 None 后第 3 次一致观测仍能重锁。"""
    lock = HandLock(lock_frames=2, min_tiles=10, min_conf=0.55)
    lock.reset(HAND13, locked_t=10.0)
    other = list(HAND13)
    other[-1] = "7筒"
    for t in (20.0, 21.0):
        assert lock.update(t, _rows(other))["relocked"] is not True
    # 插入 3 个 skip_hand 帧（None）→ 计数应保持为 2
    for t in (22.0, 23.0, 24.0):
        r = lock.update(t, None)
        assert r["tiles"] == HAND13 and r["locked"] is True
    # 第 3 次完整一致观测 → 立即重锁
    r = lock.update(25.0, _rows(other))
    assert r.get("relocked") is True and lock.tiles == other, (r, lock.tiles)

    # 传一帧"与锁定一致的旧手牌"才会清零重锁计数（防抖动契约保持不变）
    lock3 = HandLock(lock_frames=2, min_tiles=10, min_conf=0.55)
    lock3.reset(HAND13, locked_t=10.0)
    lock3.update(20.0, _rows(other))
    lock3.update(21.0, _rows(other))
    lock3.update(22.0, _rows(HAND13))
    r3 = lock3.update(23.0, _rows(other))
    assert r3.get("relocked") is not True and lock3.tiles == HAND13


def test_hand_lock_relock_min_count_adapts_after_meld():
    """锁定 13 张、副露后实际手牌 8 张：重锁张数门槛不应卡在 min_tiles=10。"""
    lock = HandLock(lock_frames=2, min_tiles=10, min_conf=0.55)
    lock.reset(HAND13, locked_t=10.0)
    eight = ["1筒", "2筒", "2万", "4万", "5条", "8万", "白板", "发财"]
    for t in (11.0, 12.0):
        r = lock.update(t, _rows(eight, 0.95))
        assert r["relocked"] is not True
    r = lock.update(13.0, _rows(eight, 0.95))
    assert r["relocked"] is True and r["tiles"] == eight, r
