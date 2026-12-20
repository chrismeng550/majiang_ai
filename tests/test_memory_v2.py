# -*- coding: utf-8 -*-
"""牌桌记忆 v2：手来向归属、忽略轨迹过期、落定身份保护、吃碰杠识别、手牌锁定。"""
import numpy as np
import pytest

from mahjong.table_memory import HandLock, TableMemory
from mahjong.tiles import BASIC_TILE_NAMES

COPIES = {tile: 4 for tile in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]


def _det(tile, x, y=300, w=80, h=110, zone="对家", conf=0.9, **extra):
    row = {"tile": tile, "conf": conf, "box": [x, y, x + w, y + h], "zone": zone}
    row.update(extra)
    return row


def _mem(**kwargs):
    kwargs.setdefault("turn_order", ("我", "下家", "对家", "上家"))
    kwargs.setdefault("start_player", "我")
    return TableMemory(COPIES, **kwargs)


def _upd(mem, t, rows, **kw):
    kw.setdefault("hand_tiles", HAND)
    return mem.update(t, rows, **kw)


def _place(mem, rows, t0, **kw):
    _upd(mem, t0, rows, **kw)
    return _upd(mem, t0 + 1.0, rows, **kw)


# ---------------------------------------------------------------------------
# 手来向（谁的手伸进来放的）
# ---------------------------------------------------------------------------

def test_hand_origin_decides_first_discard_even_when_zone_guess_is_wrong():
    mem = _mem()
    row = _det("西风", 100, zone="对家", origin_zone="我", origin_conf=0.9, origin_side="bottom")
    out = _place(mem, [row], 1.0)
    assert out[0]["zone"] == "我" and out[0]["zone_source"] == "origin"
    assert out[0]["zone_uncertain"] is False
    assert out[0]["origin_zone"] == "我" and out[0]["origin_conf"] == 0.9
    assert mem.summary()["next_player"] == "下家"


def test_hand_origin_agrees_with_turn_and_flags_mismatch():
    mem = _mem()
    first = _place(mem, [_det("西风", 100, origin_zone="我", origin_conf=0.9)], 1.0)
    assert first[0]["zone"] == "我"
    # 轮到下家，手从右侧伸进来（下家）→ 一致，确定
    rows = [_det("西风", 100), _det("2万", 400, origin_zone="下家", origin_conf=0.9, origin_side="right")]
    out = _place(mem, rows, 3.0)
    second = [r for r in out if r["tile"] == "2万"][0]
    assert second["zone"] == "下家" and second["zone_source"] == "origin" and second["zone_uncertain"] is False
    # 轮到对家，手却从右边伸进来（下家）→ 与轮转冲突：不显示“下家打的”，标 owner_unknown 待确认
    rows.append(_det("3筒", 700, origin_zone="下家", origin_conf=0.9, origin_side="right"))
    out = _place(mem, rows, 5.0)
    third = [r for r in out if r["tile"] == "3筒"][0]
    assert third["zone"] == "" and third["zone_source"] == "origin_conflict"
    assert third["zone_uncertain"] is True and third["owner_unknown"] is True


def test_low_confidence_origin_is_ignored_and_rotation_used():
    mem = _mem()
    first = _place(mem, [_det("西风", 100, origin_zone="我", origin_conf=0.9)], 1.0)
    assert first[0]["zone"] == "我"
    rows = [_det("西风", 100), _det("2万", 400, origin_zone="对家", origin_conf=0.30)]
    out = _place(mem, rows, 3.0)
    second = [r for r in out if r["tile"] == "2万"][0]
    assert second["zone"] == "下家" and second["zone_source"] == "turn"


# ---------------------------------------------------------------------------
# 忽略过的轨迹：过期后不能再吸收新牌
# ---------------------------------------------------------------------------

def test_hidden_track_expires_and_does_not_swallow_a_new_tile():
    mem = _mem()
    out = _place(mem, [_det("9筒", 100)], 1.0)
    mem.confirm(out[0]["track_id"], hide=True)
    assert out[0]["hidden"] if "hidden" in out[0] else True
    # 很久没再看到（超过 hidden_ttl）：轨迹过期
    _upd(mem, 12.0, [])
    # 之后在它旁边 0.6 张牌处出现一张真牌：不能被旧的忽略轨迹吃掉
    new_rows = [_det("西风", 150)]
    out = _place(mem, new_rows, 13.0)
    assert len(out) == 1 and out[0]["tile"] == "西风"
    assert mem.get(1) is None   # 旧忽略轨迹已删除


def test_hidden_track_still_absorbs_at_the_same_spot_when_recent():
    mem = _mem()
    out = _place(mem, [_det("9筒", 100)], 1.0)
    mem.confirm(out[0]["track_id"], hide=True)
    for i in range(3):
        assert _upd(mem, 2.0 + i, [_det("9筒", 103)]) == []
    assert mem.counted_tiles() == []


# ---------------------------------------------------------------------------
# 落定身份保护：紧挨着的新牌不能顶替已落定的旧牌
# ---------------------------------------------------------------------------

def test_settled_tile_keeps_identity_when_a_new_tile_lands_next_to_it():
    mem = _mem()
    _upd(mem, 1.0, [_det("西风", 100, origin_zone="下家", origin_conf=0.9)])
    out = _upd(mem, 2.0, [_det("西风", 100, origin_zone="下家", origin_conf=0.9)])
    tid = out[0]["track_id"]
    assert out[0]["zone"] == "下家"
    for i in range(6):
        out = _upd(mem, 3.0 + i, [_det("西风", 100, origin_zone="下家", origin_conf=0.9)])
    assert out[0]["settled"] is True and out[0]["zone"] == "下家"
    # 旧牌被挤得这一帧没看到，旁边 0.625 张牌处新落了一张北风
    out1 = _upd(mem, 10.0, [_det("北风", 150)])
    assert {r["tile"] for r in out1} == {"西风", "北风"}
    old = mem.get(tid)
    assert old is not None and old.label == "西风" and old.zone == "下家" and old.settled is True
    north = [r for r in out1 if r["tile"] == "北风"][0]
    assert north["track_id"] != tid
    # 下一帧两张都在：仍是两张，不合并
    out2 = _upd(mem, 11.0, [_det("西风", 100), _det("北风", 150)])
    assert len(out2) == 2
    assert {r["tile"] for r in out2} == {"西风", "北风"}


# ---------------------------------------------------------------------------
# 吃/碰/杠：上一张弃牌消失 + 旁边同时出现一组 3/4 张牌
# ---------------------------------------------------------------------------

def test_peng_detected_when_discard_disappears_and_three_matching_tiles_appear():
    mem = _mem()
    first = _place(mem, [_det("5万", 100)], 1.0)
    prev_id = first[0]["track_id"]
    mem.confirm(prev_id, zone="我")
    # 我打的 5万 被拿走（连续两帧看不到）
    _upd(mem, 3.0, [])
    _upd(mem, 4.0, [])
    rows = [
        _det("5万", 300, origin_zone="下家", origin_conf=0.9, origin_side="right"),
        _det("5万", 390, origin_zone="下家", origin_conf=0.9, origin_side="right"),
        _det("5万", 480, origin_zone="下家", origin_conf=0.9, origin_side="right"),
    ]
    out = _place(mem, rows, 5.0)
    assert len(mem.melds) == 1
    meld = mem.melds[0]
    assert meld["action"] == "peng" and meld["player"] == "下家"
    assert meld["tiles"] == ["5万", "5万", "5万"] and meld["uncertain"] is False
    assert meld["from_player"] == "我" and meld["from_tile"] == "5万"
    prev = mem.get(prev_id)
    assert prev.claimed is True and prev.claimed_by == "下家"
    # 副露牌不算打出的牌；被拿走的弃牌也不算
    assert mem.counted_tiles() == []
    meld_rows = [r for r in out if r["meld"]]
    assert len(meld_rows) == 3 and all(r["zone"] == "下家" for r in meld_rows)
    # 碰完轮到下家出牌：新弃牌归下家（而不是按上家的下家推成对家）
    rows.append(_det("6条", 650))
    out = _place(mem, rows, 8.0)
    nxt = [r for r in out if r["tile"] == "6条" and not r["meld"]][0]
    assert nxt["zone"] == "下家" and nxt["zone_uncertain"] is False


def test_chi_detected_from_three_consecutive_tiles_of_same_suit():
    mem = _mem()
    first = _place(mem, [_det("4万", 100)], 1.0)
    mem.confirm(first[0]["track_id"], zone="上家")
    _upd(mem, 3.0, [])
    _upd(mem, 4.0, [])
    rows = [
        _det("2万", 300, origin_zone="对家", origin_conf=0.85),
        _det("3万", 390, origin_zone="对家", origin_conf=0.85),
        _det("4万", 480, origin_zone="对家", origin_conf=0.85),
    ]
    _place(mem, rows, 5.0)
    assert len(mem.melds) == 1
    meld = mem.melds[0]
    assert meld["action"] == "chi" and meld["tiles"] == ["2万", "3万", "4万"]
    assert meld["player"] == "对家" and meld["from_tile"] == "4万"


# ---------------------------------------------------------------------------
# 本家手牌锁定与按事件更新
# ---------------------------------------------------------------------------

def _hand_rows(tiles, conf=0.85):
    return [{"tile": t, "conf": conf, "box": [40 + 70 * i, 500, 100 + 70 * i, 620]}
            for i, t in enumerate(tiles)]


def test_hand_lock_locks_once_and_ignores_later_frame_noise():
    lock = HandLock(lock_frames=2, min_tiles=10, min_conf=0.55)
    tiles = HAND
    r1 = lock.update(10.0, _hand_rows(tiles, 0.8))
    assert r1["locked"] is False
    r2 = lock.update(11.0, _hand_rows(tiles, 0.8))
    assert r2["locked"] is True and r2["just_locked"] is True and r2["tiles"] == tiles
    # 锁定后：之后哪怕只认出 11 张、牌名也变了，也不再改写锁定手牌
    r3 = lock.update(12.0, _hand_rows(tiles[:11], 0.3))
    assert r3["locked"] is True and r3["just_locked"] is False and r3["tiles"] == tiles


def test_hand_lock_does_not_lock_on_occluded_or_low_conf_frames():
    lock = HandLock(lock_frames=2, min_tiles=10, min_conf=0.55)
    # 只有 8 张（被遮挡）不锁
    for i in range(4):
        assert lock.update(float(i), _hand_rows(HAND[:8], 0.9))["locked"] is False
    # 13 张但平均置信度低不锁
    for i in range(4):
        assert lock.update(float(i), _hand_rows(HAND, 0.3))["locked"] is False
    # 连续两帧不一致不锁（抖动）
    lock.update(10.0, _hand_rows(HAND, 0.8))
    r = lock.update(11.0, _hand_rows(list(reversed(HAND)), 0.8))  # 同一组牌只是顺序不同 → 算一致
    assert r["locked"] is True


def test_hand_lock_updates_by_discard_draw_and_meld_events():
    lock = HandLock()
    lock.reset(HAND)   # 用户手动纠正或回放保存的手牌：直接锁定
    assert lock.locked and len(lock.tiles) == 13
    assert lock.apply_discard(20.0, "红中") is True
    assert "红中" not in lock.tiles and len(lock.tiles) == 12
    assert lock.apply_draw(21.0) is True
    assert lock.tiles[-1] == "?" and len(lock.tiles) == 13
    res = lock.apply_meld(22.0, "chi", ["1万", "2万", "3万"], from_player="上家")
    assert sorted(res["removed"]) == ["1万", "2万"] and res["missing"] == []
    assert "1万" not in lock.tiles and "2万" not in lock.tiles and "3万" in lock.tiles
    assert len(lock.melds) == 1 and lock.melds[0]["action"] == "chi"
    # 记一张手里没有的牌：不乱删，记提醒
    before = list(lock.tiles)
    assert lock.apply_discard(23.0, "9筒") is False
    assert lock.tiles == before and lock.warnings


def test_hand_lock_reset_from_manual_correction_and_unlock():
    lock = HandLock()
    lock.reset(["1万", "2万", "3万"])
    assert lock.locked and lock.tiles == ["1万", "2万", "3万"]
    lock.reset()
    assert not lock.locked and lock.tiles == []
    # 手动清空后恢复自动识别（重新满足清晰条件才锁）
    assert lock.update(1.0, _hand_rows(HAND, 0.8))["locked"] is False
    assert lock.update(2.0, _hand_rows(HAND, 0.8))["locked"] is True
