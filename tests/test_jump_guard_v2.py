# -*- coding: utf-8 -*-
"""串牌守卫收尾 v2：类(a) 长跳落点占位检查 + 类(b) 近距异牌名释放重识别。"""
from __future__ import annotations

from mahjong.table_memory import TableMemory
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


def _settle(mem, rows, t0, frames=6):
    _upd(mem, t0, rows)
    out = _upd(mem, t0 + 1.0, rows)
    for i in range(frames):
        out = _upd(mem, t0 + 2.0 + i, rows)
    return out


def _tid(tr, tid):
    return next(r for r in tr if r["track_id"] == tid)


# ---------------------------------------------------------------------------
# 类(a)：同牌名长跳，落点已有别的活轨迹 → 不转移（案例24，74.960s）
# ---------------------------------------------------------------------------

def test_same_label_long_jump_blocked_when_landing_occupied():
    """北风长跳 2.6 张牌到另一张活北风上：落点有主，不转移，真牌轨迹保住。"""
    mem = _mem()
    # 旧轨迹：北风@100；落点真牌：北风@300（与旧轨迹相距 2.5 张牌）
    rows = [
        _det("北风", 100, origin_zone="对家", origin_conf=0.9),
        _det("北风", 300, zone="上家", origin_zone="上家", origin_conf=0.9),
    ]
    out = _settle(mem, rows, 1.0)
    old = _tid(out, next(r["track_id"] for r in out if r["box"][0] == 100))
    landing = _tid(out, next(r["track_id"] for r in out if r["box"][0] == 300))
    old_tid, landing_tid = old["track_id"], landing["track_id"]

    # 让落点真牌这一帧“看起来不在原地”：当前 box 移到远处（> gate，主关联不会把新框配给它），
    # 但 settled_box 仍冻结在落点 x=300（距新框 x=308 只有 0.1 张牌）。
    landing_tr = mem.get(landing_tid)
    landing_tr.box = [900, 300, 980, 410]
    landing_tr.moved = True
    landing_tr.moved_t = 9.0

    # 旧北风从 100 长跳到 308（2.6 张牌），牌名高置信一致
    out = _upd(mem, 10.0, [
        _det("北风", 308, origin_zone="对家", origin_conf=0.9),
        _det("北风", 900, zone="上家", origin_zone="上家", origin_conf=0.9),
    ])
    assert mem.jump_guard_skips >= 1, "长跳应被落点占位守卫拦下"
    moved_old = next(r for r in out if r["track_id"] == old_tid)
    assert moved_old["box"][0] < 200, "旧北风轨迹不应跳到落点 308"
    assert not mem.transfers or mem.transfers[-1]["track_id"] != old_tid


# ---------------------------------------------------------------------------
# 类(b)：近距异牌名高置信 → 释放旧牌名、按新证据重识别（案例12，67.314s）
# ---------------------------------------------------------------------------

def test_near_transfer_different_high_conf_label_releases_and_reids():
    """北风位移 1.33 张牌到发财牌位、检测=发财 conf0.9：2 帧后改判，期间 zone_uncertain。"""
    mem = _mem()
    out = _settle(mem, [_det("北风", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    tid = out[0]["track_id"]
    counted_before = list(mem.counted_tiles())

    # 1.33 张牌：宽 80，中心从 140 → 246（偏移 106 ≈ 1.33*80）
    rows = [_det("发财", 206, origin_zone="我", origin_conf=0.9)]
    out = _upd(mem, 10.0, rows)
    r = _tid(out, tid)
    assert r["moved"] is True, "位置应转移过去"
    assert r["tile"] == "北风", "旧牌名不当场改写（等复核）"
    assert r["zone_uncertain"] is True, "归属先挂起，不推进轮转"

    # 第 2 帧：新牌名一致 → 采纳发财
    out = _upd(mem, 11.0, rows)
    r = _tid(out, tid)
    assert r["tile"] == "发财", "两帧一致高置信后应改判为发财"
    # 不产生第二条牌河事件：仍是同一条轨迹、牌河张数不变（牌名已被改判为发财）
    assert len(out) == 1 and out[0]["track_id"] == tid
    assert len(mem.counted_tiles()) == len(counted_before), "牌河张数不应增加"


def test_near_transfer_different_low_conf_keeps_old_behavior():
    """同场景但 conf=0.3：不足以触发释放，维持旧行为（继承旧牌名）。"""
    mem = _mem()
    out = _settle(mem, [_det("北风", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    tid = out[0]["track_id"]

    rows = [_det("发财", 206, origin_zone="我", origin_conf=0.9, conf=0.3)]
    out = _upd(mem, 10.0, rows)
    r = _tid(out, tid)
    assert r["tile"] == "北风", "低置信不触发重识别，仍继承旧牌名"
    assert r["zone_uncertain"] is False


def test_near_transfer_different_label_protected_track_not_rewritten():
    """protected（user_fixed）轨迹：近距异牌名也不改写牌名与归属。"""
    mem = _mem()
    out = _settle(mem, [_det("北风", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    tid = out[0]["track_id"]
    # 用户确认 → protected
    mem.annotate_tile(9.0, [100, 300, 180, 410], tile="北风", zone="对家")

    rows = [_det("发财", 206, origin_zone="我", origin_conf=0.9)]
    out = _upd(mem, 10.0, rows)
    r = _tid(out, tid)
    assert r["tile"] == "北风", "用户确认的牌名不被类(b) 改写"
    assert r["zone"] == "对家" and r["zone_uncertain"] is False
