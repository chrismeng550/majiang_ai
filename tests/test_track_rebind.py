# -*- coding: utf-8 -*-
"""Step 4 修复回归：遮挡重出现重绑原 track_id、关联评分尺寸/方向项、遮挡保留时长。

对应 outputs/pkg_step4/report_step4_diag.md 4.3 节修复项：
1. 密集牌堆里 0.45~1.0 张牌位移的“遮挡后重现”不再新建轨迹（身份切换/牌名互换的主因）；
2. 关联评分加入框尺寸连续性与运动方向连续性（仅动态链路，静态语义零回归）；
3. 多个相似候选 → pending_association 待确认，不强行重绑；
4. 高置信异牌名不重绑（那是落在附近的另一张新牌）；
5. occlude_after 可配置：在线链路保留更久才转 OCCLUDED。
"""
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
    kwargs.setdefault("live_tracking", True)
    kwargs.setdefault("assoc_margin", 0.20)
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


# ---------------------------------------------------------------------------
# 1) 遮挡后在 0.45~1.0 张牌范围内重现：绑回原 track_id
# ---------------------------------------------------------------------------

def test_occluded_reappear_rebinds_original_id():
    mem = _mem()
    out = _settle(mem, [_det("9万", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    tid, seq = out[0]["track_id"], out[0]["seq"]
    for t in (9.0, 9.5, 10.0):
        _upd(mem, t, [])
    assert mem.get(tid).state == "occluded"
    # 重现位置偏移 48px = 0.6 张牌：主关联 gate=0.45 接不住、handover 只看 misses<=1、
    # 身份转移只看 >0.9 张牌——修复前这里会新建轨迹（recreated_or_swap）
    out = _upd(mem, 10.5, [_det("9万", 148, origin_zone="对家", origin_conf=0.9)])
    assert len(out) == 1
    r = out[0]
    assert r["track_id"] == tid and r["seq"] == seq
    assert r["tile"] == "9万"
    assert r["reappeared"] is True
    assert mem.get(tid).misses == 0


def test_rebind_resolves_pending_within_transfer_window():
    """重现在身份转移窗口（<=2s）内：转移逻辑标的保守待确认应被唯一候选重绑解除。"""
    mem = _mem()
    out = _settle(mem, [_det("9万", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    tid = out[0]["track_id"]
    _upd(mem, 9.0, [])
    _upd(mem, 9.5, [])
    out = _upd(mem, 9.9, [_det("9万", 148, origin_zone="对家", origin_conf=0.9)])
    assert len(out) == 1 and out[0]["track_id"] == tid
    assert out[0]["pending_association"] is False
    assert out[0]["collision"] is False


def test_rebind_ambiguous_stays_pending():
    """两条等距旧轨迹都可能匹配 → 待确认新轨迹，不强行重绑任何一条。"""
    mem = _mem()
    rows = [_det("9万", 100, origin_zone="对家", origin_conf=0.9),
            _det("9万", 224, origin_zone="对家", origin_conf=0.9)]
    out = _settle(mem, rows, 1.0)
    tids = {r["track_id"] for r in out}
    assert len(tids) == 2
    for t in (9.0, 9.5, 10.0):
        _upd(mem, t, [])
    out = _upd(mem, 10.5, [_det("9万", 162, origin_zone="对家", origin_conf=0.9)])
    assert len(out) == 1
    r = out[0]
    assert r["track_id"] not in tids
    assert r["pending_association"] is True
    # 两条旧轨迹身份未被占用/改写
    for tid in tids:
        assert mem.get(tid) is not None and mem.get(tid).label == "9万"


def test_rebind_rejects_high_conf_different_tile():
    """高置信异牌名 = 落在附近的另一张新牌：不重绑，旧轨迹保持遮挡。"""
    mem = _mem()
    out = _settle(mem, [_det("9万", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    tid = out[0]["track_id"]
    for t in (9.0, 9.5, 10.0):
        _upd(mem, t, [])
    out = _upd(mem, 10.5, [_det("东风", 148, conf=0.95)])
    assert len(out) == 1 and out[0]["track_id"] != tid
    assert mem.get(tid).state == "occluded"


def test_static_mode_keeps_old_behavior():
    """静态链路（live_tracking=False）零回归：同样的重现仍走旧行为（新建轨迹）。"""
    mem = _mem(live_tracking=False, assoc_margin=0.40)
    out = _settle(mem, [_det("9万", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    tid = out[0]["track_id"]
    for t in (9.0, 9.5, 10.0):
        _upd(mem, t, [])
    out = _upd(mem, 10.5, [_det("9万", 148, origin_zone="对家", origin_conf=0.9)])
    assert len(out) == 1 and out[0]["track_id"] != tid


# ---------------------------------------------------------------------------
# 2) 关联评分：尺寸连续性 / 运动方向连续性（仅动态链路）
# ---------------------------------------------------------------------------

def test_match_score_size_term_live_only():
    mem_live = _mem()
    mem_static = _mem(live_tracking=False)
    box = [130, 295, 210, 405]
    ref_same = [100, 295, 180, 405]          # 同尺寸
    ref_small = [100, 322.5, 180, 377.5]     # 同中心、高度减半
    gain_same = mem_live._match_score(box, ref_same) - mem_static._match_score(box, ref_same)
    gain_small = mem_live._match_score(box, ref_small) - mem_static._match_score(box, ref_small)
    assert abs(gain_same - 0.30) < 1e-6
    assert gain_same > gain_small


def test_match_score_velocity_direction_bonus():
    mem = _mem()
    tr = mem._new_track(1.0, _det("9万", 100))
    tr.vel = (0.5, 0.0)   # 消失前向右运动
    box = [130, 300, 210, 410]   # 相对轨迹中心右移 30px（0.375 张牌 > settle_tol）
    base = mem._match_score(box, tr.box)
    with_vel = mem._match_score(box, tr.box, tr)
    assert with_vel > base
    assert abs(with_vel - base - 0.25) < 1e-6


# ---------------------------------------------------------------------------
# 3) 遮挡保留时长可配置：occlude_after=4 时漏检 3 帧仍在 rows()
# ---------------------------------------------------------------------------

def test_occlude_after_keeps_rows_longer():
    mem = _mem(occlude_after=4)
    out = _settle(mem, [_det("9万", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    tid = out[0]["track_id"]
    for t in (9.0, 9.5, 10.0):
        out = _upd(mem, t, [])
    assert any(r["track_id"] == tid for r in out), "漏检 3 帧 (<4) 不应移出 rows()"
    out = _upd(mem, 10.5, [])
    assert not any(r["track_id"] == tid for r in out)
    assert mem.get(tid).state == "occluded"