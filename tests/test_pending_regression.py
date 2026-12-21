# -*- coding: utf-8 -*-
"""P3 回归：已 confirmed 的牌不应因上游短暂碰撞重推而弹回 pending。"""
from __future__ import annotations

from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES

COPIES = {tile: 4 for tile in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]


def _det(tile, x, zone="对家", **kw):
    r = {"tile": tile, "conf": 0.9, "box": [x, 300, x + 80, 410], "zone": zone}
    r.update(kw)
    return r


def _mem():
    return TableMemory(COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我")


def _settle_three(mem):
    rows = [
        _det("发财", 100, "我", origin_zone="我", origin_conf=0.9),
        _det("北风", 300, "下家", origin_zone="下家", origin_conf=0.9),
        _det("东风", 500, "对家", origin_zone="对家", origin_conf=0.9),
    ]
    for t in range(1, 9):
        out = mem.update(t, rows, hand_tiles=HAND)
    return out, rows


def _state(mem, tr):
    return (tr.zone, tr.zone_source, tr.zone_uncertain, tr.decided)


def test_ev_hand_confirmed_tile_not_pulled_back_by_upstream_collision():
    """下游已确定、带手牌证据（我打的）的牌，上游碰撞触发重推后应保持 confirmed。"""
    mem = _mem()
    out, rows = _settle_three(mem)
    trs = sorted(mem._tracks.values(), key=lambda x: x.box[0])
    up, down = trs[0], trs[1]
    # 模拟“发财/我”由本家手牌减少确认：evidence=hand，归属不依赖轮转
    down.ev_hand = True
    down.zone_source = "hand"
    down.zone = "我"
    before = _state(mem, down)
    assert before[1] == "hand" and before[2] is False

    # 上游进入碰撞态 → 触发全链重推
    up.collision = True
    up.zone_uncertain = True
    up.owner_unknown = True
    mem._need_reattribute = True
    mem.update(9.0, rows, hand_tiles=HAND)

    after = _state(mem, down)
    assert after[2] is False, "已确定的下游牌不应被上游碰撞拉回 uncertain"
    assert after[0] == before[0] and after[1] == "hand", "归属应保持"


def test_collision_release_in_decide_triggers_reattribute():
    """_decide 里碰撞因手牌证据解除时，应置 _need_reattribute 让下游重排。"""
    mem = _mem()
    out, rows = _settle_three(mem)
    trs = sorted(mem._tracks.values(), key=lambda x: x.box[0])
    up = trs[0]
    up.collision = True
    up.zone_uncertain = True
    # replay=True 时 _decide 用 tr.ev_hand 作为手牌证据，会走 collision 解除分支
    up.ev_hand = True
    mem._need_reattribute = False
    mem._decide(up, None, 9.0, replay=True)
    assert up.collision is False, "手牌证据应解除碰撞"
    assert mem._need_reattribute is True, "碰撞解除应触发下游重推"


def test_user_fixed_tile_never_pulled_back_by_reattribute():
    """用户确认过（user_fixed）的牌：任意重推都不改写其归属与确定状态。"""
    mem = _mem()
    out, rows = _settle_three(mem)
    trs = sorted(mem._tracks.values(), key=lambda x: x.box[0])
    up, down = trs[0], trs[1]
    mem.annotate_tile(8.5, down.box, tile="北风", zone="下家")
    before = _state(mem, down)

    up.collision = True
    up.zone_uncertain = True
    mem._need_reattribute = True
    mem.update(9.0, rows, hand_tiles=HAND)
    assert _state(mem, down) == before, "user_fixed 牌在重推中保持原状态"
