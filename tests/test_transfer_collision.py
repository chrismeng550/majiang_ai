# -*- coding: utf-8 -*-
"""身份转移 / 碰撞隔离 / 保身份优先 / 纠正按牌生效 的单元测试。"""
from __future__ import annotations

import numpy as np
import pytest

from mahjong.learning import lookup_track_fix, record_table_correction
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


# ---------------------------------------------------------------------------
# 1) 身份转移：被用力推走的牌不产生“消失 + 新牌”
# ---------------------------------------------------------------------------

def test_pushed_tile_transfers_identity_instead_of_new_discard():
    mem = _mem()
    row = _det("9万", 100, origin_zone="对家", origin_conf=0.9)
    out = _settle(mem, [row], 1.0)
    assert out[0]["tile"] == "9万" and out[0]["zone"] == "对家"
    tid, seq = out[0]["track_id"], out[0]["seq"]
    next_before = mem.summary()["next_player"]
    counted_before = list(mem.counted_tiles())

    # 用力出牌：9万 从 x=100 滑到 x=400（3.75 张牌宽），旧位置这一帧没有检测
    out = _upd(mem, 10.0, [_det("9万", 400, origin_zone="对家", origin_conf=0.9)])
    assert len(out) == 1, "不应出现“旧牌消失 + 新牌出现”两条轨迹"
    r = out[0]
    assert r["track_id"] == tid and r["seq"] == seq
    assert r["tile"] == "9万" and r["zone"] == "对家" and r["zone_uncertain"] is False
    assert r["moved"] is True
    assert [round(v) for v in r["box"][:2]] == [400, 300]
    # 牌河条目/记牌张数不变，轮转不被“被吃碰”推进
    assert mem.counted_tiles() == counted_before
    assert mem.summary()["next_player"] == next_before
    assert mem.summary()["pending_claim"] is False
    assert mem.transfers and mem.transfers[-1]["track_id"] == tid
    # 没有新增牌河顺序
    assert [tr.seq for tr in mem._chain()] == [seq]
    # 下一帧新位置继续看到：仍是同一条轨迹，不再重复
    out = _upd(mem, 11.0, [_det("9万", 402, origin_zone="对家", origin_conf=0.9)])
    assert len(out) == 1 and out[0]["track_id"] == tid and out[0]["seq"] == seq


def test_transfer_prefers_old_track_with_same_label():
    """落点旁边还有另一张刚消失的牌时，牌名一致的旧轨迹优先被认领（9万 不会被 3筒 顶替）。"""
    mem = _mem()
    rows = [
        _det("9万", 100, origin_zone="对家", origin_conf=0.9),
        _det("3筒", 180, origin_zone="上家", origin_conf=0.9),
        _det("7条", 260, origin_zone="我", origin_conf=0.9),
    ]
    _settle(mem, rows, 1.0)
    ids = {tr.label: tr.track_id for tr in mem._chain()}
    out = _upd(mem, 10.0, [
        _det("9万", 300, origin_zone="对家", origin_conf=0.9),
        _det("7条", 260, origin_zone="我", origin_conf=0.9),
    ])
    by_id = {r["track_id"]: r for r in out}
    assert by_id[ids["9万"]]["box"][0] == 300.0 and by_id[ids["9万"]]["moved"] is True
    assert by_id[ids["9万"]]["tile"] == "9万"
    # 3筒 没有被“转移”成 9万
    assert mem.get(ids["3筒"]) is None or mem.get(ids["3筒"]).box[0] == 180.0


# ---------------------------------------------------------------------------
# 2) 碰撞隔离：落点周围同时位移/消失/新出现的牌标问号，不推进轮转
# ---------------------------------------------------------------------------

def test_collision_marks_affected_tiles_uncertain_and_does_not_advance_turn():
    mem = _mem()
    rows = [
        _det("9万", 100, origin_zone="对家", origin_conf=0.9),
        _det("3筒", 180, origin_zone="上家", origin_conf=0.9),
        _det("7条", 260, origin_zone="我", origin_conf=0.9),
    ]
    _settle(mem, rows, 1.0)
    # 9万 被推进牌堆（落点 300，离 3筒 180 正好 1.5 张牌、离 7条 260 只有 0.5 张牌）；
    # 3筒 这一帧不见了（被撞走/压住），7条 没动
    out = _upd(mem, 10.0, [
        _det("9万", 300, origin_zone="对家", origin_conf=0.9),
        _det("7条", 260, origin_zone="我", origin_conf=0.9),
    ])
    by_tile = {r["tile"]: r for r in out}
    assert by_tile["9万"]["collision"] is True and by_tile["9万"]["zone_uncertain"] is True
    assert by_tile["3筒"]["collision"] is True and by_tile["3筒"]["zone_uncertain"] is True
    # 没被牵连的 7条 保持确定
    assert by_tile["7条"]["collision"] is False and by_tile["7条"]["zone_uncertain"] is False
    assert mem.summary()["collision"] == 2
    # 碰撞区的牌不进任何人的牌河（build_rivers 会把 zone_uncertain 的牌列进待确认）
    from mahjong.glasses import build_rivers
    rivers, pending = build_rivers([], [r for r in out if not r["tentative"]])
    assert {p["tile"] for p in pending} == {"9万", "3筒"}
    assert rivers["我"]["auto"] == ["7条"]   # 没被牵连的牌照常进牌河
    # 用户点一下待确认（指定是谁打的）→ 该牌确定，碰撞解除
    nine = [r for r in out if r["tile"] == "9万"][0]
    mem.confirm(nine["track_id"], zone="对家")
    nine2 = [r for r in mem.rows() if r["tile"] == "9万"][0]
    assert nine2["zone"] == "对家" and nine2["zone_uncertain"] is False and nine2["collision"] is False


def test_collision_tiles_do_not_advance_turn_for_following_tiles():
    """碰撞区里全是待确认的牌时，下一张新牌也不硬判归属（标问号），直到用户确认一张。"""
    mem = _mem()
    rows = [
        _det("9万", 100, origin_zone="对家", origin_conf=0.9),
        _det("3筒", 180, origin_zone="上家", origin_conf=0.9),
    ]
    _settle(mem, rows, 1.0)
    out = _upd(mem, 10.0, [_det("9万", 230, origin_zone="对家", origin_conf=0.9)])
    by_tile = {r["tile"]: r for r in out}
    assert by_tile["9万"]["collision"] is True and by_tile["3筒"]["collision"] is True
    assert by_tile["9万"]["zone_uncertain"] is True and by_tile["3筒"]["zone_uncertain"] is True
    # 之后新打出一张 1万（手来向不明确）：碰撞区还没人确认 → 新牌也标问号
    rows2 = [
        _det("9万", 230, origin_zone="对家", origin_conf=0.9),
        _det("3筒", 180, origin_zone="上家", origin_conf=0.9),
        _det("1万", 620, origin_zone="下家", origin_conf=0.5),
    ]
    _upd(mem, 11.0, rows2)
    out2 = _upd(mem, 12.0, rows2)
    new_tile = [r for r in out2 if r["tile"] == "1万"][0]
    assert new_tile["zone_uncertain"] is True
    assert new_tile["zone_source"] in ("turn", "det", "origin")


def test_ambiguous_local_collision_does_not_inherit_neighbor_identity():
    """一帧新框同时落入两条相邻旧轨迹的门控范围时，保留未知候选，不让贪心匹配改写旧 ID。"""
    mem = _mem()
    initial = [
        _det("1万", 100, origin_zone="我", origin_conf=0.95),
        _det("2万", 160, origin_zone="下家", origin_conf=0.95),
    ]
    _settle(mem, initial, 1.0)
    ids = {tr.label: tr.track_id for tr in mem._chain()}
    assert set(ids) == {"1万", "2万"}
    # 一条旧轨迹已经绑定事件，后续的几何歧义不能改它的牌名/归属/事件。
    mem.bind_event(ids["1万"], event_id=701, tile="1万", player="我", t=1.0)

    out = _upd(mem, 10.0, [_det("9万", 130)])
    by_id = {r["track_id"]: r for r in out}
    assert by_id[ids["1万"]]["tile"] == "1万" and by_id[ids["1万"]]["zone"] == "我"
    assert by_id[ids["2万"]]["tile"] == "2万" and by_id[ids["2万"]]["zone"] == "下家"
    frozen = mem.get(ids["1万"])
    assert frozen is not None and frozen.event_id == 701 and frozen.event_tile == "1万" and frozen.event_zone == "我"

    pending = [r for r in out if r["track_id"] not in set(ids.values())]
    assert len(pending) == 1
    assert pending[0]["pending_association"] is True and pending[0]["collision"] is True
    assert pending[0]["zone_uncertain"] is True and pending[0]["owner_unknown"] is True
    assert pending[0]["assoc_candidates"] == sorted(ids.values())


# ---------------------------------------------------------------------------
# 3) 保身份优先：user_fixed / mark_key 的牌被推走也不改牌名/归属、不被合并
# ---------------------------------------------------------------------------

def test_user_fixed_track_keeps_label_and_zone_when_pushed():
    mem = _mem()
    out = _settle(mem, [_det("5万", 100, origin_zone="我", origin_conf=0.9)], 1.0)
    tid = out[0]["track_id"]
    mem.confirm(tid, tile="5万", zone="我")
    # 被推走 4 张牌宽，模型在落点把它认成 6万
    out = _upd(mem, 10.0, [_det("6万", 420, conf=0.95)])
    assert len(out) == 1
    r = out[0]
    assert r["track_id"] == tid and r["tile"] == "5万" and r["zone"] == "我"
    assert r["user"] is True and r["moved"] is True
    # 连续多帧模型都说是 6万：已锁定的用户结论不能被改写
    for i in range(3):
        out = _upd(mem, 11.0 + i, [_det("6万", 420, conf=0.95)])
    assert out[0]["tile"] == "5万" and out[0]["zone"] == "我" and out[0]["track_id"] == tid


def test_mark_bound_track_is_protected_from_relabel_and_prune():
    mem = _mem()
    rows = [_det("3条", 100), _det("8筒", 620)]
    _settle(mem, rows, 1.0)
    assert mem.sync_marks([("m1", "下家", "3条", 2.0)]) is True
    tr = [t for t in mem._chain() if t.label == "3条"][0]
    assert tr.mark_key == "m1" and tr.zone == "下家"
    tid = tr.track_id
    # 被推走 + 模型改口成别的牌名：牌名/归属/标记都不变
    out = _upd(mem, 10.0, [_det("9条", 420), _det("8筒", 620)])
    r = [x for x in out if x["track_id"] == tid][0]
    assert r["tile"] == "3条" and r["zone"] == "下家" and r["moved"] is True
    # 重复框（与它高度重叠的新检测）不会把它合并掉：mark_key 轨迹不参与 _prune_duplicates
    mem._new_track(11.0, {"box": [421, 300, 501, 410], "zone": "下家", "tile": "9条", "conf": 0.9})
    before = len([t for t in mem._live() if t.track_id == tid])
    mem._prune_duplicates()
    assert before == 1 and mem.get(tid) is not None and mem.get(tid).label == "3条"


# ---------------------------------------------------------------------------
# 4) 纠正按牌生效：移动后的纠正不按旧 bbox 套用，按牌名+尺寸+首次时间匹配
# ---------------------------------------------------------------------------

def test_moved_track_correction_lookup_by_tile_not_bbox(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"0" * 16)
    ldir = tmp_path / "learning"
    saved = record_table_correction(
        video, 10.0,
        [{"box": [400, 300, 480, 410], "predicted": "9万", "prev_zone": "对家",
          "tile": "6万", "zone": "对家", "moved": True}],
        frame=None, learning_dir=ldir,
    )
    assert saved["saved"] == 1 and saved["ids"]
    cid = saved["ids"][0]
    # bbox 回放：移动后记下的纠正不参与按位置匹配
    assert lookup_track_fix(video, 10.0, [400, 300, 480, 410], learning_dir=ldir) is None
    # 按“牌名 + 尺寸 + 首次时间”能匹配上（模型认成 9万 或用户教的是 6万 都能找到）
    m1 = lookup_track_fix(video, 10.0, [100, 300, 180, 410], learning_dir=ldir,
                          tile="9万", size=[80, 110], by="tile")
    assert m1 is not None and m1["id"] == cid and m1["tile"] == "6万" and m1["zone"] == "对家"
    m2 = lookup_track_fix(video, 10.0, [100, 300, 180, 410], learning_dir=ldir,
                          tile="6万", size=[80, 110], by="tile")
    assert m2 is not None and m2["id"] == cid
    # 尺寸差太多不算同一张牌
    assert lookup_track_fix(video, 10.0, [100, 300, 180, 410], learning_dir=ldir,
                            tile="9万", size=[240, 330], by="tile") is None
    # 普通的（未移动）纠正仍然按 bbox 匹配
    normal = record_table_correction(
        video, 20.0,
        [{"box": [100, 300, 180, 410], "predicted": "2筒", "prev_zone": "上家",
          "tile": "3筒", "zone": "上家"}],
        frame=None, learning_dir=ldir,
    )
    m3 = lookup_track_fix(video, 20.0, [102, 302, 182, 412], learning_dir=ldir)
    assert m3 is not None and m3["id"] == normal["ids"][0] and m3["tile"] == "3筒"


def test_moved_track_without_matching_correction_is_marked_uncertain():
    mem = _mem(memory_lookup=lambda first_t, box, **kw: None)
    tr = mem._new_track(1.0, {"box": [100, 300, 180, 410], "zone": "", "tile": "9万", "conf": 0.9})
    tr.moved = True
    tr.label = "9万"
    tr.zone_uncertain = False
    mem._restore(tr)
    assert tr.zone_uncertain is True


# ---------------------------------------------------------------------------
# 手动框选落到牌桌记忆（Part 2 的接口）
# ---------------------------------------------------------------------------

def test_annotate_tile_creates_track_with_uncertain_zone_or_confirms():
    mem = _mem()
    _settle(mem, [_det("5万", 100, origin_zone="我", origin_conf=0.9)], 1.0)
    # 模型漏掉的一张牌：手动框选 → 当场出现在牌桌记忆，归属问号
    row = mem.annotate_tile(12.0, [500, 300, 580, 410], tile="9筒")
    assert row is not None and row["tile"] == "9筒" and row["zone_uncertain"] is True
    assert row["collision"] is True and row["user"] is True
    assert any(r["tile"] == "9筒" for r in mem.rows())
    # 再框一张并指定归属 → 直接确定
    row2 = mem.annotate_tile(13.0, [650, 300, 730, 410], tile="东风", zone="下家")
    assert row2 is not None and row2["zone"] == "下家" and row2["zone_uncertain"] is False
    # 框住已有轨迹 → 直接改牌名/归属（user_fixed）
    row3 = mem.annotate_tile(14.0, [502, 302, 582, 412], tile="9筒", zone="对家")
    assert row3 is not None and row3["track_id"] == row["track_id"]
    assert row3["zone"] == "对家" and row3["zone_uncertain"] is False
    # 标注“不是牌” → 隐藏、不计数
    row4 = mem.annotate_tile(15.0, [800, 300, 880, 410], hidden=True)
    assert row4 is not None
    assert all(t["tile"] != "9筒" or t["track_id"] != row4["track_id"] for t in mem.rows())


# ---------------------------------------------------------------------------
# 串牌守卫：长距离转移只在牌名高置信一致且落点没被占时允许
# ---------------------------------------------------------------------------

def test_long_jump_onto_different_tile_does_not_inherit_identity():
    """西风轨迹消失后 2.9 张牌外出现红中：不得继承西风的牌名与归属（本视频 74.235s 同类）。"""
    mem = _mem()
    out = _settle(mem, [_det("西风", 100, origin_zone="下家", origin_conf=0.9)], 1.0)
    assert out[0]["tile"] == "西风" and out[0]["zone"] == "下家"
    old_tid = out[0]["track_id"]
    rows = [_det("红中", 380, origin_zone="对家", origin_conf=0.9)]
    for k in range(5):
        out = _upd(mem, 10.0 + k * 0.5, rows)
    red = [r for r in out if r["tile"] == "红中"]
    assert red, "红中应作为新轨迹出现"
    assert red[0]["track_id"] != old_tid
    assert red[0]["tile"] == "红中" and red[0]["moved"] is False
    assert red[0]["zone"] != "下家", "不得继承西风的归属"
    assert red[0]["zone_uncertain"] is True
    assert mem.jump_guard_skips >= 1
    # 旧西风轨迹没有被搬到红中位置
    old = [r for r in out if r["track_id"] == old_tid]
    for r in old:
        assert r["box"][0] < 200, "西风轨迹不应跳到红中位置"


def test_long_jump_with_low_conf_label_is_blocked():
    """长距离转移时新检测牌名置信度不足 0.5，即使牌名一致也不认领（低置信检测不算同牌证据）。"""
    mem = _mem()
    out = _settle(mem, [_det("9万", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    old_tid = out[0]["track_id"]
    rows = [_det("9万", 308, origin_zone="对家", origin_conf=0.9, conf=0.3)]
    for k in range(5):
        out = _upd(mem, 10.0 + k * 0.5, rows)
    nine = [r for r in out if r["tile"] == "9万"]
    assert nine and nine[0]["track_id"] != old_tid
    assert mem.jump_guard_skips >= 1
