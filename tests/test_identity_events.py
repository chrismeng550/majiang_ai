# -*- coding: utf-8 -*-
"""牌桌专项：物理追踪层 / 牌局事件层分离、移动保护、遮挡重出现关联、owner_unknown。

对应“牌桌移动、遮挡与身份追踪专项修复任务”的验收点：
1. 已确认的牌被推移后牌名不变；已绑定事件不被改写、不重复生成；
2. 遮挡后重新出现，唯一关联继承原 track_id；
3. 两张相同牌面不错误合并；
4. 多个历史目标都可能匹配 → pending_association 待确认，不自动生成事件；
5. 碰撞时不自动创建事件；
6. 移动中不覆盖已确认牌名，多帧证据一致才改判，冲突保留旧牌名与候选；
7. 同一事件连续几十帧只记录一次；
8. 无法判断出牌人 → owner_unknown；
9. 用户手动修正不被自动识别覆盖。
"""
from __future__ import annotations

import types

import pytest

from mahjong import learning
from mahjong.live_server import _origin_hint_usable, _sync_track_events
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


def _place(mem, rows, t0):
    _upd(mem, t0, rows)
    return _upd(mem, t0 + 1.0, rows)


def _settle(mem, rows, t0, frames=6):
    _upd(mem, t0, rows)
    out = _upd(mem, t0 + 1.0, rows)
    for i in range(frames):
        out = _upd(mem, t0 + 2.0 + i, rows)
    return out


def _record(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 16)
    ldir = tmp_path / "learning"
    return types.SimpleNamespace(video_path=str(video), learning_dir=str(ldir)), video, ldir


# ---------------------------------------------------------------------------
# 1) 已确认事件不可改写 / 不重复生成
# ---------------------------------------------------------------------------

def test_confirmed_event_survives_push_and_is_not_duplicated(tmp_path):
    rec, video, ldir = _record(tmp_path)
    mem = _mem()
    out = _settle(mem, [_det("5万", 100, origin_zone="我", origin_conf=0.9)], 1.0)
    tid = out[0]["track_id"]
    saved: set[tuple] = set()
    assert _sync_track_events(rec, mem, out, 8.0, 1920, 1080, saved) == 1
    evs = learning.list_recognition_events(video, learning_dir=ldir)
    assert len(evs) == 1 and evs[0]["tile"] == "5万" and evs[0]["player"] == "我"
    eid = evs[0]["id"]

    # 被推到 x=420，模型在落点连续多帧说是 6万：牌名/归属/事件都不能被改写，也不能多出一条事件
    for i in range(6):
        out = _upd(mem, 10.0 + i, [_det("6万", 420, origin_zone="我", origin_conf=0.9, conf=0.95)])
        _sync_track_events(rec, mem, out, 10.0 + i, 1920, 1080, saved)
    r = out[0]
    assert len(out) == 1 and r["track_id"] == tid
    assert r["tile"] == "5万" and r["zone"] == "我"
    assert r["event_id"] == eid and r["event_frozen"] is True
    assert r["event_tile"] == "5万" and r["event_zone"] == "我"
    evs2 = learning.list_recognition_events(video, learning_dir=ldir)
    assert len(evs2) == 1 and evs2[0]["id"] == eid and evs2[0]["tile"] == "5万"
    assert len(mem._chain()) == 1


def test_same_event_recorded_once_across_many_frames(tmp_path):
    rec, video, ldir = _record(tmp_path)
    mem = _mem()
    saved: set[tuple] = set()
    out = []
    for i in range(30):
        t = 1.0 + i * 0.5
        out = _upd(mem, t, [_det("3筒", 100, origin_zone="对家", origin_conf=0.9)])
        _sync_track_events(rec, mem, out, t, 1920, 1080, saved)
    evs = learning.list_recognition_events(video, learning_dir=ldir)
    assert len(evs) == 1 and evs[0]["tile"] == "3筒"
    assert out[0]["event_id"] == evs[0]["id"] and out[0]["event_frozen"] is True


# ---------------------------------------------------------------------------
# 2) 遮挡后重新出现：唯一关联继承原 track_id
# ---------------------------------------------------------------------------

def test_occluded_tile_reappears_and_inherits_identity():
    mem = _mem()
    out = _settle(mem, [_det("9万", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    tid, seq = out[0]["track_id"], out[0]["seq"]
    _upd(mem, 9.0, [])
    _upd(mem, 9.5, [])
    tr = mem.get(tid)
    assert tr is not None and tr.state == "occluded"
    # 重新出现在 400（3.75 张牌外，只有这一个旧轨迹可能匹配）→ 继承原 id/seq/牌名
    out = _upd(mem, 10.0, [_det("9万", 400, origin_zone="对家", origin_conf=0.9)])
    assert len(out) == 1
    r = out[0]
    assert r["track_id"] == tid and r["seq"] == seq
    assert r["tile"] == "9万" and r["moved"] is True
    assert r["reappeared"] is True or r["track_state"] in ("moving", "reappeared", "confirmed")


def test_static_reappearance_does_not_create_discard_event(tmp_path):
    rec, video, ldir = _record(tmp_path)
    mem = _mem()
    saved: set[tuple] = set()
    out = _settle(mem, [_det("7筒", 100, zone="我")], 1.0)
    tid = out[0]["track_id"]
    _sync_track_events(rec, mem, out, 8.0, 1920, 1080, saved)
    _upd(mem, 9.0, [])
    _upd(mem, 9.5, [])
    out = _upd(mem, 10.0, [_det("7筒", 400, zone="我")])
    assert out[0]["track_id"] == tid and out[0]["reappeared"] is True
    _sync_track_events(rec, mem, out, 10.0, 1920, 1080, saved)
    assert learning.list_recognition_events(video, learning_dir=ldir) == []


# ---------------------------------------------------------------------------
# 3) 两张相同牌面同时出现：不错误合并
# ---------------------------------------------------------------------------

def test_two_identical_tiles_stay_separate():
    mem = _mem()
    rows = [
        _det("5万", 100, origin_zone="对家", origin_conf=0.9),
        _det("5万", 220, origin_zone="上家", origin_conf=0.9),
    ]
    out = _settle(mem, rows, 1.0)
    assert len(out) == 2
    assert len({r["track_id"] for r in out}) == 2
    assert all(r["tile"] == "5万" for r in out)
    assert len(mem._chain()) == 2
    # 一张被推走时，只有被认领的那张移动，另一张保持原位
    tid_a = out[0]["track_id"]
    out = _upd(mem, 10.0, [_det("5万", 100, origin_zone="对家", origin_conf=0.9),
                           _det("5万", 420, origin_zone="上家", origin_conf=0.9)])
    assert len(out) == 2
    by_id = {r["track_id"]: r for r in out}
    assert by_id[tid_a]["box"][0] == 100.0
    assert any(r["box"][0] == 420.0 for r in out)


# ---------------------------------------------------------------------------
# 4) 多个历史目标都可能匹配 → pending_association，不生成事件
# ---------------------------------------------------------------------------

def test_multiple_association_candidates_go_pending_without_event(tmp_path):
    rec, video, ldir = _record(tmp_path)
    mem = _mem()
    rows = [
        _det("9万", 100, origin_zone="对家", origin_conf=0.9),
        _det("9万", 300, origin_zone="上家", origin_conf=0.9),
    ]
    out = _settle(mem, rows, 1.0)
    old_ids = {r["track_id"] for r in out}
    _upd(mem, 9.0, [])   # 两张都暂时不见
    out = _upd(mem, 9.5, [_det("9万", 200)])   # 中间冒出一张：两个旧目标距离/牌名完全相同 → 歧义
    new_rows = [r for r in out if r["track_id"] not in old_ids]
    assert len(new_rows) == 1
    nr = new_rows[0]
    assert nr["pending_association"] is True
    assert nr["collision"] is True and nr["zone_uncertain"] is True and nr["owner_unknown"] is True
    assert set(nr["assoc_candidates"]) == old_ids
    # 身份待确认：不进牌河顺序
    assert nr["track_id"] not in {tr.track_id for tr in mem._chain()}
    # 连续多帧稳定也不自动生成牌局事件
    saved: set[tuple] = set()
    for i in range(5):
        out = _upd(mem, 10.0 + i, [_det("9万", 200)])
        _sync_track_events(rec, mem, out, 10.0 + i, 1920, 1080, saved)
    assert learning.list_recognition_events(video, learning_dir=ldir) == []
    # 用户点一下归属 → 解除待确认并成为正常牌河牌
    mem.confirm(nr["track_id"], zone="下家")
    row = [r for r in mem.rows() if r["track_id"] == nr["track_id"]][0]
    assert row["zone"] == "下家" and row["zone_uncertain"] is False
    assert row["pending_association"] is False and row["collision"] is False


# ---------------------------------------------------------------------------
# 5) 碰撞时不自动创建事件
# ---------------------------------------------------------------------------

def test_collision_tiles_do_not_create_events(tmp_path):
    rec, video, ldir = _record(tmp_path)
    mem = _mem()
    rows = [
        _det("9万", 100, origin_zone="对家", origin_conf=0.9),
        _det("3筒", 180, origin_zone="上家", origin_conf=0.9),
        _det("7条", 260, origin_zone="我", origin_conf=0.9),
    ]
    _settle(mem, rows, 1.0)
    out = _upd(mem, 10.0, [
        _det("9万", 300, origin_zone="对家", origin_conf=0.9),
        _det("7条", 260, origin_zone="我", origin_conf=0.9),
    ])
    by_tile = {r["tile"]: r for r in out}
    assert by_tile["9万"]["collision"] is True and by_tile["3筒"]["collision"] is True
    saved: set[tuple] = set()
    _sync_track_events(rec, mem, out, 10.0, 1920, 1080, saved)
    evs = learning.list_recognition_events(video, learning_dir=ldir)
    # 碰撞区里的牌不生成事件；没被牵连的 7条 正常生成
    assert [e["tile"] for e in evs] == ["7条"]
    # 连续几帧仍然碰撞 → 依旧不生成
    for i in range(1, 4):
        out = _upd(mem, 10.0 + i, [
            _det("9万", 300, origin_zone="对家", origin_conf=0.9),
            _det("7条", 260, origin_zone="我", origin_conf=0.9),
        ])
        _sync_track_events(rec, mem, out, 10.0 + i, 1920, 1080, saved)
    evs = learning.list_recognition_events(video, learning_dir=ldir)
    assert [e["tile"] for e in evs] == ["7条"]


# ---------------------------------------------------------------------------
# 6) 移动中不覆盖已确认牌名；多帧一致才改判，冲突保留候选
# ---------------------------------------------------------------------------

def test_moving_tile_keeps_label_until_multiframe_evidence():
    mem = _mem()
    out = _settle(mem, [_det("5万", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    # 第 1 帧大位移 + 模型说 6万：牌名仍是 5万
    out = _upd(mem, 10.0, [_det("6万", 160, conf=0.95)])
    assert out[0]["tile"] == "5万"
    # 第 2 帧：进入移动/复核，仍不改牌名
    out = _upd(mem, 11.0, [_det("6万", 160, conf=0.95)])
    assert out[0]["tile"] == "5万"
    # 第 3 帧：连续 2 帧证据一致 → 允许按多帧证据改判
    out = _upd(mem, 12.0, [_det("6万", 160, conf=0.95)])
    assert out[0]["tile"] == "6万" and out[0]["locked"] is True
    assert any("大幅移动" in f["reason"] for f in mem.fixes)


def test_conflicting_reid_candidates_keep_old_label():
    mem = _mem()
    _settle(mem, [_det("5万", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    for i, tile in enumerate(["6万", "9万", "6万", "9万", "6万"]):
        out = _upd(mem, 10.0 + i, [_det(tile, 160, conf=0.9)])
    assert out[0]["tile"] == "5万"
    assert len(out[0]["reid_candidates"]) >= 2


# ---------------------------------------------------------------------------
# 7) 归属 unknown：多只手同时动 / 没有证据时不猜
# ---------------------------------------------------------------------------

def test_owner_unknown_when_hands_ambiguous_or_no_evidence():
    mem = _mem()
    row = _det("西风", 100, origin_zone="我", origin_conf=0.9, origin_ambiguous=True)
    out = _place(mem, [row], 1.0)
    assert out[0]["zone"] == ""
    assert out[0]["zone_source"] == "origin_ambiguous"
    assert out[0]["zone_uncertain"] is True and out[0]["owner_unknown"] is True
    # 后面的牌也不会被硬判成确定玩家
    out2 = _place(mem, [row, _det("北风", 500)], 3.0)
    nb = [r for r in out2 if r["tile"] == "北风"][0]
    assert nb["zone_uncertain"] is True and nb["owner_unknown"] is True

    mem2 = _mem()
    out3 = _place(mem2, [_det("东风", 100, zone="上家")], 1.0)
    assert out3[0]["zone_source"] == "det"
    assert out3[0]["zone_uncertain"] is True and out3[0]["owner_unknown"] is True


# ---------------------------------------------------------------------------
# 8) 用户手动修正不被自动识别覆盖
# ---------------------------------------------------------------------------

def test_user_correction_is_not_overwritten_after_move(tmp_path):
    rec, video, ldir = _record(tmp_path)
    mem = _mem()
    out = _settle(mem, [_det("5万", 100, origin_zone="对家", origin_conf=0.9)], 1.0)
    tid = out[0]["track_id"]
    mem.confirm(tid, tile="5万", zone="我")
    out = mem.rows()
    saved: set[tuple] = set()
    _sync_track_events(rec, mem, out, 8.0, 1920, 1080, saved)
    for i in range(5):
        out = _upd(mem, 10.0 + i, [_det("6万", 420, conf=0.95)])
        _sync_track_events(rec, mem, out, 10.0 + i, 1920, 1080, saved)
    r = out[0]
    assert r["track_id"] == tid and r["tile"] == "5万" and r["zone"] == "我" and r["user"] is True
    evs = learning.list_recognition_events(video, learning_dir=ldir)
    assert len(evs) == 1 and evs[0]["tile"] == "5万" and evs[0]["player"] == "我"


# ---------------------------------------------------------------------------
# 9) 事件归属从“未知”补成已知：只补未知，不改已确认
# ---------------------------------------------------------------------------

def test_owner_unknown_waits_for_user_confirmation_before_event(tmp_path):
    rec, video, ldir = _record(tmp_path)
    mem = _mem()
    # 只有静态桌面框，没有看见出牌动作或可靠归属：不得自动落成 player="?" 或猜下家
    out = _settle(mem, [_det("东风", 100, zone="上家")], 1.0)
    assert out[0]["owner_unknown"] is True
    saved: set[tuple] = set()
    diag = {"skipped": []}
    _sync_track_events(rec, mem, out, 8.0, 1920, 1080, saved, diag=diag)
    assert learning.list_recognition_events(video, learning_dir=ldir) == []
    assert any(x["reason"] in ("action_unverified", "owner_unverified") for x in diag["skipped"])
    # 用户明确确认是谁打的之后，才追加事件
    tid = out[0]["track_id"]
    mem.confirm(tid, zone="下家")
    out = mem.rows()
    _sync_track_events(rec, mem, out, 9.0, 1920, 1080, saved)
    evs = learning.list_recognition_events(video, learning_dir=ldir)
    assert len(evs) == 1 and evs[0]["player"] == "下家"
    eid = evs[0]["id"]
    # 之后画面变化/移动，也不会把已确认归属改回去
    for i in range(4):
        out = _upd(mem, 10.0 + i, [_det("东风", 400, conf=0.95)])
        _sync_track_events(rec, mem, out, 10.0 + i, 1920, 1080, saved)
    evs = learning.list_recognition_events(video, learning_dir=ldir)
    assert len(evs) == 1 and evs[0]["player"] == "下家" and evs[0]["tile"] == "东风"


def test_moderate_origin_hint_is_used_but_remains_uncertain():
    origin = {"player": "下家", "samples": 3, "confidence": 0.65, "ambiguous": False}
    assert _origin_hint_usable(origin)
    assert not _origin_hint_usable({**origin, "confidence": 0.59})
    assert not _origin_hint_usable({**origin, "samples": 1})
    assert not _origin_hint_usable({**origin, "ambiguous": True})

    # 0.60–0.72 的手来向可作为“待确认”候选，但不能凭它直接认定出牌人。
    mem = _mem(start_player=None)
    out = _settle(
        mem,
        [_det("9万", 100, origin_zone="下家", origin_conf=0.65)],
        1.0,
    )
    row = next(r for r in out if r["tile"] == "9万")
    assert row["zone"] == "下家"
    assert row["zone_source"] == "origin"
    assert row["zone_uncertain"] is True
    assert row["owner_unknown"] is True
