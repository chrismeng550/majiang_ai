# -*- coding: utf-8 -*-
"""死牌身份修复 P0 单测（#41 几何回绑 + #42 解绑转 _gone，默认关）。

口径与方案 docs/死牌重新识别_函数级定位与修复方案_20261228.md 一致：
- 几何回绑：已锁名死牌不看检测牌名回绑（开关 MAHJONG_DEAD_TILE_REBIND / dead_tile_rebind）；
  回绑不改 label/seq/first_t；同物理位置已有活轨迹时不接。
- 解绑转 _gone：位移解绑后轨迹进 _gone 保留 label/seq/first_t（开关 MAHJONG_RELEASE_TO_GONE /
  release_to_gone）；开关关时旧行为不变。
"""
import pytest

from mahjong.table_memory import TableMemory
from mahjong.locked_label_audit import install_displaced_track_release


def _det(tile, x, y=300, w=80, h=100, conf=0.95):
    return {"box": [x, y, x + w, y + h], "tile": tile, "conf": conf, "zone": "下家"}


# 与 tests/test_table_memory.py 的 HAND 对齐：喂手牌 = 已发牌，牌才进历史
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]


def _upd(mem, t, dets, **kw):
    kw.setdefault("hand_tiles", HAND)
    return mem.update(t, dets, **kw)


def _mem(**kw):
    kw.setdefault("live_tracking", True)
    kw.setdefault("ownership", False)
    kw.setdefault("lock_min_hits", 1)
    return TableMemory(**kw)


# ---------------------------------------------------------------------------
# #41 几何回绑：_revive_gone 异名高置信不再一票否决（已锁名死牌）
# ---------------------------------------------------------------------------

def _gone_setup(**mem_kw):
    """西风@400 已确认后消失 4 帧进 _gone（remove_locked_after=3）。"""
    mem = _mem(remove_locked_after=3, **mem_kw)
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, [_det("西风", 400, conf=0.95), _det("9万", 700, conf=0.95)])
    h0 = {r["tile"]: r for r in mem.history_rows()}
    tid = h0["西风"]["track_id"]
    for k in range(4):
        _upd(mem, 3.5 + k * 0.5, [_det("9万", 700, conf=0.95)])
    assert any(t.track_id == tid for t in mem._gone)
    return mem, h0["西风"], tid


def test_geo_rebind_off_high_conf_mismatch_stays_new():
    """开关关（默认）：异名高置信 → 不复活，当新牌（旧行为）。"""
    mem, xf0, tid = _gone_setup()
    out = _upd(mem, 5.6, [_det("9万", 700, conf=0.95), _det("4筒", 400, conf=0.90)])
    four = next(r for r in out if r["tile"] == "4筒")
    assert four["track_id"] != tid
    assert any(t.track_id == tid for t in mem._gone)


def test_geo_rebind_on_high_conf_mismatch_revives_original():
    """开关开：异名高置信（conf=0.90）仍按几何复活原 track_id，label/seq/first_t 不变。"""
    mem, xf0, tid = _gone_setup(dead_tile_rebind=True)
    out = _upd(mem, 5.6, [_det("9万", 700, conf=0.95), _det("4筒", 400, conf=0.90)])
    rev = next(r for r in out if r["track_id"] == tid)
    assert rev["tile"] == "西风"
    assert rev["seq"] == xf0["seq"] and rev["first_t"] == xf0["first_t"]
    assert not any(t.track_id == tid for t in mem._gone)


def test_geo_rebind_on_no_tile_revives_original():
    """开关开：无牌名检测在原位（<=0.40 张牌）也复活；开关关时无牌名只认原位仍复活（旧行为不回归）。"""
    mem, xf0, tid = _gone_setup(dead_tile_rebind=True)
    _upd(mem, 5.6, [_det("9万", 700, conf=0.95), _det("", 400, conf=0.6)])
    assert mem._tracks.get(tid) is not None
    assert mem._tracks[tid].label == "西风"


def test_geo_rebind_on_far_dist_still_rejected():
    """开关开：超过 dead_tile_rebind_dist（1.0 张牌=80px）不复活（几何门仍在）。"""
    mem, xf0, tid = _gone_setup(dead_tile_rebind=True)
    out = _upd(mem, 5.6, [_det("9万", 700, conf=0.95), _det("4筒", 400 + 100, conf=0.90)])
    assert not any(r["track_id"] == tid for r in out)
    assert any(t.track_id == tid for t in mem._gone)


def test_geo_rebind_off_by_default():
    """默认构造不带 env 时开关关闭（零回归）。"""
    import os
    assert "MAHJONG_DEAD_TILE_REBIND" not in os.environ
    assert _mem().dead_tile_rebind is False


def test_geo_rebind_env_enables(monkeypatch):
    monkeypatch.setenv("MAHJONG_DEAD_TILE_REBIND", "1")
    assert _mem().dead_tile_rebind is True


# ---------------------------------------------------------------------------
# #42 解绑转 _gone
# ---------------------------------------------------------------------------

def _release_setup(**kw):
    """西风@400 已确认锁名。install 后先喂一帧原位（建锚点@400），再连续喂 >release_px 的同名位移。"""
    import numpy as np

    mem = _mem(remove_locked_after=3)
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, [_det("西风", 400, conf=0.95)])
    tr = next(t for t in mem._tracks.values() if t.label == "西风")
    return mem, tr.track_id, np.eye(3)


def _install_release(mem, *, release_to_gone=False):
    return install_displaced_track_release(
        mem, enabled=True,
        config={"release_px": 45, "streak_required": 2, "only_nonfast": True},
        release_to_gone=release_to_gone,
    )


def test_release_to_gone_off_by_default_keeps_old_behavior():
    """release_to_gone=False（默认）：释放后轨迹消失（不进 _gone），行为与 57d3b3d 一致。"""
    mem, tid, I3 = _release_setup()
    _install_release(mem)
    _upd(mem, 3.0, [_det("西风", 400, conf=0.95)], motion=I3, fast=False)   # 建锚点@400
    assert mem._displaced_release_stats["released_total"] == 0
    for k in range(2):
        _upd(mem, 3.5 + k * 0.5, [_det("西风", 600, conf=0.95)], motion=I3, fast=False)
    assert mem._displaced_release_stats["released_total"] == 1
    assert tid not in mem._tracks
    assert not any(t.track_id == tid for t in mem._gone)


def test_release_to_gone_preserves_identity():
    """release_to_gone=True：释放后进 _gone，label/seq/first_t 保留，removed=True 且不设 retracted，
    box 复位到锚点（事实 B），历史不消失。"""
    mem, tid, I3 = _release_setup()
    h0 = next(r for r in mem.history_rows() if r["tile"] == "西风")
    _install_release(mem, release_to_gone=True)
    _upd(mem, 3.0, [_det("西风", 400, conf=0.95)], motion=I3, fast=False)   # 建锚点@400
    for k in range(2):
        _upd(mem, 3.5 + k * 0.5, [_det("西风", 600, conf=0.95)], motion=I3, fast=False)
    assert mem._displaced_release_stats["released_total"] == 1
    assert tid not in mem._tracks
    gone = [t for t in mem._gone if t.track_id == tid]
    assert gone, "解绑转 _gone 后轨迹必须留在 _gone"
    tr = gone[0]
    assert tr.label == "西风"
    assert tr.seq == h0["seq"] and tr.first_t == h0["first_t"]
    assert tr.removed is True and tr.retracted is False
    # 事实 B：退役轨迹 box 复位到运动补偿后锚点（400），不再停在漂移位 600
    assert tr.box[0] == 400 and tr.box[2] == 480
    assert tr.vel == (0.0, 0.0) and tr.settled is False and tr.settled_box is None
    # 历史仍有一条西风（_gone 参与 _history），且 box 不在漂移位
    hist = [r for r in mem.history_rows() if r["track_id"] == tid]
    assert len(hist) == 1 and hist[0]["box"][0] == 400


def test_release_to_gone_then_revive_reuses_original():
    """release_to_gone + dead_tile_rebind：解绑转 _gone 后原位重现复活原 track_id，
    seq/first_t/label 不变，且不新建第二个身份。"""
    mem, tid, I3 = _release_setup()
    h0 = next(r for r in mem.history_rows() if r["tile"] == "西风")
    mem.dead_tile_rebind = True  # 运行时开启（与 env 开启等价）
    _install_release(mem, release_to_gone=True)
    _upd(mem, 3.0, [_det("西风", 400, conf=0.95)], motion=I3, fast=False)   # 建锚点@400
    for k in range(2):
        _upd(mem, 3.5 + k * 0.5, [_det("西风", 600, conf=0.95)], motion=I3, fast=False)
    assert any(t.track_id == tid for t in mem._gone)
    # 原位置（400）重现：复活原轨迹（锚点复位后 dist=0，走 in_place 通道）
    _upd(mem, 4.6, [_det("西风", 400, conf=0.95)])
    tr = mem._tracks.get(tid)
    assert tr is not None and tr.seq == h0["seq"] and tr.first_t == h0["first_t"]
    assert tr.label == "西风"
    assert not any(t.track_id == tid for t in mem._gone)
    assert sum(1 for r in mem.history_rows() if r["track_id"] == tid) == 1
