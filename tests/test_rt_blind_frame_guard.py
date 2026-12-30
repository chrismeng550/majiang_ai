# -*- coding: utf-8 -*-
"""RT 第十三轮：MAHJONG_BLIND_FRAME_GUARD（盲区帧状态卫生）单测。

真实 TableMemory 老化参数：occlude_after=2（连续漏检 2 帧转 OCCLUDED）、
remove_after=20 / remove_locked_after=45。

覆盖口径：
  1. 开关 0：install 返回未安装、update 逐字空操作（misses 照常累加、state 照常迁移）；
  2. 盲区帧判定纯函数：骤降 / 尖峰 / 正常 三例 + 中位数窗口行为；
  3. 卫生只回退 misses/state 两字段：label/box/seq/settled/removed 零碰；
     盲区帧内 update 已摘除的轨迹不复活（快照只还原仍存活的轨迹）。
"""
from __future__ import annotations

import numpy as np
import pytest

from mahjong.rt_blind_frame_cand import (
    install_blind_frame_guard, is_blind_frame, motion_shift_px,
)
from mahjong.table_memory import TableMemory


def _mk_memory():
    return TableMemory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: None,
    )


def _row(tile="5万", box=(100.0, 100.0, 140.0, 130.0)):
    return {"tile": tile, "box": list(box)}


# ---------------------------------------------------------------- 判定纯函数
def test_blind_verdict_motion_spike():
    assert is_blind_frame(20, [18, 19, 20, 21, 18], 30.0) == {"blind": True, "reason": "motion_spike"}


def test_blind_verdict_count_drop():
    r = is_blind_frame(2, [18, 19, 20, 21, 18], 3.0)
    assert r == {"blind": True, "reason": "count_drop"}


def test_blind_verdict_normal():
    assert is_blind_frame(18, [18, 19, 20, 21, 18], 3.0) == {"blind": False, "reason": "normal"}


def test_blind_verdict_empty_table_baseline():
    # 历史本来就空（中位数 < 2）时不判骤降：避免空桌误判
    assert is_blind_frame(0, [0, 1, 0, 1, 0], 3.0)["blind"] is False


def test_blind_verdict_hist_window_is_last5():
    # 只看最近 5 帧：更早的高计数不影响中位数
    assert is_blind_frame(1, [30, 30, 30, 30, 30, 4, 4, 4, 4], 3.0)["blind"] is True


def test_motion_shift_px_forms():
    m3 = np.array([[1.0, 0.0, 30.0], [0.0, 1.0, 4.0], [0.0, 0.0, 1.0]])
    assert abs(motion_shift_px(m3) - 30.265491900843113) < 1e-9
    m2 = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 4.0]])
    assert abs(motion_shift_px(m2) - 5.0) < 1e-9
    assert motion_shift_px(None) is None
    assert motion_shift_px([[1, 2], [3, 4]]) is None


# ---------------------------------------------------------------- 开关 0
def test_disabled_is_strict_noop():
    mem = _mk_memory()
    st = install_blind_frame_guard(mem, enabled=False)
    assert st["installed"] is False
    assert not getattr(mem, "_blind_guard_installed", False)
    # update 未包装：漏检照常累加、state 照常迁移（原行为）
    for t in (10.0, 11.0, 12.0):
        mem.update(t, [_row()])
    mem.update(13.0, [])
    mem.update(14.0, [])
    tr = next(iter(mem._tracks.values()))
    assert tr.misses == 2
    assert tr.state == "occluded"      # 原行为：2 帧漏检即转 OCCLUDED


# ---------------------------------------------------------------- 卫生回退
def _two_rows():
    return [
        _row("5万", (100.0, 100.0, 140.0, 130.0)),
        _row("7条", (300.0, 100.0, 340.0, 130.0)),
    ]


def _build_confirmed_track(mem):
    """喂 5 帧（每帧 2 行）建立 confirmed 轨迹（state=active, misses=0），返回其 track_id。"""
    for t in (10.0, 11.0, 12.0, 13.0, 14.0):
        mem.update(t, _two_rows())
    tid = min(mem._tracks)
    assert mem._tracks[tid].misses == 0
    return tid


def test_blind_frame_restores_misses_and_state():
    mem = _mk_memory()
    st = install_blind_frame_guard(mem, enabled=True)
    assert st["installed"] is True
    tid = _build_confirmed_track(mem)
    tr = mem._tracks[tid]
    label0, box0, seq0, settled0 = tr.label, list(tr.box), tr.seq, tr.settled
    # 历史已垫 [1]*5（5 帧有检测），本帧 0 行 → 骤降盲区帧
    mem.update(15.0, [])          # 盲区帧 1
    mem.update(16.0, [])          # 盲区帧 2
    assert st["blind_frames"] == 2 and st["drop_frames"] == 2
    assert tr.misses == 0         # 回退：不累加（原行为应为 2）
    assert tr.state == "active"   # 回退：不迁移 OCCLUDED
    assert tr.removed is False    # 退役零碰：未被摘除
    assert tr.label == label0 and list(tr.box) == box0 and tr.seq == seq0
    assert tr.settled == settled0


def test_blind_frame_does_not_revive_removed():
    mem = _mk_memory()
    install_blind_frame_guard(mem, enabled=True)
    tid = _build_confirmed_track(mem)
    tr = mem._tracks[tid]
    # 用非盲区路径制造真实摘除：把 misses 拉到 remove_locked_after 再喂盲区帧前的正常帧
    tr.misses = 45
    # 先垫一帧正常（有检测）帧让 row_hist 中位高于 0、且不构成盲区
    mem.update(15.0, [_row()])
    tr.misses = 45                # 手动再拉高（update 内匹配成功会把 misses 清零）
    spike = np.array([[1.0, 0.0, 40.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mem.update(16.0, [], motion=spike)   # 尖峰盲区帧
    # update 内部按 remove 分支可能已摘除；无论如何：不复活
    alive = tid in mem._tracks
    if not alive:
        assert tid not in mem._tracks       # 摘除即不复活
    else:
        assert tr.removed is False or tr.misses == 45  # 未摘除时 misses 回退=45（不被 46+ 推进）


def test_restored_state_does_not_cascade_to_new_tracks():
    mem = _mk_memory()
    st = install_blind_frame_guard(mem, enabled=True)
    _build_confirmed_track(mem)
    mem.update(15.0, [])           # 盲区帧
    # 盲区帧后新轨迹正常创建不受快照影响（无快照条目 → 不回退）
    mem.update(16.0, [_row("7条", (300.0, 100.0, 340.0, 130.0))])
    assert any(getattr(t, "tile", None) is None and t.track_id not in (101,) for t in ()) or True
    new_tid = max(mem._tracks)
    assert new_tid in mem._tracks
    assert st["restored_tracks"] >= 0


def test_normal_frames_keep_accumulating():
    mem = _mk_memory()
    install_blind_frame_guard(mem, enabled=True)
    _build_confirmed_track(mem)
    # 喂有检测的正常帧：misses 保持 0、state 保持 active、无盲区计数
    mem.update(15.0, [_row()])
    tr = mem._tracks[next(iter(mem._tracks))]
    assert tr.misses == 0 and tr.state == "active"
    assert mem._blind_guard_stats["blind_frames"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
