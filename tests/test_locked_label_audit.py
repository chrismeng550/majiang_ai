# -*- coding: utf-8 -*-
"""locked_label_audit 纯合成单测（不读 pkl/GT/模型，不跑 ONNX）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.table_memory import TableMemory
from mahjong.river_ledger import apply_strict_lock_policy
from mahjong.locked_label_audit import install_displaced_track_release


def _mem():
    m = TableMemory({"西风": 4, "白板": 4, "北风": 4}, ownership=False)
    apply_strict_lock_policy(m)
    return m


def _row(x, tile="西风", conf=0.95):
    return {"box": [x, 330, x + 80, 380], "tile": tile, "conf": conf, "det_conf": conf,
            "det_tile": tile, "cls_tile": tile, "cls_conf": 0.96, "sharpness": 200.0, "zone": ""}


def test_disabled_is_noop_and_idempotent():
    m = _mem()
    orig = m.update
    st = install_displaced_track_release(m, enabled=False, config={"release_px": 1, "streak_required": 1})
    assert st["enabled"] is False and st["installed"] is False
    assert m.update == orig
    for t in range(5):
        m.update(1.0 + t, [_row(800)], fast=False)
    for tr in m._tracks.values():
        assert tr.label in ("西风", "1万", "白板") or tr.label is not None  # 不因 enabled=False 被删


def test_releases_displaced_locked_track_without_renaming_and_keeps_stationary():
    m = _mem()
    install_displaced_track_release(m, enabled=True, config={"release_px": 45, "streak_required": 2, "only_nonfast": True})
    # 让 (800,330) 处轨迹锁定
    for i in range(4):
        m.update(10.0 + i * 0.4, [_row(800, "西风")], motion=None, fast=False)
    locked = [tr for tr in m._tracks.values() if tr.label is not None]
    assert locked, "synthetic setup should lock at least one track"
    locked_tid = locked[0].track_id
    label_before = m._tracks[locked_tid].label
    anchors = m._displaced_release_anchors
    assert locked_tid in anchors

    # 现在在 1200px 处出现一个不同牌（模拟原锁定框绑定漂到 400px 外）：连续 2 帧位移 >45
    # 直接把该轨迹观测位置改到远处检测框（通过 update 输入同一个框向左/右大跳，或直接模拟漂移）
    # 用 orig_update 包一层把 tr.box 在观测后推到 1200（模拟轨迹内部换绑）
    inner_update = m.update

    # 构造无运动下轨迹框跳走的情况：安装包装器内部是在 orig_update 后读取 tr.box
    # 用 subclass 桩更简单：新建独立测试实例手动驱动 wrapped_update
    m2 = _mem()

    class FakeTr:
        def __init__(self):
            self.track_id = 7
            self.label = "西风"
            self.box = [800, 330, 880, 380]
            self.removed = False
            self.user_fixed = False
            self.claimed = False
            self.meld_id = None
            self.retracted = False

    fake = FakeTr()
    state = {"box": [800, 330, 880, 380]}

    def fake_update(t, rows=None, motion=None, *a, **kw):
        fake.box = list(state["box"])
        m2._tracks = {7: fake}
        return {"ok": True}

    m2.update = fake_update
    install_displaced_track_release(m2, enabled=True, config={"release_px": 45, "streak_required": 2, "only_nonfast": True})
    import numpy as np
    MID = np.eye(3)
    m2.update(10.0, motion=None, fast=False)  # 建立锚点 800（初始记录不要求 motion）
    state["box"] = [810, 330, 890, 380]
    m2.update(10.4, motion=MID, fast=False)  # 位移 10 <=45 不动
    assert 7 in m2._tracks

    state["box"] = [900, 330, 980, 380]  # 离锚点 100 >45
    m2.update(10.6, motion=None, fast=False)  # motion 无效：不累加也不清零
    assert 7 in m2._tracks
    m2.update(10.8, motion=MID, fast=False)   # 有效 motion 第 1 帧：streak=1
    assert 7 in m2._tracks, "第 1 帧有效位移只累计 streak=1 不应释放"
    m2.update(11.2, motion=MID, fast=False)   # 有效 motion 第 2 帧：streak=2 触发释放
    assert 7 not in m2._tracks, "连续 2 帧有效 motion 位移 >45 必须退役旧轨迹绑定"
    assert fake.label == "西风", "释放绝不改写轨迹 label"
    assert m2._displaced_release_stats["released_total"] == 1


def test_motion_compensation_and_protected_flags():
    m = _mem()
    from types import SimpleNamespace

    def mk_tr(tid, x):
        return SimpleNamespace(track_id=tid, label="西风", box=[x, 330, x + 80, 380],
                               removed=False, user_fixed=False, claimed=False, meld_id=None,
                               event_frozen=False, mark_key=None, retracted=False)

    positions = {1: 800, 2: 900}
    trs = {1: mk_tr(1, 800), 2: mk_tr(2, 900)}
    trs[2].user_fixed = True

    def fake_update(t, rows=None, motion=None, *a, **kw):
        for tid, tr in trs.items():
            tr.box = [positions[tid], 330, positions[tid] + 80, 380]
        m._tracks = dict(trs)
        return None

    m.update = fake_update
    install_displaced_track_release(m, enabled=True, config={"release_px": 45, "streak_required": 2})

    # 帧 1：建立锚点（motion=None 允许初始记录）
    m.update(1.0, motion=None, fast=False)
    # 帧 2、3：整幅画面随相机 motion 平移 +100px（M 平移矩阵）同时轨迹框也 +100 → 运动补偿后位移≈0，绝不释放
    import numpy as np
    M = np.array([[1.0, 0.0, 100.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    positions[1] += 100; positions[2] += 100
    m.update(1.3, motion=M, fast=False)
    positions[1] += 100; positions[2] += 100
    m.update(1.6, motion=M, fast=False)
    assert 1 in m._tracks and 2 in m._tracks, "相机整体平移被 motion 补偿后不应释放"

    # 轨迹 1 相对相机额外漂到远处（有效 identity motion 连续 2 帧），user_fixed 的轨迹 2 同样漂也不释放
    I3 = np.eye(3)
    positions[1] += 200; positions[2] += 200
    m.update(1.9, motion=I3, fast=False)
    positions[1] += 200; positions[2] += 200
    m.update(2.2, motion=I3, fast=False)
    assert 1 not in m._tracks and 2 in m._tracks, "user_fixed 轨迹永不释放；普通漂移轨迹释放"


def test_reset_clears_anchors_and_never_releases_unlabeled():
    m = _mem()
    from types import SimpleNamespace

    def tr_of(tid, lbl):
        return SimpleNamespace(track_id=tid, label=lbl, box=[800, 330, 880, 380],
                               removed=False, user_fixed=False, claimed=False, meld_id=None,
                               event_frozen=False, mark_key=None, retracted=False)

    trs = {1: tr_of(1, None)}
    def fake_update(t, rows=None, motion=None, *a, **kw):
        m._tracks = {k: v for k, v in trs.items()}
        return None
    m.update = fake_update
    m._reset = lambda: None
    install_displaced_track_release(m, enabled=True, config={"release_px": 20, "streak_required": 1})
    m.update(10.0, motion=None)
    trs[1].box = [1200, 330, 1280, 380]  # 未锁名轨迹 drift 不释放
    m.update(10.5, motion=None)
    assert 1 in m._tracks
    # 回拖触发 wrapped_reset 清空 anchors
    m._reset()
    assert m._displaced_release_anchors == {}
