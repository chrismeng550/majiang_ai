# -*- coding: utf-8 -*-
"""ML R10：MAHJONG_RECHECK_CONFLICT 冲突感知复核调度单测（预算/优先级/保护/回退一致性）。"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.table_memory import ACTIVE, TableMemory, TileTrack  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402
from mahjong.ml_r8_stale_label_replace_cand import StaleReplaceState, TrackEvidence  # noqa: E402

# 改前实测 201 帧回放 + pick_recheck_ids 快照 SHA256
PRE_EDIT_SHA_OFF = "cc3ca0b432028c95d02c4ee8ed545d47f6da321f2404f8c760bf9e30fc89b7f6"
PRE_EDIT_SHA_R8ON = "0236503a840f23813fc1d02789f673ab261a2a49a92e717ec3634301d6d98c77"


def _mem(**kw):
    return TableMemory({str(t): 4 for t in BASIC_TILE_NAMES},
                       turn_order=("我", "下家", "对家", "上家"), ownership=False, **kw)


def _mk_track(tid, label="1万", x=None, **kw):
    xx = float(x if x is not None else tid * 120)
    tr = TileTrack(tid, tid, [xx, 300.0, xx + 80.0, 420.0], "下家", 1.0, [xx, 300.0, xx + 80.0, 420.0], 2.0)
    tr.label = label
    tr.confirmed = True
    tr.hits = 5
    tr.state = ACTIVE
    for k, v in kw.items():
        setattr(tr, k, v)
    return tr


def _eligible(tr):
    return not (
        tr.label is None or tr.removed or tr.moving
        or tr.user_fixed or tr.event_frozen or tr.mark_key is not None
        or tr.claimed or tr.meld_id is not None
        or tr.state != ACTIVE or tr.misses > 1
    )


def test_default_off_and_snapshot_sha256(monkeypatch):
    import os
    saved_env = dict(os.environ)
    try:
        monkeypatch.delenv("MAHJONG_RECHECK_CONFLICT", raising=False)
        assert _mem().recheck_conflict is False
        sys.path.insert(0, str(ROOT / "outputs/handoff_1226/ML_r10/scripts"))
        sys.path.insert(0, str(ROOT / "outputs/pkg_live"))
        if not (ROOT / "outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl").exists():
            pytest.skip("改前基准缓存 cache_dyn_40_100_s3_v5.pkl 不在本机（仅旧机器/未随库），跳过逐位比对")
        import sched_off_snapshot as S
        assert S.snap_for_env(None, "0")[0] == PRE_EDIT_SHA_OFF
        assert S.snap_for_env("0", "0")[0] == PRE_EDIT_SHA_OFF
        assert S.snap_for_env("false", "0")[0] == PRE_EDIT_SHA_OFF
        assert S.snap_for_env("0", "1")[0] == PRE_EDIT_SHA_R8ON
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


def test_budget_and_eligibility_preserved(monkeypatch):
    monkeypatch.setenv("MAHJONG_RECHECK_CONFLICT", "1")
    m = _mem()
    m.recheck_conflict = True
    m._tracks[1] = _mk_track(1, label_conflict={"t": 1, "conflict": "2万"})
    m._tracks[2] = _mk_track(2, user_fixed=True)
    m._tracks[3] = _mk_track(3, event_frozen=True)
    m._tracks[4] = _mk_track(4, mark_key="m4")
    m._tracks[5] = _mk_track(5, claimed=True)
    m._tracks[6] = _mk_track(6, meld_id=9)
    m._tracks[7] = _mk_track(7, moving=True)
    m._tracks[8] = _mk_track(8, misses=5)
    for i in range(10, 18):
        m._tracks[i] = _mk_track(i)
    for budget in (0, 1, 2, 3, 4, 20):
        ids = m.pick_recheck_ids(10.0, budget)
        assert len(ids) <= budget
        assert len(ids) == len(set(ids))
        for tid in ids:
            assert _eligible(m._tracks[tid]), f"不合格轨迹 {tid} 被选中"
    assert m.pick_recheck_ids(10.0, 0) == []


def test_prioritizes_label_conflict_over_older_normal_tracks(monkeypatch):
    monkeypatch.setenv("MAHJONG_RECHECK_CONFLICT", "1")
    m = _mem()
    # 4 个普通轨迹很久未复核（_recheck_last=0），2 个 label_conflict 轨迹最近刚复核过（last=9.9）
    for i in range(1, 5):
        m._tracks[i] = _mk_track(i)
        m._recheck_last[i] = 0.0
    m._tracks[10] = _mk_track(10, label_conflict={"t": 9.8, "conflict": "5筒"})
    m._recheck_last[10] = 9.9
    m._tracks[11] = _mk_track(11, label_conflict={"t": 9.8, "conflict": "7万"})
    m._recheck_last[11] = 9.9
    ids = m.pick_recheck_ids(10.0, 4)
    assert set(ids[:2]) == {10, 11}, f"label_conflict 未被最优先选中: {ids}"


def test_wait_streak_tracks_get_consecutive_rechecks(monkeypatch):
    monkeypatch.setenv("MAHJONG_RECHECK_CONFLICT", "1")
    monkeypatch.setenv("MAHJONG_ML_R8_STALE_REPLACE", "1")
    m = _mem()
    assert m.ml_r8_stale_replace is True
    m._stale_replace_state = StaleReplaceState()
    # A：正在等 ML R8 第 2 帧 streak（rank 0），虽然刚刚复核过 last=10.1；
    # B：有 label_conflict 但还没进状态机（rank 1）；其余普通轨迹（rank 3）
    m._tracks[1] = _mk_track(1)
    m._recheck_last[1] = 10.1
    m._stale_replace_state.tracks[1] = TrackEvidence(tile="北风", streak=1, first_t=10.1, last_t=10.1)
    m._tracks[2] = _mk_track(2, label_conflict={"t": 10.0, "conflict": "西风"})
    m._recheck_last[2] = 5.0
    for i in range(10, 14):
        m._tracks[i] = _mk_track(i)
        m._recheck_last[i] = 0.0

    ids1 = m.pick_recheck_ids(10.3, 2)
    assert ids1[0] == 1 and 1 in ids1, f"WAIT_STREAK 未排第一: {ids1}"
    # 模拟第 1 次已把 streak 推进到 1（第 2 帧来时仍是同一轨迹），下一轮继续优先给同一轨迹
    ids2 = m.pick_recheck_ids(10.6, 2)
    assert ids2[0] == 1, f"未能在下一帧连续给同一 WAIT_STREAK 轨迹复核: {ids2}"

    # 已达 max_changes=2 的轨迹不再占 rank 0
    m._stale_replace_state.tracks[1].changes = 2
    m._stale_replace_state.tracks[1].last_replace_t = 10.3
    m._tracks[2] = _mk_track(2)  # 非冲突普通轨迹
    m._recheck_last[2] = 0.0
    # track 1 有 streak 但 changes>=2 → rank 3；track 10..13 均 last=10.3 已较新，另造一个 older rank 0 校验排序
    m._tracks[5] = _mk_track(5, label_conflict={"t": 10.5, "conflict": "3条"})
    m._recheck_last[5] = 0.0
    ids3 = m.pick_recheck_ids(11.0, 1)
    assert ids3 == [5], f"超 max_changes 后未把位置让给 label_conflict 轨迹: {ids3}"


def test_locked_boxes_excludes_picked_conflict_tracks(monkeypatch):
    monkeypatch.setenv("MAHJONG_RECHECK_CONFLICT", "1")
    m = _mem()
    m._tracks[1] = _mk_track(1, label_conflict={"t": 9, "conflict": "北风"})
    for i in range(2, 8):
        m._tracks[i] = _mk_track(i)
    ids = m.pick_recheck_ids(10.0, 2)
    assert 1 in ids
    known = m.locked_boxes(None, exclude_ids=ids)
    b1 = m._tracks[1].box
    assert b1 not in known, "被挑中的冲突轨迹仍在 locked_boxes 里，会被跳分类"
    # 未被挑中的已锁定轨迹仍在 known 中（预算外不受影响）
    not_picked = [i for i in range(2, 8) if i not in ids]
    assert m._tracks[not_picked[0]].box in known


def test_conflict_and_det_mismatch_rank_above_normal(monkeypatch):
    monkeypatch.setenv("MAHJONG_RECHECK_CONFLICT", "1")
    m = _mem()
    for i in range(1, 7):
        m._tracks[i] = _mk_track(i)
        m._recheck_last[i] = 0.0   # 普通轨迹都很久没复核
    m._tracks[20] = _mk_track(20, conflict=True, det_tile="1万")
    m._recheck_last[20] = 9.8
    m._tracks[21] = _mk_track(21, label="1万", det_tile="9筒")
    m._recheck_last[21] = 9.9
    ids = m.pick_recheck_ids(10.0, 2)
    assert set(ids) == {20, 21}, f"conflict / det!=label 未优先于普通轨迹: {ids}"


def test_env_values_off_vs_on_parse(monkeypatch):
    for v in ("1", "true", "on", "yes"):
        monkeypatch.setenv("MAHJONG_RECHECK_CONFLICT", v)
        assert _mem().recheck_conflict is True
    for v in ("0", "", "off", "false", "no"):
        monkeypatch.setenv("MAHJONG_RECHECK_CONFLICT", v)
        assert _mem().recheck_conflict is False
