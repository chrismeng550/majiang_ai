# -*- coding: utf-8 -*-
"""RT 检测调度去重单测（第八轮）。

口径：
- plan 纯函数去重前后调用数：meld 帧 4→3（full + central + meld×2 → full + wide + yolo=3 含 yolo；
  D-FINE 家族 4→2），普通非 fast 帧不变（2），fast wide_once+skip_hand 帧不变（1）；
- 开关 0 时严格空操作（install 返回 enabled=False、不包装）；
- 接线只在 meld 帧合并宽覆盖，非 meld/fast 帧逐字走原 _stage_table_dets。
"""
import numpy as np

from mahjong.rt_detect_sched_cand import (
    FrameState, plan_detect_calls, plan_detect_calls_dedup, avg_calls_for_trace,
    install_rt_detect_sched, sched_enabled,
)


def _nonfast(idx, *, hand_cands=3):
    return FrameState(fast=False, skip_hand=False, debug=False,
                      table_detect_mode="default", roi=None,
                      meld_roi_enabled=True, detector_loaded=True,
                      roi_frame_index=idx, dfine_hand_candidates=hand_cands)


def test_meld_frame_dedup_saves_two_calls():
    """meld 帧（roi_frame_index % 4 == 0）：去重前 central+meld×2=3 次 ROI，去重后宽覆盖 1 次。"""
    st = _nonfast(0)
    base = plan_detect_calls(st)
    assert base.central_roi is True and base.meld_roi == 2 and base.wide_roi is False
    # full(1) + central(1) + meld(2) + yolo(1) = 5；D-FINE 家族 4 次
    assert base.total_calls() == 5
    ded = plan_detect_calls_dedup(st)
    assert ded.wide_roi is True and ded.central_roi is False and ded.meld_roi == 0
    assert ded.dedup_merged is True
    assert ded.total_calls() == 3  # full + wide + yolo
    assert ded.total_calls() == base.total_calls() - 2


def test_non_meld_frame_unchanged_by_dedup():
    """普通非 fast 帧（非 meld）：去重前后完全一致（整帧 + 中央 ROI 是互补覆盖，不合并）。"""
    for idx in (1, 2, 3, 5, 6, 7):
        st = _nonfast(idx)
        base = plan_detect_calls(st)
        ded = plan_detect_calls_dedup(st)
        assert ded == base or (
            ded.total_calls() == base.total_calls()
            and ded.central_roi == base.central_roi and ded.meld_roi == base.meld_roi
            and ded.wide_roi == base.wide_roi and ded.full_dfine == base.full_dfine
            and ded.hand_yolo == base.hand_yolo and not ded.dedup_merged)


def test_fast_wide_once_skip_hand_unchanged():
    """fast 帧（wide_once + skip_hand）：去重前后只有一次宽 ROI 调用，不变。"""
    st = FrameState(fast=True, skip_hand=True, table_detect_mode="wide_once", roi=True)
    base = plan_detect_calls(st)
    ded = plan_detect_calls_dedup(st)
    assert base.total_calls() == 1 and ded.total_calls() == 1
    assert base.wide_roi is True and ded.wide_roi is True and not ded.dedup_merged


def test_avg_calls_drops_with_dedup():
    """8 帧序列（2 个 meld 帧）：去重后每帧平均调用数下降。"""
    states = [_nonfast(i) for i in range(8)]
    base = avg_calls_for_trace(states, dedup=False)
    ded = avg_calls_for_trace(states, dedup=True)
    assert base["frames"] == 8 and ded["frames"] == 8
    # 8 帧中 2 个 meld 帧（idx 0,4）：去重前 2×5 + 6×3 = 28 → 3.5/帧；去重后 2×3 + 6×3 = 24 → 3.0/帧
    assert base["avg_calls_per_frame"] == 3.5
    assert ded["avg_calls_per_frame"] == 3.0
    assert ded["avg_calls_per_frame"] < base["avg_calls_per_frame"]
    assert ded["dedup_merged_frames"] == 2


def test_sched_disabled_is_noop():
    """开关 0：install 返回 enabled=False 且不包装引擎（严格空操作）。"""
    class FakeEngine:
        _meld_roi_count = 0

        def _stage_table_dets(self, *a, **kw):
            return "orig"

    eng = FakeEngine()
    orig = eng._stage_table_dets
    stats = install_rt_detect_sched(eng, enabled=False)
    assert stats["enabled"] is False and stats["installed"] is False
    assert eng._stage_table_dets == orig
    assert not getattr(eng, "_rt_detect_sched_installed", False)
    assert sched_enabled({}) is False
    assert sched_enabled({"MAHJONG_RT_DETECT_SCHED": "1"}) is True


def test_install_meld_frame_merges_non_meld_passthrough():
    """接线：meld 帧（_meld_roi_count=3 → 本帧自增后 %4==0）走宽覆盖合并；
    非 meld 帧逐字走原 _stage_table_dets。"""
    calls = {"stage": 0, "detect": 0}

    class FakeEngine:
        _meld_roi_count = 3
        _detector = object()
        _lock = __import__("threading").RLock()

        def _detect(self, crop):
            calls["detect"] += 1
            return [{"tile": "西风", "raw_name": "3z", "conf": 0.9,
                     "box": [10.0, 10.0, 90.0, 110.0]}]

        def _stage_table_dets(self, frame, dets, allowed, h, w, hand_band, fast, roi,
                              wide_once, roi_only):
            calls["stage"] += 1
            return [{"orig": True}]

    eng = FakeEngine()
    stats = install_rt_detect_sched(eng, enabled=True)
    assert stats["installed"] is True
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    out = eng._stage_table_dets(frame, [], {"西风"}, 1080, 1920, None,
                                fast=False, roi=None, wide_once=False, roi_only=False)
    assert calls["stage"] == 0, "meld 帧不应走原 _stage_table_dets"
    assert calls["detect"] == 1, "meld 帧应只跑一次宽覆盖 _detect"
    assert eng._meld_roi_count == 4, "节奏计数仍自增"
    assert stats["merged_frames"] == 1
    assert any(d.get("_sched_merged") for d in out)
    # 非 meld 帧：_meld_roi_count=4 → 本帧自增后 5 %4!=0，走原方法
    out2 = eng._stage_table_dets(frame, [], {"西风"}, 1080, 1920, None,
                                 fast=False, roi=None, wide_once=False, roi_only=False)
    assert calls["stage"] == 1 and out2 == [{"orig": True}]
    # fast 帧：直接走原方法
    eng._stage_table_dets(frame, [], {"西风"}, 1080, 1920, None,
                          fast=True, roi=None, wide_once=True, roi_only=False)
    assert calls["stage"] == 2
