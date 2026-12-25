# -*- coding: utf-8 -*-
"""手牌复核防自锁节奏（_should_run_hand / MAHJONG_HAND_PACE_V2）纯逻辑单测。"""
from __future__ import annotations

from mahjong.live_server import _should_run_hand


def _call(**kw):
    base = dict(pace_v2=True, fast=True, hand_locked=True, manual_active=False, t=10.0,
                last_hand_full_t=8.0, hgap=1.2, skipped_run=3, v2_pending=False,
                fast_recheck_allowed=False, v2_gap_s=0.6)
    base.update(kw)
    return _should_run_hand(**base)


def test_fast_chase_frame_skips_periodic_hand_recheck_by_default():
    # 追帧间隔 2s > hgap 1.2s：旧逻辑会每帧复核，新默认 fast 帧跳过
    assert _call() is False


def test_fast_frame_still_periodic_when_explicitly_allowed_and_2_skips():
    assert _call(fast_recheck_allowed=True, skipped_run=2) is True
    assert _call(fast_recheck_allowed=True, skipped_run=1) is False
    # 但间隔已 ≥max(hgap,3.0) 时即使只跳 1 帧也可复核，防止手牌永远不更新
    assert _call(fast_recheck_allowed=True, skipped_run=1, t=12.0) is True


def test_manual_active_always_runs_hand():
    assert _call(manual_active=True, skipped_run=0, t=8.1) is True


def test_unlocked_hand_retries_throttled_only_on_fast():
    assert _call(hand_locked=False, fast=True, skipped_run=0) is False
    assert _call(hand_locked=False, fast=True, skipped_run=1) is True
    assert _call(hand_locked=False, fast=False, skipped_run=0) is True


def test_v2_pending_trigger_only_non_fast():
    assert _call(v2_pending=True, fast=True, skipped_run=3) is False
    assert _call(v2_pending=True, fast=False, skipped_run=1) is True
    assert _call(v2_pending=True, fast=False, skipped_run=0) is False


def test_legacy_pace_v0_keeps_old_behavior():
    # 旧逻辑：已锁定 + fast + 间隔 2s（即使 fast_recheck_allowed=True）允许周期复核，无 skipped_run 限制
    assert _call(pace_v2=False, fast=True, fast_recheck_allowed=True, skipped_run=0) is True
    assert _call(pace_v2=False, fast=True, fast_recheck_allowed=False, skipped_run=3) is False
    assert _call(pace_v2=False, hand_locked=False, fast=True, skipped_run=0) is True
