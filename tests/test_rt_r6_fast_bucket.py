# -*- coding: utf-8 -*-
"""RT_r6 单测：fast 整秒桶误触发候选(MAHJONG_FAST_BUCKET_FIX)。纯逻辑，不起线程/不跑模型。"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mahjong.live_server import _compute_fast, _fast_bucket_fix_enabled  # noqa


def _original_expr(chase, last_t_seen, last_bucket, run_t, afl):
    """当前生产逐字节原式（关闭态必须与之完全一致）。"""
    return (chase > 0) or (
        last_t_seen is not None and (run_t - last_t_seen) >= afl
    ) or (last_bucket is not None and (run_t - float(last_bucket)) >= afl)


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("MAHJONG_FAST_BUCKET_FIX", raising=False)
    assert _fast_bucket_fix_enabled() is False
    monkeypatch.setenv("MAHJONG_FAST_BUCKET_FIX", "1")
    assert _fast_bucket_fix_enabled() is True


def test_off_matches_original_grid():
    # 关闭态与原始表达式在网格上逐点一致
    for chase in (0, 1):
        for lts in (None, 41.0, 42.9):
            for lb in (None, 41, 42):
                for run_t in (42.0, 42.15, 43.15, 44.0):
                    for afl in (1.1, 1.8):
                        assert _compute_fast(chase, lts, lb, run_t, afl, False) == _original_expr(chase, lts, lb, run_t, afl)


def test_misfire_reproduced_when_off():
    # 上一帧 42.9（bucket=42），下一帧 43.15（真实间隔仅 0.25s，worker 未落后）
    # _afl=1.1：关闭态被整秒桶误判为 fast=True；开启态应为 False
    assert _compute_fast(0, 42.9, 42, 43.15, 1.1, bucket_fix=False) is True
    assert _compute_fast(0, 42.9, 42, 43.15, 1.1, bucket_fix=True) is False


def test_real_lag_still_fast_both():
    # 真实间隔 2.0s >= _afl=1.8 → 无论开关都应 fast
    assert _compute_fast(0, 41.0, 41, 43.0, 1.8, False) is True
    assert _compute_fast(0, 41.0, 41, 43.0, 1.8, True) is True


def test_chase_always_fast_both():
    assert _compute_fast(3, 43.0, 43, 43.1, 1.8, False) is True
    assert _compute_fast(3, 43.0, 43, 43.1, 1.8, True) is True


def test_keepup_not_fast_both():
    # 正常 0.3s 步进、未跨多桶 → 都不 fast
    assert _compute_fast(0, 43.0, 43, 43.3, 1.8, False) is False
    assert _compute_fast(0, 43.0, 43, 43.3, 1.8, True) is False


def test_first_frame_no_state():
    # last_t_seen/last_bucket 均 None、chase=0 → 不 fast
    assert _compute_fast(0, None, None, 41.0, 1.1, False) is False
    assert _compute_fast(0, None, None, 41.0, 1.1, True) is False


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
