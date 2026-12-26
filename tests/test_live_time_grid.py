# -*- coding: utf-8 -*-
"""固定时间栅格采样（MAHJONG_TIME_GRID）调度单测。

用假引擎 + 假读帧器 + 包装 TableMemory.update 的探针验证：
1. 网格对齐与严格单调（t 为 G 整数倍、间隔为 G 整数倍）；
2. 卡顿后按整格向前跳，不逐格补旧帧；
3. target 停住时不重复处理同一网格点（暂停探针不改网格游标）；
4. env MAHJONG_TIME_GRID="0" 完全回退旧逻辑；
5. target 回退（拖进度条）时游标重置并对齐当前 target 网格；
6. 自定义网格步长 env（如 0.6s）生效且默认不设置时 G=0.3。
"""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from mahjong.live import build_simulated_document
from mahjong.live_server import LiveSessionRecord, _auto_worker
from mahjong.rules import load_rules

G_DEFAULT = 0.3


def _is_grid_multiple(t: float, g: float = G_DEFAULT) -> bool:
    k = t / g
    return abs(k - round(k)) < 1e-3


class _MemSpy:
    def __init__(self, inner, sink: list[float]):
        self._inner = inner
        self._sink = sink

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def update(self, t, rows, **kw):
        self._sink.append(round(float(t), 6))
        return self._inner.update(t, rows, **kw)


class _FakeReader:
    reads: list[float] = []

    def __init__(self, video_path):
        self.video_path = video_path

    def read_at(self, ts):
        _FakeReader.reads.append(round(float(ts), 6))
        return np.zeros((120, 160, 3), dtype=np.uint8)

    def close(self):
        pass


class _FakeEngine:
    available = True

    def __init__(self):
        self.delay = 0.0

    def warmup(self):
        return True

    def analyze_frame(self, frame, rules, fast=False, **kw):
        if self.delay > 0:
            time.sleep(self.delay)
        return {"hand": [], "hand_tiles": [], "hand_conf": 0.0,
                "table": [], "table_by_zone": {}, "n_dets": 0}


def _start_worker(monkeypatch, tmp_path, start_t=0.0, end_t=60.0, target_t=0.0):
    rules = load_rules(Path(__file__).resolve().parents[1] / "config" / "hainan_rules.json")
    doc = build_simulated_document(rules, 0.0, end_t, seed=3)
    sink: list[float] = []
    engine = _FakeEngine()
    _FakeReader.reads = []

    import mahjong.live_server as ls
    import mahjong.vision_auto as va
    import mahjong.video as video_mod

    orig_ensure = ls._ensure_table_memory

    def _spy_ensure(rec):
        return _MemSpy(orig_ensure(rec), sink)

    monkeypatch.setattr(ls, "_ensure_table_memory", _spy_ensure)
    monkeypatch.setattr(ls, "_play_dense_enabled", lambda: False)
    monkeypatch.setattr(va, "get_vision_engine", lambda: engine)
    monkeypatch.setattr(video_mod, "VideoFrameReader", _FakeReader)

    rec = LiveSessionRecord(
        session_id="gridtest",
        video_path=str(tmp_path / "fake.mp4"),
        start_time=start_t,
        end_time=end_t,
        doc=doc,
        mode="sim",
        video_name="fake.mp4",
        analysis=None,
        auto_enabled=True,
        auto_status="warming",
        target_t=target_t,
        learning_dir=str(tmp_path / "learning"),
    )
    w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True)
    w.start()

    deadline = time.monotonic() + 5.0
    while rec.auto_status in ("warming", "off") and time.monotonic() < deadline:
        time.sleep(0.02)
    assert rec.auto_status == "running", f"engine not running: {rec.auto_status}"
    return rec, w, sink, engine


def _stop_worker(rec, w):
    rec.auto_stop.set()
    w.join(timeout=4.0)


def _pump_target(rec, start_t, duration, stop_flag, rate=1.0, dt=0.03):
    t0 = time.monotonic()
    while not stop_flag.is_set() and time.monotonic() - t0 < duration:
        rec.target_t = start_t + (time.monotonic() - t0) * rate
        time.sleep(dt)


def _wait_for(cond, timeout=4.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def test_default_env_is_off(monkeypatch, tmp_path):
    """2026-12-26 验收未达标后默认回退：不设 MAHJONG_TIME_GRID 时默认关闭，走旧非网格时刻。"""
    monkeypatch.delenv("MAHJONG_TIME_GRID", raising=False)
    rec, w, sink, _ = _start_worker(monkeypatch, tmp_path, start_t=0.0, target_t=0.0)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.2:
            rec.target_t = 0.137 + (time.monotonic() - t0)
            time.sleep(0.03)
    finally:
        _stop_worker(rec, w)
    non_grid = [t for t in sink if not _is_grid_multiple(t)]
    assert len(non_grid) >= 2, f"默认应为关闭（非网格时刻），实际 sink={sink}"


def test_grid_alignment_and_monotonicity(monkeypatch, tmp_path):
    """开启 G=0.3：所有主帧 memory.update 的网格 t 为 0.3 整数倍且严格递增、间隔为整格。"""
    monkeypatch.setenv("MAHJONG_TIME_GRID", "0.3")
    rec, w, sink, _ = _start_worker(monkeypatch, tmp_path, start_t=0.0, target_t=0.0)
    stop = threading.Event()
    try:
        _pump_target(rec, 0.0, duration=1.8, stop_flag=stop)
    finally:
        stop.set()
        _stop_worker(rec, w)
    grid_ts = [t for t in sink if _is_grid_multiple(t, G_DEFAULT)]
    assert len(grid_ts) >= 3, f"网格点过少: {sink}"
    for t in grid_ts:
        assert _is_grid_multiple(t, G_DEFAULT), f"非 0.3 整数倍: {t} (all={grid_ts})"
    diffs = [round(b - a, 6) for a, b in zip(grid_ts, grid_ts[1:])]
    assert all(d > 0 for d in diffs), f"非严格递增: {grid_ts}"
    assert all(_is_grid_multiple(d, G_DEFAULT) for d in diffs), f"间隔非 0.3 整数倍: {diffs} (grid_ts={grid_ts})"


def test_grid_jumps_whole_cells_after_stall_no_backfill(monkeypatch, tmp_path):
    """模拟卡顿（单次推理慢 0.9s 且 target 前进）：恢复后跳到当前整数网格点，不逐格补旧帧。"""
    monkeypatch.setenv("MAHJONG_TIME_GRID", "0.3")
    rec, w, sink, engine = _start_worker(monkeypatch, tmp_path, start_t=0.0, target_t=0.0)
    stop = threading.Event()
    try:
        # 先平稳推进到 target≈1.2，建立若干网格点
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.2:
            rec.target_t = time.monotonic() - t0
            time.sleep(0.03)
        before = [t for t in sink if _is_grid_multiple(t)]
        assert len(before) >= 1
        last_before = before[-1]

        # 下一次主帧推理卡顿 0.9s，期间前端 target 推进约 0.9s
        engine.delay = 0.9
        t_jump0 = time.monotonic()
        while time.monotonic() - t_jump0 < 0.95:
            rec.target_t = 1.2 + (time.monotonic() - t_jump0)
            time.sleep(0.03)
        engine.delay = 0.0
        # 保持目标继续前进一小段以产生恢复后的主帧
        t_resume0 = time.monotonic()
        while time.monotonic() - t_resume0 < 0.5:
            rec.target_t = time.monotonic() - t_resume0 + 2.15
            time.sleep(0.03)
    finally:
        stop.set()
        _stop_worker(rec, w)

    after = [t for t in sink if _is_grid_multiple(t)]
    # 卡顿前 grid_last_t 之后的所有主帧网格点仍严格单调且相邻差为 0.3 整数倍
    idx_last = after.index(last_before)
    seq = after[idx_last:]
    diffs = [round(b - a, 6) for a, b in zip(seq, seq[1:])]
    assert diffs and max(diffs) > G_DEFAULT + 1e-4, f"未发生整格跳帧: {seq} (卡顿前末点={last_before})"
    assert all(_is_grid_multiple(d) for d in diffs), f"跳帧后间隔非整格: {diffs} seq={seq}"
    # 跳跃区间被跳过的中间网格点不能出现在处理序列里（没有逐格补旧帧）
    jumped_gap = max(diffs)
    if jumped_gap >= 2 * G_DEFAULT:
        i_max = diffs.index(jumped_gap)
        lo, hi = seq[i_max], seq[i_max + 1]
        skipped = [round(lo + G_DEFAULT * k, 6) for k in range(1, int(round(jumped_gap / G_DEFAULT)))]
        for s in skipped:
            assert s not in seq, f"补了旧网格帧 {s}: {seq}"


def test_target_stop_no_duplicate_grid_point(monkeypatch, tmp_path):
    """target 停住（含跨过 0.65s 触发暂停探针）：0.3 网格点不重复、不回退；探针不推进网格游标。"""
    monkeypatch.setenv("MAHJONG_TIME_GRID", "0.3")
    rec, w, sink, _ = _start_worker(monkeypatch, tmp_path, start_t=0.0, target_t=0.0)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.9:
            rec.target_t = time.monotonic() - t0
            time.sleep(0.02)
        # 停住 target 2.0s（跨过 0.65s 暂停探针窗口）
        held_target = rec.target_t
        rec.target_t = held_target
        time.sleep(2.0)
        grid_ts = [t for t in sink if _is_grid_multiple(t)]
        assert len(grid_ts) >= 2, f"前置网格点太少: {sink}"
        assert len(grid_ts) == len(set(grid_ts)), f"停住后重复处理同一网格点: {grid_ts}"
        assert all(b > a for a, b in zip(grid_ts, grid_ts[1:])), f"网格点非递增: {grid_ts}"
        # 网格游标最大值不得超过停住时 target 附近的网格点（探针 t+0.35 未推进游标）
        assert max(grid_ts) <= math.floor(held_target / G_DEFAULT + 1e-6) * G_DEFAULT + 1e-6
    finally:
        _stop_worker(rec, w)


def test_env_zero_disables_grid(monkeypatch, tmp_path):
    """MAHJONG_TIME_GRID=0 回退旧逻辑：主帧 t 直接取 target_t（出现非 0.3 整数倍时刻）。"""
    monkeypatch.setenv("MAHJONG_TIME_GRID", "0")
    rec, w, sink, _ = _start_worker(monkeypatch, tmp_path, start_t=0.0, target_t=0.0)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.5:
            rec.target_t = 0.137 + (time.monotonic() - t0)
            time.sleep(0.03)
    finally:
        _stop_worker(rec, w)
    non_grid = [t for t in sink if not _is_grid_multiple(t)]
    assert len(non_grid) >= 3, f"MAHJONG_TIME_GRID=0 未回退旧逻辑（仍全是网格点）: {sink}"


def test_target_backward_jump_resets_grid_cursor(monkeypatch, tmp_path):
    """t 回退超过 0.5s：网格游标重置，后续主帧对齐当前 target 的 0.3 网格并重新单调递增。"""
    monkeypatch.setenv("MAHJONG_TIME_GRID", "0.3")
    rec, w, sink, _ = _start_worker(monkeypatch, tmp_path, start_t=0.0, target_t=0.0)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.6:
            rec.target_t = time.monotonic() - t0
            time.sleep(0.03)
        n_before = len(sink)
        # 回退到 0.25（距上次 target≈1.6 回退 >0.5s，触发游标重置）并继续慢速推进
        rec.target_t = 0.25
        t1 = time.monotonic()
        while time.monotonic() - t1 < 1.2:
            rec.target_t = 0.25 + (time.monotonic() - t1)
            time.sleep(0.03)
        post_grid = [t for t in sink[n_before:] if _is_grid_multiple(t)]
        assert len(post_grid) >= 2, f"回退后未在新区间重新产生网格点: sink={sink}"
        assert all(b > a for a, b in zip(post_grid, post_grid[1:])), f"回退后网格点未严格递增: {post_grid}"
        assert post_grid[0] <= 0.6 + 1e-6, f"回退后首格未对齐当前 target 附近网格: {post_grid}"
    finally:
        _stop_worker(rec, w)


def test_custom_grid_step_env(monkeypatch, tmp_path):
    """MAHJONG_TIME_GRID=0.6 时，主帧 t 为 0.6 的整数倍。"""
    monkeypatch.setenv("MAHJONG_TIME_GRID", "0.6")
    rec, w, sink, _ = _start_worker(monkeypatch, tmp_path, start_t=0.0, target_t=0.0)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.6:
            rec.target_t = time.monotonic() - t0
            time.sleep(0.03)
    finally:
        _stop_worker(rec, w)
    ts06 = [t for t in sink if abs(t / 0.6 - round(t / 0.6)) < 1e-3]
    assert len(ts06) >= 3, f"0.6 网格点太少: {sink}"
    assert all(_is_grid_multiple(t, 0.6) for t in ts06)
