# -*- coding: utf-8 -*-
"""C_perc_r5 单测：合并宽框拆分候选(MAHJONG_SPLIT_MERGED) + 默认开关回归护栏 + GPU 红线。纯 CPU。"""
from __future__ import annotations
import os
import sys
import types
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mahjong.vision_auto as V  # noqa: E402


def _row(tile="白板", box=None):
    return {"tile": tile, "conf": 0.9, "det_conf": 0.8, "face_score": 0.8,
            "box": box or [100, 100, 160, 180]}


def test_split_flag_default_off(monkeypatch):
    monkeypatch.delenv("MAHJONG_SPLIT_MERGED", raising=False)
    assert V._split_merged_enabled() is False
    monkeypatch.setenv("MAHJONG_SPLIT_MERGED", "1")
    assert V._split_merged_enabled() is True


def test_det_box_split_frame_none_noop():
    stub = types.SimpleNamespace(_classify_crops=lambda fr, boxes: [("Circle 1", 0.9)])
    rows = [_row("1筒", [100, 100, 260, 180])]
    out, events = V.GlassesVision._det_box_split(stub, None, rows, {"1筒", "2筒"})
    assert events == []
    assert len(out) == 1 and out[0] is not rows[0]  # 返回浅拷贝，不改入参


def test_det_box_split_graceful_on_error(monkeypatch):
    import mahjong.det_box_split as D
    def _boom(*a, **k):
        raise RuntimeError("split fail")
    monkeypatch.setattr(D, "split_rows", _boom)
    stub = types.SimpleNamespace(_classify_crops=lambda fr, boxes: [("Circle 1", 0.9)])
    rows = [_row("1筒")]
    out, events = V.GlassesVision._det_box_split(stub, object(), rows, {"1筒"})
    assert out is rows and events == []  # 异常 → 原样返回


def test_split_rows_empty():
    from mahjong.det_box_split import split_rows
    out, ev = split_rows([], frame=None)
    assert out == [] and ev == []


def test_white_fix_still_default_on():
    old = os.environ.pop("MAHJONG_WHITE_FIX", None)
    try:
        assert V._white_fix_enabled() is True
    finally:
        if old is not None:
            os.environ["MAHJONG_WHITE_FIX"] = old


def test_fast_wind_still_default_off():
    old = os.environ.pop("MAHJONG_FAST_WIND_FULL", None)
    try:
        assert V._fast_wind_full_enabled() is False
    finally:
        if old is not None:
            os.environ["MAHJONG_FAST_WIND_FULL"] = old


def test_tile_gate_still_default_off():
    old = os.environ.pop("MAHJONG_TILE_GATE", None)
    try:
        from mahjong import tile_gate
        tile_gate._cache = {"path": None, "model": None, "loaded": False}
        assert tile_gate.enabled() is False
    finally:
        if old is not None:
            os.environ["MAHJONG_TILE_GATE"] = old


def test_providers_no_directml():
    if os.environ.get("MAHJONG_ORT_EP", "auto").lower() == "cpu":
        pytest.skip("显式 CPU 模式")
    assert not any("Dml" in p or "dml" in p for p in V._ort_providers())


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
