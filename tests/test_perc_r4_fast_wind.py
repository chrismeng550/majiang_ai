# -*- coding: utf-8 -*-
"""C_perc_r4 单测：候选B(fast 风向牌多方向复核) + 默认开关回归护栏 + GPU providers 红线。纯 CPU。"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mahjong.vision_auto as V  # noqa: E402


def _r(det_tile, tile=""):
    return {"det_tile": det_tile, "tile": tile or det_tile, "conf": 0.8, "box": [0, 0, 50, 70]}


def test_fast_wind_flag_default_off(monkeypatch):
    monkeypatch.delenv("MAHJONG_FAST_WIND_FULL", raising=False)
    assert V._fast_wind_full_enabled() is False
    monkeypatch.setenv("MAHJONG_FAST_WIND_FULL", "1")
    assert V._fast_wind_full_enabled() is True


def test_wind_tiles_membership():
    for w in ("东风", "南风", "西风", "北风"):
        assert w in V._WIND_TILES
    assert "白板" not in V._WIND_TILES and "9万" not in V._WIND_TILES


def test_partition_disabled_is_noop():
    rows = [_r("北风"), _r("西风"), _r("9万")]
    wind, other = V._partition_fast_rows(rows, enabled=False)
    assert wind == []
    assert [id(x) for x in other] == [id(x) for x in rows]  # 关闭时原样全走单方向 fast


def test_partition_enabled_splits_winds():
    rows = [_r("北风"), _r("9万"), _r("西风"), _r("白板")]
    wind, other = V._partition_fast_rows(rows, enabled=True)
    assert {r["det_tile"] for r in wind} == {"北风", "西风"}
    assert {r["det_tile"] for r in other} == {"9万", "白板"}


def test_partition_enabled_no_wind_all_other():
    rows = [_r("9万"), _r("发财")]
    wind, other = V._partition_fast_rows(rows, enabled=True)
    assert wind == [] and len(other) == 2


def test_white_fix_still_default_on():
    # r3 默认项不能被本轮改动破坏
    old = os.environ.pop("MAHJONG_WHITE_FIX", None)
    try:
        assert V._white_fix_enabled() is True
    finally:
        if old is not None:
            os.environ["MAHJONG_WHITE_FIX"] = old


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
    prov = V._ort_providers()
    assert not any("Dml" in p or "dml" in p for p in prov)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
