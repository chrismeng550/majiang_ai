# -*- coding: utf-8 -*-
"""tile_gate（开放集"是否牌面"拒绝门）单元测试。纯 CPU，不跑推理。"""
from __future__ import annotations
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong import tile_gate  # noqa: E402


# 可控假模型：z = 10*face_fraction - 5 → p=sigmoid(z)，阈值 0.5 时 face=0.5 为边界
FAKE = {
    "version": 1, "feat_names": ["face_fraction", "aspect", "sharpness", "brightness", "contrast"],
    "mu": [0, 0, 0, 0, 0], "sd": [1, 1, 1, 1, 1], "w": [10, 0, 0, 0, 0, -5],
    "threshold": 0.5,
}


def _row(face, box=None):
    return {"tile": "白板", "conf": 0.9, "box": box or [100, 100, 160, 180],
            "face_score": face, "sharpness": 500.0, "brightness": 150.0, "contrast": 50.0}


def _reset_cache():
    tile_gate._cache = {"path": None, "model": None, "loaded": False}


def test_default_disabled(monkeypatch):
    monkeypatch.delenv("MAHJONG_TILE_GATE", raising=False)
    assert tile_gate.enabled() is False
    monkeypatch.setenv("MAHJONG_TILE_GATE", "1")
    assert tile_gate.enabled() is True
    monkeypatch.setenv("MAHJONG_TILE_GATE", "0")
    assert tile_gate.enabled() is False


def test_missing_model_degrades_to_none():
    _reset_cache()
    m = tile_gate.load(str(ROOT / "mahjong" / "__no_such_model__.json"))
    assert m is None
    rows = [_row(0.1), _row(0.9)]
    kept, rej = tile_gate.gate_rows(rows, model=None)
    assert rej == 0 and len(kept) == 2  # 模型缺失 → 原样放行，不报错


def test_score_monotonic_and_threshold_boundary():
    p_lo = tile_gate.score_row(_row(0.4), FAKE)
    p_mid = tile_gate.score_row(_row(0.5), FAKE)
    p_hi = tile_gate.score_row(_row(0.6), FAKE)
    assert p_lo < p_mid < p_hi
    assert abs(p_mid - 0.5) < 1e-6  # 边界


def test_gate_rows_drops_low_and_sets_score():
    rows = [_row(0.4), _row(0.6), _row(0.9)]
    kept, rej = tile_gate.gate_rows(rows, model=FAKE, thr=0.5)
    assert rej == 1 and len(kept) == 2
    assert all("tile_gate_p" in r for r in kept)
    assert kept[0]["tile_gate_p"] >= 0.5


def test_gate_rows_passthrough_when_env_threshold_override(monkeypatch):
    monkeypatch.setenv("MAHJONG_TILE_GATE_THR", "0.2")
    assert tile_gate.threshold(FAKE) == pytest.approx(0.2)
    rows = [_row(0.4)]  # p≈0.27 >= 0.2 → 保留
    kept, rej = tile_gate.gate_rows(rows, model=FAKE)
    assert rej == 0 and len(kept) == 1


def test_apply_tile_gate_helper_respects_model(monkeypatch):
    import mahjong.vision_auto as V
    monkeypatch.setattr(tile_gate, "load", lambda path=None: FAKE)
    rows = [_row(0.4), _row(0.9)]
    kept, rej = V._apply_tile_gate(rows)
    assert rej == 1 and len(kept) == 1


def test_apply_tile_gate_noop_when_model_missing(monkeypatch):
    import mahjong.vision_auto as V
    monkeypatch.setattr(tile_gate, "load", lambda path=None: None)
    rows = [_row(0.4), _row(0.9)]
    kept, rej = V._apply_tile_gate(rows)
    assert rej == 0 and len(kept) == 2  # 不改动原行


def test_enabled_helper_off_by_default(monkeypatch):
    import mahjong.vision_auto as V
    monkeypatch.delenv("MAHJONG_TILE_GATE", raising=False)
    assert V._tile_gate_enabled() is False


def test_providers_no_directml_and_cpu_override():
    import mahjong.vision_auto as V
    prov = V._ort_providers()
    assert isinstance(prov, list) and prov
    # GPU 红线：绝不出现 DirectML（D-FINE 检测器在 DML 上数值错误）
    assert not any("Dml" in p or "dml" in p for p in prov)
    os.environ["MAHJONG_ORT_EP"] = "cpu"
    try:
        assert V._ort_providers() == ["CPUExecutionProvider"]
    finally:
        os.environ.pop("MAHJONG_ORT_EP", None)


def test_real_shipped_model_loads_if_present():
    _reset_cache()
    p = ROOT / "mahjong" / "tile_gate_model.json"
    if not p.exists():
        pytest.skip("未随包发布模型 json（可选）")
    m = tile_gate.load(str(p))
    assert m and m["feat_names"] == ["face_fraction", "aspect", "sharpness", "brightness", "contrast"]
    assert 0 < float(m["threshold"]) < 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
