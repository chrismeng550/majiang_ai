# -*- coding: utf-8 -*-
"""C_perc_r3 回归：候选A(白板FP抑制) + 保留 tile_gate 默认关 + GPU providers 红线。纯 CPU。"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mahjong.vision_auto as V  # noqa: E402


def _row(tile, det, face, box=None):
    return {"tile": tile, "cls_tile": tile, "conf": 0.9, "det_conf": det, "face_score": face,
            "box": box or [100, 100, 160, 180]}


def test_white_fixture_rejects_low_det_low_face_white():
    rows = [_row("白板", 0.15, 0.30)]  # 骰子盘 FP 特征
    kept, rej = V._white_fixture_reject(rows)
    assert rej == 1 and kept == []


def test_white_fixture_keeps_real_white_high_face():
    rows = [_row("白板", 0.15, 0.85)]  # 真白板：低 det 但高 face
    kept, rej = V._white_fixture_reject(rows)
    assert rej == 0 and len(kept) == 1


def test_white_fixture_keeps_white_high_det():
    rows = [_row("白板", 0.60, 0.30)]  # 高 det_conf：即便 face 低也不误杀（证据充分）
    kept, rej = V._white_fixture_reject(rows)
    assert rej == 0 and len(kept) == 1


def test_white_fixture_does_not_touch_other_tiles():
    rows = [_row("西风", 0.10, 0.30), _row("北风", 0.12, 0.35), _row("1筒", 0.15, 0.30)]
    kept, rej = V._white_fixture_reject(rows)
    assert rej == 0 and len(kept) == 3  # 只针对白板


def test_white_fixture_default_thresholds_match_report(monkeypatch):
    # 收口核对：验收口径是 det<0.25 且 face<0.40（报告明确 0.45 更差），默认值不得漂移
    monkeypatch.delenv("MAHJONG_WHITE_FIX_DET", raising=False)
    monkeypatch.delenv("MAHJONG_WHITE_FIX_FACE", raising=False)
    kept, rej = V._white_fixture_reject([_row("白板", 0.15, 0.42)])  # 0.40~0.45 之间：应保留
    assert rej == 0 and len(kept) == 1
    kept, rej = V._white_fixture_reject([_row("白板", 0.15, 0.38)])  # <0.40：应丢弃
    assert rej == 1 and kept == []


def test_white_fixture_threshold_override(monkeypatch):
    monkeypatch.setenv("MAHJONG_WHITE_FIX_DET", "0.05")
    monkeypatch.setenv("MAHJONG_WHITE_FIX_FACE", "0.05")
    rows = [_row("白板", 0.15, 0.30)]  # det/face 都高于收紧后的阈值 → 保留
    kept, rej = V._white_fixture_reject(rows)
    assert rej == 0 and len(kept) == 1


def test_white_fix_enabled_flag(monkeypatch):
    monkeypatch.setenv("MAHJONG_WHITE_FIX", "0")
    assert V._white_fix_enabled() is False
    monkeypatch.setenv("MAHJONG_WHITE_FIX", "1")
    assert V._white_fix_enabled() is True


def test_tile_gate_still_default_off(monkeypatch):
    # 上一轮 tile_gate 不能被本轮破坏：默认关
    monkeypatch.delenv("MAHJONG_TILE_GATE", raising=False)
    from mahjong import tile_gate
    tile_gate._cache = {"path": None, "model": None, "loaded": False}
    assert tile_gate.enabled() is False
    assert V._tile_gate_enabled() is False


def test_providers_cuda_no_directml():
    if os.environ.get("MAHJONG_ORT_EP", "auto").lower() == "cpu":
        pytest.skip("显式 CPU 模式")
    prov = V._ort_providers()
    assert not any("Dml" in p or "dml" in p for p in prov)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
