# -*- coding: utf-8 -*-
"""C_perc 感知层候选开关的纯逻辑单测（不依赖 GPU/模型）。"""
from __future__ import annotations
import os
import numpy as np
import pytest

from mahjong import vision_auto as V


def _probs(tile: str, conf: float) -> np.ndarray:
    p = np.full(len(V.CLS_ORDER), 0.001, dtype=np.float32)
    idx = V._TILE_CLASSES.index(tile)
    p[idx] = conf
    p /= p.sum()
    return p


def test_perc_switches_default_off(monkeypatch):
    monkeypatch.delenv("MAHJONG_PERC_FAST1_GATE", raising=False)
    monkeypatch.delenv("MAHJONG_PERC_ROT4_GATE", raising=False)
    assert V._perc_fast1_gate() is False
    assert V._perc_rot4_gate() is False
    monkeypatch.setenv("MAHJONG_PERC_FAST1_GATE", "1")
    monkeypatch.setenv("MAHJONG_PERC_ROT4_GATE", "1")
    assert V._perc_fast1_gate() is True
    assert V._perc_rot4_gate() is True


@pytest.mark.parametrize("det_tile,cls_tile,cls_conf,expect", [
    ("北风", "北风", 0.84, False),
    ("北风", "北风", 0.85, True),
    ("北风", "西风", 0.85, False),
    ("北风", "西风", 0.94, False),
    ("北风", "西风", 0.95, True),
])
def test_fast1_gate_boundary(det_tile, cls_tile, cls_conf, expect):
    assert V._perc_fast1_accept(det_tile, cls_tile, cls_conf) is expect


def test_fast1_gate_protects_trusted_det_from_single_dir_mistake(monkeypatch):
    monkeypatch.setenv("MAHJONG_PERC_FAST1_GATE", "1")
    allowed = set(V._TILE_CLASSES)
    row = {"tile": "北风", "det_tile": "北风", "det_conf": 0.72, "conf": 0.72}
    V._apply_cls_vote_row(row, [_probs("西风", 0.62)], allowed,
                          debug=False, classify_only=False, rotations=(0,))
    assert row["tile"] == "北风" and row.get("cls_source") != "cls_fast1"


def test_fast1_gate_allows_high_conf_agreement(monkeypatch):
    monkeypatch.setenv("MAHJONG_PERC_FAST1_GATE", "1")
    allowed = set(V._TILE_CLASSES)
    row = {"tile": "北风", "det_tile": "北风", "det_conf": 0.72, "conf": 0.72}
    V._apply_cls_vote_row(row, [_probs("北风", 0.91)], allowed,
                          debug=False, classify_only=False, rotations=(0,))
    assert row["tile"] == "北风" and row["cls_source"] == "cls_fast1"


def test_rot4_needed_only_for_unstable_nontrusted_rows():
    allowed = set(V._TILE_CLASSES)
    strong = {"det_conf": 0.40}
    chunk_strong = [_probs("西风", 0.94)] * 3
    assert V._perc_rot4_needed(strong, chunk_strong, allowed) is False
    weak = {"det_conf": 0.40}
    chunk_weak = [_probs("北风", 0.50), _probs("北风", 0.48), _probs("发财", 0.42)]
    assert V._perc_rot4_needed(weak, chunk_weak, allowed) is True
    trusted = {"det_conf": 0.95}
    assert V._perc_rot4_needed(trusted, chunk_weak, allowed) is False


def test_rot4_vote_recovers_wrong_three_dir_majority(monkeypatch):
    monkeypatch.setenv("MAHJONG_PERC_ROT4_GATE", "1")
    """0/90/180 三票北风(0.5/0.48/0.46)、270 一票发财(0.83) → 4 方向最高置信发财胜出。"""
    allowed = set(V._TILE_CLASSES)
    row = {"tile": "北风", "det_tile": "2条", "det_conf": 0.665, "conf": 0.665}
    chunk = [_probs("北风", 0.54), _probs("北风", 0.46), _probs("发财", 0.42), _probs("发财", 0.83)]
    V._apply_cls_vote_row(row, chunk, allowed, debug=False, classify_only=False,
                          rotations=(0, 90, 180, 270))
    assert row["tile"] == "发财"


def test_ort_providers_env_cpu_override(monkeypatch):
    monkeypatch.setenv("MAHJONG_ORT_EP", "cpu")
    assert V._ort_providers() == ["CPUExecutionProvider"]
