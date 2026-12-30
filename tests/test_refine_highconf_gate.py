# -*- coding: utf-8 -*-
"""RT 十六轮 C1 门控单测：mahjong/refine_gates.py 与 vision_analyze 接线。"""
from __future__ import annotations

import importlib
import os

import pytest

import mahjong.refine_gates as RG
from mahjong import vision_analyze as van


@pytest.fixture()
def clean_env(monkeypatch):
    for k in ("MAHJONG_REFINE_SKIP_HIGHCONF", "MAHJONG_REFINE_SKIP_CONF", "MAHJONG_REFINE_SKIP_WIND_EXEMPT"):
        monkeypatch.delenv(k, raising=False)
    importlib.reload(RG)
    yield
    importlib.reload(RG)


def _row(det="5万", dc=0.95):
    return {"tile": det, "det_tile": det, "conf": dc, "det_conf": dc, "box": [0.0, 0.0, 60.0, 100.0]}


def test_default_off_is_byte_identical(clean_env):
    rows = [_row(), _row(det="西风")]
    todo, skipped = RG.filter_highconf_rows(rows)
    assert todo == rows and skipped == []
    assert RG.refine_skip_highconf_enabled() is False


def test_on_skips_highconf_number_tiles(clean_env, monkeypatch):
    monkeypatch.setenv("MAHJONG_REFINE_SKIP_HIGHCONF", "1")
    importlib.reload(RG)
    rows = [_row(dc=0.95), _row(dc=0.80), _row(det="西风", dc=0.95)]
    todo, skipped = RG.filter_highconf_rows(rows)
    assert len(skipped) == 1 and skipped[0]["det_tile"] == "5万"
    assert len(todo) == 2 and todo[0]["det_conf"] == 0.80 and todo[1]["det_tile"] == "西风"
    assert skipped[0].get("highconf_skipped") is True
    # 高置信行不该改动牌名（免复核 = 用检测标签，行本身就是检测标签）
    assert skipped[0]["tile"] == "5万"


def test_wind_exempt_toggle(clean_env, monkeypatch):
    monkeypatch.setenv("MAHJONG_REFINE_SKIP_HIGHCONF", "1")
    monkeypatch.setenv("MAHJONG_REFINE_SKIP_WIND_EXEMPT", "0")
    importlib.reload(RG)
    todo, skipped = RG.filter_highconf_rows([_row(det="西风", dc=0.95)])
    assert len(skipped) == 1
    monkeypatch.setenv("MAHJONG_REFINE_SKIP_WIND_EXEMPT", "1")
    importlib.reload(RG)
    todo, skipped = RG.filter_highconf_rows([_row(det="西风", dc=0.95)])
    assert skipped == [] and len(todo) == 1


def test_conf_threshold_env_clamped(clean_env, monkeypatch):
    monkeypatch.setenv("MAHJONG_REFINE_SKIP_CONF", "0.7")
    importlib.reload(RG)
    assert RG.refine_skip_conf() == 0.7
    monkeypatch.setenv("MAHJONG_REFINE_SKIP_CONF", "9.9")
    importlib.reload(RG)
    assert RG.refine_skip_conf() == 0.99  # 上限钳制
    monkeypatch.setenv("MAHJONG_REFINE_SKIP_CONF", "abc")
    importlib.reload(RG)
    assert RG.refine_skip_conf() == 0.85  # 非法回退默认


def test_missing_det_conf_falls_back_to_conf(clean_env, monkeypatch):
    monkeypatch.setenv("MAHJONG_REFINE_SKIP_HIGHCONF", "1")
    importlib.reload(RG)
    r = {"tile": "3筒", "det_tile": "3筒", "conf": 0.97, "box": [0, 0, 10, 20]}
    todo, skipped = RG.filter_highconf_rows([r])
    assert len(skipped) == 1


def test_flags_registry_entries():
    from mahjong.flags import FLAG_DEFAULTS
    assert FLAG_DEFAULTS["MAHJONG_REFINE_SKIP_HIGHCONF"] == "0"
    assert FLAG_DEFAULTS["MAHJONG_REFINE_SKIP_CONF"] == "0.85"
    assert FLAG_DEFAULTS["MAHJONG_REFINE_SKIP_WIND_EXEMPT"] == "1"


def test_vision_analyze_wires_gate_default_off(clean_env):
    """默认关时 _stage_table_refine 行为不变：todo 全部送 _refine_table_rows。"""
    import numpy as np

    class FakeVision(van.GlassesVisionAnalyzeMixin):
        def __init__(self):
            self.sent = None

        def _refine_table_rows(self, frame, rows, *a, **kw):
            self.sent = list(rows or [])

    fv = FakeVision()
    rows = [_row(dc=0.95), _row(dc=0.30)]
    fv._stage_table_refine(None, rows, set(), None, False, False, False, False, False)
    assert fv.sent == rows


def test_vision_analyze_gate_on_splits_todo(clean_env, monkeypatch):
    """开关打开：高置信行不进 _refine_table_rows（不送 cls），低置信行照送。"""
    import numpy as np

    monkeypatch.setenv("MAHJONG_REFINE_SKIP_HIGHCONF", "1")
    importlib.reload(RG)

    class FakeVision(van.GlassesVisionAnalyzeMixin):
        def __init__(self):
            self.sent = None

        def _refine_table_rows(self, frame, rows, *a, **kw):
            self.sent = list(rows or [])

    fv = FakeVision()
    hi = _row(dc=0.95)
    lo = _row(dc=0.30)
    fv._stage_table_refine(None, [hi, lo], set(), None, False, False, False, False, False)
    assert fv.sent == [lo]
    assert hi.get("highconf_skipped") is True and "cls_skipped" not in hi


def test_vision_analyze_debug_mode_never_skips(clean_env, monkeypatch):
    """诊断模式（debug=True）不跳高置信：必须能看到分类模型会认成什么。"""
    monkeypatch.setenv("MAHJONG_REFINE_SKIP_HIGHCONF", "1")
    importlib.reload(RG)

    class FakeVision(van.GlassesVisionAnalyzeMixin):
        def __init__(self):
            self.sent = None

        def _refine_table_rows(self, frame, rows, *a, **kw):
            self.sent = list(rows or [])

    fv = FakeVision()
    hi = _row(dc=0.95)
    fv._stage_table_refine(None, [hi], set(), None, True, False, False, False, False)
    assert fv.sent == [hi]
