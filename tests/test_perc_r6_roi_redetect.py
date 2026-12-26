# -*- coding: utf-8 -*-
"""C_perc_r6 单测：桌面牌堆放大二次检测候选（默认关）+ 关闭态守卫 + 既有默认开关护栏。纯 CPU。"""
from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mahjong.vision_auto as V  # noqa: E402


def test_roi_redetect_flag_default_off(monkeypatch):
    monkeypatch.delenv("MAHJONG_ROI_REDETECT", raising=False)
    assert V._roi_redetect_enabled() is False
    for val in ("1", "true", "ON", "yes"):
        monkeypatch.setenv("MAHJONG_ROI_REDETECT", val)
        assert V._roi_redetect_enabled() is True
    for val in ("0", "false", "off", ""):
        monkeypatch.setenv("MAHJONG_ROI_REDETECT", val)
        assert V._roi_redetect_enabled() is False


def test_roi_redetect_cfg_defaults_and_clamp(monkeypatch):
    for k in ("MAHJONG_ROI_REDETECT_SCALE", "MAHJONG_ROI_REDETECT_CONF",
              "MAHJONG_ROI_REDETECT_MIN_DETS", "MAHJONG_ROI_REDETECT_PARTS"):
        monkeypatch.delenv(k, raising=False)
    assert V._roi_redetect_cfg() == (1.5, 0.25, 6, 2)
    monkeypatch.setenv("MAHJONG_ROI_REDETECT_SCALE", "9")
    monkeypatch.setenv("MAHJONG_ROI_REDETECT_CONF", "0.01")
    monkeypatch.setenv("MAHJONG_ROI_REDETECT_PARTS", "99")
    scale, conf, min_dets, parts = V._roi_redetect_cfg()
    assert scale == 2.5 and conf == 0.10 and parts == 4 and min_dets == 6
    monkeypatch.setenv("MAHJONG_ROI_REDETECT_SCALE", "bad")
    assert V._roi_redetect_cfg() == (1.5, 0.25, 6, 2)


def test_roi_redetect_subboxes_geometry():
    roi = (500, 200, 1500, 600)
    whole = V._roi_redetect_subboxes(roi, 1)
    assert whole == [roi]
    two = V._roi_redetect_subboxes(roi, 2)
    assert len(two) == 2
    assert two[0][0] == roi[0] and two[1][2] == roi[2]
    assert two[0][1] == two[1][1] == roi[1] and two[0][3] == two[1][3] == roi[3]
    assert two[0][2] > two[1][0]  # 有重叠，避免切缝漏牌
    three = V._roi_redetect_subboxes(roi, 3)
    assert len(three) == 3 and all(b[2] > b[0] for b in three)
    assert V._roi_redetect_subboxes((0, 0, 40, 40), 2) == []


def test_off_state_additive_block_is_guarded():
    src = inspect.getsource(V.GlassesVision.analyze_frame)
    anchor = "if _roi_redetect_enabled() and not fast"
    assert anchor in src
    before, after = src.split(anchor, 1)
    # 候选调用仅出现在该守卫之后，关闭态不会进入
    assert V._roi_redetect_subboxes.__name__ not in before
    assert V._roi_redetect_cfg.__name__ not in before


def test_existing_default_switches_unchanged(monkeypatch):
    for k in ("MAHJONG_ROI_REDETECT", "MAHJONG_SPLIT_MERGED", "MAHJONG_FAST_WIND_FULL"):
        monkeypatch.delenv(k, raising=False)
    assert V._white_fix_enabled() is True
    assert V._roi_redetect_enabled() is False
    assert V._split_merged_enabled() is False
    assert V._fast_wind_full_enabled() is False


def test_ort_providers_no_directml():
    provs = V._ort_providers()
    assert "DmlExecutionProvider" not in provs
    assert "CUDAExecutionProvider" in provs or "CPUExecutionProvider" in provs
