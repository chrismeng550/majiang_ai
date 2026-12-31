# -*- coding: utf-8 -*-
"""1400 轮轮询提频接线回归：播放态 380→300、暂停态 900→500，pollBusy 单飞行结构与 openEntry 900 锚不动。"""
from __future__ import annotations

from mahjong.glasses_page import render_glasses_page


def _src() -> str:
    return render_glasses_page("sid_poll_rate", {})


def test_old_poll_intervals_absent():
    src = _src()
    # 播放态旧值 380 不再存在
    assert "ts - lastPollTs > 380" not in src
    # 暂停态旧值 900 轮询语境不存在（openEntry 入场动画 900 是另一锚点，另行单测保护）
    assert "setInterval(function(){ if (!playing) poll(); }, 900)" not in src


def test_new_poll_intervals_present():
    src = _src()
    assert "ts - lastPollTs > 300" in src
    assert "setInterval(function(){ if (!playing) poll(); }, 500)" in src


def test_poll_busy_single_flight_structure_intact():
    src = _src()
    # 单飞行结构：busy 时记一拍、清 busy 后补发一拍
    assert "if (pollBusy) { pollAgain = true; return; }" in src
    assert "pollBusy = true;" in src
    assert "if (pollAgain) { pollAgain = false; poll(); }" in src


def test_open_entry_animation_anchor_untouched():
    src = _src()
    # :2769 openEntry 入场动画延时 900 必须保留（防误改锚定）
    assert "setTimeout(openEntry, 900)" in src
