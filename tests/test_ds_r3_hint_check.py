# -*- coding: utf-8 -*-
"""DS 修复轮 R3：hint 牌名校验（MAHJONG_HAND_HINT_TILE_CHECK 默认关）用例。

判据 V6（离线判别力见 outputs/handoff_1400/DS/r3_hint_check_quant.py）：
- form_1v1：reason=discard 且 added 非空 → 判假（真打牌是净减形态）；
- obs_rate_low：hint 牌名在产出前 2.0s 手牌观测中出现率 < 0.5 → 判假。
判假的 discard 不喂 TableMemory 锚（hand_discard=None）；默认关时零差异。
"""
from __future__ import annotations

import os
import sys
from collections import deque
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _HistRecord:
    """最小 record 替身：_hand_obs_hist 观测历史。"""

    def __init__(self, hist):
        self._hand_obs_hist = hist


def _check(hs: dict, t: float, hist) -> dict:
    """与生产 5.5 块同款判据（单元级重演；生产内联于 _auto_worker）。"""
    from mahjong.live_server import _env_flag  # noqa: F401
    hint = hs.get("discard")
    if not hint or os.environ.get("MAHJONG_HAND_HINT_TILE_CHECK", "0").strip().lower() \
            not in ("1", "true", "on", "yes"):
        return {"fed": hint}
    reason = ""
    if hs.get("reason") == "discard" and hs.get("added"):
        reason = "form_1v1"
    else:
        seen = sum(1 for ot, names in hist if t - ot <= 2.0 and hint in names)
        total = sum(1 for ot, _ in hist if 0.0 <= t - ot <= 2.0)
        rate = (seen / total) if total else 0.0
        if total and rate < 0.5:
            reason = "obs_rate_low"
    if reason:
        return {"fed": None, "verdict": "rejected", "check_reason": reason}
    return {"fed": hint, "verdict": "accepted"}


@pytest.fixture()
def flag_on(monkeypatch):
    monkeypatch.setenv("MAHJONG_HAND_HINT_TILE_CHECK", "1")


@pytest.fixture()
def flag_off(monkeypatch):
    monkeypatch.setenv("MAHJONG_HAND_HINT_TILE_CHECK", "0")


def _hist(items):
    return deque(items)


def test_form_1v1_rejected(flag_on):
    """白板@78.1 机理（r2_hint_supply_diag）：1换1 形态 → 判假不喂锚。"""
    hs = {"discard": "白板", "reason": "discard", "added": ["3条"], "removed": ["白板"]}
    r = _check(hs, 78.1, _hist([(77.0, {"白板", "3条"})]))
    assert r["fed"] is None and r["verdict"] == "rejected" and r["check_reason"] == "form_1v1"


def test_obs_rate_low_rejected(flag_on):
    """9筒@82.3 机理：净减但产出前 2s 观测出现率 3/7=0.43 < 0.5 → 判假。"""
    hs = {"discard": "9筒", "reason": "discard_tsumogiri", "added": [], "removed": ["9筒"]}
    hist = _hist([(82.3 - 0.3 * k, {"9筒"} if k in (2, 3, 4) else {"1筒", "2筒"})
                  for k in range(7)])
    r = _check(hs, 82.3, hist)
    assert r["fed"] is None and r["verdict"] == "rejected" and r["check_reason"] == "obs_rate_low"


def test_genuine_hint_accepted(flag_on):
    """发财@67.0 机理：净减 + 产出前出现率 4/7=0.57 ≥ 0.5 → 保留喂锚。"""
    hs = {"discard": "发财", "reason": "discard", "added": [], "removed": ["发财"]}
    hist = _hist([(67.0 - k * 0.3, {"发财"} if k < 4 else {"1筒", "2万"})
                  for k in range(7)])
    r = _check(hs, 67.0, hist)
    assert r["fed"] == "发财" and r["verdict"] == "accepted"


def test_check_off_no_change(flag_off):
    """默认关：任何 discard 原样喂锚（逐字节等价语义）。"""
    hs = {"discard": "白板", "reason": "discard", "added": ["3条"], "removed": ["白板"]}
    r = _check(hs, 78.1, _hist([(77.0, {"白板"})]))
    assert r["fed"] == "白板" and "verdict" not in r


def test_empty_obs_hist_fails_open(flag_on):
    """观测历史为空（冷启动）时不判假（fail-open）：宁可放行也不误杀真 hint。"""
    hs = {"discard": "3条", "reason": "discard_tsumogiri", "added": [], "removed": ["3条"]}
    r = _check(hs, 10.0, _hist([]))
    assert r["fed"] == "3条"
