# -*- coding: utf-8 -*-
"""模型 B5 早期轨迹保守锁牌门单测（纯函数，不依赖生产代码）。"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.early_lock_v5 import EarlyLockConfig, apply_early_lock_v5  # noqa: E402


def _row(tid, tile="西风", box=(900, 350, 980, 410), **kw):
    r = {
        "track_id": tid, "tile": tile, "box": list(box),
        "first_t": 40.5, "t": 74.2, "hits": 5,
        "det_tile": tile, "det_conf": 0.8,
        "cls_conf": 0.98, "class_top3": [{"tile": tile, "p": 0.98}, {"tile": "北风", "p": 0.01}],
    }
    r.update(kw)
    return r


def test_pure_function_does_not_mutate_input():
    state = {"t": 74.2, "deal_t": 42.1, "rows": [_row(1)], "history": [_row(1)]}
    snap = copy.deepcopy(state)
    out = apply_early_lock_v5(state)
    assert state == snap
    assert out["rows"][0] is not state["rows"][0]
    assert len(out["rows"]) == 1


def test_hand_band_row_excluded_even_when_in_history():
    # tid8: 中心 y=720/1080=0.667 >= 0.64 → 手牌带，不属于桌面出牌
    hand = _row(8, "5筒", box=(780, 690, 876, 750), det_tile="3筒", det_conf=0.21,
                cls_conf=0.981, first_t=46.3)
    state = {"t": 74.2, "deal_t": 42.1, "rows": [hand], "history": [hand], "frame_w": 1920, "frame_h": 1080}
    out = apply_early_lock_v5(state)
    assert out["rows"] == []
    assert out["history"] == []
    assert 8 in out["hand_ids"]
    assert out["stats"]["hand_excluded"] == 1
    assert out["stats"]["history_dropped"] == 1


def test_hand_box_overlap_filters_row_above_band():
    r = _row(9, "白板", box=(800, 600, 880, 660), first_t=55.0)
    state = {"t": 60.0, "deal_t": 42.1, "rows": [r], "history": [],
             "hand_boxes": [[790, 640, 890, 720]]}
    out = apply_early_lock_v5(state)
    assert out["rows"] == []
    assert 9 in out["hand_ids"]


def test_early_weak_evidence_deferred_until_reviewed():
    weak = _row(33, "西风", det_tile="南风", det_conf=0.20, cls_conf=0.55,
                class_top3=[{"tile": "西风", "p": 0.55}, {"tile": "南风", "p": 0.40}], first_t=43.0)
    state = {"t": 46.0, "deal_t": 42.1, "rows": [weak], "history": [weak], "seen": {33: 1}}
    out = apply_early_lock_v5(state)
    assert out["rows"] == [] and out["history"] == []
    assert 33 in out["defer_ids"]
    state2 = dict(state, seen={33: 3})
    out2 = apply_early_lock_v5(state2)
    assert len(out2["rows"]) == 1 and len(out2["history"]) == 1
    assert out2["rows"][0]["weak_early"] is True
    assert out2["rows"][0]["early_lock_v5"] == "pass_early"


def test_early_strong_evidence_passes_immediately():
    strong = _row(20, "西风", det_tile="南风", det_conf=0.90, cls_conf=0.998,
                  class_top3=[{"tile": "西风", "p": 0.998}, {"tile": "北风", "p": 0.001}],
                  first_t=43.0)
    state = {"t": 45.0, "deal_t": 42.1, "rows": [strong], "history": [strong], "seen": {20: 1}}
    out = apply_early_lock_v5(state)
    assert len(out["rows"]) == 1 and len(out["history"]) == 1
    assert out["rows"][0]["weak_early"] is False
    assert out["stats"]["early_passed"] == 1


def test_late_weak_row_is_not_deferred():
    late = _row(77, "白板", det_tile="3条", det_conf=0.21, cls_conf=0.51,
                class_top3=[{"tile": "白板", "p": 0.51}, {"tile": "西风", "p": 0.40}], first_t=70.0)
    state = {"t": 74.2, "deal_t": 42.1, "rows": [late], "history": [late], "seen": {77: 1}}
    out = apply_early_lock_v5(state)
    assert len(out["rows"]) == 1 and len(out["history"]) == 1
    assert out["stats"]["early_deferred"] == 0


def test_mode_switches():
    hand = _row(8, "5筒", box=(780, 690, 876, 750), first_t=46.3)
    weak = _row(9, "西风", det_conf=0.20, cls_conf=0.55, first_t=43.0)
    state = {"t": 74.2, "deal_t": 42.1, "rows": [hand, weak], "history": [hand, weak], "seen": {9: 1}}
    assert len(apply_early_lock_v5(state, mode="hand_only")["rows"]) == 1
    assert len(apply_early_lock_v5(state, mode="early_only")["rows"]) == 1
    assert apply_early_lock_v5(state, mode="hand_only")["hand_ids"] == [8]
    assert apply_early_lock_v5(state, mode="early_only")["defer_ids"] == [9]


def test_empty_and_missing_fields_safe():
    assert apply_early_lock_v5({})["rows"] == []
    assert apply_early_lock_v5({"t": 50.0, "deal_t": None, "rows": [_row(1, first_t=49.0)]})["rows"]
    with pytest.raises(ValueError):
        apply_early_lock_v5({}, mode="unknown")
