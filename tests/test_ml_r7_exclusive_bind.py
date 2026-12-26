# -*- coding: utf-8 -*-
"""ML R7 候选单测：纯逻辑、小构造框，不依赖 GPU/ONNX，不修改生产。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import ml_r7_exclusive_bind_cand as C  # noqa: E402

TW = 113.0


def _box(cx, cy, w=100.0, h=145.0):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def _tr(tid, cx, cy=400.0, **kw):
    d = {
        "track_id": tid, "seq": tid, "box": _box(cx, cy), "hits": 3, "misses": 0,
        "settled": True, "confirmed": True, "cls_conf": 0.9, "det_conf": 0.9,
        "tile": "北风", "cls_tile": "北风", "votes": {"北风": 3.0},
    }
    d.update(kw)
    return d


def test_strong_track_keeps_and_weak_is_suppressed():
    strong = _tr(1, 900.0, hits=8, cls_conf=0.98, confirmed=True)
    weak = _tr(2, 920.0, hits=1, cls_conf=0.30, confirmed=False, collision=True)
    dec = C.exclusive_bind_decision(strong, weak, tile_width=TW)
    assert dec.suppress_weak is True
    assert dec.keep_track_id == 1 and dec.weak_track_id == 2
    assert dec.reason == C.REASON_SUPPRESS_COVERED_WEAK
    assert dec.dist_tiles < C.DEFAULT_CFG["cover_tiles"]
    assert dec.strong_score > dec.weak_score


def test_adjacent_real_tile_not_merged_even_with_high_iou():
    # 相邻两张牌中心距 0.85 张牌，宽框重叠 IoU ~0.45：绝不能并
    a = _tr(1, 900.0, hits=8, cls_conf=0.98, confirmed=True)
    b = _tr(2, 900.0 + 0.85 * TW, hits=6, cls_conf=0.95, confirmed=True, tile="9万", cls_tile="9万")
    # 模拟合并框/碎框带来的宽框重叠（R5 取证相邻真牌 IoU 0.3~0.6）
    a["box"] = _box(900.0, 400.0, w=210.0, h=145.0)
    b["box"] = _box(900.0 + 0.85 * TW, 400.0, w=210.0, h=145.0)
    iou = C.box_iou(a["box"], b["box"])
    assert 0.25 <= iou <= 0.70, f"构造的相邻牌重叠应落在 0.3~0.6，实际 {iou:.3f}"
    dec = C.exclusive_bind_decision(a, b, tile_width=TW)
    assert dec.suppress_weak is False
    assert dec.reason == C.REASON_ADJACENT_TILE_KEEP


def test_weak_suppressed_only_when_covered_by_strong_current_or_recent_path():
    strong = _tr(1, 900.0, hits=8, cls_conf=0.98, confirmed=True)
    weak_overlap = _tr(2, 925.0, hits=1, cls_conf=0.30, confirmed=False)
    dec = C.exclusive_bind_decision(strong, weak_overlap, tile_width=TW)
    assert dec.suppress_weak is True and dec.covered is True
    # 强方当前位置在 930、弱方在 900：弱方没被强方当前位置覆盖，不抑制
    strong_moved = _tr(1, 900.0 + 0.95 * TW, hits=8, cls_conf=0.98, confirmed=True,
                       recent_boxes=[_box(900.0 + 0.95 * TW, 400.0)])
    dec2 = C.exclusive_bind_decision(strong_moved, weak_overlap, tile_width=TW)
    assert dec2.suppress_weak is False
    # 短时轨迹经过弱方位置但强方已明显移开：也不抑制（避免吃掉刚移开的真牌）
    strong_path = _tr(1, 900.0 + 0.95 * TW, hits=8, cls_conf=0.98, confirmed=True,
                      recent_boxes=[_box(900.0, 400.0)])
    dec3 = C.exclusive_bind_decision(strong_path, weak_overlap, tile_width=TW)
    assert dec3.suppress_weak is False


def test_release_when_strong_moves_away_and_weak_has_independent_obs():
    weak = _tr(2, 900.0, hits=2, cls_conf=0.6, confirmed=False)
    strong_near = _tr(1, 910.0, hits=8, cls_conf=0.98, confirmed=True)
    dets_near = [{"box": _box(902.0, 400.0), "tile": "北风"}]
    assert C.should_release(weak, strong_near, dets_near, TW).release is False
    # 强方移开 0.9 张牌，弱方仍有独立观测且远离强方 → 释放
    strong_far = _tr(1, 900.0 + 0.90 * TW, hits=8, cls_conf=0.98, confirmed=True)
    rd = C.should_release(weak, strong_far, dets_near, TW)
    assert rd.release is True and rd.reason == C.RELEASE_STRONG_MOVED_AWAY_WITH_WEAK_OBS
    assert rd.independent_obs >= 1
    # 强方移开但弱方无独立观测 → 不释放
    rd2 = C.should_release(weak, strong_far, [], TW)
    assert rd2.release is False and rd2.reason == C.RELEASE_WEAK_NO_INDEPENDENT_OBS
    # 强方消失 → 释放
    rd3 = C.should_release(weak, None, [], TW)
    assert rd3.release is True and rd3.reason == C.RELEASE_STRONG_GONE


def test_high_conflict_different_labels_are_not_merged():
    a = _tr(1, 900.0, hits=8, cls_conf=0.98, confirmed=True, tile="西风", cls_tile="西风")
    b = _tr(2, 915.0, hits=5, cls_conf=0.93, confirmed=True, tile="9万", cls_tile="9万")
    dec = C.exclusive_bind_decision(a, b, tile_width=TW)
    assert dec.suppress_weak is False
    assert dec.reason == C.REASON_DIFFERENT_LABEL_NO_BIND


def test_user_fixed_or_event_frozen_track_is_never_weak():
    strong = _tr(1, 900.0, hits=8, cls_conf=0.98, confirmed=True)
    weak_user = _tr(2, 918.0, hits=1, cls_conf=0.30, confirmed=False, user_fixed=True)
    dec = C.exclusive_bind_decision(strong, weak_user, tile_width=TW)
    assert dec.keep_track_id == 2 and dec.weak_track_id == 1
    weak_frozen = _tr(2, 918.0, hits=1, cls_conf=0.30, confirmed=False, event_frozen=True)
    dec2 = C.exclusive_bind_decision(strong, weak_frozen, tile_width=TW)
    assert dec2.keep_track_id == 2 and dec2.weak_track_id == 1
    equal_a, equal_b = _tr(1, 900.0, hits=3, cls_conf=0.5), _tr(2, 918.0, hits=3, cls_conf=0.5)
    dec3 = C.exclusive_bind_decision(equal_a, equal_b, tile_width=TW)
    assert dec3.suppress_weak is False and dec3.reason == C.REASON_INSUFFICIENT_MARGIN


def test_state_machine_suppress_then_release_cycle():
    st = C.ExclusiveBindState()
    strong = _tr(1, 900.0, hits=8, cls_conf=0.98, confirmed=True)
    weak = _tr(2, 920.0, hits=1, cls_conf=0.30, confirmed=False)
    acts = st.apply_frame([strong, weak], tile_width=TW)
    assert any(a.action == "suppress" and a.track_id == 2 for a in acts)
    assert 2 in st.suppressed and st.release_events == 0
    # 强方移开，弱方继续被独立观测到 → 释放
    strong_far = _tr(1, 900.0 + 0.9 * TW, hits=8, cls_conf=0.98, confirmed=True)
    weak_seen = _tr(2, 920.0, hits=2, cls_conf=0.30, confirmed=False)
    dets = [{"box": _box(920.0, 400.0), "tile": "北风"}]
    acts2 = st.apply_frame([strong_far, weak_seen], dets, tile_width=TW)
    assert any(a.action == "release" and a.track_id == 2 for a in acts2)
    assert 2 not in st.suppressed and st.release_events == 1


def test_empty_invalid_inputs_do_not_crash():
    st = C.ExclusiveBindState()
    assert st.apply_frame([], [], tile_width=TW) == []
    bad = {"track_id": 1, "box": None}
    assert C.exclusive_bind_decision(bad, _tr(2, 900.0), tile_width=TW).reason == C.REASON_NO_BOX
    assert C.exclusive_bind_decision(_tr(1, 900.0), _tr(2, 900.0), tile_width=0).reason == C.REASON_NO_BOX
    assert C.norm_center_dist(None, _box(0, 0), TW) == float("inf")
    assert C.box_center([1, 2, 3]) is None


def test_pre_det_gate_suppresses_duplicate_detection_covered_by_strong_track():
    strong = _tr(1, 900.0, hits=8, cls_conf=0.98, confirmed=True)
    dup = {"box": _box(908.0, 400.0), "tile": "北风", "cls_conf": 0.95, "conf": 0.95}
    dec = C.pre_det_decision(strong, dup, tile_width=TW)
    assert dec.suppress_det is True and dec.reason == C.REASON_SUPPRESS_COVERED_WEAK
    # 相邻真牌检测（中心距 0.9 张牌）不抑制
    other = {"box": _box(900.0 + 0.9 * TW, 400.0), "tile": "9万", "cls_conf": 0.95, "conf": 0.95}
    dec2 = C.pre_det_decision(strong, other, tile_width=TW)
    assert dec2.suppress_det is False and dec2.reason == C.REASON_ADJACENT_TILE_KEEP
    # 强置信异名不抑制
    diff = {"box": _box(908.0, 400.0), "tile": "9万", "cls_conf": 0.95, "conf": 0.95}
    dec3 = C.pre_det_decision(strong, diff, tile_width=TW)
    assert dec3.suppress_det is False and dec3.reason == C.REASON_DIFFERENT_LABEL_NO_BIND


def test_state_merges_custom_cfg_with_defaults():
    st = C.ExclusiveBindState({"cover_tiles": 0.25})
    assert st.cfg["cover_tiles"] == 0.25
    assert st.cfg["release_tiles"] == C.DEFAULT_CFG["release_tiles"]
