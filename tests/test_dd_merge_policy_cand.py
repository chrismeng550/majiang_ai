"""DD 候选（P1.1）合并资格策略的单测——纯合成数据，不依赖生产对象与缓存。"""

import pytest

from mahjong.dd_merge_policy_cand import (
    R_BOTH_ACTIVE,
    R_DISABLED,
    R_DOUBLE,
    R_FAR,
    R_LABEL_DIFF,
    R_LOWEVID,
    R_NOT_STALE,
    R_SUCCESSOR,
    dedup_by_policy,
    merge_allowed,
    pair_geometry,
)


def mk(tid, label, cx, cy, *, w=100.0, misses=0, state="ACTIVE", first_t=0.0, seq=1, **kw):
    d = {
        "track_id": tid, "label": label,
        "box": [cx - w / 2.0, cy - w / 2.0, cx + w / 2.0, cy + w / 2.0],
        "misses": misses, "state": state, "first_t": first_t, "seq": seq,
        "share": 0.9, "hits": 30,
    }
    d.update(kw)
    return d


def test_geometry_normalised_by_box_width():
    a = mk(1, "西风", 500, 300)
    b = mk(2, "西风", 560, 300)          # 中心距 60px / 牌宽 100px = 0.6 张牌
    dist, iou = pair_geometry(a, b)
    assert round(dist, 3) == 0.6
    assert 0.24 < iou < 0.26               # 100px 框横向重叠 40px → 4000/16000


def test_two_active_same_name_tiles_are_not_merged():
    """两张同时活跃的同名真牌（生产现状会被合并）→ 新策略必须拒绝。"""
    a = mk(1, "西风", 500, 300, misses=0, first_t=20.0, seq=5)
    b = mk(2, "西风", 560, 300, misses=0, first_t=33.0, seq=9)
    ok, reason = merge_allowed(a, b)
    assert ok is False
    assert reason == R_BOTH_ACTIVE


def test_active_pair_far_apart_is_rejected_as_far():
    a = mk(1, "西风", 500, 300)
    b = mk(2, "西风", 700, 300)          # 2.0 张牌
    assert merge_allowed(a, b) == (False, R_FAR)


def test_same_frame_double_box_keeps_extreme_close_protection():
    """同一物理牌同帧双框：两条都活跃但框几乎重合 → 仍允许合并。"""
    a = mk(1, "北风", 500, 300, first_t=30.0)
    b = mk(2, "北风", 525, 300, first_t=30.2)
    ok, reason = merge_allowed(a, b)
    assert ok is True
    assert reason == R_DOUBLE


def test_loose_overlap_protects_even_when_first_time_far_apart():
    a = mk(1, "北风", 500, 300, first_t=10.0)
    b = mk(2, "北风", 508, 300, first_t=40.0)   # IoU≈0.84，中心距 0.08 张牌
    ok, reason = merge_allowed(a, b)
    assert ok is True
    assert reason in (R_DOUBLE, R_SUCCESSOR)


def test_stale_successor_is_allowed_to_merge():
    """一方已 OCCLUDED/连续漏检，另一方更晚建立 → 接续合并。"""
    gone = mk(1, "西风", 500, 300, misses=5, state="OCCLUDED", first_t=10.0, seq=3)
    new = mk(2, "西风", 590, 300, misses=0, state="ACTIVE", first_t=16.0, seq=11)  # 0.9 张牌
    ok, reason = merge_allowed(gone, new)
    assert ok is True
    assert reason == R_SUCCESSOR


def test_successor_requires_the_live_track_to_be_later():
    """后继方向反了（活跃那条更早建立）→ 不算接续，拒绝合并。"""
    gone = mk(1, "西风", 500, 300, misses=5, state="OCCLUDED", first_t=20.0, seq=3)
    old = mk(2, "西风", 560, 300, misses=0, state="ACTIVE", first_t=5.0, seq=1)
    ok, reason = merge_allowed(gone, old)
    assert ok is False
    assert reason == R_NOT_STALE


def test_stale_pair_too_far_is_rejected():
    gone = mk(1, "西风", 500, 300, misses=9, state="OCCLUDED", first_t=10.0)
    new = mk(2, "西风", 700, 300, misses=0, state="ACTIVE", first_t=20.0)
    assert merge_allowed(gone, new) == (False, R_FAR)


def test_gone_flag_counts_as_stale():
    gone = mk(1, "北风", 500, 300, misses=0, state="ACTIVE", first_t=10.0, gone=True)
    new = mk(2, "北风", 560, 300, misses=0, state="ACTIVE", first_t=14.0)
    ok, reason = merge_allowed(gone, new)
    assert ok is True and reason == R_SUCCESSOR


def test_different_labels_are_never_merged():
    a = mk(1, "西风", 500, 300)
    b = mk(2, "北风", 505, 300)
    assert merge_allowed(a, b) == (False, R_LABEL_DIFF)


def test_one_unlabelled_pair_still_uses_geometry_rules():
    """一条没牌名（生产里也允许合并）→ 都活跃时仍按新规则拒绝。"""
    a = mk(1, "", 500, 300)
    b = mk(2, "西风", 560, 300)
    assert merge_allowed(a, b) == (False, R_BOTH_ACTIVE)


def test_disabled_returns_reject_disabled():
    a = mk(1, "西风", 500, 300)
    b = mk(2, "西风", 505, 300)
    assert merge_allowed(a, b, enabled=False) == (False, R_DISABLED)


def test_both_stale_close_pairs_merge():
    a = mk(1, "红中", 500, 300, misses=7, state="OCCLUDED", first_t=8.0, seq=2)
    b = mk(2, "红中", 545, 300, misses=6, state="OCCLUDED", first_t=12.0, seq=6)
    ok, reason = merge_allowed(a, b)
    assert ok is True and reason == R_SUCCESSOR


def test_duplicate_threshold_is_tunable_for_stricter_active_protection():
    """successor_min_misses 调大时，misses=2 的「半活跃」不再算离场 → 拒绝合并。"""
    a = mk(1, "西风", 500, 300, misses=2, state="ACTIVE", first_t=10.0)
    b = mk(2, "西风", 560, 300, misses=0, state="ACTIVE", first_t=18.0)
    assert merge_allowed(a, b, successor_min_misses=3) == (False, R_BOTH_ACTIVE)
    assert merge_allowed(a, b, successor_min_misses=2)[0] is True


def test_dedup_disabled_is_passthrough():
    items = [mk(1, "西风", 500, 300), mk(2, "西风", 505, 300), mk(3, "北风", 900, 300)]
    kept, dropped = dedup_by_policy(items, enabled=False)
    assert [x["track_id"] for x in kept] == [1, 2, 3]
    assert dropped == []


def test_dedup_keeps_both_active_true_tiles_and_preserves_input_order():
    items = [
        mk(1, "西风", 500, 300, misses=0, first_t=20.0, seq=5),
        mk(2, "西风", 560, 300, misses=0, first_t=33.0, seq=9),   # 生产会并掉的那条真牌
        mk(3, "北风", 800, 300, misses=0, first_t=40.0, seq=10),
    ]
    kept, dropped = dedup_by_policy(items)
    assert [x["track_id"] for x in kept] == [1, 2, 3]
    assert dropped == []


def test_dedup_merges_double_box_and_reports_reason():
    items = [
        mk(1, "北风", 500, 300, misses=0, first_t=30.0, seq=4, share=0.95),
        mk(2, "北风", 520, 300, misses=0, first_t=30.1, seq=8, share=0.60),
    ]
    kept, dropped = dedup_by_policy(items)
    assert [x["track_id"] for x in kept] == [1]
    assert dropped[0]["reason"] == R_DOUBLE
    assert dropped[0]["kept_by"] == 1


def test_dedup_prefers_user_fixed_over_visible_track():
    """保留优先级：用户确认/标记 > 当前在画面。"""
    items = [
        mk(2, "西风", 500, 300, misses=0, first_t=30.0, seq=4, user_fixed=True),
        mk(1, "西风", 508, 300, misses=4, state="OCCLUDED", first_t=10.0, seq=2),
    ]
    kept, dropped = dedup_by_policy(items)
    assert [x["track_id"] for x in kept] == [2]
    assert dropped[0]["track_id"] == 1


def test_dedup_drops_stale_successor_of_visible_track():
    """活跃轨迹保留、离场那条被合并（与生产一致的收益方向）。"""
    items = [
        mk(1, "西风", 500, 300, misses=6, state="OCCLUDED", first_t=10.0, seq=2, share=0.5),
        mk(2, "西风", 555, 300, misses=0, state="ACTIVE", first_t=18.0, seq=7, share=0.95),
    ]
    kept, dropped = dedup_by_policy(items)
    assert [x["track_id"] for x in kept] == [2]
    assert dropped[0]["reason"] == R_SUCCESSOR


def test_dedup_single_item_passthrough():
    items = [mk(1, "西风", 500, 300)]
    kept, dropped = dedup_by_policy(items)
    assert kept == items and dropped == []


def test_dedup_is_transparent_for_distinct_tiles():
    items = [
        mk(1, "1条", 500, 300, first_t=10.0),
        mk(2, "2条", 700, 300, first_t=12.0),
        mk(3, "3条", 900, 300, first_t=14.0),
    ]
    kept, dropped = dedup_by_policy(items)
    assert len(kept) == 3 and dropped == []


def test_active_pair_with_weak_evidence_still_merges():
    """两条都活跃，但一方 hits 很低（更像重复/幽灵）→ 证据门下仍允许合并。"""
    strong = mk(1, "西风", 500, 300, misses=0, first_t=20.0, hits=40, share=0.95)
    ghost = mk(2, "西风", 560, 300, misses=0, first_t=33.0, hits=3, share=0.90)
    assert merge_allowed(strong, ghost) == (False, R_BOTH_ACTIVE)          # 无证据门：拒绝合并
    ok, reason = merge_allowed(strong, ghost, active_min_hits=8)
    assert ok is True and reason == R_LOWEVID


def test_active_pair_with_strong_evidence_on_both_sides_is_refused():
    a = mk(1, "西风", 500, 300, hits=40, share=0.95)
    b = mk(2, "西风", 560, 300, hits=22, share=0.88)
    assert merge_allowed(a, b, active_min_hits=8, active_min_share=0.6) == (False, R_BOTH_ACTIVE)


def test_share_gate_refuses_only_when_both_sides_are_confident():
    a = mk(1, "西风", 500, 300, hits=40, share=0.95)
    b = mk(2, "西风", 560, 300, hits=40, share=0.42)
    ok, reason = merge_allowed(a, b, active_min_hits=8, active_min_share=0.6)
    assert ok is True and reason == R_LOWEVID


def test_dedup_with_evidence_gate_merges_ghost_but_keeps_two_real_tiles():
    items = [
        mk(1, "西风", 500, 300, first_t=20.0, seq=5, hits=40, share=0.95),
        mk(2, "西风", 560, 300, first_t=21.0, seq=6, hits=2, share=0.30),    # 幽灵：该并
        mk(3, "西风", 500, 520, first_t=30.0, seq=9, hits=30, share=0.92),   # 第二张真牌(距 2.2 张牌)：保留
    ]
    kept, dropped = dedup_by_policy(items, active_min_hits=8, active_min_share=0.6)
    assert [x["track_id"] for x in kept] == [1, 3]
    assert dropped[0]["reason"] == R_LOWEVID


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
