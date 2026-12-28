# -*- coding: utf-8 -*-
"""MAHJONG_STRICT_LOCK_V2「先认熟、再冻名」专项单测（纯内存对象，不加载模型）。"""
from __future__ import annotations

import threading
import types

from mahjong.flags import FLAG_DEFAULTS
from mahjong.river_ledger import apply_strict_lock_policy_v2, v2_is_mature_track
from mahjong.table_memory import TableMemory


def _cfg(**kw):
    base = {"min_hits": 6, "min_age_s": 2.0, "min_share": 0.55, "conflict_streak": 2, "recheck_budget": 4}
    base.update(kw)
    return base


def _tr(tid=1, label="西风", hits=8, votes=None, **kw):
    t = types.SimpleNamespace(
        track_id=tid, seq=tid, label=label, label_source="auto", hits=hits, first_t=10.0, confirm_t=10.5,
        votes={"西风": 8.0} if votes is None else votes, refresh_tile="", refresh_streak=0, refresh_weight=0.0,
        user_fixed=False, mark_key=None, event_frozen=False, claimed=False, meld_id=None,
        reid_stable=1, reid_active=True, reid_votes={"北风": 3.0}, reid_hits=2,
        state="active", misses=0, collision=False, confirmed=True, removed=False,
    )
    for k, v in kw.items():
        setattr(t, k, v)
    return t


class _StubMem:
    def __init__(self):
        self.allow_stable_refresh = False
        self.strong_refresh = False
        self.refresh_moved = True
        self.label_lock = True
        self._lock = threading.RLock()
        self._tracks = {}
        self._gone = []
        self.refresh_calls = []

    def _maybe_refresh_label(self, tr, d, t, delta):
        self.refresh_calls.append((tr.track_id, bool(self.label_lock), d.get("cls_tile")))
        if self.allow_stable_refresh and d.get("cls_tile"):
            tr.refresh_tile = d["cls_tile"]
            tr.refresh_streak += 1
            if d["cls_tile"] != tr.label:
                tr.label = d["cls_tile"]
                tr.label_source = "refresh"

    def _apply_copies_rule(self, t, hand_tiles=None):
        for tr in self._tracks.values():
            tr.label = "被4张规则改写"
        return None


def test_default_flag_off():
    assert FLAG_DEFAULTS["MAHJONG_STRICT_LOCK_V2"] == "0"


def test_does_not_touch_class_methods_or_other_instances():
    before = TableMemory._maybe_refresh_label
    m = _StubMem()
    apply_strict_lock_policy_v2(m)
    assert TableMemory._maybe_refresh_label is before
    assert m.label_lock is True  # 结束后不留在被改写的状态


def test_immature_track_can_be_corrected_and_label_lock_restored():
    m = _StubMem()
    tr = _tr(hits=3)  # hits=3 < min_hits=6 → 未成熟
    apply_strict_lock_policy_v2(m, min_hits=6)
    m._maybe_refresh_label(tr, {"cls_tile": "北风"}, 12.0, 0.3)
    assert tr.label == "北风"
    assert m.label_lock is True
    assert m.refresh_calls == [(1, False, "北风")]  # 调用时临时解开 label_lock


def test_label_lock_restored_even_when_refresh_raises():
    m = _StubMem()
    tr = _tr(hits=3)

    def boom(tr, d, t, delta):
        raise RuntimeError("x")

    m._maybe_refresh_label = boom
    apply_strict_lock_policy_v2(m)
    m.label_lock = True
    try:
        m._maybe_refresh_label(tr, {"cls_tile": "北风"}, 12.0, 0.3)
        raise AssertionError("should have raised")
    except RuntimeError:
        pass
    assert m.label_lock is True


def test_mature_track_is_frozen_against_refresh_and_stale_streak_cleared():
    m = _StubMem()
    tr = _tr(hits=10, refresh_tile="北风", refresh_streak=1)
    apply_strict_lock_policy_v2(m, min_hits=6)
    m._maybe_refresh_label(tr, {"cls_tile": "北风"}, 15.0, 0.3)
    assert tr.label == "西风"
    assert tr.refresh_streak == 0 and tr.refresh_tile == ""
    assert m.refresh_calls == []


def test_strong_conflict_keeps_track_unmature_until_resolved():
    m = _StubMem()
    # 正在积累 2 次连续强冲突 → 不冻；冲突证据消失后下一轮才冻
    tr = _tr(hits=20, refresh_tile="北风", refresh_streak=2)
    apply_strict_lock_policy_v2(m, min_hits=6, conflict_streak=2)
    m._maybe_refresh_label(tr, {"cls_tile": "北风"}, 15.0, 0.3)
    assert tr.label == "北风"


def test_maturity_predicate_cases():
    c = _cfg()
    assert v2_is_mature_track(_tr(user_fixed=True), 15.0, c) is True
    assert v2_is_mature_track(_tr(label=None), 15.0, c) is False
    assert v2_is_mature_track(_tr(label="?"), 15.0, c) is False
    assert v2_is_mature_track(_tr(hits=5), 15.0, c) is False
    assert v2_is_mature_track(_tr(hits=8, confirm_t=14.0), 15.0, c) is False     # 年龄 1s < 2s
    assert v2_is_mature_track(_tr(votes={"西风": 3.0, "北风": 7.0}), 15.0, c) is False  # share 0.3 < 0.55
    assert v2_is_mature_track(_tr(hits=8), 15.0, c) is True


def test_recheck_budget_only_picks_immature_non_collision_active():
    m = _StubMem()
    trs = [
        _tr(1, hits=20),                                            # 成熟 → 不选
        _tr(2, hits=3),                                             # 未成熟 → 选
        _tr(3, hits=3, collision=True),                             # 碰撞中 → 不选
        _tr(4, hits=3, user_fixed=True),                            # 用户锁 → 不选
        _tr(5, hits=3, misses=2),                                   # 不在画面 → 不选
        _tr(6, hits=3, state="occluded"),                           # 非 active → 不选
        _tr(7, hits=3),                                             # 未成熟 → 选
    ]
    m._tracks = {t.track_id: t for t in trs}
    apply_strict_lock_policy_v2(m, recheck_budget=2)
    picked = m.v2_pick_immature_recheck_ids(14.0)
    assert set(picked) == {2, 7}
    # 下一轮轮询换另一个（刚选过的排后）
    picked2 = m.v2_pick_immature_recheck_ids(14.3, budget=1)
    assert len(picked2) == 1


def test_reid_and_copies_rule_cannot_change_labels():
    m = _StubMem()
    tr = _tr(hits=3)
    m._tracks = {1: tr}
    apply_strict_lock_policy_v2(m)
    tr.reid_votes = {"北风": 50.0}
    m._maybe_reid(tr, 20.0)
    assert tr.label == "西风" and tr.reid_active is False and tr.reid_hits == 0
    m._apply_copies_rule(20.0)
    assert tr.label == "西风"
