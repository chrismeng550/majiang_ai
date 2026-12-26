# -*- coding: utf-8 -*-
"""ML R8 候选单测：纯逻辑、小构造，不依赖 GPU/ONNX，不修改生产。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import ml_r8_stale_label_replace_cand as C  # noqa: E402


def _tr(**kw):
    d = {"track_id": 1, "label": "西风", "confirmed": True, "hits": 6,
         "label_lock_hits": 3, "user_fixed": False, "event_frozen": False,
         "mark_key": None, "claimed": False, "meld_id": None, "pending_association": False}
    d.update(kw)
    return d


def _det(tile, conf=0.98, det_tile=None, **kw):
    d = {"cls_tile": tile, "cls_conf": conf, "det_tile": det_tile if det_tile is not None else tile,
         "cls_skipped": False}
    d.update(kw)
    return d


def test_conflict_streak_replaces_locked_wrong_label():
    st = C.StaleReplaceState()
    tr = _tr()
    d0 = st.observe(tr, _det("北风", 0.996), 10.0)
    assert d0.replace is False and d0.reason == C.REASON_WAIT_STREAK and d0.note_conflict is True
    d1 = st.observe(tr, _det("北风", 0.998), 10.3)
    assert d1.replace is True and d1.reason == C.REASON_REPLACE
    assert d1.old_tile == "西风" and d1.new_tile == "北风" and d1.streak == 2


def test_debounce_cooldown_and_max_changes_prevent_oscillation():
    st = C.StaleReplaceState()
    tr = _tr()
    assert st.observe(tr, _det("北风", 0.99), 10.0).replace is False
    assert st.observe(tr, _det("北风", 0.99), 10.3).replace is True   # streak 2 首次替换
    tr = _tr(label="北风")
    assert st.observe(tr, _det("西风", 0.99), 10.4).reason == C.REASON_BLOCKED_COOLDOWN
    assert st.observe(tr, _det("西风", 0.99), 12.0).replace is False
    assert st.observe(tr, _det("西风", 0.99), 12.3).replace is True   # 冷却后第二次替换
    tr = _tr(label="西风")
    d = st.observe(tr, _det("北风", 0.99), 14.0)
    assert d.replace is False and d.reason == C.REASON_BLOCKED_MAX_CHANGES

def test_user_fixed_and_event_frozen_are_never_changed():
    st = C.StaleReplaceState()
    for kw in ({"user_fixed": True}, {"event_frozen": True}, {"mark_key": "m1"},
               {"claimed": True}, {"meld_id": 7}, {"pending_association": True}):
        tr = _tr(**kw)
        d = st.observe(tr, _det("北风", 0.999), 10.0)
        assert d.replace is False and d.reason == C.REASON_BLOCKED_PROTECTED
        assert d.note_conflict is True


def test_same_label_and_no_cls_evidence_do_not_trigger():
    st = C.StaleReplaceState()
    assert st.observe(_tr(), _det("西风", 0.999), 10.0).reason == C.REASON_SAME_LABEL
    assert st.observe(_tr(), _det("", 0.0, cls_skipped=True), 10.0).reason == C.REASON_NO_CLS
    assert st.observe(_tr(), _det("北风", 0.5), 10.0).reason == C.REASON_LOW_CONF


def test_locked_requires_det_agreement_or_very_high_conf():
    st = C.StaleReplaceState()
    tr = _tr()
    # det 与 cls 不一致且 cls<0.97 → 只记冲突不替换
    d = st.observe(tr, _det("北风", 0.93, det_tile="发财"), 10.0)
    assert d.replace is False and d.reason == C.REASON_BLOCKED_LOCKED and d.note_conflict is True
    # cls>=0.97 允许覆盖（防抖仍需要 streak=2）
    assert st.observe(tr, _det("北风", 0.98, det_tile="发财"), 10.0).reason == C.REASON_WAIT_STREAK
    assert st.observe(tr, _det("北风", 0.98, det_tile="发财"), 10.3).replace is True


def test_streak_window_reset_and_release_clears_state():
    st = C.StaleReplaceState({"streak": 2, "window_s": 1.0})
    tr = _tr()
    assert st.observe(tr, _det("北风", 0.99), 10.0).reason == C.REASON_WAIT_STREAK
    assert st.observe(tr, _det("3筒", 0.99), 10.2).reason == C.REASON_WAIT_STREAK
    assert st.observe(tr, _det("北风", 0.99), 10.4).reason == C.REASON_WAIT_STREAK  # 换了牌名，streak 重置
    assert st.observe(tr, _det("北风", 0.99), 12.0).reason == C.REASON_WAIT_STREAK  # 超窗重置
    assert st.observe(tr, _det("北风", 0.99), 12.2).replace is True
    st.release(1)
    assert 1 not in st.tracks


def test_cfg_merges_with_defaults():
    st = C.StaleReplaceState({"streak": 3})
    assert st.cfg["streak"] == 3 and st.cfg["cls_conf"] == C.DEFAULT_CFG["cls_conf"]
