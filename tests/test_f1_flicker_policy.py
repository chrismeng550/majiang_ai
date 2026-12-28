# -*- coding: utf-8 -*-
"""F1 合成单测（纯内存合成数据，不读 pkl/GT/不跑模型）。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1] / "outputs" / "mainline_1228"
sys.path.insert(0, str(HERE))

import pytest  # noqa: E402

import F1_flicker_policy as FP  # noqa: E402


def mkrow(tid, tile, cx, cy, *, det_conf=1.0, class_conf=0.95, settled=True, conflict=False):
    return {
        "tile": tile, "conf": det_conf, "det_tile": tile if det_conf >= 0.5 else tile,
        "det_conf": det_conf, "class_conf": class_conf, "cls_tile": tile, "cls_conf": class_conf,
        "box": [cx - 55.0, cy - 25.0, cx + 55.0, cy + 25.0],
        "track_id": tid, "seq": tid, "settled": settled, "conflict": conflict,
        "track_state": "stable" if settled else "collision",
        "first_t": 10.0, "hits": 20, "source": "auto",
    }


def mktr(tid, tile, cx, cy, *, confirmed=True, hidden=False, retracted=False, claimed=False, meld_id=None):
    return SimpleNamespace(track_id=tid, seq=tid, label=tile, box=[cx - 55.0, cy - 25.0, cx + 55.0, cy + 25.0],
                           confirmed=confirmed, hidden=hidden, retracted=retracted, claimed=claimed,
                           meld_id=meld_id, misses=0, state="active", removed=False)


class Mem:
    def __init__(self):
        self.occlude_after = 4


# ---------------------------------------------------------------------------
# 1) 实例级治理入口
# ---------------------------------------------------------------------------

def test_policy_disabled_is_strict_noop():
    mem = Mem()
    r = FP.apply_f1_flicker_policy(mem, enabled=False, config={"occlude_after": 9})
    assert r == {"enabled": False, "applied": {}}
    assert mem.occlude_after == 4            # 未被改动


def test_policy_enabled_applies_whitelisted_param():
    mem = Mem()
    r = FP.apply_f1_flicker_policy(mem, enabled=True, config={"occlude_after": 6})
    assert r["enabled"] is True and r["applied"]["occlude_after"] == 6
    assert mem.occlude_after == 6


def test_policy_bad_value_is_skipped_not_crash():
    mem = Mem()
    r = FP.apply_f1_flicker_policy(mem, enabled=True, config={"occlude_after": "abc"})
    assert r["applied"]["occlude_after"] == "skipped"
    assert mem.occlude_after == 4


# ---------------------------------------------------------------------------
# 2) 视图层短窗回补（默认关 / 因果 / 硬清除优先 / 无硬编码）
# ---------------------------------------------------------------------------

CFG_ON = {"reinstate_enabled": True, "reinstate_window_s": 1.2, "max_reinstate_px": 20.0,
          "reinstate_max_per_frame": 2, "require_confirmed": True}


def test_filter_default_off_passthrough_and_state_maintained():
    kept = [mkrow(1, "西风", 500, 300)]
    state = {}
    out = FP.apply_f1_flicker_filter(kept, [], state=state, t=50.0, motion=None, tracks=[], cfg=None)
    assert out == kept or (len(out) == 1 and out[0]["tile"] == "西风")
    assert 1 in state["shown"]               # 展示表仍被维护，保证开启瞬间因果正确


def _prime_and_drop(state, *, t_prime=100.0, t_drop=100.4, tid=7, tile="北风",
                    det_conf=0.5, class_conf=0.6, settled=False, cx=500.0, cy=300.0,
                    tr=None, cfg=None):
    """先展示，再让同名行被 fp 软规则丢掉（det/class 双低 + 未静止）。"""
    kept0 = [mkrow(tid, tile, cx, cy, det_conf=0.99, class_conf=0.95, settled=True)]
    FP.apply_f1_flicker_filter(kept0, [], state=state, t=t_prime, motion=None, tracks=[], cfg=CFG_ON)
    dropped = [mkrow(tid, tile, cx + 5.0, cy + 3.0, det_conf=det_conf, class_conf=class_conf,
                     settled=settled)]
    kept = []
    tracks = [tr] if tr is not None else [mktr(tid, tile, cx + 5.0, cy + 3.0)]
    out = FP.apply_f1_flicker_filter(kept, dropped, state=state, t=t_drop, motion=None,
                                     tracks=tracks, cfg=cfg or CFG_ON)
    return out, dropped


def test_reinstate_recovers_recently_shown_low_conf_row():
    state = {}
    out, _ = _prime_and_drop(state)
    assert len(out) == 1 and out[0]["tile"] == "北风"
    assert out[0].get("p4_f1_reinstated") is True and out[0].get("p4_f1_cause") == "low_conf_unsettled"


def test_reinstate_works_at_arbitrary_time_and_position():
    """无硬编码时段/坐标：任意时刻、任意位置同样生效。"""
    state = {}
    out, _ = _prime_and_drop(state, t_prime=523.7, t_drop=524.1, cx=1234.0, cy=567.0)
    assert len(out) == 1 and out[0].get("p4_f1_reinstated") is True


def test_reinstate_refuses_never_shown_row():
    state = {}
    dropped = [mkrow(42, "北风", 500, 300, det_conf=0.5, class_conf=0.6, settled=False)]
    out = FP.apply_f1_flicker_filter([], dropped, state=state, t=100.4, motion=None,
                                     tracks=[mktr(42, "北风", 500, 300)], cfg=CFG_ON)
    assert out == []                          # 从未展示过 → 绝不凭空补行


def test_reinstate_refuses_stale_window():
    state = {}
    out, _ = _prime_and_drop(state, t_prime=100.0, t_drop=102.0)   # 间隔 2.0s > 1.2s 窗
    assert out == []


def test_reinstate_refuses_moved_beyond_20px():
    state = {}
    kept0 = [mkrow(7, "北风", 500, 300, det_conf=0.99, class_conf=0.95, settled=True)]
    FP.apply_f1_flicker_filter(kept0, [], state=state, t=100.0, motion=None, tracks=[], cfg=CFG_ON)
    dropped = [mkrow(7, "北风", 640, 300, det_conf=0.5, class_conf=0.6, settled=False)]  # 140px
    out = FP.apply_f1_flicker_filter([], dropped, state=state, t=100.4, motion=None,
                                     tracks=[mktr(7, "北风", 640, 300)], cfg=CFG_ON)
    assert out == []


def test_reinstate_refuses_hard_dead_and_unconfirmed_tracks():
    state = {}
    for tr, name in ((mktr(7, "北风", 500, 300, hidden=True), "hidden"),
                     (mktr(7, "北风", 500, 300, retracted=True), "retracted"),
                     (mktr(7, "北风", 500, 300, claimed=True), "claimed"),
                     (mktr(7, "北风", 500, 300, meld_id=9), "meld"),
                     (mktr(7, "北风", 500, 300, confirmed=False), "unconfirmed")):
        kept0 = [mkrow(7, "北风", 500, 300, det_conf=0.99, class_conf=0.95, settled=True)]
        st = {}
        FP.apply_f1_flicker_filter(kept0, [], state=st, t=100.0, motion=None, tracks=[], cfg=CFG_ON)
        dropped = [mkrow(7, "北风", 505, 300, det_conf=0.5, class_conf=0.6, settled=False)]
        out = FP.apply_f1_flicker_filter([], dropped, state=st, t=100.4, motion=None, tracks=[tr], cfg=CFG_ON)
        assert out == [], name


def test_reinstate_budget_cap_two_per_frame():
    state = {}
    kept0 = [mkrow(i, f"牌{i}", 500 + 200 * i, 300, det_conf=0.99, class_conf=0.95, settled=True)
             for i in (1, 2, 3)]
    FP.apply_f1_flicker_filter(kept0, [], state=state, t=100.0, motion=None, tracks=[], cfg=CFG_ON)
    dropped = [mkrow(i, f"牌{i}", 500 + 200 * i, 300, det_conf=0.5, class_conf=0.6, settled=False)
               for i in (1, 2, 3)]
    out = FP.apply_f1_flicker_filter([], dropped, state=state, t=100.4, motion=None,
                                     tracks=[mktr(i, f"牌{i}", 500 + 200 * i, 300) for i in (1, 2, 3)],
                                     cfg=CFG_ON)
    assert len(out) == 2                      # 预算 2：只回补置信最高的 2 行
    assert all(r.get("p4_f1_reinstated") for r in out)


def test_causality_future_frames_do_not_change_past_output():
    """同一前缀 + 不同未来帧：前缀帧的输出必须完全一致（不使用未来信息）。"""
    seq_a = [
        ([mkrow(1, "西风", 500, 300)], []),
        ([], [mkrow(1, "西风", 500, 300, det_conf=0.5, class_conf=0.6, settled=False)]),
        ([mkrow(2, "红中", 900, 300)], []),
    ]
    seq_b = [
        ([mkrow(1, "西风", 500, 300)], []),
        ([], [mkrow(1, "西风", 500, 300, det_conf=0.5, class_conf=0.6, settled=False)]),
        ([mkrow(3, "九万", 1300, 600)], []),
    ]

    def run(seq):
        state = {}
        outs = []
        for i, (kept, dropped) in enumerate(seq):
            outs.append(FP.apply_f1_flicker_filter(kept, dropped, state=state, t=200.0 + i,
                                                   motion=None, tracks=[], cfg=CFG_ON))
        return outs

    a, b = run(seq_a), run(seq_b)
    n_prefix = 2                              # 两条序列共享的前缀帧数（第 3 帧起未来不同）
    for ra, rb in zip(a[:n_prefix], b[:n_prefix]):
        assert [(r.get("tile"), r.get("box")) for r in ra] == [(r.get("tile"), r.get("box")) for r in rb]


def test_dedup30_cause_reinstate():
    """fp 30px 去重竞争落选的近展示行：允许回补（软规则白名单内）。"""
    state = {}
    kept0 = [mkrow(7, "北风", 500, 300, det_conf=0.99, class_conf=0.95, settled=True)]
    FP.apply_f1_flicker_filter(kept0, [], state=state, t=100.0, motion=None, tracks=[], cfg=CFG_ON)
    winner = mkrow(8, "北风", 505, 300)                    # 竞争胜者（同位置）
    loser = mkrow(7, "北风", 500, 300, det_conf=0.9, class_conf=0.95, settled=True)
    out = FP.apply_f1_flicker_filter([winner], [loser], state=state, t=100.4, motion=None,
                                     tracks=[mktr(7, "北风", 500, 300)], cfg=CFG_ON)
    assert any(r.get("track_id") == 7 and r.get("p4_f1_reinstated") for r in out)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
