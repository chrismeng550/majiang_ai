# -*- coding: utf-8 -*-
"""ML R13 候选：reid 证据卫生收紧 —— 纯合成单测（不加载模型/视频/缓存/锁）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.ml_r13_evidence_hygiene_cand import (
    HYGIENE_CONFIG, filter_decisions, install_ml_r13_hygiene, new_hygiene_state,
    observe_frame, reid_hygiene_ok,
)


def _cfg(**kw):
    c = dict(HYGIENE_CONFIG)
    c.update(kw)
    return c


def _row(tid, tile, *, box=(100, 100, 160, 160), hits=10, reid=None, **flags):
    r = {"track_id": tid, "tile": tile, "box": list(box), "hits": hits,
         "reid_candidates": reid or [], "confirmed": True}
    r.update(flags)
    return r


def _det(tile, *, box=(100, 100, 160, 160), conf=0.8):
    return {"tile": tile, "box": list(box), "conf": conf}


# 1) 卫生关闭 → 决策逐位直通（等同纯 R12）
def test_hygiene_disabled_passthrough_identical():
    dec = [{"old_tid": 1, "evidence": ["reid_disagree"], "hits": 40, "was": "8条", "new_tile": "9条"}]
    rows = {1: _row(1, "8条", hits=40)}
    kept, vetoes = filter_decisions(dec, rows, new_hygiene_state(), 90.0, _cfg(), hygiene_enabled=False)
    assert kept == dec and vetoes == []


# 2) 长行 reid 单族 → 否决
def test_long_row_reid_only_vetoed():
    st = new_hygiene_state()
    st["tid"][11] = {"reid_top": "9条", "reid_streak": 5, "reid_first_t": 80.0,
                     "last_self_agree_t": None, "last_seen_t": 89.0}
    ok, reason = reid_hygiene_ok(11, ["reid_disagree"], 36, st, 89.5, _cfg(long_row_hits=20))
    assert ok is False and reason == "long_row_reid_only"


# 3) 长行但有 votes 佐证 → 放行（卫生只收紧 reid 单族）
def test_long_row_with_votes_corroboration_allowed():
    st = new_hygiene_state()
    ok, reason = reid_hygiene_ok(11, ["reid_disagree", "votes_disagree"], 36, st, 89.5, _cfg())
    assert ok is True and reason == "corroborated"


# 3b) 长行但 conflict 佐证 → 放行
def test_long_row_with_conflict_corroboration_allowed():
    ok, reason = reid_hygiene_ok(5, ["reid_disagree", "conflict_flag"], 30, new_hygiene_state(), 50.0, _cfg())
    assert ok is True and reason == "corroborated"


# 4) 短行 reid 单族、连续、无 self-agree → 放行
def test_short_row_reid_clean_allowed():
    st = new_hygiene_state()
    st["tid"][7] = {"reid_top": "9条", "reid_streak": 3, "reid_first_t": 60.0,
                    "last_self_agree_t": None, "last_seen_t": 63.0}
    ok, reason = reid_hygiene_ok(7, ["reid_disagree"], 5, st, 63.0, _cfg(long_row_hits=20))
    assert ok is True and reason == "reid_clean"


# 5) 新鲜度：最近 self-agreement（支持旧行自身牌名）→ 判陈旧否决
def test_freshness_self_agree_veto():
    st = new_hygiene_state()
    st["tid"][7] = {"reid_top": "9条", "reid_streak": 3, "reid_first_t": 55.0,
                    "last_self_agree_t": 62.0, "last_seen_t": 63.0}
    ok, reason = reid_hygiene_ok(7, ["reid_disagree"], 5, st, 63.0, _cfg(reid_fresh_s=6.0))
    assert ok is False and reason == "reid_stale_self_agree"


# 5b) self-agreement 太旧（超窗）→ 不再算陈旧，放行
def test_self_agree_too_old_allowed():
    st = new_hygiene_state()
    st["tid"][7] = {"reid_top": "9条", "reid_streak": 3, "reid_first_t": 40.0,
                    "last_self_agree_t": 50.0, "last_seen_t": 63.0}
    ok, reason = reid_hygiene_ok(7, ["reid_disagree"], 5, st, 63.0, _cfg(reid_fresh_s=6.0))
    assert ok is True and reason == "reid_clean"


# 6) 连续性：reid 异名 top1 连续帧不足 → 否决
def test_continuity_veto():
    st = new_hygiene_state()
    st["tid"][7] = {"reid_top": "9条", "reid_streak": 1, "reid_first_t": 62.5,
                    "last_self_agree_t": None, "last_seen_t": 63.0}
    ok, reason = reid_hygiene_ok(7, ["reid_disagree"], 5, st, 63.0, _cfg(reid_min_streak=2))
    assert ok is False and reason == "reid_not_continuous"


# 7) 非 reid 决策（纯 conflict 组合）不受卫生干预
def test_non_reid_unaffected():
    ok, reason = reid_hygiene_ok(3, ["conflict_flag"], 8, new_hygiene_state(), 40.0, _cfg())
    assert ok is True and reason == "not_reid"


# 8) observe_frame：reid 异名连续性累加 + 换名重置
def test_observe_reid_streak_and_reset():
    st = new_hygiene_state()
    cfg = _cfg()
    row = _row(1, "8条", hits=5, reid=[{"tile": "9条", "share": 0.8}])
    observe_frame([row], [], 10.0, st, cfg)
    assert st["tid"][1]["reid_streak"] == 1 and st["tid"][1]["reid_top"] == "9条"
    observe_frame([row], [], 10.5, st, cfg)
    assert st["tid"][1]["reid_streak"] == 2
    row2 = _row(1, "8条", hits=5, reid=[{"tile": "7条", "share": 0.8}])  # 换了异名 top
    observe_frame([row2], [], 11.0, st, cfg)
    assert st["tid"][1]["reid_streak"] == 1 and st["tid"][1]["reid_top"] == "7条"


# 9) observe_frame：同槽支持旧行牌名的 det → 记 self-agreement
def test_observe_self_agreement():
    st = new_hygiene_state()
    cfg = _cfg()
    row = _row(1, "8条", hits=5, reid=[{"tile": "9条", "share": 0.8}])
    det_same = _det("8条", box=(102, 101, 162, 161), conf=0.7)  # 同槽支持旧行
    observe_frame([row], [det_same], 20.0, st, cfg)
    assert st["tid"][1]["last_self_agree_t"] == 20.0


# 10) observe_frame：保护名单行不追踪（reid 计数清零）
def test_observe_skips_protected():
    st = new_hygiene_state()
    st["tid"][1] = {"reid_top": "9条", "reid_streak": 3, "reid_first_t": 5.0,
                    "last_self_agree_t": None, "last_seen_t": 5.0}
    prot = _row(1, "8条", hits=5, reid=[{"tile": "9条", "share": 0.8}], claimed=True)
    observe_frame([prot], [], 30.0, st, _cfg())
    assert st["tid"][1]["reid_streak"] == 0 and st["tid"][1]["reid_top"] == ""


# 11) 端到端 filter：长行 reid 单族被剔、带佐证保留
def test_filter_mixed():
    st = new_hygiene_state()
    st["tid"][11] = {"reid_top": "9条", "reid_streak": 4, "reid_first_t": 80.0,
                     "last_self_agree_t": None, "last_seen_t": 89.0}
    dec = [
        {"old_tid": 11, "evidence": ["reid_disagree"], "was": "8条", "new_tile": "9条"},
        {"old_tid": 12, "evidence": ["reid_disagree", "votes_disagree"], "was": "5万", "new_tile": "6万"},
    ]
    rows = {11: _row(11, "8条", hits=36), 12: _row(12, "5万", hits=36)}
    kept, vetoes = filter_decisions(dec, rows, st, 89.5, _cfg(long_row_hits=20), hygiene_enabled=True)
    assert [d["old_tid"] for d in kept] == [12]
    assert len(vetoes) == 1 and vetoes[0]["reason"] == "long_row_reid_only"


# 12) install：r12_enabled=False → 严格空操作（不改 update）
def test_install_noop_when_r12_disabled():
    class Mem:
        def __init__(self):
            self.update = lambda *a, **k: "orig"
            self._tracks = {}
            self._gone = []
    m = Mem()
    before = m.update
    st = install_ml_r13_hygiene(m, r12_enabled=False)
    assert st["installed"] is False and m.update is before


# 13) 确定性 / 无未来信息：相同输入序列 → 相同 veto
def test_determinism():
    def run():
        st = new_hygiene_state()
        cfg = _cfg()
        row = _row(1, "8条", hits=25, reid=[{"tile": "9条", "share": 0.85}])
        for t in (10.0, 10.5, 11.0):
            observe_frame([row], [], t, st, cfg)
        ok, reason = reid_hygiene_ok(1, ["reid_disagree"], 25, st, 11.0, cfg)
        return ok, reason
    assert run() == run() == (False, "long_row_reid_only")
