# -*- coding: utf-8 -*-
"""DD 候选 pending_association 超时回填：纯合成单测（不加载模型/视频/缓存/锁）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.dd_pending_readmit_cand import (RECOMMENDED_CONFIG, apply_readmit,
                                             pending_readmit_plan)


class Tr:
    """最小 TileTrack 替身（只带候选会读的可观测字段）。"""

    def __init__(self, tid, *, pending=True, first_t=0.0, hits=3, misses=0, moving=False,
                 confirmed=False, label=None, seq=None, box=(100, 100, 160, 160),
                 user_fixed=False, event_frozen=False, claimed=False, mark_key=None,
                 meld_id=None, live=True, hidden=False, removed=False,
                 assoc_candidates=(1, 2), pending_stable=0, votes=None):
        self.track_id = tid
        self.pending_association = pending
        self.first_t = first_t
        self.hits = hits
        self.misses = misses
        self.moving = moving
        self.confirmed = confirmed
        self.label = label
        self.seq = tid if seq is None else seq
        self.box = list(box)
        self.user_fixed = user_fixed
        self.event_frozen = event_frozen
        self.claimed = claimed
        self.mark_key = mark_key
        self.meld_id = meld_id
        self.live = live
        self.hidden = hidden
        self.removed = removed
        self.assoc_candidates = list(assoc_candidates)
        self.pending_stable = pending_stable
        self.votes = votes or {"1万": 1.0}
        self.label_source = "auto"


def _plan(tracks, now_t, **kw):
    cfg = dict(RECOMMENDED_CONFIG)
    cfg.update(kw)
    return pending_readmit_plan(tracks, now_t, readmit_s=cfg["readmit_s"], min_hits=cfg["min_hits"],
                                cover_tiles=cfg["cover_tiles"], max_per_frame=cfg["max_per_frame"],
                                require_observed=cfg["require_observed"], pending_since=kw.get("pending_since"))


# 1) 禁用
def test_disabled_returns_empty():
    r = _plan([Tr(1)], 100.0, readmit_s=0)
    assert r["readmit"] == [] and r["stats"]["disabled"] is True


# 2) 未超时 → too_young
def test_too_young_not_readmitted():
    r = _plan([Tr(1, first_t=0.0)], now_t=2.0, readmit_s=3.0)
    assert r["readmit"] == [] and 1 in r["too_young"]


# 3) 基本回填：pending 超时、hits 够、无覆盖
def test_basic_readmit():
    r = _plan([Tr(1, first_t=0.0, hits=3)], now_t=5.0, readmit_s=3.0)
    assert r["readmit"] == [1]


# 4) 保护名单永不回填
def test_protected_never_readmitted():
    for kw in ({"user_fixed": True}, {"claimed": True}, {"meld_id": 7},
               {"mark_key": "m"}, {"event_frozen": True}):
        r = _plan([Tr(1, first_t=0.0, hits=3, **kw)], now_t=5.0, readmit_s=3.0)
        assert r["readmit"] == [], kw


# 5) 位置被别的活轨迹覆盖 → 不回填（防双身份）
def test_covered_not_readmitted():
    pend = Tr(1, first_t=0.0, hits=3, box=(100, 100, 160, 160))
    cover = Tr(2, pending=False, live=True, box=(105, 102, 165, 162))  # 几乎同位、非 pending
    r = _plan([pend, cover], now_t=5.0, readmit_s=3.0, cover_tiles=0.6)
    assert r["readmit"] == [] and 1 in r["covered"]


# 5b) 覆盖者自身是 pending → 不算覆盖（不能互相挡死）
def test_pending_other_not_covering():
    a = Tr(1, first_t=0.0, hits=3, box=(100, 100, 160, 160))
    b = Tr(2, first_t=0.0, hits=3, box=(102, 100, 162, 160), pending=True)  # 也 pending
    r = _plan([a, b], now_t=5.0, readmit_s=3.0, cover_tiles=0.6)
    # 二者互不为覆盖者；但一对一门会只放最强一条（hits 相同→按 seq 小者优先）
    assert r["readmit"] == [1] and 2 not in r["covered"]


# 6) 一对一门：两条重叠候选只放最强的一条
def test_one_to_one_gate():
    strong = Tr(1, first_t=0.0, hits=5, box=(100, 100, 160, 160))
    weak = Tr(2, first_t=0.0, hits=2, box=(110, 105, 170, 165), seq=2)  # 与 strong 重叠
    r = _plan([weak, strong], now_t=6.0, readmit_s=3.0, min_hits=2, cover_tiles=0.6)
    assert r["readmit"] == [1]        # 只放最强
    assert 2 not in r["readmit"]


# 7) min_hits 门：pending 超时但看到帧数不足 → 不回填
def test_min_hits_gate():
    r = _plan([Tr(1, first_t=0.0, hits=1)], now_t=5.0, readmit_s=3.0, min_hits=2)
    assert r["readmit"] == []


# 8) require_observed：开启时 misses>0 不回填
def test_require_observed_gate():
    tr = Tr(1, first_t=0.0, hits=3, misses=2)
    assert _plan([tr], now_t=5.0, readmit_s=3.0, require_observed=True)["readmit"] == []
    assert _plan([tr], now_t=5.0, readmit_s=3.0, require_observed=False)["readmit"] == [1]


# 9) max_per_frame 上限
def test_max_per_frame_cap():
    a = Tr(1, first_t=0.0, hits=5, box=(100, 100, 160, 160))
    b = Tr(2, first_t=0.0, hits=4, box=(600, 400, 660, 460))  # 与 a 不重叠
    r = _plan([a, b], now_t=6.0, readmit_s=3.0, max_per_frame=1)
    assert len(r["readmit"]) == 1 and r["readmit"][0] == 1


# 10) apply_readmit 只清标志，不改 label/seq/first_t/hits/box
def test_apply_readmit_preserves_identity():
    tr = Tr(1, first_t=1.0, hits=3, label="1万", seq=9)
    before = (tr.label, tr.seq, tr.first_t, tr.hits, list(tr.box))
    n = apply_readmit([tr], [1])
    assert n == 1
    assert tr.pending_association is False
    assert tr.assoc_candidates == [] and tr.pending_stable == 0
    assert (tr.label, tr.seq, tr.first_t, tr.hits, tr.box) == before


# 10b) apply_readmit 幂等：非 pending 的不动；重复调用只生效一次
def test_apply_readmit_idempotent():
    tr = Tr(1)
    apply_readmit([tr], [1])
    assert apply_readmit([tr], [1]) == 0


# 11) 纯函数无副作用：plan 不修改入参
def test_plan_is_pure_no_mutation():
    tr = Tr(1, first_t=0.0, hits=3, label="1万")
    snap = (tr.pending_association, tr.label, tr.seq, tr.first_t, tr.hits, list(tr.box), list(tr.assoc_candidates))
    pending_readmit_plan([tr], 5.0, readmit_s=3.0, min_hits=2, cover_tiles=0.6,
                         max_per_frame=0, require_observed=False, pending_since=None)
    assert (tr.pending_association, tr.label, tr.seq, tr.first_t, tr.hits, tr.box, tr.assoc_candidates) == snap


# 12) 支持 dict 快照输入（history_rows 行有 track_state/source，无 label_source）
def test_dict_tracks_supported():
    d = {"track_id": 1, "pending_association": True, "first_t": 0.0, "hits": 3, "misses": 0,
         "live": True, "hidden": False, "removed": False, "box": [100, 100, 160, 160],
         "confirmed": False, "label": None, "seq": 1, "votes": {"1万": 1.0},
         "track_state": "pending_association", "source": "auto"}
    r = _plan([d], now_t=5.0, readmit_s=3.0)
    assert r["readmit"] == [1]


# 13) pending_since 覆盖 first_t（生产无 pending_since_t 时由调用方维护）
def test_pending_since_overrides_first_t():
    tr = Tr(1, first_t=0.0, hits=3)   # first_t 很早，但真正变 pending 是 4.5s 前
    r = pending_readmit_plan([tr], now_t=5.0, pending_since={1: 4.5}, readmit_s=3.0,
                             min_hits=2, cover_tiles=0.6, max_per_frame=0, require_observed=False)
    assert r["readmit"] == [] and 1 in r["too_young"]
