# -*- coding: utf-8 -*-
"""fp_evidence_gate 纯合成 dict 单测（不加载 ONNX、不回放缓存）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.fp_evidence_gate import apply_evidence_gate, evidence_score  # noqa: E402


def _row(tile="发财", cx=900, cy=450, *, w=100.0, h=60.0, cc=0.95, dc=0.9,
         share=1.0, hits=8, ascore=1.1, **kw):
    d = {
        "tile": tile, "box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
        "class_conf": cc, "det_conf": dc, "share": share, "conf": share,
        "hits": hits, "association_score": ascore, "candidates": [],
        "collision": False, "reappeared": False, "conflict": False,
        "uncertain": False, "locked": True, "settled": True, "track_state": "stable",
    }
    d.update(kw)
    return d


def test_01_enabled_false_passthrough_copy():
    rows = [_row(cc=0.1)]
    out = apply_evidence_gate(rows, enabled=False)
    assert out == rows and out is not rows and out[0] is not rows[0]


def test_02_no_input_mutation_and_order():
    rows = [_row(tile="东风", cx=700), _row(cc=0.2), _row(tile="北风", cx=1200)]
    snap = [{k: (list(v) if isinstance(v, list) else v) for k, v in r.items()} for r in rows]
    out = apply_evidence_gate(rows)
    assert rows == snap
    assert [r["tile"] for r in out] == ["东风", "北风"]


def test_03_low_class_conf_hidden():
    assert len(apply_evidence_gate([_row(cc=0.3)])) == 0
    assert len(apply_evidence_gate([_row(cc=0.95)])) == 1


def test_04_low_det_and_class_pair():
    assert len(apply_evidence_gate([_row(dc=0.2, cc=0.6)])) == 0
    assert len(apply_evidence_gate([_row(dc=0.2, cc=0.95)])) == 1  # 分类强 → 保留


def test_05_reappeared_low_class_hidden():
    assert len(apply_evidence_gate([_row(cc=0.7, reappeared=True)])) == 0
    assert len(apply_evidence_gate([_row(cc=0.95, reappeared=True)])) == 1


def test_06_uncertain_low_hits_hidden():
    assert len(apply_evidence_gate([_row(uncertain=True, hits=2)])) == 0
    assert len(apply_evidence_gate([_row(uncertain=True, hits=9)])) == 1


def test_07_many_candidates_hidden():
    assert len(apply_evidence_gate([_row(candidates=["a", "b", "c"])])) == 0
    assert len(apply_evidence_gate([_row(candidates=["a", "b"])])) == 1


def test_08_user_rows_never_hidden():
    rows = [
        _row(cc=0.05, user=True),
        _row(cc=0.05, user_fixed=True),
        _row(cc=0.05, source="user"),
        _row(cc=0.05, label_source="user"),
        _row(cc=0.05),
    ]
    out = apply_evidence_gate(rows)
    assert len(out) == 4 and all(r.get("user") or r.get("user_fixed") or str(r.get("source")) == "user"
                                 or str(r.get("label_source")) == "user" for r in out)


def test_09_competition_keeps_stronger_evidence():
    strong = _row(tile="发财", cc=0.99, dc=0.95, ascore=1.3, hits=12)
    weak = _row(tile="白板", cx=920, cc=0.55, dc=0.3, ascore=0.3, hits=2, collision=True, locked=False)
    assert evidence_score(strong) > evidence_score(weak)
    out = apply_evidence_gate([weak, strong], compete_px=45.0, compete_min_gap=0.15)
    assert len(out) == 1 and out[0]["tile"] == "发财"


def test_10_competition_does_not_merge_far_tiles():
    a = _row(tile="发财", cx=900, cc=0.99, ascore=1.3)
    b = _row(tile="发财", cx=1050, cc=0.95, dc=0.9, ascore=0.3)  # 1.5 牌宽外，正常相邻真牌
    out = apply_evidence_gate([a, b], compete_px=45.0, compete_min_gap=0.15)
    assert len(out) == 2


def test_11_empty_and_short():
    assert apply_evidence_gate([]) == []
    assert len(apply_evidence_gate([_row(cc=0.05)])) == 0  # 单条同样走准入隐藏
    assert len(apply_evidence_gate([_row(cc=0.95)])) == 1
