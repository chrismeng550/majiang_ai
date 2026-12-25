# -*- coding: utf-8 -*-
"""ml_meld_member_gate_cand 纯函数单测（不加载 ONNX）。"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.ml_meld_member_gate_cand import (  # noqa: E402
    meld_member_eligible, filter_meld_candidates, member_gate_summary,
)


def _tr(tid=1, *, misses=0, state="CONFIRMED", occluded=False, tentative=False,
        hidden=False, removed=False, pending=False, meld_id=None, claimed=False,
        zone="下家", box=(900, 300, 1000, 360), settled_box=None):
    return {
        "track_id": tid, "misses": misses, "state": state, "occluded": occluded,
        "tentative": tentative, "hidden": hidden, "removed": removed,
        "pending_association": pending, "meld_id": meld_id, "claimed": claimed,
        "live": not (hidden or removed), "confirmed": True, "settled": True,
        "zone": zone, "box": list(box), "settled_box": settled_box,
    }


def _zone_of(box):
    return "下家" if box and box[1] < 400 else ""


def test_01_observed_member_eligible():
    assert meld_member_eligible(_tr(), meld_zone_of=_zone_of) is True


def test_02_misses_gt_0_rejected():
    assert meld_member_eligible(_tr(misses=1), meld_zone_of=_zone_of) is False
    assert meld_member_eligible(_tr(misses=13), meld_zone_of=_zone_of) is False
    assert meld_member_eligible(_tr(misses=1), meld_zone_of=_zone_of, max_misses=1) is True


def test_03_occluded_and_tentative_rejected():
    assert meld_member_eligible(_tr(occluded=True), meld_zone_of=_zone_of) is False
    assert meld_member_eligible(_tr(tentative=True), meld_zone_of=_zone_of) is False
    assert meld_member_eligible(_tr(state="TENTATIVE"), meld_zone_of=_zone_of) is False
    assert meld_member_eligible(_tr(state="OCCLUDED"), meld_zone_of=_zone_of) is False


def test_04_gone_rejected_unless_allowed():
    assert meld_member_eligible(_tr(), meld_zone_of=_zone_of, in_gone=True) is False
    assert meld_member_eligible(_tr(), meld_zone_of=_zone_of, in_gone=True, allow_gone=True) is True


def test_05_outside_meld_zone_rejected():
    assert meld_member_eligible(_tr(box=(900, 500, 1000, 560)), meld_zone_of=_zone_of) is False
    assert meld_member_eligible(_tr(box=(900, 500, 1000, 560)), meld_zone_of=_zone_of,
                                require_meld_zone=False) is True


def test_06_filter_meld_candidates_preserves_order():
    tracks = [
        _tr(1), _tr(2, misses=10, occluded=True), _tr(3, tentative=True), _tr(4),
    ]
    out = filter_meld_candidates(tracks, meld_zone_of=_zone_of, track_gone_ids=[9])
    assert [t["track_id"] for t in out] == [1, 4]
    assert tracks[1]["misses"] == 10  # 输入未被修改


def test_07_member_gate_summary_reasons():
    cl = [_tr(1), _tr(2, misses=13, occluded=True), _tr(3, tentative=True), _tr(4, box=(0, 500, 100, 560))]
    s = member_gate_summary(cl, meld_zone_of=_zone_of, track_gone_ids=[4])
    assert s["n_total"] == 4 and s["n_eligible"] == 1
    assert s["members"][1]["reasons"] == ["misses>0", "occluded"]
    assert "outside_meld_zone" in s["members"][3]["reasons"]


def test_08_melded_or_claimed_or_retracted_rejected():
    assert meld_member_eligible(_tr(meld_id=7), meld_zone_of=_zone_of) is False
    assert meld_member_eligible(_tr(claimed=True), meld_zone_of=_zone_of) is False
    assert meld_member_eligible(_tr(removed=True), meld_zone_of=_zone_of) is False


def test_09_require_confirmed_settled_flags():
    t = _tr()
    t["confirmed"] = False
    assert meld_member_eligible(t, meld_zone_of=_zone_of) is True  # 默认不强制 confirmed
    assert meld_member_eligible(t, meld_zone_of=_zone_of, require_confirmed=True) is False
