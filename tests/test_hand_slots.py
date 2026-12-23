# -*- coding: utf-8 -*-
"""mahjong.hand_slots 单测（纯合成手牌行，不依赖模型/视频）。"""
from __future__ import annotations

from mahjong.hand_slots import HandSlotTracker, SlotConfig, majority_tile


def _row(idx, tile="1万", conf=0.9, x0=100, pitch=100, w=100):
    x = x0 + idx * pitch
    return {"tile": tile, "conf": conf, "box": [float(x), 700.0, float(x + w), 860.0]}


def _hand(tiles, conf=0.9, x0=100, pitch=100):
    return [_row(i, t, conf=conf, x0=x0, pitch=pitch) for i, t in enumerate(tiles)]


def test_missing_slot_filled_from_neighbor_frames():
    tr = HandSlotTracker()
    base = ["1万", "2万", "3万", "4万", "5万"]
    for t in range(4):
        out, _ = tr.update(_hand(base), t)
        assert len(out) == 5
    partial = [_hand(base)[i] for i in (0, 1, 3, 4)]
    out, info = tr.update(partial, 4)
    assert len(out) == 5
    assert info["filled"] == [2]
    filled = [r for r in out if r.get("slot_fill")]
    assert len(filled) == 1 and filled[0]["tile"] == "3万" and filled[0]["slot"] == 2


def test_single_frame_misclassification_corrected_by_majority():
    tr = HandSlotTracker()
    base = ["1万", "2万", "3万", "4万", "5万"]
    for t in range(5):
        tr.update(_hand(base), t)
    rows = _hand(base)
    rows[0]["tile"] = "9万"
    rows[0]["conf"] = 0.55
    out, info = tr.update(rows, 5)
    assert info["corrected"] == [0]
    assert out[0]["tile"] == "1万" and out[0].get("slot_vote")


def test_real_tile_change_not_overwritten_by_old_majority():
    tr = HandSlotTracker()
    base = ["1万", "2万", "3万", "4万", "5万"]
    for t in range(4):
        tr.update(_hand(base), t)
    new = list(base)
    new[0] = "5万"
    out1, info1 = tr.update(_hand(new), 4)
    assert info1["corrected"] == [0] and out1[0]["tile"] == "1万"
    out2, info2 = tr.update(_hand(new), 5)
    assert info2["changed"] == [0] and out2[0]["tile"] == "5万" and out2[0].get("slot_changed")
    out3, info3 = tr.update(_hand(new), 6)
    assert out3[0]["tile"] == "5万" and not info3["corrected"]


def test_occlusion_of_three_fills_only_with_evidence():
    tr = HandSlotTracker()
    slot_tile = {0: "1万", 1: "2万", 2: "3万", 3: "4万", 4: "5万", 5: "6万", 6: "7万"}
    base = [_row(i, slot_tile[i]) for i in (0, 1, 2, 4, 5, 6)]  # 槽位 3 尚未出现
    for t in range(4):
        tr.update(base, t)
    # 第 5 帧才第一次出现槽位 3（证据仅 1 帧）
    tr.update([_row(i, slot_tile[i]) for i in range(7)], 4)
    # 第 6 帧遮挡槽位 1,3,5：1/5 有充分证据，3 只有 1 帧证据 → 不补
    partial = [_row(i, slot_tile[i]) for i in (0, 2, 4, 6)]
    out, info = tr.update(partial, 5)
    filled_tiles = {r["tile"] for r in out if r.get("slot_fill")}
    assert filled_tiles == {"2万", "6万"}  # 槽位 1/5 有充分证据，4万 仅 1 帧证据 → 不补
    assert len(out) == 6
    assert all(r["tile"] != "4万" for r in out)


def test_empty_and_single_frame_are_safe():
    tr = HandSlotTracker()
    assert tr.update([], 0) == ([], {"filled": [], "corrected": [], "changed": [],
                                     "reset": False, "n_in": 0, "n_out": 0})
    tr.update([], 1)
    tr.update([], 2)
    assert tr._slots == {}  # 连续空帧后状态重置
    rows = _hand(["1万", "2万"])
    out, info = tr.update(rows, 3)
    assert len(out) == 2 and info["filled"] == []
    out2, info2 = tr.update([{"tile": "x"}, {"box": [0, 0, 10]}], 4)
    assert out2 == [] and info2["n_in"] == 0


def test_hand_count_change_13_to_10_does_not_leak_old_slots():
    tr = HandSlotTracker()
    base13 = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "4筒"]
    for t in range(3):
        tr.update(_hand(base13), t)
    base10 = ["9筒"] * 10
    out1, info1 = tr.update(_hand(base10), 3)
    assert len(out1) == 10 and not any(r.get("slot_fill") for r in out1)
    out2, info2 = tr.update(_hand(base10), 4)
    assert info2["reset"] is True
    assert len(out2) == 10 and all(r["tile"] == "9筒" for r in out2)
    assert not any(r.get("slot_fill") or r.get("slot_vote") for r in out2)


def test_global_shift_keeps_slot_identity():
    tr = HandSlotTracker()
    base = ["1万", "2万", "3万", "4万", "5万"]
    for t in range(3):
        tr.update(_hand(base), t)
    out, info = tr.update(_hand(base, x0=140), 3)  # 整体右移 40px（<0.6 牌宽）
    assert info["filled"] == [] and len(out) == 5
    assert [r["slot"] for r in out] == [0, 1, 2, 3, 4]
    assert [r["tile"] for r in out] == base


def test_majority_tile_requires_min_votes_and_share():
    hist = [(0.0, "1万", 0.9), (1.0, "1万", 0.9), (2.0, "9万", 0.5)]
    assert majority_tile(hist, now=2.0, window_s=3.0, min_share=0.6, min_votes=2) == ("1万", 2 / 3, 2)
    assert majority_tile([(0.0, "1万", 0.9)], now=2.0, window_s=3.0, min_share=0.6, min_votes=2) == ("", 1.0, 1)
    assert majority_tile(hist, now=10.0, window_s=3.0, min_share=0.6, min_votes=2) == ("", 0.0, 0)


def test_config_edge_fill_allows_end_slot_recovery():
    tr = HandSlotTracker(SlotConfig(edge_fill=True))
    base = ["1万", "2万", "3万", "4万", "5万"]
    for t in range(4):
        tr.update(_hand(base), t)
    partial = [_hand(base)[i] for i in (0, 1, 2, 3)]  # 缺右端槽位 4
    out, info = tr.update(partial, 4)
    assert info["filled"] == [4] and len(out) == 5 and out[-1]["tile"] == "5万"
