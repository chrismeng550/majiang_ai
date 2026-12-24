# -*- coding: utf-8 -*-
"""模型 C6 账本冻结/重关联纯函数单测。"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.ledger_gaze import ledger_decide  # noqa: E402


def _old(tid, tile, seq, first_t, box=(900, 380, 990, 440)):
    return {"track_id": tid, "tile": tile, "seq": seq, "first_t": first_t, "box": list(box)}


def _new(tid, tile, box=(900, 380, 990, 440), same_id=None, first_t=99.0):
    return {"track_id": tid, "tile": tile, "box": list(box), "same_as_old_id": same_id, "first_t": first_t}


def test_away_ledger_unchanged_even_with_new_tracks():
    old = [_old(1, "西风", 1, 58.3), _old(2, "北风", 2, 58.5)]
    before = copy.deepcopy(old)
    new = [_new(10, "发财", (1200, 300, 1290, 360), same_id=1), _new(11, "5筒", (400, 700, 490, 760))]
    out = ledger_decide(old, new, view_state="away")
    assert old == before  # 输入不被修改
    assert out["ledger_rows"] == old
    assert out["ledger_rows"] is not old
    assert out["rebind_pairs"] == [] and out["accept_new_ids"] == []
    assert out["pending_new_ids"] == []
    assert set(out["blocked_new_track_ids"]) == {10, 11}
    # 位置也完全不变
    assert [r["box"] for r in out["ledger_rows"]] == [r["box"] for r in old]


def test_realign_pending_blocks_new_and_marks_claims_when_realign_not_ok():
    old = [_old(1, "西风", 1, 58.3), _old(2, "北风", 2, 58.5)]
    new = [
        _new(10, "西风", (905, 382, 995, 442), same_id=1),   # 声称配回，但 realign_ok=False
        _new(11, "发财", (1200, 300, 1290, 360)),             # 真新牌也不能在 pending 阶段入账
    ]
    out = ledger_decide(old, new, view_state="realign_pending", realign_ok=False)
    assert out["ledger_rows"] == old
    assert out["accept_new_ids"] == [] and out["rebind_pairs"] == []
    assert 10 in out["pending_new_ids"] and 11 not in out["pending_new_ids"]
    assert set(out["blocked_new_track_ids"]) == {10, 11}


def test_realign_pending_with_realign_ok_still_blocks_new_until_normal():
    # realign_ok=True 只表示“配准结果可用”，但 view_state 仍为 realign_pending：保守不建新行
    old = [_old(1, "西风", 1, 58.3)]
    new = [_new(10, "西风", same_id=1)]
    out = ledger_decide(old, new, view_state="realign_pending", realign_ok=True)
    assert out["ledger_rows"] == old
    assert out["pending_new_ids"] == []
    assert 10 in out["blocked_new_track_ids"]


def test_normal_rebind_inherits_seq_no_new_row():
    old = [_old(1, "西风", 1, 58.3, (980, 430, 1070, 490)), _old(2, "北风", 2, 60.1, (1100, 400, 1190, 460))]
    new = [_new(50, "西风", (985, 432, 1075, 492), same_id=1, first_t=75.0)]
    out = ledger_decide(old, new, view_state="normal", realign_ok=True)
    assert out["rebind_pairs"] == [(50, 1)]
    assert out["accept_new_ids"] == [] and out["accepted_new_rows"] == []
    assert len(out["ledger_rows"]) == 2
    assert out["ledger_rows"][0]["seq"] == 1 and out["ledger_rows"][0]["first_t"] == 58.3
    assert out["ledger_rows"][1]["seq"] == 2 and out["ledger_rows"][1]["first_t"] == 60.1


def test_normal_same_tile_near_missing_old_position_is_suspended():
    old = [_old(1, "5筒", 1, 58.3, (900, 380, 990, 440)), _old(2, "西风", 2, 60.0, (1100, 400, 1190, 460))]
    # 5筒重现到原缺失旧行附近（35px），但调用方没给出 same_as_old_id → 挂起不重复记
    new = [_new(60, "5筒", (935, 380, 1025, 440))]
    pred_boxes = [(900, 380, 990, 440)]
    out = ledger_decide(old, new, view_state="normal", pred_missing_boxes=pred_boxes)
    assert out["accept_new_ids"] == []
    assert out["pending_new_ids"] == [60]
    assert len(out["ledger_rows"]) == 2


def test_normal_near_missing_old_of_different_tile_still_suspended():
    # 规则基于位置几何而非牌名：即使旧行 tile 标记漂移，靠近缺失旧行位置的新框仍先挂起
    old = [_old(1, "北风", 1, 58.3, (900, 380, 990, 440))]
    new = [_new(61, "西风", (915, 385, 1005, 445))]
    out = ledger_decide(old, new, view_state="normal", pred_missing_boxes=[{"track_id": 1, "box": [900, 380, 990, 440]}])
    assert out["pending_new_ids"] == [61]
    assert 1 in out["missing_old_ids"]


def test_normal_truly_new_position_is_accepted_at_end():
    old = [_old(1, "西风", 1, 58.3, (900, 380, 990, 440)), _old(2, "北风", 2, 60.0, (1100, 400, 1190, 460))]
    new = [_new(70, "红中", (600, 350, 690, 410), first_t=70.5)]
    out = ledger_decide(old, new, view_state="normal", pred_missing_boxes=[(900, 380, 990, 440)])
    assert out["accept_new_ids"] == [70]
    assert out["pending_new_ids"] == []
    assert len(out["ledger_rows"]) == 3
    assert out["ledger_rows"][-1]["track_id"] == 70
    assert out["ledger_rows"][-1]["seq"] == 3 and out["ledger_rows"][-1]["first_t"] == 70.5


def test_missing_old_tracks_never_deleted():
    old = [_old(1, "西风", 1, 58.3, (900, 380, 990, 440)), _old(2, "北风", 2, 60.0, (1500, 400, 1590, 460))]
    # 轨迹 1 缺失（在 pred_missing_boxes 里），轨迹 2 重绑 → 两条旧行都保留
    new = [_new(80, "北风", (1505, 402, 1595, 462), same_id=2), _new(81, "西风", (902, 381, 992, 441))]
    out = ledger_decide(old, new, view_state="normal", pred_missing_boxes=[(900, 380, 990, 440)])
    assert out["rebind_pairs"] == [(80, 2)]
    assert out["pending_new_ids"] == [81]
    assert [r["track_id"] for r in out["ledger_rows"]] == [1, 2]


def test_seq_and_first_t_order_never_reordered():
    old = [_old(10, "9万", 7, 62.0), _old(11, "3条", 9, 64.0), _old(12, "东风", 10, 65.0)]
    old_snapshot = [(r["track_id"], r["seq"], r["first_t"]) for r in old]
    new = [_new(20, "东风", (300, 300, 390, 360), first_t=80.0)]
    out = ledger_decide(old, new, view_state="normal")
    got = [(r["track_id"], r["seq"], r["first_t"]) for r in out["ledger_rows"][:3]]
    assert got == old_snapshot
    # 新行 seq 排在所有旧行之后
    assert out["ledger_rows"][-1]["seq"] > max(r["seq"] for r in old)


def test_idempotent_and_deterministic():
    old = [_old(1, "西风", 1, 58.3), _old(2, "北风", 2, 60.0, (1100, 400, 1190, 460))]
    new = [_new(10, "西风", (902, 381, 992, 441), same_id=1),
           _new(11, "5筒", (905, 380, 995, 440)),
           _new(12, "发财", (500, 350, 590, 410))]
    args = dict(view_state="normal", pred_missing_boxes=[(905, 380, 995, 440)])
    o1 = ledger_decide(old, new, **args)
    o2 = ledger_decide(old, new, **args)
    assert o1 == o2
    # 对已产出账本再次调用（无新输入）不改变账本
    o3 = ledger_decide(o1["ledger_rows"], [], **args)
    assert o3["ledger_rows"] == o1["ledger_rows"]


def test_same_tile_two_entities_not_merged_by_name():
    # 账本里已有一张西风，新来两张西风：一张声称配回旧 1，另一张位于远处新位置（不是同一张牌）
    old = [_old(1, "西风", 1, 58.3, (900, 380, 990, 440))]
    new = [
        _new(20, "西风", (905, 380, 995, 440), same_id=1),
        _new(21, "西风", (1300, 300, 1390, 360)),   # 另一张同名实体
    ]
    out = ledger_decide(old, new, view_state="normal")
    assert out["rebind_pairs"] == [(20, 1)]
    assert out["accept_new_ids"] == [21]
    assert [r["track_id"] for r in out["ledger_rows"]] == [1, 21]
    # 反过来：same_as_old_id 指向不存在/错误旧 id 时，不按牌名强合并
    out2 = ledger_decide(old, [_new(22, "西风", (905, 380, 995, 440), same_id=999)], view_state="normal")
    assert out2["rebind_pairs"] == []
    assert out2["accept_new_ids"] == [22]


def test_empty_inputs_safe_and_invalid_state_raises():
    out = ledger_decide([], [], view_state="normal")
    assert out["ledger_rows"] == [] and out["rebind_pairs"] == []
    assert out["accept_new_ids"] == [] and out["pending_new_ids"] == []
    out2 = ledger_decide(None, None, view_state="away")
    assert out2["ledger_rows"] == []
    with pytest.raises(ValueError):
        ledger_decide([], [], view_state="bogus")
