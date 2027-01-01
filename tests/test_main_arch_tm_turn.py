# -*- coding: utf-8 -*-
"""主线 tm_turn 拆分护栏：Mixin 归属、MRO、_decide/_apply_copies_rule 仍留主类、门面导入可用。"""
from __future__ import annotations
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mahjong.table_memory as TM  # noqa: E402
import mahjong.tm_turn as TT  # noqa: E402

MOVED = ["_hint_active", "_hint_matches_track", "_hint_clear_if_matched",
         "_break_turn_recovery", "_maybe_recover_turn",
         "_last_strong_anchor", "_rot_advance", "_advance_turn", "_reattribute"]
STAY = ["_decide", "update", "_chain"]  # _apply_copies_rule 已随 tm_melds 步骤移入 MeldsMixin


def test_mro_includes_turn_mixin():
    assert TT.TableMemoryTurnMixin in TM.TableMemory.__mro__


def test_moved_turn_methods_belong_to_mixin():
    for name in MOVED:
        owner = next((c.__name__ for c in TM.TableMemory.__mro__ if name in c.__dict__), None)
        assert owner == "TableMemoryTurnMixin", f"{name} 归属 {owner}"


def test_decide_and_copies_stay_in_main_class():
    for name in STAY:
        assert name in TM.TableMemory.__dict__, f"{name} 不应被搬出主类"


def test_facade_import_and_next_of_reuse():
    from mahjong.table_memory import TableMemory  # noqa: F401
    from mahjong.tm_turn import TableMemoryTurnMixin  # noqa: F401
    # _next_of 定义在 tm_state，tm_turn 通过 self 复用（不在 turn mixin 里重复定义）
    assert "_next_of" not in TableMemoryTurnMixin.__dict__
    assert "_next_of" in TM.TableMemory.__dict__ or any(
        "_next_of" in c.__dict__ for c in TableMemory.__mro__)


def test_update_smoke_no_error():
    mem = TM.TableMemory()
    det = {"tile": "西风", "box": [100, 100, 160, 180], "conf": 0.95, "det_conf": 0.95,
           "det_tile": "西风", "zone": "下家", "face_score": 0.9, "sharpness": 800.0,
           "brightness": 120.0, "contrast": 40.0}
    for i in range(4):
        mem.update(1.0 + i, [dict(det)], fast=False)
    rows = mem.rows()
    assert isinstance(rows, list)
    sm = mem.summary()
    assert isinstance(sm, dict) and "next_player" in sm and "turn_certain" in sm


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
