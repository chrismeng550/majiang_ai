# -*- coding: utf-8 -*-
"""主线 tm_history 拆分护栏：Mixin 归属、MRO、跟踪主链仍留主类、复核调度冒烟。"""
from __future__ import annotations
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mahjong.table_memory as TM  # noqa: E402
import mahjong.tm_history as TH  # noqa: E402

MOVED = ["history_rows", "_dedup_history_positions", "locked_boxes", "pick_recheck_ids", "_pick_recheck_ids_conflict"]
STAY = ["update", "_decide", "_observe", "_chain"]


def test_mro_includes_history_mixin():
    assert TH.TableMemoryHistoryMixin in TM.TableMemory.__mro__


def test_moved_history_methods_belong_to_mixin():
    for name in MOVED:
        owner = next((c.__name__ for c in TM.TableMemory.__mro__ if name in c.__dict__), None)
        assert owner == "TableMemoryHistoryMixin", f"{name} 归属 {owner}"


def test_tracking_core_stays_in_main_class():
    for name in STAY:
        assert name in TM.TableMemory.__dict__, f"{name} 不应被搬出主类本体"


def test_recheck_and_locked_boxes_smoke():
    mem = TM.TableMemory()
    assert mem.pick_recheck_ids(1.0, 0) == []          # budget<=0 直接空
    assert mem.locked_boxes() == []                     # 空记忆无已知框
    det = {"tile": "西风", "box": [100, 100, 160, 180], "conf": 0.95, "det_conf": 0.95,
           "det_tile": "西风", "zone": "下家", "face_score": 0.9, "sharpness": 800.0,
           "brightness": 120.0, "contrast": 40.0}
    for i in range(4):
        mem.update(1.0 + i, [dict(det)], fast=False)
    hr = mem.history_rows()
    assert isinstance(hr, list)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
