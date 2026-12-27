# -*- coding: utf-8 -*-
"""主线 tm_melds 拆分护栏：Mixin 归属、MRO、_chain/_decide/update 仍留主类。"""
from __future__ import annotations
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mahjong.table_memory as TM  # noqa: E402
import mahjong.tm_melds as TMD  # noqa: E402

MOVED = ["_is_predeal", "_mark_deal", "_meld_zone_of", "_in_live_meld_band", "_apply_copies_rule",
         "_meld_from_labels", "_set_meld_override", "_register_pending_meld", "_meld_candidate_score",
         "_detect_melds"]
STAY = ["_chain", "_decide", "update", "_observe", "_reattribute"]


def test_mro_includes_melds_mixin():
    assert TMD.TableMemoryMeldsMixin in TM.TableMemory.__mro__


def test_moved_meld_methods_belong_to_melds_mixin():
    for name in MOVED:
        owner = next((c.__name__ for c in TM.TableMemory.__mro__ if name in c.__dict__), None)
        assert owner == "TableMemoryMeldsMixin", f"{name} 归属 {owner}"


def test_core_stays_in_main_class():
    for name in STAY:
        assert name in TM.TableMemory.__dict__ or any(name in c.__dict__ for c in TM.TableMemory.__mro__ if c is not TM.TableMemory.__mro__[-1])
    # _chain/_decide/update 明确仍在主类本体
    for name in ["_chain", "_decide", "update"]:
        assert name in TM.TableMemory.__dict__, f"{name} 不应被搬出主类本体"


def test_meld_from_labels_smoke():
    assert TM.TableMemory._meld_from_labels(["5万", "5万", "5万"]) == ("peng", "5万", ["5万", "5万", "5万"])
    assert TM.TableMemory._meld_from_labels(["3万", "4万", "5万"])[0] == "chi"
    assert TM.TableMemory._meld_from_labels(["白板"]) is None


def test_update_smoke_no_error():
    mem = TM.TableMemory()
    det = {"tile": "西风", "box": [100, 100, 160, 180], "conf": 0.95, "det_conf": 0.95,
           "det_tile": "西风", "zone": "下家", "face_score": 0.9, "sharpness": 800.0,
           "brightness": 120.0, "contrast": 40.0}
    for i in range(4):
        mem.update(1.0 + i, [dict(det)], fast=False)
    assert isinstance(mem.rows(), list)
    assert isinstance(mem.summary(), dict)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
