# -*- coding: utf-8 -*-
"""主线 tm_state 拆分护栏：Mixin 继承、re-export 同一对象、行为冒烟。纯 CPU。"""
from __future__ import annotations
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mahjong.table_memory as TM  # noqa: E402
import mahjong.tm_models as TMM  # noqa: E402
import mahjong.tm_state as TMS  # noqa: E402

MOVED = ["last_t", "copies_of", "_top_of", "_top", "_next_of", "_live", "_history", "_missing",
         "_is_confirmed_tile", "_track_state", "_row", "_rows_locked", "rows", "counted_tiles", "summary", "get"]


def test_mro_includes_state_mixin():
    assert TMS.TableMemoryStateMixin in TM.TableMemory.__mro__


def test_moved_methods_resolve_to_mixin():
    for name in MOVED:
        assert hasattr(TM.TableMemory, name), name
        # 这些方法现在定义在 Mixin 上（未被主类同名覆盖）
        owner = next(c for c in TM.TableMemory.__mro__ if name in c.__dict__)
        assert owner is TMS.TableMemoryStateMixin, f"{name} 定义在 {owner.__name__} 而非 mixin"


def test_domain_model_reexport_identity():
    assert TM.TileTrack is TMM.TileTrack
    for const in ("ZONES", "TENTATIVE", "ACTIVE", "OCCLUDED"):
        assert getattr(TM, const) is getattr(TMM, const)


def test_facade_import_paths_still_work():
    from mahjong.table_memory import TileTrack, ZONES, TENTATIVE, ACTIVE, OCCLUDED  # noqa: F401
    from mahjong.table_memory import TableMemory  # noqa: F401


def test_top_of_behavior_smoke():
    label, share, total = TM.TableMemory._top_of({"西风": 3.0, "北风": 1.0})
    assert label == "西风" and abs(total - 4.0) < 1e-9 and abs(share - 0.75) < 1e-9
    assert TM.TableMemory._top_of({}) == (None, 0.0, 0.0)


def test_rows_summary_shape_on_empty_memory():
    mem = TM.TableMemory()
    rows = mem.rows()
    assert isinstance(rows, list)
    sm = mem.summary()
    assert isinstance(sm, dict) and sm["tracks"] == 0
    assert mem.counted_tiles() == []
    assert mem.get(999) is None


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
