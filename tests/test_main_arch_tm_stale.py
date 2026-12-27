# -*- coding: utf-8 -*-
"""主线 tm_stale 拆分护栏：5 个陈旧/消失方法逐字等价、Mixin 归属、MRO、跟踪主链留主类。"""
from __future__ import annotations
import ast
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BAK = ROOT / "outputs" / "handoff_1226" / "MAIN_tm_stale" / "table_memory.py.bak_before"
MOVED = ['_retract_vanished', '_vanished_amid_new_tiles', '_has_confirmed_neighbor',
         '_stale_row_scan', '_ml_r8_stale_replace_check']
STAY = ["update", "_decide", "_observe", "_chain", "_new_track"]


def _funcs(path, cls_name, wanted):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name][0]
    return {m.name: ast.dump(m) for m in cls.body
            if isinstance(m, ast.FunctionDef) and m.name in wanted}


def test_mro_includes_stale_mixin():
    import mahjong.table_memory as TM, mahjong.tm_stale as TS
    assert TS.TableMemoryStaleMixin in TM.TableMemory.__mro__


def test_moved_methods_belong_to_mixin():
    import mahjong.table_memory as TM
    for name in MOVED:
        owner = next((c.__name__ for c in TM.TableMemory.__mro__ if name in c.__dict__), None)
        assert owner == "TableMemoryStaleMixin", f"{name} 归属 {owner}"


@pytest.mark.skipif(not BAK.exists(), reason="备份不在（回退后跳过）")
def test_moved_methods_ast_verbatim_against_backup():
    import mahjong.tm_stale as TS
    before = _funcs(BAK, "TableMemory", set(MOVED))
    after = _funcs(TS.__file__, "TableMemoryStaleMixin", set(MOVED))
    assert set(before) == set(MOVED) == set(after), "方法集合不匹配"
    for name in MOVED:
        assert before[name] == after[name], f"{name} 搬前后 AST 不一致"


def test_tracking_orchestrator_stays_in_main_class():
    import mahjong.table_memory as TM
    for name in STAY:
        assert name in TM.TableMemory.__dict__, f"{name} 不应被搬出主类本体"


def test_stale_smoke():
    import mahjong.table_memory as TM
    mem = TM.TableMemory()
    for i in range(3):
        mem.update(1.0 + i, [{"tile": "九条", "box": [300, 300, 360, 380], "conf": 0.95,
            "det_conf": 0.95, "det_tile": "九条", "zone": "对家", "face_score": 0.9,
            "sharpness": 800.0, "brightness": 120.0, "contrast": 40.0}], fast=False)
    assert callable(mem._retract_vanished) and callable(mem._stale_row_scan)
    assert callable(mem._vanished_amid_new_tiles) and callable(mem._has_confirmed_neighbor)
    assert callable(mem._ml_r8_stale_replace_check)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
