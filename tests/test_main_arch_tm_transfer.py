# -*- coding: utf-8 -*-
"""主线 tm_transfer 拆分护栏：8 个转移/合并方法逐字等价、Mixin 归属、MRO、跟踪主链留主类。"""
from __future__ import annotations
import ast
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BAK = ROOT / "outputs" / "handoff_1226" / "MAIN_tm_transfer" / "table_memory.py.bak_before"
# 主线 r10（2026-12-29）评审并有意修改的两个方法（死牌身份修复 P0：已锁名死牌无牌名判据几何回绑）：
# 改为与评审后快照逐字比对——以后未经评审再改这两个方法，本守卫同样会失败（断言未放宽，只是重钉基准）。
PINNED = ROOT / "outputs" / "handoff_1229" / "MAIN" / "tm_transfer_pinned_r10.py"
PINNED_MOVED = {"_rebind_occluded", "_revive_gone"}
MOVED = ['_split', '_landing_occupied', '_pair_transfers', '_rebind_occluded',
         '_revive_gone', '_transfer', '_mark_collision', '_handover']
UNCHANGED_MOVED = [m for m in MOVED if m not in PINNED_MOVED]
STAY = ["update", "_decide", "_observe", "_chain", "_new_track", "_prune_duplicates"]


def _funcs(path, cls_name, wanted):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name][0]
    return {m.name: ast.dump(m) for m in cls.body
            if isinstance(m, ast.FunctionDef) and m.name in wanted}


def test_mro_includes_transfer_mixin():
    import mahjong.table_memory as TM, mahjong.tm_transfer as TT
    assert TT.TableMemoryTransferMixin in TM.TableMemory.__mro__


def test_moved_methods_belong_to_mixin():
    import mahjong.table_memory as TM
    for name in MOVED:
        owner = next((c.__name__ for c in TM.TableMemory.__mro__ if name in c.__dict__), None)
        assert owner == "TableMemoryTransferMixin", f"{name} 归属 {owner}"


@pytest.mark.skipif(not BAK.exists(), reason="备份不在（回退后跳过）")
def test_moved_methods_ast_verbatim_against_backup():
    import mahjong.tm_transfer as TT
    before = _funcs(BAK, "TableMemory", set(UNCHANGED_MOVED))
    pinned = _funcs(PINNED, "TableMemoryTransferMixin", PINNED_MOVED) if PINNED.exists() else {}
    after = _funcs(TT.__file__, "TableMemoryTransferMixin", set(MOVED))
    assert set(before) | set(pinned) == set(MOVED) == set(after), "方法集合不匹配"
    for name in UNCHANGED_MOVED:
        assert before[name] == after[name], f"{name} 搬前后 AST 不一致"
    for name in PINNED_MOVED:
        assert pinned.get(name) == after[name], f"{name} 与主线 r10 评审后基准不一致（如需改动请重新评审并更新快照）"


def test_tracking_orchestrator_stays_in_main_class():
    import mahjong.table_memory as TM
    for name in STAY:
        assert name in TM.TableMemory.__dict__, f"{name} 不应被搬出主类本体"


def test_transfer_smoke():
    import mahjong.table_memory as TM
    mem = TM.TableMemory()
    for i in range(3):
        mem.update(1.0 + i, [{"tile": "三万", "box": [200, 200, 260, 280], "conf": 0.95,
            "det_conf": 0.95, "det_tile": "三万", "zone": "下家", "face_score": 0.9,
            "sharpness": 800.0, "brightness": 120.0, "contrast": 40.0}], fast=False)
    assert callable(mem._transfer) and callable(mem._revive_gone)
    assert callable(mem._pair_transfers) and callable(mem._handover)
    assert callable(mem._mark_collision) and callable(mem._landing_occupied)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
