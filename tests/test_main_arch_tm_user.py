# -*- coding: utf-8 -*-
"""主线 tm_user 拆分护栏：9 个用户接口方法逐字等价、Mixin 归属、MRO、跟踪主链留主类、功能冒烟。"""
from __future__ import annotations
import ast
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BAK = ROOT / "outputs" / "handoff_1226" / "MAIN_tm_user" / "table_memory.py.bak_before"
MOVED = ["bind_event", "set_event_zone", "confirm", "annotate_tile", "anchor_latest",
         "user_marked_discard", "sync_marks", "revert", "reset"]
STAY = ["update", "_decide", "_observe", "_chain"]


def _funcs(path, cls_name, wanted):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name][0]
    return {m.name: ast.dump(m) for m in cls.body
            if isinstance(m, ast.FunctionDef) and m.name in wanted}


def test_mro_includes_user_mixin():
    import mahjong.table_memory as TM, mahjong.tm_user as TU
    assert TU.TableMemoryUserMixin in TM.TableMemory.__mro__


def test_moved_user_methods_belong_to_mixin():
    import mahjong.table_memory as TM, mahjong.tm_user as TU
    for name in MOVED:
        owner = next((c.__name__ for c in TM.TableMemory.__mro__ if name in c.__dict__), None)
        assert owner == "TableMemoryUserMixin", f"{name} 归属 {owner}"


@pytest.mark.skipif(not BAK.exists(), reason="备份不在（回退后跳过）")
def test_moved_methods_ast_verbatim_against_backup():
    import mahjong.tm_user as TU
    before = _funcs(BAK, "TableMemory", set(MOVED))
    after = _funcs(TU.__file__, "TableMemoryUserMixin", set(MOVED))
    assert set(before) == set(MOVED) == set(after), "方法集合不匹配"
    for name in MOVED:
        assert before[name] == after[name], f"{name} 搬前后 AST 不一致"


def test_tracking_core_stays_in_main_class():
    import mahjong.table_memory as TM
    for name in STAY:
        assert name in TM.TableMemory.__dict__, f"{name} 不应被搬出主类本体"


def test_user_api_smoke():
    import mahjong.table_memory as TM
    mem = TM.TableMemory()
    det = {"tile": "五万", "box": [100, 100, 160, 180], "conf": 0.95, "det_conf": 0.95,
           "det_tile": "五万", "zone": "对家", "face_score": 0.9, "sharpness": 800.0,
           "brightness": 120.0, "contrast": 40.0}
    for i in range(4):
        mem.update(1.0 + i, [dict(det)], fast=False)
    tid = next(iter(mem._tracks.values())).track_id if mem._tracks else None
    assert tid is not None
    assert callable(mem.confirm) and callable(mem.annotate_tile)
    assert callable(mem.bind_event) and callable(mem.set_event_zone)
    assert callable(mem.anchor_latest) and callable(mem.user_marked_discard)
    assert callable(mem.sync_marks) and callable(mem.revert) and callable(mem.reset)
    mem.reset()
    assert mem.history_rows() == []


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
