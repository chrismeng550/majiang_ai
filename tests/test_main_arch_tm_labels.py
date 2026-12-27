# -*- coding: utf-8 -*-
"""主线 tm_labels 拆分护栏：14 个标签方法逐字等价、Mixin 归属、MRO、跟踪主链留主类。"""
from __future__ import annotations
import ast
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BAK = ROOT / "outputs" / "handoff_1226" / "MAIN_tm_labels" / "table_memory.py.bak_before"
MOVED = ['_match_score', '_freeze_ledger_labels', '_restore_protected_labels',
         '_translation_fallback', '_try_realign', '_count_shift_inliers', '_add_fix',
         '_note_label_conflict', '_maybe_reid', '_quality_factor', '_evidence_weight',
         '_maybe_refresh_label', '_update_settle', '_unlock']
STAY = ["update", "_decide", "_observe", "_chain", "_new_track"]


def _funcs(path, cls_name, wanted):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name][0]
    return {m.name: ast.dump(m) for m in cls.body
            if isinstance(m, ast.FunctionDef) and m.name in wanted}


def test_mro_includes_labels_mixin():
    import mahjong.table_memory as TM, mahjong.tm_labels as TL
    assert TL.TableMemoryLabelsMixin in TM.TableMemory.__mro__


def test_moved_label_methods_belong_to_mixin():
    import mahjong.table_memory as TM
    for name in MOVED:
        owner = next((c.__name__ for c in TM.TableMemory.__mro__ if name in c.__dict__), None)
        assert owner == "TableMemoryLabelsMixin", f"{name} 归属 {owner}"


@pytest.mark.skipif(not BAK.exists(), reason="备份不在（回退后跳过）")
def test_moved_methods_ast_verbatim_against_backup():
    import mahjong.tm_labels as TL
    before = _funcs(BAK, "TableMemory", set(MOVED))
    after = _funcs(TL.__file__, "TableMemoryLabelsMixin", set(MOVED))
    assert set(before) == set(MOVED) == set(after), "方法集合不匹配"
    for name in MOVED:
        assert before[name] == after[name], f"{name} 搬前后 AST 不一致"


def test_tracking_core_stays_in_main_class():
    import mahjong.table_memory as TM
    for name in STAY:
        assert name in TM.TableMemory.__dict__, f"{name} 不应被搬出主类本体"


def test_label_helpers_smoke():
    import mahjong.table_memory as TM
    mem = TM.TableMemory()
    det = {"tile": "二筒", "box": [100, 100, 160, 180], "conf": 0.95, "det_conf": 0.95,
           "det_tile": "二筒", "zone": "上家", "face_score": 0.9, "sharpness": 800.0,
           "brightness": 120.0, "contrast": 40.0}
    for i in range(4):
        mem.update(1.0 + i, [dict(det)], fast=False)
    assert callable(mem._match_score) and callable(mem._evidence_weight)
    assert callable(mem._quality_factor) and callable(mem._update_settle)
    assert callable(mem._unlock) and callable(mem._maybe_refresh_label)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
