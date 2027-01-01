# -*- coding: utf-8 -*-
"""主线 G（TABLE_arch）拆分护栏：STAY/搬移方法逐字等价、Mixin 归属、MRO、跨模块符号身份与冒烟。"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE_COMMIT = "01beb4a912049ce15b4aada227742c7432bff83f"
# 主线 r10（2026-12-29）评审并有意修改的方法（死牌身份修复 P0 新增 dead_tile_rebind* 参数）：
# 与评审后快照逐字比对；未经评审再改将同样失败（断言未放宽，只是重钉基准）。
PINNED_INIT = ROOT / "outputs" / "handoff_1229" / "MAIN" / "tm_init_pinned_r10.py"
PINNED_MOVED = {"__init__"}
# DD R20（2026-12-31）评审并有意修改的方法（hand 锚解耦：_decide 牌名回填受 MAHJONG_HAND_LABEL_HINT
# 门控 + hint 消费注释；__init__ 增 _hand_label_hint_enabled 装配）。断言未放宽，只是重钉基准：
# 新快照 outputs/handoff_1390/DD/{table_memory,tm_init}_pinned_r20.py；未经评审再改将同样失败。
PINNED_R20_DIR = ROOT / "outputs" / "handoff_1390" / "DD"
PINNED_STAY_R20 = {"_decide"}
PINNED_INIT_R20 = ROOT / "outputs" / "handoff_1390" / "DD" / "tm_init_pinned_r20.py"
PINNED_TABLE_R20 = ROOT / "outputs" / "handoff_1390" / "DD" / "table_memory_pinned_r20.py"
# DS 1400 修复轮（2027-01-01）重钉：update（F4 keep-first hint 队列写入块）与 _decide
# （F2 predeal 禁消费 / F4 队列消费 / F5F6 压制分支受控清 hint，均默认关）改比 r30 快照；
# __init__ 未动（r20 快照继续作 __init__ 基准）。
# 新快照 outputs/handoff_1400/DS/{table_memory,tm_init}_pinned_r30.py；未经评审再改将同样失败。
PINNED_R30_DIR = ROOT / "outputs" / "handoff_1400" / "DS"
PINNED_STAY_R30 = {"update", "_decide"}
PINNED_TABLE_R30 = ROOT / "outputs" / "handoff_1400" / "DS" / "table_memory_pinned_r30.py"
PINNED_INIT_R30 = ROOT / "outputs" / "handoff_1400" / "DS" / "tm_init_pinned_r30.py"
STAY = ["update", "_decide", "_observe", "_chain", "_new_track", "_prune_duplicates"]
INIT_MOVED = ["__init__", "_reset", "_reset_keep_ledger", "_call_lookup",
              "_apply_saved", "_restore", "_restore_by_tile"]
LIVE_MOVED = ["_lock_ready", "_is_duplicate_detection", "_resolve_live_flags"]
MOVED = INIT_MOVED + LIVE_MOVED
HAND_CLASSES = ["HandStabilizer", "HandLock"]
ORIGINAL_MIXINS = [
    "TableMemoryStateMixin", "TableMemoryTurnMixin", "TableMemoryMeldsMixin",
    "TableMemoryHistoryMixin", "TableMemoryUserMixin", "TableMemoryLabelsMixin",
    "TableMemoryTransferMixin", "TableMemoryStaleMixin",
]


def _normalize(node):
    """归一化 AST：剔除行/列属性与类型注释，只比较语义结构。"""
    for n in ast.walk(node):
        for attr in ("lineno", "col_offset", "end_lineno", "end_col_offset", "type_comment"):
            if hasattr(n, attr):
                setattr(n, attr, None)
    return ast.dump(node, include_attributes=False)


def _before_tree():
    src = subprocess.check_output(
        ["git", "show", f"{BASE_COMMIT}:mahjong/table_memory.py"],
        cwd=str(ROOT), encoding="utf-8",
    )
    return ast.parse(src)


def _cls(tree, name):
    return [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name][0]


def _funcs(tree, cls_name, wanted):
    cls = _cls(tree, cls_name)
    return {m.name: _normalize(m) for m in cls.body
            if isinstance(m, ast.FunctionDef) and m.name in wanted}


def _before_funcs():
    return _funcs(_before_tree(), "TableMemory", set(STAY + MOVED))


def _before_top_level_names():
    names = set()
    for n in _before_tree().body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                names.add(a.asname or a.name.split(".")[0])
        elif isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
    return names


def test_stay_methods_verbatim_in_main_class():
    import mahjong.table_memory as TM
    before = _before_funcs()
    after = _funcs(ast.parse(Path(TM.__file__).read_text(encoding="utf-8")),
                   "TableMemory", set(STAY))
    assert set(after) == set(STAY) == set(before) & set(STAY)
    # DS 1400 修复轮重钉：update/_decide 改比 r30 评审后快照（F2/F4/F5/F6 修复，均默认关），
    # 其余 STAY 仍比 01beb4a 基线；r20 快照仅作历史留档
    pinned_stay = (_funcs(ast.parse(PINNED_TABLE_R30.read_text(encoding="utf-8")),
                          "TableMemory", PINNED_STAY_R30)
                   if PINNED_TABLE_R30.exists() else {})
    pinned_stay_names = PINNED_STAY_R30 if PINNED_TABLE_R30.exists() else PINNED_STAY_R20
    if not PINNED_TABLE_R30.exists():
        pinned_stay = (_funcs(ast.parse(PINNED_TABLE_R20.read_text(encoding="utf-8")),
                              "TableMemory", PINNED_STAY_R20)
                       if PINNED_TABLE_R20.exists() else {})
    for name in STAY:
        assert name in TM.TableMemory.__dict__, f"{name} 不可搬出 TableMemory.__dict__"
        if name in pinned_stay_names:
            assert pinned_stay.get(name) == after[name], (
                f"STAY {name} 与评审后基准快照不一致（如需改动请重新评审并更新快照）")
        else:
            assert after[name] == before[name], f"STAY {name} AST 不一致"


def test_moved_methods_verbatim_and_mixin_ownership():
    import mahjong.table_memory as TM
    import mahjong.tm_init as TI
    import mahjong.tm_live_flags as TL
    before = _before_funcs()
    after_init = _funcs(ast.parse(Path(TI.__file__).read_text(encoding="utf-8")),
                        "TableMemoryInitMixin", set(INIT_MOVED))
    after_live = _funcs(ast.parse(Path(TL.__file__).read_text(encoding="utf-8")),
                        "TableMemoryLiveFlagsMixin", set(LIVE_MOVED))
    pinned = (_funcs(ast.parse(PINNED_INIT.read_text(encoding="utf-8")),
                     "TableMemoryInitMixin", PINNED_MOVED) if PINNED_INIT.exists() else {})
    # DD R20 重钉：__init__ 改比 r20 快照（含 _hand_label_hint_enabled 装配），r10 快照仅作历史留档
    pinned_r20 = (_funcs(ast.parse(PINNED_INIT_R20.read_text(encoding="utf-8")),
                         "TableMemoryInitMixin", PINNED_MOVED)
                  if PINNED_INIT_R20.exists() else {})
    assert set(after_init) == set(INIT_MOVED)
    assert set(after_live) == set(LIVE_MOVED)
    for name, expected_cls, after in (
        [(n, TI.TableMemoryInitMixin, after_init) for n in INIT_MOVED]
        + [(n, TL.TableMemoryLiveFlagsMixin, after_live) for n in LIVE_MOVED]
    ):
        if name in PINNED_MOVED:
            assert pinned_r20.get(name) == after[name], (
                f"搬移方法 {name} 与 DD R20 评审后基准不一致（如需改动请重新评审并更新快照）")
        else:
            assert after[name] == before[name], f"搬移方法 {name} AST 不一致"
        assert name not in TM.TableMemory.__dict__, f"{name} 不应留在主类"
        assert expected_cls.__dict__[name] is getattr(TM.TableMemory, name), (
            f"{name} MRO 解析归属不是 {expected_cls.__name__}"
        )
        assert getattr(TM.TableMemory, name).__qualname__.startswith(expected_cls.__name__ + ".")


def test_mro_order_and_no_duplicate_definitions():
    import mahjong.table_memory as TM
    import mahjong.tm_init as TI
    import mahjong.tm_live_flags as TL
    mro = [c.__name__ for c in TM.TableMemory.__mro__]
    assert mro[:1 + len(ORIGINAL_MIXINS)] == ["TableMemory"] + ORIGINAL_MIXINS
    assert mro[1 + len(ORIGINAL_MIXINS):-1] == ["TableMemoryInitMixin", "TableMemoryLiveFlagsMixin"]
    assert TI.TableMemoryInitMixin in TM.TableMemory.__mro__
    assert TL.TableMemoryLiveFlagsMixin in TM.TableMemory.__mro__
    # 每个方法名在整条 MRO 中只定义一次（主类无重复定义，Mixin 间无交集）
    seen = {}
    for cls in TM.TableMemory.__mro__:
        if cls is object:
            continue
        for name in cls.__dict__:
            if name.startswith("__") and name != "__init__":
                continue
            assert name not in seen, f"重复定义 {name}: {seen[name]} 与 {cls.__name__}"
            seen[name] = cls.__name__
    for name in STAY + MOVED:
        assert seen.get(name) == ("TableMemory" if name in STAY else
                                  ("TableMemoryInitMixin" if name in INIT_MOVED
                                   else "TableMemoryLiveFlagsMixin"))


def test_hand_classes_verbatim_and_identity():
    import mahjong.table_memory as TM
    import mahjong.tm_hand_lock as TH
    before = _before_tree()
    after = ast.parse(Path(TH.__file__).read_text(encoding="utf-8"))
    for name in HAND_CLASSES:
        assert _normalize(_cls(before, name)) == _normalize(_cls(after, name)), (
            f"{name} 类 AST 不一致"
        )
        assert getattr(TM, name) is getattr(TH, name), f"{name} 跨模块身份不一致"


def test_all_top_level_symbols_reexported():
    import mahjong.table_memory as TM
    import mahjong.tm_hand_lock as TH
    import mahjong.tm_init as TI
    import mahjong.tm_live_flags as TL
    names = _before_top_level_names()
    assert names <= set(vars(TM)), f"缺失顶层符号: {sorted(names - set(vars(TM)))}"
    identity_sources = {
        "TableMemoryInitMixin": TI,
        "TableMemoryLiveFlagsMixin": TL,
        "HandStabilizer": TH,
        "HandLock": TH,
    }
    for name, src_mod in identity_sources.items():
        assert getattr(TM, name) is getattr(src_mod, name), f"{name} 身份不一致"


def test_behavior_smoke():
    import mahjong.table_memory as TM
    mem = TM.TableMemory()
    det = {"tile": "二筒", "box": [100, 100, 160, 180], "conf": 0.95, "det_conf": 0.95,
           "det_tile": "二筒", "zone": "上家", "face_score": 0.9, "sharpness": 800.0,
           "brightness": 120.0, "contrast": 40.0}
    for i in range(4):
        mem.update(1.0 + i, [dict(det)], fast=False)
    assert mem._tracks and callable(mem._lock_ready)
    assert callable(mem._is_duplicate_detection) and callable(mem._resolve_live_flags)
    hs = TM.HandStabilizer()
    hl = TM.HandLock()
    hs.update(1.0, ["一万"] * 13)
    hl.update(1.0, [{"tile": "一万", "conf": 0.95}] * 10)
    assert isinstance(hl.summary(), dict)
    hs.reset()
    hl.reset()
    assert hs.current == [] and hl.tiles == []


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
