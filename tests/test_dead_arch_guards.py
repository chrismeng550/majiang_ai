# -*- coding: utf-8 -*-
"""DEAD_arch 守卫：dead_ledger.py 拆为模型/引擎/门面的零行为变化。

1) 拆前提交 01beb4a 的全部顶层符号（含导入可见名）逐一在门面 re-export 且身份 `is` 一致；
2) 门面无 def/class 定义，子模块无反向 from .dead_ledger import；
3) 全部函数/类归一化 AST 与拆前逐字一致；
4) DeadLedger / 视图过滤纯函数基本行为冒烟。
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRE_SPLIT_COMMIT = "01beb4a912049ce15b4aada227742c7432bff83f"
SUBMODULES = ("dead_ledger_models", "dead_ledger_engine")


def _norm(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def _pre_split_tree() -> ast.Module:
    src = subprocess.run(
        ["git", "show", f"{PRE_SPLIT_COMMIT}:mahjong/dead_ledger.py"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    return ast.parse(src)


def _symbols(tree: ast.Module) -> tuple[dict[str, ast.AST], set[str]]:
    defs: dict[str, ast.AST] = {}
    imported: set[str] = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs[n.name] = n
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    defs[t.id] = n
        elif isinstance(n, ast.Import):
            for a in n.names:
                imported.add(a.asname or a.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                imported.add(a.asname or a.name)
    return defs, imported


def _owner_map() -> dict[str, str]:
    import importlib
    owners: dict[str, str] = {}
    for mod_name in SUBMODULES:
        mod = importlib.import_module(f"mahjong.{mod_name}")
        defs, imported = _symbols(ast.parse(Path(mod.__file__).read_text(encoding="utf-8")))
        for name in set(defs) | imported:
            if name not in owners:
                owners[name] = mod_name
    return owners


def test_facade_reexports_all_presplit_names_with_identity():
    from mahjong import dead_ledger as DL
    import importlib

    before_defs, before_imports = _symbols(_pre_split_tree())
    owners = _owner_map()
    for name in set(before_defs) | before_imports:
        assert hasattr(DL, name), f"facade missing: {name}"
        if name in owners:
            mod = importlib.import_module(f"mahjong.{owners[name]}")
            assert getattr(DL, name) is getattr(mod, name), f"identity mismatch: {name}"


def test_facade_thin_and_no_reverse_import():
    from mahjong import dead_ledger as DL
    tree = ast.parse(Path(DL.__file__).read_text(encoding="utf-8"))
    assert not [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    for mod_name in SUBMODULES:
        mod = sys.modules.get(f"mahjong.{mod_name}") or __import__(f"mahjong.{mod_name}", fromlist=["x"])
        sub_tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for n in sub_tree.body:
            if isinstance(n, ast.ImportFrom) and n.level >= 1 and n.module == "dead_ledger":
                raise AssertionError(f"reverse import in {mod_name}: {ast.unparse(n)}")


def test_all_definitions_ast_identical_to_presplit():
    import importlib

    before_defs, _ = _symbols(_pre_split_tree())
    owners = _owner_map()
    for name, old_node in before_defs.items():
        mod = importlib.import_module(f"mahjong.{owners[name]}")
        after_defs, _ = _symbols(ast.parse(Path(mod.__file__).read_text(encoding="utf-8")))
        assert name in after_defs, f"{name} missing in {mod.__name__}"
        if isinstance(old_node, ast.Assign):
            assert any(_norm(old_node) == _norm(x) for x in ast.parse(Path(mod.__file__).read_text(encoding="utf-8")).body
                       if isinstance(x, ast.Assign)), name
        else:
            assert _norm(old_node) == _norm(after_defs[name]), f"AST changed: {name}"


def test_live_server_import_identity_and_view_helpers():
    from mahjong import dead_ledger as DL, live_server as LS
    from mahjong import dead_ledger_engine as DE

    assert LS.filter_dead_history_rows is DL.filter_dead_history_rows is DE.filter_dead_history_rows
    assert DL.filter_dead_history_rows(
        [{"tile": "1万", "track_state": "occluded"}, {"tile": "?", "track_state": "active"},
         {"tile": "2万", "track_state": "active"}]
    ) == [{"tile": "2万", "track_state": "active"}]
    rows = [
        {"tile": "1万", "box": [100, 100, 160, 150], "user": True},
        {"tile": "2万", "box": [110, 102, 170, 152]},
        {"tile": "3万", "box": [300, 100, 360, 150]},
    ]
    dedup = DL.dedup_near_history_rows(rows)
    assert [r["tile"] for r in dedup] == ["1万", "3万"]
    led = DL.DeadLedger(frame_w=1920, frame_h=1080)
    assert led.snapshot() == []
