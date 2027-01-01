# -*- coding: utf-8 -*-
"""ROUTE_arch 守卫：live_routes.py 按职责拆为单一职责模块后的零行为变化。

1) 门面 mahjong.live_routes 对拆前全部顶层符号逐一 re-export，且身份 `is` 一致；
2) 门面无 def/class 定义，子模块无反向 `from .live_routes import`；
3) 全部 35 个函数与 GET_ROUTES / POST_HANDLERS / RESPONDED 的归一化 AST
   与拆分前提交 01beb4a 逐字一致（仅跨文件行号/列偏移不同，比较时剔除属性）；
4) HTTP 逐字节等价由既有 tests/test_rt_arch_routes.py 继续守卫。
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRE_SPLIT_COMMIT = "01beb4a912049ce15b4aada227742c7432bff83f"
SUBMODULES = (
    "live_routes_common",
    "live_routes_get",
    "live_routes_post_hand",
    "live_routes_post_events",
    "live_routes_post_session",
    "live_routes_post_dispatch",
)


def _norm(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def _pre_split_tree() -> ast.Module:
    src = subprocess.run(
        ["git", "show", f"{PRE_SPLIT_COMMIT}:mahjong/live_routes.py"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    return ast.parse(src)


def _top_defs(tree: ast.Module) -> dict[str, ast.AST]:
    out: dict[str, ast.AST] = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = n
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out[n.target.id] = n
    return out


def _owner_map() -> dict[str, str]:
    from mahjong import live_routes as LR
    import importlib
    owners: dict[str, str] = {}
    for mod_name in SUBMODULES:
        mod = importlib.import_module(f"mahjong.{mod_name}")
        for name in _top_defs(ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))):
            assert name not in owners, f"duplicate symbol across submodules: {name}"
            owners[name] = mod_name
    return owners


def test_facade_reexports_every_presplit_symbol_with_identity():
    from mahjong import live_routes as LR
    import importlib

    before = _top_defs(_pre_split_tree())
    owners = _owner_map()
    # DS 修复轮 R3：_undo_sync_trackers 是拆分后新增的辅助 def（矩阵 #14 undo 处置），
    # 不在 pre-split 符号面——登记为允许的"新增符号"（其余仍须与 pre-split 一一对应）。
    _ALLOWED_EXTRA_DEFS = {"_undo_sync_trackers"}
    assert set(before) == (set(owners) - _ALLOWED_EXTRA_DEFS), (
        set(before) - set(owners), (set(owners) - _ALLOWED_EXTRA_DEFS) - set(before))
    for name in before:
        assert hasattr(LR, name), f"facade missing: {name}"
        mod = importlib.import_module(f"mahjong.{owners[name]}")
        assert getattr(LR, name) is getattr(mod, name), f"identity mismatch: {name}"


def test_facade_has_no_implementation_and_no_reverse_import():
    from mahjong import live_routes as LR
    tree = ast.parse(Path(LR.__file__).read_text(encoding="utf-8"))
    assert not [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    for mod_name in SUBMODULES:
        mod = sys.modules.get(f"mahjong.{mod_name}") or __import__(f"mahjong.{mod_name}", fromlist=["x"])
        sub_tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for n in sub_tree.body:
            if isinstance(n, ast.ImportFrom) and n.level >= 1 and n.module == "live_routes":
                raise AssertionError(f"reverse import in {mod_name}: {ast.unparse(n)}")


def test_all_function_and_table_bodies_ast_identical_to_presplit():
    import importlib

    # DS 1400 轮 F3：handle_post_hand 允许显式新增的默认关钩子块
    # （MAHJONG_HAND_V2_MANUAL_RESET，手动改手牌后同步 reset v2 HandEvidenceTracker）；
    # 剔除该块后其余语句必须与拆前逐字一致。断言未放宽，只是按协议登记新豁免。
    # DS 修复轮 R2：缺口 C/D/E 修复同开关登记（post_events 的 handle_post_event /
    # post_hand 的 handle_post_hand_draw / post_session 的 handle_post_saved_clear）。
    # DS 修复轮 R3：矩阵 #14 undo 处置同开关族登记（post_events 的 handle_post_undo /
    # handle_post_event_delete，MAHJONG_HAND_V2_UNDO_SYNC，经 _undo_sync_trackers 辅助函数）。
    _DEFAULT_OFF_HOOKS = ("MAHJONG_HAND_V2_MANUAL_RESET", "MAHJONG_HAND_V2_UNDO_SYNC")
    _HOOKED_FUNCS = {"handle_post_hand", "handle_post_event", "handle_post_hand_draw",
                     "handle_post_saved_clear", "handle_post_undo", "handle_post_event_delete"}

    def _strip_hooks(fn_node: ast.AST) -> ast.AST:
        c = ast.parse(ast.unparse(fn_node)).body[0]

        def _prune(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.If, ast.For, ast.While, ast.With, ast.Try)):
                node.body = [
                    s for s in node.body
                    # DS 修复轮 R2：匹配只看 If 的 test 子树——嵌套 If 的父块 unparse
                    # 会包含子块 hook 字串，整块 unparse 匹配会误剥父块（handle_post_event 实测）。
                    if not (isinstance(s, ast.If)
                            and any(h in ast.unparse(s.test) for h in _DEFAULT_OFF_HOOKS))
                    # DS 修复轮 R3：_undo_sync_trackers 辅助函数的调用行（Expr，非 If 块）——
                    # 函数体内部门控，调用行本身无 hook 字串；按函数名+调用名精确剥除。
                    and not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                             and getattr(s.value.func, "id", "") == "_undo_sync_trackers")
                ]
            for child in ast.iter_child_nodes(node):
                _prune(child)

        _prune(c)
        return c

    before = _top_defs(_pre_split_tree())
    owners = _owner_map()
    for name, old_node in before.items():
        mod = importlib.import_module(f"mahjong.{owners[name]}")
        new_tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        after = _top_defs(new_tree)
        assert name in after, f"{name} missing in {mod.__name__}"
        new_node = after[name]
        if isinstance(old_node, ast.Assign):
            # 新模块可能有额外常量赋值在同文件，但目标赋值本身必须逐字一致
            assert any(_norm(old_node) == _norm(x) for x in new_tree.body if isinstance(x, ast.Assign)), name
        elif name in _HOOKED_FUNCS:
            assert _norm(old_node) == _norm(_strip_hooks(new_node)), f"AST changed: {name}"
        else:
            assert _norm(old_node) == _norm(new_node), f"AST changed: {name}"
