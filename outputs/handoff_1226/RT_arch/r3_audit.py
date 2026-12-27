# -*- coding: utf-8 -*-
"""R3 审计：do_GET/do_POST 体内全部“模块级自由名”（搬运后必须走 live_server 运行时解析）。"""
import ast
import builtins
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
src = (ROOT / "mahjong/live_server.py").read_text(encoding="utf-8")
tree = ast.parse(src)

mk = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_make_handler")
cls = next(n for n in mk.body if isinstance(n, ast.ClassDef))

mod_top = set()          # live_server 模块级定义的函数名
mod_assign = set()       # 模块级赋值名
imported = set()         # 顶层 import 进来的名字
for n in tree.body:
    if isinstance(n, ast.FunctionDef):
        mod_top.add(n.name)
    elif isinstance(n, ast.ClassDef):
        mod_top.add(n.name)
    elif isinstance(n, ast.Assign):
        mod_assign |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    elif isinstance(n, (ast.Import, ast.ImportFrom)):
        for a in n.names:
            imported.add(a.asname or a.name.split(".")[0])

LIVE_PRIV = mod_top | mod_assign          # 定义在 live_server 的
IMPORTED = imported                        # 来自其它模块但经 live_server 命名空间解析
for mname in ("do_GET", "do_POST"):
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == mname)
    local = {a.arg for a in fn.args.args}
    stores = set()
    nested_def = set()
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            stores.add(sub.id)
        if isinstance(sub, ast.arg):
            local.add(sub.arg)
        if isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
            nested_def.add(sub.name)
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            for a in sub.names:
                stores.add(a.asname or a.name.split(".")[0])
    loads = set()
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self":
            continue
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            loads.add(sub.id)
    free = loads - stores - local - nested_def - set(dir(builtins)) - {"self", "server"}
    via_ls = sorted(free & (LIVE_PRIV | IMPORTED))
    unclassified = sorted(free - LIVE_PRIV - IMPORTED - {"server"})
    print(f"== {mname}: 自由名 {len(free)}")
    print("   走 _LS 的 live_server 私有:", sorted(free & LIVE_PRIV))
    print("   走 _LS 的外部导入名:", sorted(free & IMPORTED))
    print("   未归类(须核实):", unclassified)
