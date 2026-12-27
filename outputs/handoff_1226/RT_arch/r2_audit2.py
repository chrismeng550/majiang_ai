# -*- coding: utf-8 -*-
"""R2 精确审计：tracker 逐方法模块级依赖 + SIM_MODE/get_tile_spec 定义位置 + live_server 顶部 import 源。"""
import ast
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
src = (ROOT / "mahjong/live_server.py").read_text(encoding="utf-8")
tree = ast.parse(src)

top_consts = set()
top_funcs = set()
for n in tree.body:
    if isinstance(n, ast.Assign):
        top_consts |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    if isinstance(n, ast.FunctionDef):
        top_funcs.add(n.name)

def module_refs(fn_node):
    ids = set()
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            ids.add(sub.id)
    # 去掉本函数(含嵌套)内的局部与参数
    local = set()
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.arg):
            local.add(sub.arg)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            local.add(sub.id)
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            for a in sub.names:
                local.add(a.asname or a.name.split(".")[0])
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local.add(sub.name)
        if isinstance(sub, ast.Global):
            local -= set(sub.names)
    return sorted(i for i in ids - local if i in top_consts or i in top_funcs or i[0].isupper())

for cls_name in ("LiveSessionRecord", "HandEvidenceTracker"):
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    print("==", cls_name, cls.lineno, cls.end_lineno)
    for sub in ast.walk(cls):
        if isinstance(sub, ast.FunctionDef) and sub.col_offset == 4:
            refs = module_refs(sub)
            if refs:
                print(f"  {sub.name}: {refs}")
    # 类级(方法体外)引用
    print("  [类级注解/装饰等已并入方法扫描]")

# SIM_MODE / get_tile_spec / LiveAnalysisSession 来源
for name in ("SIM_MODE", "get_tile_spec", "LiveAnalysisSession", "SYNC_MODE"):
    m = next((n for n in tree.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)), None)
    if m:
        print(name, "= 定义于 live_server 行", m.lineno, ast.unparse(m)[:60])
    else:
        for n in tree.body:
            if isinstance(n, ast.ImportFrom) and any(a.name == name for a in n.names):
                print(name, "← from", n.module, "import")
