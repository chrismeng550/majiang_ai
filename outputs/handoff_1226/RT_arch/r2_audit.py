# -*- coding: utf-8 -*-
"""R2 审计：live_records 候选符号的依赖闭包、副作用与外部引用。"""
import ast
import re
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
SRC = ROOT / "mahjong/live_server.py"
tree = ast.parse(SRC.read_text(encoding="utf-8"))

FUNCS = {}
CLASSES = {}
consts = set()
for node in tree.body:
    if isinstance(node, ast.FunctionDef):
        FUNCS[node.name] = node
    elif isinstance(node, ast.ClassDef):
        CLASSES[node.name] = node
    elif isinstance(node, ast.Assign):
        consts |= {t.id for t in node.targets if isinstance(t, ast.Name)}

CAND_F = ["_hand_v2_enabled", "_hand_rest_count", "_hand_tile_sort_key", "_order_tiles_by_box",
          "_stabilize_hand_display_order", "_should_run_hand"]
CAND_C = ["LiveSessionRecord", "HandEvidenceTracker"]

def func_refs(fn):
    ids, attrs = set(), set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Name):
            ids.add(n.id)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            attrs.add(n.value.id)
    params = {a.arg for a in fn.args.args} | {a.arg for a in fn.args.kwonlyargs}
    if fn.args.posonlyargs:
        params |= {a.arg for a in fn.args.posonlyargs}
    if fn.args.vararg:
        params.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        params.add(fn.args.kwarg.arg)
    locals_ = params | {n.name for n in ast.walk(fn) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    locals_ |= {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    for imp in [n for n in ast.walk(fn) if isinstance(n, (ast.Import, ast.ImportFrom))]:
        for a in imp.names:
            locals_.add(a.asname or a.name.split(".")[0])
    return {x for x in ids if x not in locals_}, attrs

def class_refs(cls):
    ids, attrs = set(), set()
    for sub in ast.walk(cls):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            i, a = func_refs(sub)
            ids |= i
            attrs |= a
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            ids.add(sub.id)
    deco = set()
    for d in cls.decorator_list:
        if isinstance(d, ast.Name):
            deco.add(d.id)
    return ids, attrs, deco

print("== 函数候选 ==")
for name in CAND_F:
    fn = FUNCS.get(name)
    if not fn:
        print("!! 缺", name)
        continue
    ids, attrs = func_refs(fn)
    gm = sorted(ids & (set(FUNCS) | consts - {name}))
    print(f"{name} [{fn.lineno}-{fn.end_lineno}] 依赖模块级: {gm} | import属性: {sorted(attrs)}")

for name in CAND_C:
    cls = CLASSES.get(name)
    if not cls:
        print("!! 缺", name)
        continue
    ids, attrs, deco = class_refs(cls)
    ids -= {name}
    gm = sorted(ids & (set(FUNCS) | consts))
    print(f"class {name} [{cls.lineno}-{cls.end_lineno}] 装饰: {sorted(deco)}")
    print(f"    依赖模块级函数/常量: {gm[:40]}")
    print(f"    属性引用: {sorted(attrs)[:25]}")
    fields_assign = []
    for n in cls.body:
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            t = ast.unparse(n.annotation)
            fields_assign.append((n.target.id, t))
    print(f"    注解字段 {len(fields_assign)} 个; 类型名: {sorted({re.sub(r'[\\[.].*', '', f[1]) for f in fields_assign})[:25]}")

print("\n== 外部引用这些符号的文件 ==")
names = set(CAND_F) | set(CAND_C)
for p in ROOT.rglob("*.py"):
    if ".git" in p.parts or p == SRC:
        continue
    try:
        text = p.read_text(encoding="utf-8")
    except Exception:
        continue
    hits = set()
    for m in re.finditer(r"from\s+[\w.]*live_server\s+import\s*(?:\(([^)]*)\)|([^\n]*))", text):
        grp = m.group(1) or m.group(2) or ""
        hits |= set(re.findall(r"\w+", grp)) & names
    for m in re.finditer(r"live_server\.(\w+)", text):
        if m.group(1) in names:
            hits.add(m.group(1))
    if hits:
        print(p.relative_to(ROOT), "->", sorted(hits))
