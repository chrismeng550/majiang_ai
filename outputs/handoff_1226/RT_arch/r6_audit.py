# -*- coding: utf-8 -*-
"""R6 审计：saved_mode 回放簇——边界、自由名、模块全局写/变异、默认参数求值位。"""
import ast
import builtins
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
src = (ROOT / "mahjong/live_server.py").read_text(encoding="utf-8")
tree = ast.parse(src)
lines = src.splitlines()

mod_names = set(dir(builtins))
for n in tree.body:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        mod_names.add(n.name)
    elif isinstance(n, ast.Assign):
        mod_names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    elif isinstance(n, (ast.Import, ast.ImportFrom)):
        for a in n.names:
            mod_names.add(a.asname or a.name.split(".")[0])

CORE = ['_saved_cutoff', '_saved_effective_at', '_build_saved_auto', '_manual_hand_active']
SAVEDISH = ("saved_near", "saved_max_ids", "SAVED_", "_saved_", "saved_mode", "list_recognition_events")

# 簇边界：模块级函数体引用 saved 关键词的全列出来
print("== 模块级函数引用 saved 关键词（候选边界） ==")
for n in tree.body:
    if isinstance(n, ast.FunctionDef):
        body_src = ast.unparse(n)
        hits = [k for k in SAVEDISH if k in body_src]
        if hits:
            print(f"  {n.name} [{n.lineno}-{n.end_lineno}] {'CORE' if n.name in CORE else '关联'} hits={hits}")

funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CORE}
assert len(funcs) == 4, funcs.keys()
fnset = set(funcs)

for nm in CORE:
    f = funcs[nm]
    local = {a.arg for a in f.args.args} | {a.arg for a in f.args.kwonlyargs}
    for sub in ast.walk(f):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            local.add(sub.id)
        if isinstance(sub, ast.arg):
            local.add(sub.arg)
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            for a in sub.names:
                local.add(a.asname or a.name.split(".")[0])
        if isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
            local.add(sub.name)
        if isinstance(sub, ast.ExceptHandler) and sub.name:
            local.add(sub.name)
    loads, stores = set(), set()
    for sub in ast.walk(f):
        if isinstance(sub, ast.Name) and sub.id in mod_names and sub.id not in local:
            (loads if isinstance(sub.ctx, ast.Load) else stores).add(sub.id)
    mut = set()
    for sub in ast.walk(f):
        tgt = sub.targets[0] if isinstance(sub, ast.Assign) else (sub.target if isinstance(sub, ast.AugAssign) else None)
        if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id in mod_names:
            mut.add(tgt.value.id + "[]")
        if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id in mod_names:
            mut.add(tgt.value.id + ".attr")
    gs = [g.names for g in ast.walk(f) if isinstance(g, ast.Global)]
    defs = [d for d in f.args.defaults + [d for d in f.args.kw_defaults if d]]
    ext = sorted(loads - mod_names if False else loads - {"bool", "float", "int", "str", "dict", "list", "tuple", "set", "len", "max", "min", "abs", "round", "sorted", "sum", "range", "enumerate", "zip", "isinstance", "getattr", "setattr", "any", "all", "Exception", "TypeError", "ValueError", "KeyError", "IndexError", "Any", "Optional", "Sequence"})
    print(f"\n{nm} [{f.lineno}-{f.end_lineno}]")
    print(f"  非内建自由名: {ext}")
    print(f"  同簇互引: {sorted(loads & fnset)}  全局写: {sorted(stores)}  global: {gs}  变异: {sorted(mut)}")
    print(f"  默认参数: {[ast.unparse(d) for d in defs]}")
    print(f"  装饰器: {f.decorator_list}  嵌套def: {[s.name for s in ast.walk(f) if isinstance(s, ast.FunctionDef) and s.name != nm]}")

# 引用点全仓扫描（tests/outputs 脚本）
print("\n== 全仓引用点（除 live_server） ==")
import re
pat = re.compile(r"\b(" + "|".join(CORE) + r")\b")
for p in list((ROOT / "tests").glob("*.py")) + list((ROOT / "mahjong").glob("*.py")):
    if p.name == "live_server.py":
        continue
    t = p.read_text(encoding="utf-8", errors="ignore")
    ms = set(pat.findall(t))
    if ms:
        print(f"  {p.relative_to(ROOT)}: {sorted(ms)}")
n_ls = len(pat.findall(src))
print("live_server 内出现次数(含def行):", n_ls)

# saved_near / saved_max_ids / list_recognition_events 的来源 import
for i, l in enumerate(lines[:120], 1):
    if any(k in l for k in ("saved_near", "saved_max_ids", "list_recognition_events", "SAVED_NEAR_TOL")) or "table_memory" in l or "learning" in l.lower():
        print("L", i, ":", l.strip()[:120])
