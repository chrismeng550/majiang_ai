# -*- coding: utf-8 -*-
"""R7 审计：纠正/表格行修补簇——边界、自由名、模块全局写/变异、默认参数、全仓引用点。"""
import ast
import builtins
import re
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
src = (ROOT / "mahjong/live_server.py").read_text(encoding="utf-8")
tree = ast.parse(src)

mod_names = set(dir(builtins))
for n in tree.body:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        mod_names.add(n.name)
    elif isinstance(n, ast.Assign):
        mod_names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    elif isinstance(n, (ast.Import, ast.ImportFrom)):
        for a in n.names:
            mod_names.add(a.asname or a.name.split(".")[0])

CORE = ['_boxes_near', '_collapse_overlapping_table_rows', '_exclude_meldzone_ledger_rows',
        '_find_track_for_correction', '_patch_auto_rows_for_correction', '_find_track_for_item',
        'table_marks', 'discard_conflict']
BUILTINISH = {"bool", "float", "int", "str", "dict", "list", "tuple", "set", "len", "max", "min",
              "abs", "round", "sorted", "sum", "range", "enumerate", "zip", "isinstance", "getattr",
              "setattr", "any", "all", "Exception", "TypeError", "ValueError", "KeyError",
              "IndexError", "RuntimeError", "any", "reversed", "filter", "map", "id", "repr", "next",
              "Any", "Optional", "Sequence", "print"}
funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in CORE}
fnset = set(funcs)
all_subst = set()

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
    for sub in ast.walk(f):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) \
                and sub.func.attr in ('append', 'update', 'add', 'clear', 'pop', 'setdefault') \
                and isinstance(sub.func.value, ast.Name) and sub.func.value.id in mod_names:
            mut.add(sub.func.value.id + "." + sub.func.attr + "()")
    gs = [g.names for g in ast.walk(f) if isinstance(g, ast.Global)]
    defs = [ast.unparse(d) for d in f.args.defaults + [d for d in f.args.kw_defaults if d]]
    ext = sorted(loads - fnset - BUILTINISH)
    all_subst |= set(ext)
    lazy_imp = [ast.unparse(s)[:70] for s in ast.walk(f)
                if isinstance(s, (ast.Import, ast.ImportFrom)) and getattr(s, 'col_offset', 0) > 0]
    print(f"\n{nm} [{f.lineno}-{f.end_lineno}]")
    print(f"  外部自由名: {ext}  同簇: {sorted(loads & fnset)}")
    print(f"  全局写: {sorted(stores)}  变异: {sorted(mut)}  global: {gs}")
    print(f"  默认参数: {defs}  嵌套def: {[s.name for s in ast.walk(f) if isinstance(s, ast.FunctionDef) and s.name != nm]}")
    if lazy_imp:
        print(f"  体内延迟import: {lazy_imp}")

print("\n== SUBST 汇总 ==")
print(sorted(all_subst | fnset))

# 全仓引用点
print("\n== 全仓引用（除 live_server 本体） ==")
pat = re.compile(r"\b(" + "|".join(CORE) + r")\b")
for base in ("tests", "mahjong"):
    for p in sorted((ROOT / base).glob("*.py")):
        if p.name == "live_server.py":
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        ms = sorted(set(pat.findall(t)))
        if ms:
            print(f"  {p.relative_to(ROOT)}: {ms}")
import glob as g
for p in ROOT.glob("outputs/handoff_1226/**/*.py"):
    t = p.read_text(encoding="utf-8", errors="ignore")
    ms = sorted(set(pat.findall(t)))
    if ms and 'rt_arch' not in p.name and 'live_server' not in p.name:
        print(f"  [outputs] {p.relative_to(ROOT)}: {ms}")
# 兼容旧脚本名
for p in g.glob(str(ROOT / "scripts" / "*.py")) + g.glob(str(ROOT / "*.py")):
    t = Path(p).read_text(encoding="utf-8", errors="ignore")
    ms = sorted(set(pat.findall(t)))
    if ms:
        print(f"  [root/scripts] {p}: {ms}")
