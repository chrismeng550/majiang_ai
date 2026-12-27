# -*- coding: utf-8 -*-
"""RT_arch 步骤三 AST 审计。

对候选符号：
- 定位行号、参数；
- 递归展开它引用到的「模块级函数 / 模块级常量」闭包；
- 标记函数体内对模块级名字的写入（潜在共享状态/副作用）；
- 扫描仓库内从 live_server 导入这些符号的文件（re-export 覆盖面）。
"""
import ast
import re
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
SRC = ROOT / "mahjong/live_server.py"
tree = ast.parse(SRC.read_text(encoding="utf-8"))

funcs, consts, global_names = {}, {}, set()
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        funcs[node.name] = node
    elif isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name):
                consts[t.id] = node
                global_names.add(t.id)
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        consts[node.target.id] = node
        global_names.add(node.target.id)

CAND = [
    "_compute_fast", "_desk_small_gray", "_desk_diff", "_parse_box_safe", "_q_float",
    "_filter_hand_band_history", "_drop_stale_occluded_history", "_filter_hand_rows",
    "_hand_band_ref",
]

def refs_of(fn):
    ids, attrs = set(), set()
    local = {a.arg for a in fn.args.args} | {n.arg for n in ast.walk(fn) if isinstance(n, ast.arg)}
    for n in ast.walk(fn):
        if isinstance(n, ast.Name):
            (ids.add(n.id))
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            attrs.add(n.value.id)
    return ids, attrs, local

def stored_globals(fn):
    """函数体内以 ModuleName.attr= 或 global 声明写入的模块级名（共享状态信号）。"""
    writes = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name):
            writes.add(n.value.id)
    return writes

def closure(name, seen=None):
    seen = seen or set()
    if name in seen or name not in funcs:
        return seen
    seen.add(name)
    ids, attrs, local = refs_of(funcs[name])
    for x in sorted(ids):
        if x in local:
            continue
        if x in funcs or x in consts:
            closure(x, seen)
    return seen

print("=== 候选：闭包 / 对模块级对象的属性写入 ===")
allc = set()
for name in CAND:
    fn = funcs.get(name)
    if not fn:
        print(f"!! MISSING {name}")
        continue
    clos = closure(name)
    clos.discard(name)
    extra = clos - {name}
    wg = stored_globals(fn)
    allc |= clos | {name}
    print(f"{name} [{fn.lineno}-{fn.end_lineno}] 参数={[a.arg for a in fn.args.args]}")
    print(f"    依赖闭包(模块级函数/常量): {sorted(extra)}")
    print(f"    函数体内属性写入到对象: {sorted(wg)}")

print("\n=== 闭包是否触及类/实例或其他函数 ===")
for name in sorted(allc):
    if name in funcs and name not in CAND:
        print("  非候选、被依赖函数:", name, funcs[name].lineno)
    elif name in consts:
        print("  常量:", name)

print("\n=== 外部从 live_server 导入候选名的位置 ===")
files = [p for p in ROOT.rglob("*.py") if ".git" not in p.parts and "handoff_1226" not in p.parts and "qa_0_75" not in p.parts]
for p in files:
    if p == SRC:
        continue
    try:
        text = p.read_text(encoding="utf-8")
    except Exception:
        continue
    for m in re.finditer(r"from\s+[\w.]*live_server\s+import\s*(?:\(([^)]*)\)|([^\n]*))", text):
        grp = m.group(1) or m.group(2) or ""
        names = set(re.findall(r"\w+", grp))
        inter = sorted(names & set(CAND))
        if inter:
            print(f"  {p.relative_to(ROOT)} -> {inter}")
    # 也看属性式 live_server.NAME
    attr_hits = sorted(set(re.findall(r"live_server\.(\w+)", text)) & set(CAND))
    if attr_hits:
        print(f"  {p.relative_to(ROOT)} (attr) -> {attr_hits}")
