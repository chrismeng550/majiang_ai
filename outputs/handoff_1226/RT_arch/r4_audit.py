# -*- coding: utf-8 -*-
"""R4 审计：_auto_worker 内部嵌套函数、阶段块行区间、闭包共享状态与模块级自由名。"""
import ast
import builtins
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
src = (ROOT / "mahjong/live_server.py").read_text(encoding="utf-8")
tree = ast.parse(src)

mod_level = set(dir(builtins))
for n in tree.body:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        mod_level.add(n.name)
    elif isinstance(n, ast.Assign):
        mod_level |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    elif isinstance(n, (ast.Import, ast.ImportFrom)):
        for a in n.names:
            mod_level.add(a.asname or a.name.split(".")[0])

fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_auto_worker")
print("_auto_worker:", fn.lineno, "-", fn.end_lineno, "共", fn.end_lineno - fn.lineno + 1, "行")

nested = [n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) and n.name.startswith("_")]
for sub in ast.walk(fn):
    if isinstance(sub, ast.FunctionDef) and sub not in [fn]:
        pass

def local_names(f):
    locs = {a.arg for a in f.args.args} | {a.arg for a in f.args.kwonlyargs}
    for sub in ast.walk(f):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            locs.add(sub.id)
        if isinstance(sub, ast.arg):
            locs.add(sub.arg)
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            for a in sub.names:
                locs.add(a.asname or a.name.split(".")[0])
        if isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
            locs.add(sub.name)
        if isinstance(sub, ast.ExceptHandler) and sub.name:
            locs.add(sub.name)
    return locs

# 嵌套 def 概览（仅 _auto_worker 直接函数体内的 def：深度=1）
class Depth(ast.NodeVisitor):
    def __init__(self):
        self.d = 0
        self.funcs = []
    def visit_FunctionDef(self, node):
        self.d += 1
        if self.d == 2:
            self.funcs.append(node)
        self.generic_visit(node)
        self.d -= 1
dv = Depth(); dv.visit(fn)
for nf in dv.funcs:
    locs = local_names(nf)
    loads = {x.id for x in ast.walk(nf) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}
    free_mod = sorted((loads & mod_level) - {"record"})
    print(f"\n  def {nf.name} [{nf.lineno}-{nf.end_lineno}] 参数={[a.arg for a in nf.args.args]}")
    print(f"    引用模块级名: {free_mod}")

# nonlocal 声明
for sub in ast.walk(fn):
    if isinstance(sub, ast.Nonlocal):
        host = None
        print("  nonlocal:", sub.names, "at line", sub.lineno)

# _analyze / _store 调用点
for pat, lineno_list in [("_analyze(", []), ("_store(", []), ("_compute_fast(", []), ("_aux_read(", [])]:
    for i, l in enumerate(src.splitlines(), 1):
        if fn.lineno <= i <= fn.end_lineno and pat in l:
            lineno_list.append(i)
    print(pat, "调用行:", lineno_list)

# 循环头部目标选择块定位
lines = src.splitlines()
for i in range(fn.lineno, fn.end_lineno + 1):
    l = lines[i - 1]
    if "t = float(record.target_t)" in l:
        print("loop-head t 行:", i)
    if "grid_last_t = None   # t 回退" in l or "t 回退（拖动进度条）" in l:
        print("回退 grid 重置行:", i)
