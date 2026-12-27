# -*- coding: utf-8 -*-
"""R5 审计：origin 簇模块级函数的自由名 / 模块全局写 / 共享可变对象变异。"""
import ast
import builtins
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

NAMES = ['_origin_hint_usable', '_origin_v2_enabled', '_origin_calib_enabled', '_side_from_origin_vector',
         '_origin_moving_skin_blobs', '_origin_pick_samples', '_origin_skin_blobs',
         '_estimate_origin_enhanced', '_origin_calib_conf', '_origin_window_frames',
         '_origin_blob_side_prior', '_origin_predict_window', '_estimate_origin_calibrated']

funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES}
fnset = set(funcs)

for nm in NAMES:
    f = funcs[nm]
    local = {a.arg for a in f.args.args} | {a.arg for a in f.args.kwonlyargs} | {'exc', 'e', 'i', 'k'}
    for sub in ast.walk(f):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            local.add(sub.id)
        if isinstance(sub, ast.arg):
            local.add(sub.arg)
        if isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
            local.add(sub.name)
        if isinstance(sub, ast.ExceptHandler) and sub.name:
            local.add(sub.name)
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            for a in sub.names:
                local.add(a.asname or a.name.split(".")[0])
    loads, stores = set(), set()
    for sub in ast.walk(f):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in mod_names and sub.id not in local:
            loads.add(sub.id)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store) and sub.id in mod_names and sub.id not in local:
            stores.add(sub.id)
    # 模块级可变对象被下标/属性写：如 _ORIGIN_CACHE[...] = x / _X.append(
    mut = set()
    for sub in ast.walk(f):
        tgt = None
        if isinstance(sub, ast.Assign):
            tgt = sub.targets[0]
        elif isinstance(sub, ast.AugAssign):
            tgt = sub.target
        if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id in mod_names:
            mut.add(tgt.value.id + "[]")
        if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id in mod_names:
            mut.add(tgt.value.id + ".attr")
    for sub in ast.walk(f):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) \
                and sub.func.attr in ('append', 'update', 'add', 'pop', 'clear', 'setdefault') \
                and isinstance(sub.func.value, ast.Name) and sub.func.value.id in mod_names:
            mut.add(sub.func.value.id + "." + sub.func.attr + "()")
    globals_stmt = [g.names for g in ast.walk(f) if isinstance(g, ast.Global)]
    inner = [s.name for s in ast.walk(f) if isinstance(s, ast.FunctionDef) and s.name != nm]
    print(f"\n{nm} [{f.lineno}-{f.end_lineno}] decs={[ast.unparse(d) for d in f.decorator_list]} nested={inner}")
    print(f"  自由模块名: {sorted(loads - fnset)}")
    print(f"  搬入同簇引用: {sorted(loads & fnset)}")
    print(f"  全局写: {sorted(stores)} global声明:{globals_stmt} 变异:{sorted(mut)}")

# 1392-1458 之间是什么
seg = src.splitlines()
print("\n--- 1392..1458 之间的模块级语句 ---")
for n in tree.body:
    if 1392 <= n.lineno <= 1458:
        head = ast.unparse(n)[:110]
        print(f"  L{n.lineno}-{n.end_lineno}: {head}")
