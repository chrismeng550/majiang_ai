# -*- coding: utf-8 -*-
"""R1 审计：两份 _exclude_meldzone_ledger_rows 的 AST 一致性证明 + 行区间。"""
import ast
from pathlib import Path

src = Path("D:/AI-Projects/mahjong_ai_v1/mahjong/live_server.py").read_text(encoding="utf-8")
tree = ast.parse(src)
defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_exclude_meldzone_ledger_rows"]
print("def 数量:", len(defs), [(d.lineno, d.end_lineno) for d in defs])
if len(defs) == 2:
    a, b = defs
    ta = ast.dump(ast.Module(body=[a], type_ignores=[]), annotate_fields=True)
    tb = ast.dump(ast.Module(body=[b], type_ignores=[]), annotate_fields=True)
    # 忽略行号/列号后再比一次（AST 带 lineno 属性，dump 不含，直接等值即可）
    print("AST dump 完全一致:", ta == tb)
    la = src.splitlines()[a.lineno - 1:b.end_lineno]
    lb = src.splitlines()[b.lineno - 1:a.lineno - 1 - 1][:0] or src.splitlines()[b.lineno - 1:b.end_lineno]
    print("源码文本逐行一致:", la == lb, "| 行数", len(la), len(lb))
    sig_a = (a.args.posonlyargs, a.args.args, a.args.kwonlyargs, a.args.defaults)
    print("参数名:", [x.arg for x in a.args.args], [x.arg for x in b.args.args])
    # 前一份结束行、后一份开始行之间的分隔
    print("两份之间行:", repr(src.splitlines()[a.end_lineno:a.lineno]))
