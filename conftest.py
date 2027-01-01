# -*- coding: utf-8 -*-
"""仓库级 pytest 收集边界（新1 第八轮收集污染治理，大脑派工"conftest 限 collect"授权落地）。

背景
----
`pytest`（无参、rootdir 收集模式）会把 outputs/ 下各线留档的 test_*.py 副本
（如 `outputs/handoff_1610/DD/test_meld_ledger_1610.py`、
`outputs/handoff_1710/RT/_r32tmp_snapshot/test_server_arch_guards.py`）误当
测试收集——与 tests/ 同名模块基名冲突，实测 3 errors during collection
（Interrupted）。outputs/ 是产物/留档面，不是测试面。

规则
----
1. 规范口径：全量回归命令 = `pytest tests -q`（只收 tests/，本治理不影响）。
2. 本 conftest 兜底：无参/rootdir 收集模式也只认 tests/，outputs/_r32tmp/
   data/ learning 临时目录等一律忽略——基名冲突 Interrupted 根治。
3. 各线在 outputs/ 下落 test_*.py 留档副本时无需改名（保留考古原名），
   收集边界由本文件统一承载；若某线确需把可收集测试放 tests/ 外，
   先报大脑并在此文件显式登记白名单。
"""
from __future__ import annotations

collect_ignore_glob = [
    "outputs/*",
    "_r32tmp/*",
    "data/*",
    "docs/*",
    "tools/*",
    "scripts/*",
    "models/*",
]
