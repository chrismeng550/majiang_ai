# -*- coding: utf-8 -*-
"""R2 装配：live_records.py 生成 + live_server.py 拼接 + 未解析全局名自检。"""
import ast
import builtins
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
SRC = ROOT / "mahjong/live_server.py"
lines = SRC.read_text(encoding="utf-8").splitlines(keepends=True)

def seg(a: int, b: int) -> str:
    return "".join(lines[a - 1:b]).rstrip("\n")

# —— 边界断言（防行号漂移误删） ——
assert lines[491].startswith("# ------"), lines[491][:40]
assert lines[500].startswith("HAND_V2_CONFIRM_OBS"), lines[500][:40]
assert lines[514].startswith("def _hand_v2_enabled(")
assert lines[656].strip() == "return False"
assert lines[657] == "\n" and lines[658] == "\n"
assert lines[225].startswith("# ------")
assert lines[229].startswith("@dataclass")
assert lines[230].startswith("class LiveSessionRecord:")
assert lines[320].strip() == "}"
assert lines[321] == "\n" and lines[322] == "\n"
assert lines[323].startswith("# ------")
assert lines[681].startswith("class HandEvidenceTracker:")
assert lines[1069].strip().endswith("rejected=rejected)")
assert lines[1070] == "\n" and lines[1071] == "\n"
assert lines[1072].startswith("def _find_track_for_correction(")
assert lines[1812].startswith("def _record_runtime_config(")
assert lines[1821].strip() == "return cfg"
assert lines[1822] == "\n" and lines[1823] == "\n"
assert lines[1824].startswith("def _owner_enabled_default(")

CONST_NAMES = [
    "HAND_V2_CONFIRM_OBS", "HAND_V2_CONFIRM_LONG_S", "HAND_V2_FULL_WINDOW", "HAND_V2_REST_COUNTS",
    "HAND_V2_REST_MAP", "HAND_V2_SETTLED_OBS", "HAND_V2_RESET_OBS", "HAND_V2_RESET_MIN_S",
    "HAND_V2_LOW_WINDOW", "HAND_V2_LOW_RECENT", "HAND_V2_DRAW_GRACE_S", "HAND_V2_RECHECK_GAP_S",
]
for i, nm in enumerate(CONST_NAMES):
    assert lines[500 + i].startswith(nm + " ="), (nm, lines[500 + i][:40])

HEADER = '''# -*- coding: utf-8 -*-
"""mahjong 运行时解耦（RT_arch 步骤四 / R2）：会话记录与手牌证据层。

本模块只做“搬家”：以下符号原样来自 mahjong/live_server.py（逐字未改），
mahjong/live_server.py 通过 ``from .live_records import ...`` 显式 re-export，
保证 ``from mahjong.live_server import ...``（含 tests/test_live.py、test_tile_vote.py、
test_live_time_grid.py 与 outputs 大量脚本的直接导入路径）零变化。

包含：HAND_V2_* 常量 12 个、_hand_v2_enabled/_hand_rest_count/_hand_tile_sort_key/
_order_tiles_by_box/_stabilize_hand_display_order/_should_run_hand、
_record_runtime_config、LiveSessionRecord、HandEvidenceTracker。
"""
from __future__ import annotations

import contextlib
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .capabilities import RuntimeConfig, runtime_config_from_env
from .flags import env_flag as _env_flag  # live_server._env_flag 即此函数的直通包装（步骤二已证逐字等价）
from .live import LiveAnalysisSession, SIM_MODE
from .live_helpers import _filter_hand_rows
from .rules import get_tile_spec

'''

parts = [HEADER]
parts.append("\n\n" + seg(492, 512) + "\n")          # 注释头 + 12 常量
parts.append("\n\n" + seg(515, 657) + "\n")          # 六个纯函数
parts.append("\n\n" + seg(1813, 1822) + "\n")        # _record_runtime_config
parts.append("\n\n" + seg(226, 321) + "\n")          # 节题注释 + @dataclass LiveSessionRecord
parts.append("\n\n" + seg(682, 1070) + "\n")         # HandEvidenceTracker

code = "".join(parts)
compile(code, "live_records.py", "exec")
(ROOT / "mahjong/live_records.py").write_text(code, encoding="utf-8")
print("live_records.py 写出", code.count("\n") + 1, "行")

# —— 未解析全局名自检（live_records） ——
tree = ast.parse(code)
bound = set(dir(builtins))
for n in ast.walk(tree):
    if isinstance(n, (ast.Import, ast.ImportFrom)):
        for a in n.names:
            bound.add(a.asname or a.name.split(".")[0])
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        bound.add(n.name)
    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
        bound.add(n.id)
    if isinstance(n, ast.arg):
        bound.add(n.arg)
    if isinstance(n, (ast.Lambda,)):
        for a in n.args.args:
            bound.add(a.arg)
loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
missing = sorted(loaded - bound)
print("live_records 未解析名:", missing)
assert not missing, missing

# —— live_server 拼接 ——
IMPORT_BLOCK = (
    "\n"
    "# RT_arch 步骤四：会话记录/手牌证据层已搬至 live_records.py；此处 re-export，\n"
    "# 保证所有既有 import 路径与对象同一性不变。\n"
    "from .live_records import (  # noqa: F401\n"
    + "".join(f"    {nm},\n" for nm in CONST_NAMES)
    + ("    LiveSessionRecord,\n    HandEvidenceTracker,\n"
       "    _hand_v2_enabled,\n    _hand_rest_count,\n    _hand_tile_sort_key,\n"
       "    _order_tiles_by_box,\n    _stabilize_hand_display_order,\n    _should_run_hand,\n"
       "    _record_runtime_config,\n")
    + ")\n"
)

# 自底向上删（行号不失效）：区间为 1-based 闭区间
SPANS = [
    (1813, 1824),   # _record_runtime_config + 2 空行
    (682, 1072),    # tracker + 2 空行
    (492, 659),     # 注释头 + 常量 + 六函数 + 尾随 2 空行
    (226, 323),     # 节题 3 行 + @dataclass 类 + 尾随 2 空行
]
for a, b in SPANS:
    del lines[a - 1:b]

anchor = next(i for i, ln in enumerate(lines) if ln.startswith("from .live_helpers import ("))
j = anchor
while not lines[j].rstrip().endswith(")"):
    j += 1
lines[j + 1:j + 1] = [IMPORT_BLOCK]

out = "".join(lines)
compile(out, str(SRC), "exec")
SRC.write_text(out, encoding="utf-8")
print("live_server 拼接完成，总行数", out.count("\n") + 1)

# —— live_server 未解析名自检 ——
tree2 = ast.parse(out)
bound2 = set(dir(builtins))
for n in ast.walk(tree2):
    if isinstance(n, (ast.Import, ast.ImportFrom)):
        for a in n.names:
            bound2.add(a.asname or a.name.split(".")[0])
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        bound2.add(n.name)
    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
        bound2.add(n.id)
    if isinstance(n, ast.arg):
        bound2.add(n.arg)
loaded2 = {n.id for n in ast.walk(tree2) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
miss2 = sorted(loaded2 - bound2)
print("live_server 未解析名(应空):", miss2)
