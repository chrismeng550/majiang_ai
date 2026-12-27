# -*- coding: utf-8 -*-
"""R8 装配：实时结果与账本/事件同步簇 7 个模块级函数逐字搬到 mahjong/live_sync.py。

沿用 R5-R7 模式：tokenize 坐标级 `_LS.<name>` 调用期解析 + live_server 尾部按模块 import +
live_sync 模块尾回填原名。安全阀：断言失败即不写文件。
"""
import ast
import builtins
import io
import re
import tokenize
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
LSP = ROOT / "mahjong/live_server.py"
OSP = ROOT / "mahjong/live_sync.py"

src = LSP.read_text(encoding="utf-8")
lines = src.split("\n")
tree = ast.parse(src)

NAMES = ['_ensure_table_memory', '_sync_auto_from_memory', '_sync_marks',
         '_sync_track_events', '_record_diag_frame', '_dense_frames_tail', '_pop_pending_origin']
funcs = {}
for n in tree.body:
    if isinstance(n, ast.FunctionDef) and n.name in NAMES:
        assert n.name not in funcs, "重复定义"
        funcs[n.name] = n
assert set(funcs) == set(NAMES)
order = sorted(NAMES, key=lambda nm: funcs[nm].lineno)

# SUBST 动态计算（与 r8_audit 同判据）：模块级名 ∩ 各函数体 Load 自由名 − 内建/typing 白名单
import builtins as _b
mod_names = set(dir(_b))
for n in tree.body:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        mod_names.add(n.name)
    elif isinstance(n, ast.Assign):
        mod_names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    elif isinstance(n, (ast.Import, ast.ImportFrom)):
        for a in n.names:
            mod_names.add(a.asname or a.name.split(".")[0])
BUILTINISH = {"bool", "float", "int", "str", "dict", "list", "tuple", "set", "len", "max", "min",
              "abs", "round", "sorted", "sum", "range", "enumerate", "zip", "isinstance", "getattr",
              "setattr", "any", "all", "Exception", "TypeError", "ValueError", "KeyError", "reversed",
              "IndexError", "RuntimeError", "print", "frozenset", "callable", "repr", "next", "id",
              "Any", "Optional", "Sequence", "map", "filter"}
SUBST = set(NAMES) | {"table_marks"}  # R7 名字只在运行时回填、不在 live_server AST 里，必须显式补
for nm in NAMES:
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
    for sub in ast.walk(f):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in mod_names \
                and sub.id not in local and sub.id not in BUILTINISH:
            SUBST.add(sub.id)

def ls_replace(fragment: str) -> str:
    toks = list(tokenize.generate_tokens(io.StringIO(fragment).readline))
    edits = []
    for idx, tk in enumerate(toks):
        if tk.type != tokenize.NAME or tk.string not in SUBST:
            continue
        j = idx - 1
        while j >= 0 and toks[j].type in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                                          tokenize.DEDENT, tokenize.COMMENT):
            j -= 1
        prev = toks[j] if j >= 0 else None
        if prev is not None and prev.type == tokenize.OP and prev.string == ".":
            continue
        if prev is not None and prev.type == tokenize.NAME and prev.string in (
                "def", "class", "import", "from", "as", "global", "nonlocal"):
            continue
        edits.append((tk.start[0], tk.start[1]))
    out = fragment.split("\n")
    for row, col in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        L = out[row - 1]
        out[row - 1] = L[:col] + "_LS." + L[col:]
    return "\n".join(out)

HEADER = r'''# -*- coding: utf-8 -*-
"""RT_arch R8 —— “实时结果与账本/事件同步”函数簇（逐字搬自 live_server 模块级，零逻辑改动）。

职责：把牌桌记忆（TableMemory）里的权威轨迹状态同步到三个消费端——
1. HUD 轮询结果（`_sync_auto_from_memory`：table/table_tracks/table_by_zone/pending 按记忆账本重建，
   手动手牌窗口内不覆盖手牌）；
2. 牌局文档标记（`_sync_marks`：record.doc 的 discard 标记 → memory.apply_marks，绑定后写回事件 id；
   `table_marks` 在 live_correct.py，R7 已搬）；
3. 学习库事件流（`_sync_track_events`：轨迹首现/改名/归属确认 → upsert recognition_events /
   build_event_from_payload / 冲突丢弃标记，是 /correct 与撤销写库的中枢）。
另含三件支撑工具：
- `_ensure_table_memory`：每会话懒建/复用 TableMemory（配置快照变化即重建；状态全在 record 上）；
- `_record_diag_frame`：诊断帧采集（raw dets/rows/rejected + 输入帧落盘，仅 diag 开启时零开销原则不变）；
- `_dense_frames_tail` / `_pop_pending_origin`：追拍密帧窗口尾段与挂账 origin 的就地匹配消费。

判据记录（r8_audit.py）：7 个函数零模块全局写、零 global 声明、零模块级可变对象变异；
默认参数全部是字面量（None/''/0.0）——无 def 期名字求值，双向 import 顺序天然安全。
`_ensure_table_memory` 虽管“每会话状态”，但状态挂在 record.memory* 属性上（搬运前后同一对象），
不触碰 live_server 模块级可变全局 → 符合搬移判据。

导入说明（与 live_routes/live_worker/live_origin/live_saved/live_correct 同一循环安全模式）：
顶层只 `from . import live_server as _LS`（不取名字）；函数体内外部自由名
（TABLE_MEMORY_MAX_ROWS / TABLE_MEMORY_STALE_S / MANUAL_HAND_WINDOW / MELD_ACTIONS 常量，
_env_flag / _boxes_near / table_marks / build_event_from_payload / list_corrections /
get_recognition_event / DiagnosticsRecorder / diag_log_path / TableMemory）一律 `_LS.<name>`
调用期解析；本模块尾部把 7 个原名回填 live_server globals（等效 re-export，调用点零改动）。
"""
from typing import Any, Mapping, Optional, Sequence

from . import live_server as _LS  # 仅模块对象引用，无初始化顺序依赖

'''

parts = [HEADER]
for nm in order:
    f = funcs[nm]
    frag = "\n".join(lines[f.lineno - 1:f.end_lineno])
    parts.append(ls_replace(frag))
    parts.append("\n")

opp_text = "\n".join(parts).rstrip("\n") + "\n\n" + (
    "# 回填 live_server globals（等效 re-export；机制与理由同 R5/R6/R7）。\n"
) + "\n".join(f"_LS.{nm} = {nm}" for nm in NAMES) + "\n"
opp_text = re.sub(r"\n{1,}(?=\ndef )", "\n\n\n", opp_text)
opp_text = re.sub(r"\n{4,}", "\n\n\n", opp_text)
compile(opp_text, "live_sync.py", "exec")
assert "_LS._LS" not in opp_text
otree = ast.parse(opp_text)
for n in otree.body:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        continue
    if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
        continue
    if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute) \
            and isinstance(n.targets[0].value, ast.Name) and n.targets[0].value.id == "_LS":
        continue
    assert "_LS." not in ast.unparse(n) or isinstance(n, (ast.Import, ast.ImportFrom)), "import 期访问 _LS 属性"


def _unresolved():
    """live_sync 里每个 Name-Load 必须可由 本模块定义/内建/局部/`_LS.` 承载，否则=替换漏网。"""
    own = set(dir(builtins))
    for n in otree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            own.add(n.name)
        elif isinstance(n, ast.Assign):
            own |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                own.add(a.asname or a.name.split(".")[0])
    bad = set()
    for fn_ in [x for x in otree.body if isinstance(x, ast.FunctionDef)]:
        loc = {a.arg for a in fn_.args.args} | {a.arg for a in fn_.args.kwonlyargs}
        for sub in ast.walk(fn_):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                loc.add(sub.id)
            if isinstance(sub, ast.arg):
                loc.add(sub.arg)
            if isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
                loc.add(sub.name)
            if isinstance(sub, ast.ExceptHandler) and sub.name:
                loc.add(sub.name)
            if isinstance(sub, (ast.Import, ast.ImportFrom)):
                for a in sub.names:
                    loc.add(a.asname or a.name.split(".")[0])
        for sub in ast.walk(fn_):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) \
                    and sub.id not in loc and sub.id not in own:
                bad.add(fn_.name + ":" + sub.id)
    return bad


assert not _unresolved(), "替换漏网: " + str(_unresolved())

# ---- live_server 拼接 ----
def block_comment(nm):
    return f"# （RT_arch R8：`{nm}` 已逐字搬至 live_sync.py，原名由 live_sync 尾部回填到本模块 globals）"

drops = []
for nm in NAMES:
    f = funcs[nm]
    s = f.lineno - 1
    ss = s
    while ss - 1 >= 0 and lines[ss - 1].lstrip().startswith("#"):
        ss -= 1
    drops.append((ss, f.end_lineno, nm))
drops.sort()
out, prev_end = [], 0
for s, e, nm in drops:
    out.extend(lines[prev_end:s])
    out.append(block_comment(nm))
    prev_end = e
out.extend(lines[prev_end:])
spliced = "\n".join(out)
spliced = re.sub(r"\n{4,}", "\n\n\n", spliced)

tail_import = (
    "\n\n# RT_arch R8：实时结果与账本/事件同步函数簇已逐字搬至 live_sync（原名由该模块尾部回填到\n"
    "# 本模块 globals，调用点与 monkeypatch 语义零改动；本簇默认参数均为字面量，无 def 期名字求值）。\n"
    "from . import live_sync as _live_sync  # noqa: E402  (re-export 见 live_sync 尾部回填)\n"
)
spliced = spliced.rstrip("\n") + tail_import
compile(spliced, "live_server.py", "exec")

for s, e, nm in drops:
    if s != funcs[nm].lineno - 1:
        print("注：附带上方注释块", nm)
LSP.write_text(spliced, encoding="utf-8")
OSP.write_text(opp_text, encoding="utf-8")
print("R8 装配完成：live_server", spliced.count("\n") + 1, "行；live_sync", opp_text.count("\n") + 1, "行")
