# -*- coding: utf-8 -*-
"""R7 装配：纠正/表格行修补簇 8 个模块级函数逐字搬到 mahjong/live_correct.py。

沿用 R5/R6 模式：tokenize 坐标级 `_LS.<name>` 运行时解析 + live_server 尾部只按模块 import +
live_correct 模块尾回填原名。本簇默认参数全为字面量（无 def 期名字求值）。
安全阀：marker/AST 断言失败即不写文件。
"""
import ast
import io
import re
import tokenize
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
LSP = ROOT / "mahjong/live_server.py"
OCP = ROOT / "mahjong/live_correct.py"

src = LSP.read_text(encoding="utf-8")
lines = src.split("\n")
tree = ast.parse(src)

NAMES = ['_boxes_near', '_collapse_overlapping_table_rows', '_exclude_meldzone_ledger_rows',
         '_find_track_for_correction', '_patch_auto_rows_for_correction', '_find_track_for_item',
         'table_marks', 'discard_conflict']
funcs = {}
for n in tree.body:
    if isinstance(n, ast.FunctionDef) and n.name in NAMES:
        assert n.name not in funcs, "重复定义"
        funcs[n.name] = n
assert set(funcs) == set(NAMES)
order = sorted(NAMES, key=lambda nm: funcs[nm].lineno)

SUBST = set(NAMES) | {'_parse_box_safe', 'tile_distance', 'UNKNOWN_ZONE', 'MELD_ACTIONS'}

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
"""RT_arch R7 —— “识别结果纠正 / 表格行修补”函数簇（逐字搬自 live_server 模块级，零逻辑改动）。

职责：用户纠错（/correct、事件确认、冲突丢弃）落到当前显示结果所需的空间匹配与行修补：
- `_boxes_near`：两框近似重合判定（容差 6px，面积按 max 归一）；
- `_collapse_overlapping_table_rows`：同刻同牌多来源重复行折叠（user > mark > 其余）；
- `_exclude_meldzone_ledger_rows`：副露带多边形内的非用户确认行不进牌河账本（体内延迟 import
  table_regions.meld_zone_of_box 随块搬移，原防循环结构不变）；
- `_find_track_for_correction`：纠错目标轨迹匹配（距离/时间双评分，tile_distance 经 _LS 运行时取）；
- `_patch_auto_rows_for_correction`：把纠正结果打补丁到 auto 结果的 table/table_tracks/
  table_by_zone/pending 四类结构（同帧同牌去重也在此，依赖 _boxes_near 同簇）；
- `_find_track_for_item`：HUD 条目→跟踪轨迹 id 反查；
- `table_marks`：账本行→“是否牌局标记”归一视图；
- `discard_conflict`：用户丢弃冲突事件（写的是传入的 memory / record 对象状态，
  非 live_server 模块全局 —— AST 审计本簇 8 函数零全局写）。

判据记录（r7_audit.py）：8 个函数零模块全局写、零 global 声明、零模块级可变对象变异；
默认参数全部是字面量（'' / 0.0 / 2.5 / 15.0 / None）——无 def 期名字求值，双向 import 顺序天然安全。

导入说明（与 live_routes / live_worker / live_origin / live_saved 同一循环安全模式）：
- 顶层只 `from . import live_server as _LS`（不取名字）；
- 函数体内外部自由名（_parse_box_safe / tile_distance / UNKNOWN_ZONE / MELD_ACTIONS 及同簇互引）
  一律 `_LS.<name>` **调用期**解析，与搬运前在 live_server globals 查找同一槽位，
  测试对 live_server 属性的 monkeypatch 继续生效；
- live_server 尾部只按模块 import 本模块；4 类原名由本模块尾部回填进 live_server globals
  （等效 re-export，调用点零改动）。tests 侧 `from mahjong.live_server import X`、
  live_routes 侧 `_LS.X`、outputs 评测脚本侧的引用在回填后全部指向同一对象。
"""
from typing import Any, Optional, Sequence

from . import live_server as _LS  # 仅模块对象引用，无初始化顺序依赖

'''

parts = [HEADER]
for nm in order:
    f = funcs[nm]
    frag = "\n".join(lines[f.lineno - 1:f.end_lineno])
    parts.append(ls_replace(frag))
    parts.append("\n")

opp_text = "\n".join(parts).rstrip("\n") + "\n\n" + (
    "# 回填 live_server globals（等效 re-export；机制与理由同 live_origin R5 / live_saved R6）。\n"
) + "\n".join(f"_LS.{nm} = {nm}" for nm in NAMES) + "\n"
opp_text = re.sub(r"\n{1,}(?=\ndef )", "\n\n\n", opp_text)
opp_text = re.sub(r"\n{4,}", "\n\n\n", opp_text)
compile(opp_text, "live_correct.py", "exec")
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

# ---- live_server 拼接（顺带检测被搬 def 上方注释块归属） ----
def block_comment(nm):
    return f"# （RT_arch R7：`{nm}` 已逐字搬至 live_correct.py，原名由 live_correct 尾部回填到本模块 globals）"

drops = []
for nm in NAMES:
    f = funcs[nm]
    s = f.lineno - 1
    # 若 def 紧邻上方是连续注释块（无空行隔开），随函数一起搬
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
    "\n\n# RT_arch R7：识别结果纠正/表格行修补函数簇已逐字搬至 live_correct（原名由该模块尾部回填到\n"
    "# 本模块 globals，调用点与 monkeypatch 语义零改动；本簇默认参数均为字面量，无 def 期名字求值）。\n"
    "from . import live_correct as _live_correct  # noqa: E402  (re-export 见 live_correct 尾部回填)\n"
)
spliced = spliced.rstrip("\n") + tail_import
compile(spliced, "live_server.py", "exec")

for i, l in enumerate(drops):
    if l[0] != funcs[l[2]].lineno - 1:
        print("注：搬移时附带上方注释块", l[2], f"{funcs[l[2]].lineno - l[0]} 行")
LSP.write_text(spliced, encoding="utf-8")
OCP.write_text(opp_text, encoding="utf-8")
print("R7 装配完成：live_server", spliced.count("\n") + 1, "行；live_correct", opp_text.count("\n") + 1, "行")
