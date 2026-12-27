# -*- coding: utf-8 -*-
"""R6 装配：saved_mode 回放簇 4 个模块级函数逐字搬到 mahjong/live_saved.py。

与 R5 同规范：tokenize 坐标级 `_LS.<name>` 运行时解析 + live_saved 尾部回填 live_server globals。
本簇特殊优势：默认参数只有 None —— 无任何 def 期名字求值，满足“不得在 import 期求值”的强约束。
安全阀：marker/AST 断言失败即不写文件。
"""
import ast
import io
import re
import tokenize
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
LSP = ROOT / "mahjong/live_server.py"
OSP = ROOT / "mahjong/live_saved.py"

src = LSP.read_text(encoding="utf-8")
lines = src.split("\n")
tree = ast.parse(src)

NAMES = ['_manual_hand_active', '_saved_cutoff', '_saved_effective_at', '_build_saved_auto']
funcs = {}
for n in tree.body:
    if isinstance(n, ast.FunctionDef) and n.name in NAMES:
        assert n.name not in funcs, "重复定义"
        funcs[n.name] = n
assert set(funcs) == set(NAMES), set(NAMES) - set(funcs)
# 行序断言：按源文件顺序搬
order = sorted(NAMES, key=lambda nm: funcs[nm].lineno)

SUBST = set(NAMES) | {
    'MANUAL_HAND_WINDOW', 'saved_max_ids', 'saved_near', 'SAVED_NEAR_TOL',
    '_history_preload_enabled', 'list_recognition_events', 'latest_hand_snapshot', '_video_size_cached',
}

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

HEADER = '''# -*- coding: utf-8 -*-
"""RT_arch R6 —— “已保存识别结果回放”（saved_mode）函数簇（逐字搬自 live_server 模块级，零逻辑改动）。

职责：用户开启 saved_mode 后，HUD 在“附近有已保存数据”的时点直接用 learning 库（事件 + 手牌快照）
拼出与实时识别同构的 auto 结果，不重跑模型：
- `_manual_hand_active`：手动纠正手牌的生效窗口判定（MANUAL_HAND_WINDOW 内；空 t 旧语义一直生效）；
- `_saved_cutoff`：开回放时捕获的保存数据截止线（首用即固化在 record.saved_cutoff_ids，
  之后实时新写入的更大 id 不会反过来把当前时段切进回放）——注意它写的是 **record 参数对象**，
  不是 live_server 模块全局（AST 审计：本簇 4 函数零全局写/零 global 声明/零模块级可变对象变异）；
- `_saved_effective_at`：当前时点是否该走回放（主开关 _history_preload_enabled + saved_mode +
  saved_near 的 any/has_before 因果判定）；
- `_build_saved_auto`：事件→table_history 行（saved=True/locked/settled、track_id=saved-<id>）、
  快照→hand_lock、turn 汇总（next_player/last_placed/turn_certain）、saved_empty 回退实时标记。

与实时链路的关系：_auto_worker 与 HTTP 层每帧/每请求先问 _saved_effective_at，为 True 则
_build_saved_auto 回放、为 False 走实时识别；混放时段识别线程不退出（skipped_bucket 逻辑在本模块外）。

导入说明（与 live_routes/live_worker/live_origin 同一循环安全模式）：
- 顶层只 `from . import live_server as _LS`（不取名字）；
- 函数体内所有非内建自由名（MANUAL_HAND_WINDOW / SAVED_NEAR_TOL 常量，saved_max_ids / saved_near /
  list_recognition_events / latest_hand_snapshot 数据访问，_history_preload_enabled / _video_size_cached /
  同簇 _saved_cutoff）一律 `_LS.<name>` **调用期**解析 —— 与搬运前在 live_server globals 查找同一槽位，
  测试 monkeypatch 继续生效；本簇默认参数只有 None，无任何 import 期名字求值；
- 模块尾把 4 个原名回填 live_server globals（等效 re-export，调用点零改动）。
"""
from typing import Any, Optional

from . import live_server as _LS  # 仅模块对象引用，无初始化顺序依赖

'''

parts = [HEADER]
for nm in order:
    f = funcs[nm]
    frag = "\n".join(lines[f.lineno - 1:f.end_lineno])
    parts.append(ls_replace(frag))
    parts.append("\n")

opp_text = "\n".join(parts).rstrip("\n") + "\n\n" + (
    "# 回填 live_server globals（等效 re-export）：写入槽位与搬运前相同（LOAD_GLOBAL / setattr 语义不变），\n"
    "# live_server 尾部只按模块 import（避免“先 import 本模块→反向触发 live_server→按名 import 拿不到”\n"
    "# 的循环，见 live_routes R3 与 live_origin R5 的同类说明）。\n"
) + "\n".join(f"_LS.{nm} = {nm}" for nm in NAMES) + "\n"
opp_text = re.sub(r"\n{1,}(?=\ndef )", "\n\n\n", opp_text)
opp_text = re.sub(r"\n{4,}", "\n\n\n", opp_text)
compile(opp_text, "live_saved.py", "exec")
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

# ---- live_server 拼接 ----
def block_comment(nm):
    return f"# （RT_arch R6：`{nm}` 已逐字搬至 live_saved.py，原名由 live_saved 尾部回填到本模块 globals）"

drops = []
for nm in NAMES:
    f = funcs[nm]
    drops.append((f.lineno - 1, f.end_lineno, nm))
drops.sort()
out = []
prev_end = 0
for s, e, nm in drops:
    out.extend(lines[prev_end:s])
    out.append(block_comment(nm))
    prev_end = e
out.extend(lines[prev_end:])
spliced = "\n".join(out)
spliced = re.sub(r"\n{4,}", "\n\n\n", spliced)

tail_import = (
    "\n\n# RT_arch R6：saved_mode 回放函数簇已逐字搬至 live_saved（原名由该模块尾部回填到本模块 globals，\n"
    "# 调用点与 monkeypatch 语义零改动；本簇默认参数无名字求值，双向 import 顺序均安全）。\n"
    "from . import live_saved as _live_saved  # noqa: E402  (re-export 见 live_saved 尾部回填)\n"
)
spliced = spliced.rstrip("\n") + tail_import
compile(spliced, "live_server.py", "exec")

LSP.write_text(spliced, encoding="utf-8")
OSP.write_text(opp_text, encoding="utf-8")
print("R6 装配完成：live_server", spliced.count("\n") + 1, "行；live_saved", opp_text.count("\n") + 1, "行")
