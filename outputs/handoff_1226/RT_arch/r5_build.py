# -*- coding: utf-8 -*-
"""R5 装配：origin 簇 13 个模块级函数逐字搬到 mahjong/live_origin.py + live_server re-export。

安全阀：所有边界按 AST 行号 + marker 断言；任何断言失败即不写文件。
机械变换只有一种（与 R3/R4 同规范）：函数体内非内建自由名（常量/_env_flag/skin_mask/math/同簇函数）
→ tokenize 坐标级 `_LS.<name>` 运行时解析；字符串/注释/def 名/属性访问位不动。
"""
import ast
import io
import tokenize
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
LSP = ROOT / "mahjong/live_server.py"
OPP = ROOT / "mahjong/live_origin.py"

src = LSP.read_text(encoding="utf-8")
lines = src.split("\n")
tree = ast.parse(src)

NAMES = ['_origin_hint_usable', '_origin_v2_enabled', '_origin_calib_enabled', '_side_from_origin_vector',
         '_origin_moving_skin_blobs', '_origin_pick_samples', '_origin_skin_blobs',
         '_estimate_origin_enhanced', '_origin_calib_conf', '_origin_window_frames',
         '_origin_blob_side_prior', '_origin_predict_window', '_estimate_origin_calibrated']

funcs = {}
for n in tree.body:
    if isinstance(n, ast.FunctionDef) and n.name in NAMES:
        assert n.name not in funcs, "重复定义: " + n.name
        funcs[n.name] = n
assert set(funcs) == set(NAMES), "缺函数: " + str(set(NAMES) - set(funcs))

SUBST = set(NAMES) | {
    '_env_flag', 'skin_mask', 'math',
    'ORIGIN_CAPTURE_MIN_CONF', 'ORIGIN_CAPTURE_MIN_SAMPLES', 'ORIGIN_MIN_AREA_FRAC',
    '_ORIGIN_SIDE_TO_PLAYER', 'ORIGIN_CALIB_TABLE', 'ORIGIN_LINK_PX', 'ORIGIN_B_VETO',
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
            continue  # 已是属性访问
        if prev is not None and prev.type == tokenize.NAME and prev.string in (
                "def", "class", "import", "from", "as", "global", "nonlocal"):
            continue  # 定义名/导入名不是运行时解析位
        edits.append((tk.start[0], tk.start[1]))
    out = fragment.split("\n")
    for row, col in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        L = out[row - 1]
        out[row - 1] = L[:col] + "_LS." + L[col:]
    return "\n".join(out)

groups = {
    "v2": ['_origin_hint_usable', '_origin_v2_enabled', '_origin_calib_enabled',
           '_side_from_origin_vector', '_origin_moving_skin_blobs', '_origin_pick_samples',
           '_origin_skin_blobs', '_estimate_origin_enhanced'],
    "calib": ['_origin_calib_conf', '_origin_window_frames', '_origin_blob_side_prior',
              '_origin_predict_window', '_estimate_origin_calibrated'],
}
# 断言 v2 组在前、calib 组在后，与源文件行序一致
assert max(funcs[n].end_lineno for n in groups["v2"]) < min(funcs[n].lineno for n in groups["calib"])

HEADER = '''# -*- coding: utf-8 -*-
"""RT_arch R5 —— 手来向估计 / 归属侧别纯函数簇（逐字搬自 live_server 模块级，零逻辑改动）。

职责：从“出牌瞬间的密帧/追拍帧”估计这张牌来自哪一侧（手来向 origin），以及把侧别映射到玩家
（bottom=我 / left=上家 / top=对家 / right=下家）：
- `_origin_hint_usable` / `_origin_v2_enabled` / `_origin_calib_enabled`：入口与开关（纯读 env，默认值原样）；
- `_side_from_origin_vector`：位移向量 → 四侧（几何判定，无状态）；
- `_origin_moving_skin_blobs` / `_origin_skin_blobs` / `_origin_pick_samples`：手区肤色团提取与多帧采样；
- `_estimate_origin_enhanced`：v2 主估计（形状门槛 + 跨帧投票）；
- Step 5A-R2 校准层：`_origin_blob_side_prior` / `_origin_window_frames` / `_origin_calib_conf` /
  `_origin_predict_window` / `_estimate_origin_calibrated`：侧别先验归一、多窗口投票、conf 校准映射、A/B 窗否决。

本簇全部为“输入 frames/参数 → 输出估计结果”的纯函数：AST 审计（r5_audit.py）确认 13 个函数
零模块全局写、零 `global` 声明、零共享可变对象变异（无缓存 dict/list 被就地改写）。

导入说明（与 live_routes/live_worker 同一循环安全模式）：顶层只 `from . import live_server as _LS`
（不取名字）；函数体内所有非内建自由名——阈值常量（ORIGIN_*）、`_env_flag`、`skin_mask`、`math`、
以及同簇互引——在调用时经 `_LS.<name>` 从 live_server 命名空间运行时解析，与搬运前在同一 globals
里查找完全等价：测试对 live_server 属性（含 _env_flag/常量的 monkeypatch）继续生效。
live_server 尾部按模块 import 本模块（本簇 def 的默认参数需 live_server 常量已定义，且双向 import
顺序都要求顶层只按模块名绑定）；13 个原名由本模块尾部回填进 live_server globals（见下方回填注释），
所有调用点一字未改。
"""
from typing import Any, Optional

from collections.abc import Sequence

from . import live_server as _LS  # 仅模块对象引用，无初始化顺序依赖

'''

def block_comment(nm):
    return f"# （RT_arch R5：`{nm}` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）"

parts = [HEADER]
parts.append("# ---------------------------------------------------------------------------")
parts.append("# Step 5A：手来向 v2（放牌后回收窗口也能判来向）——本簇函数逐字搬自 live_server（原 docstring 随迁）")
parts.append("# ---------------------------------------------------------------------------")
parts.append("")
for nm in groups["v2"]:
    f = funcs[nm]
    frag = "\n".join(lines[f.lineno - 1:f.end_lineno])
    parts.append(ls_replace(frag))
    parts.append("\n")  # 模块级 def 间 2 空行（PEP8，与源文件一致）
# 校准层分区注释（Step 5A-R2 标题及其上下 `# ----` 行）随块搬入——动态定位
lo_c = funcs['_origin_calib_conf'].lineno - 1          # def 行 0-based
floor = funcs['_estimate_origin_enhanced'].end_lineno   # 0-based 下限（其间是 KEEP 函数，不许越界）

def prev_nonempty(start):
    j = start
    while j > floor and lines[j].strip() == "":
        j -= 1
    return j

j1 = prev_nonempty(lo_c - 1)
assert lines[j1].strip().startswith("# ----"), lines[j1]
j2 = prev_nonempty(j1 - 1)
assert "Step 5A-R2" in lines[j2], lines[j2]
j3 = prev_nonempty(j2 - 1)
assert lines[j3].strip().startswith("# ----"), lines[j3]
top, bot = j3, j1
cal_head = [l for l in lines[top:bot + 1] if l.strip()]
parts.extend([""] + cal_head + [""])
for nm in groups["calib"]:
    f = funcs[nm]
    frag = "\n".join(lines[f.lineno - 1:f.end_lineno])
    parts.append(ls_replace(frag))
    parts.append("\n")

opp_text = "\n".join(parts).rstrip("\n") + "\n\n" + (
    "# 回填 live_server globals（等效 re-export，见模块头“导入说明”）。顺序约束决定不能用\n"
    "# live_server 顶层 `from .live_origin import (...)`：\n"
    "#  (1) _estimate_origin_enhanced/_origin_predict_window 的默认参数 ORIGIN_MIN_AREA_FRAC 在 def 期求值；\n"
    "#  (2) 先 import live_origin 时，其 line 26 会触发 live_server 完整执行到尾部，那时本模块函数尚未定义，\n"
    "#      live_server 侧顶层按名 import 必然拿不到属性。回填写入的正是 live_server.__dict__，与搬运前\n"
    "#      名字就在 live_server globals 的解析槽位完全相同（调用点 LOAD_GLOBAL / 测试 setattr 均不变）。\n"
) + "\n".join(f"_LS.{nm} = {nm}" for nm in NAMES) + "\n"
import re as _re0
opp_text = _re0.sub(r"\n{1,}(?=\ndef )", "\n\n\n", opp_text)   # 模块级 def 前统一 2 空行（源风格）
opp_text = _re0.sub(r"\n{4,}", "\n\n\n", opp_text)
compile(opp_text, "live_origin.py", "exec")
assert "_LS._LS" not in opp_text, "误替换检测"
# 顶层无 _LS 属性访问（全部只应出现在函数体内）
otree = ast.parse(opp_text)
for n in otree.body:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        continue
    if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
        continue  # docstring 文本非运行时求值
    if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute) \
            and isinstance(n.targets[0].value, ast.Name) and n.targets[0].value.id == "_LS":
        continue  # 末尾回填（右值是本模块已定义函数对象，不触碰 _LS 属性）
    assert "_LS." not in ast.unparse(n) or isinstance(n, (ast.Import, ast.ImportFrom)), "import 期访问 _LS 属性"

# ---- 拼接 live_server：删除 13 个 def + 校准分区头，留一行指针注释 ----
drops = []  # (start0, end0_excl)
for nm in NAMES:
    f = funcs[nm]
    drops.append((f.lineno - 1, f.end_lineno))
drops.append((top, bot + 1))
drops.sort()
out = []
prev_end = 0
for s, e in drops:
    out.extend(lines[prev_end:s])
    if s != top:
        out.append(block_comment(next(nm for nm in NAMES if funcs[nm].lineno - 1 == s)))
    prev_end = e
out.extend(lines[prev_end:])
spliced = "\n".join(out)
# 连续 3+ 空行压到 2（纯观感；原文件无 3 连空行）
import re as _re
spliced = _re.sub(r"\n{4,}", "\n\n\n", spliced)

tail_import = (
    "\n\n# RT_arch R5：手来向估计/归属侧别纯函数簇已逐字搬至 live_origin（本簇函数 def 的默认参数需在 live_server\n"
    "# 常量定义之后求值，且双向 import 安全要求只按模块 import；原名由 live_origin 模块尾回填到本模块 globals，\n"
    "# 调用点与 monkeypatch 语义零改动）。\n"
    "from . import live_origin as _live_origin  # noqa: E402  (re-export 见 live_origin 尾部回填)\n"
)
spliced = spliced.rstrip("\n") + tail_import
compile(spliced, "live_server.py", "exec")

LSP.write_text(spliced, encoding="utf-8")
OPP.write_text(opp_text, encoding="utf-8")
print("R5 装配完成：live_server", spliced.count("\n") + 1, "行；live_origin", opp_text.count("\n") + 1, "行")
