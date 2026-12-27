# -*- coding: utf-8 -*-
"""R4 装配：逐字抽出 _auto_worker 阶段函数到 mahjong/live_worker.py 并拼接 live_server.py。

安全阀：所有替换按 marker 精确断言定位；任何断言失败即不写文件。
"""
import textwrap
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
LSP = ROOT / "mahjong/live_server.py"
WPP = ROOT / "mahjong/live_worker.py"

src = LSP.read_text(encoding="utf-8")
lines = src.split("\n")

def find(sub, start=0):
    for i in range(start, len(lines)):
        if sub in lines[i]:
            return i
    raise AssertionError("marker 未找到: " + sub)

# ---- 边界定位 ----
i_store = find("    def _store(res: dict[str, Any], bucket: int, fast: bool, t: Optional[float] = None,")
assert lines[i_store + 1].lstrip().startswith("input_t:")
i_store_end = find("            record.auto_history = record.auto_history[-40:]", i_store)
i_an = find("    def _analyze(", i_store_end)
assert "roi: bool = True," in lines[i_an + 3]
i_run = find("    def _run(frame: Any, t: float, rules: Any, fast: bool, roi: bool = True) -> dict[str, Any]:")
i_an_end = i_run - 1
while not lines[i_an_end].strip():
    i_an_end -= 1
assert lines[i_an_end] == "                return engine.analyze_frame(frame, rules, fast=fast)"
i_loop = find("            t = float(record.target_t)")
assert "min(max(t, record.start_time)" in lines[i_loop + 1]
i_loop_end = find("            last_target_t = t", i_loop)
assert "last_target_t = t" in lines[i_loop_end]
i_fast = find("            fast = _compute_fast(chase, last_t_seen, last_bucket, run_t, _afl, _fast_bucket_fix_enabled())")
i_imp = find("from . import live_routes")

# ---- 逐字提取 _store 体（1761..1781，8 空格基准 → 模块函数 4 空格）----
store_body = textwrap.indent(textwrap.dedent("\n".join(lines[i_store + 2:i_store_end + 1])), "    ")
assert "res[\"ok\"] = True" in store_body and "record.auto_history[-40:]" in store_body

# ---- 逐字提取 _analyze 体（含原注释；仅 _env_flag → _LS._env_flag 两处）----
an_raw = "\n".join(lines[i_an + 5:i_an_end + 1])
assert an_raw.lstrip().startswith("# 已关闭 40×40")
an_shift = "\n".join(l[4:] if l.startswith("    ") else l for l in an_raw.split("\n"))
an_body = an_shift  # 体基准 8→4：只减 4，不再加回
assert an_body.count("if _env_flag(") == 2
an_body = an_body.replace("if _env_flag(", "if _LS._env_flag(")
assert "return engine.analyze_frame(frame, rules, fast=fast, debug=debug, **extra)" in an_body

worker = '''# -*- coding: utf-8 -*-
"""RT_arch R4 —— 实时识别调度核心：`live_server._auto_worker` 的选帧/判定阶段（逐字搬出，零逻辑改动）。

本模块职责（一帧循环的四个决策阶段；候选/牌桌记忆/规则判定仍在 `_run`，未动）：
1. `_pick_target_and_run_t`：target_t 夹取到 [start, end-0.05]、整数秒 bucket、回拖（进度条回退）重置判定。
   时间栅格（MAHJONG_TIME_GRID，默认关闭）下的“只接受新的 k*G 网格点、单调前进、卡顿跳格不逐格补旧帧”
   由调用方循环配合 `grid_last_t` 游标实现；本函数负责其中与回拖相关的部分。
2. `_fast_decision`：fast 追赶帧判定 —— 委托 live_server._compute_fast（即 live_helpers 实现），不重写。
3. `_analyze_stage`：单帧识别调用 —— known_boxes 跳过分类复核（锁定牌只做位置匹配）、skip_hand 快帧
   跳过整条手牌分支、ROI 门控（画面变化/间隔到点才做中央放大）。
4. `_store_stage`：结果落位 —— auto_result“更晚时间不被过时结果覆盖”守卫、auto_history 40 条环形。

为什么实时链路和离线（离线恒 fast=False）不同：离线一遍过逐帧跑完整识别，没有“客户端目标已领先”的概念；
实时每帧推理约 1s 而前端每 ~0.38s 推一次 target_t，必须追赶/ hitchhike / 暂停补帧 —— fast、栅格、探针/补帧
都是为“延迟 vs 正确率”服务的折中，改动任何一段都会同时影响 HUD 即时性与评测对齐。

改这里会坏什么（红线）：
- _fast_decision 判定翻转：false→true 会把正常帧当快帧（牌名/归属可能过时一拍）；true→false 每帧全量复核、
  帧耗时爆炸，追赶反而崩溃（HUD 永远落后）。
- _pick_target_and_run_t 的回拖判定（t < last - 0.5）：放宽/删掉 → 往回拖进度条后，_store 的防过时覆盖守卫
  会一直挡掉新时点结果，HUD 卡在旧时刻。
- _analyze_stage 的 extras 键与 TypeError 回退链：增删/换序 → 改变 vision_auto 行为（实时与离线测试替身同时受影响）；
  MAHJONG_FAST_TABLE_MODE / MAHJONG_CLUSTER_DUP / MAHJONG_WHITE_GUARD 的默认值与语义必须原样保留。
- _store_stage 的时间守卫、round(3) 与 input_t 语义：改动 → HUD 时间回跳、评测出现 dt_or_alignment 假错。

导入说明：本模块顶层只反向引用 live_server 模块对象（`_LS`），不取名字；函数体内所有模块级名
（_env_flag、_compute_fast）在调用时从 live_server 命名空间运行时解析 —— 与搬运前在同一 globals
里查找完全等价，测试对 live_server 属性的运行时 monkeypatch 继续生效。live_server 顶层
`from . import live_worker` 同样只绑模块对象，两种导入先后顺序均安全。
"""
from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any, Optional

from . import live_server as _LS  # 仅模块对象引用，无初始化顺序依赖（与 live_routes 同一循环安全模式）


''' + '''def _pick_target_and_run_t(record: Any, last_target_t: Optional[float],
                           last_target_advance_wall: float):
    """循环头目标选择（逐字搬自 _auto_worker while 首部，闭包状态除外零逻辑改动）。

    返回 (t, bucket, last_target_advance_wall, last_target_t, back_seek)。
    back_seek=True 时调用方补 `resume_reset = True; grid_last_t = None`（原闭包状态，语义逐字一致）。

    时间栅格/回拖为什么要这样做：
    - t 夹进 [start_time, end_time-0.05] 并取整数 bucket：HUD 与 /api/glasses 都以“秒桶”对齐展示；
    - target 前进（>last+1e-3）刷新 last_target_advance_wall：主循环用它区分“播放中”与“真暂停”
      （0.65s 内前进过 → 稍等，不当暂停去补拍 t±0.35s，省几帧白做工）；
    - t 比上次目标小 0.5s 以上 = 用户往回拖进度条：更晚时点的旧结果必须清掉，否则 _store 的
      “防过时结果覆盖”守卫会把回拖后所有新结果一直挡掉；同时重置牌桌记忆/手牌与网格游标。
    - 与离线差异：离线 target 恒等于视频时间、单调，无回拖/追赶概念。
    改这里会影响：拖轴响应正确性、暂停探针触发时机、网格游标对齐。
    """
    t = float(record.target_t)
    t = min(max(t, record.start_time), max(record.start_time, record.end_time - 0.05))
    bucket = int(t)
    if last_target_t is not None and t > last_target_t + 1e-3:
        last_target_advance_wall = time.monotonic()
    back_seek = last_target_t is not None and t < last_target_t - 0.5
    if back_seek:
''' + textwrap.indent(textwrap.dedent("\n".join(lines[i_loop + 6:i_loop + 8])), "        ") + '''
        with record.auto_lock:
            if record.auto_result is not None and float(record.auto_result.get("t", 0.0)) > t + 0.5:
                record.auto_result = None
        # 原此处为 `resume_reset = True; grid_last_t = None`（_auto_worker 闭包状态），由调用方补回退位。
    last_target_t = t
    return t, bucket, last_target_advance_wall, last_target_t, back_seek


''' + '''def _fast_decision(chase: int, last_t_seen: Optional[float], last_bucket: Optional[int],
                   run_t: float, auto_fast_lag: float, bucket_fix: bool) -> bool:
    """fast 追赶帧判定：委托 _LS._compute_fast（live_helpers 实现），不重写、不改写常量。

    为什么要 fast 帧：播放中每帧推理约 1s，客户端却每 ~0.38s 把目标推前 —— 目标领先结果
    ≥ auto_fast_lag（MAHJONG_AUTO_FAST_LAG，默认 AUTO_FAST_LAG=1.0s）或跨整数秒桶
    （bucket_fix 开启时，MAHJONG_FAST_BUCKET_FIX 语义不变）就用 fast=True：跳过部分分类复核
    /手牌分支，先保 HUD 画面跟得上，暂停后由 _enter_pause 分支把快速结果补成完整识别（last_fast 路径）。
    改判定会影响：false→true 牌名/归属过时一拍；true→false 帧耗时爆炸、追赶失效。
    与离线 fast=False 的差异：离线恒完整识别（三缓存全量复核），不存在追赶；所以实时评测口径里
    fast 帧的“分类未复核”是延迟换正确率的已知代价，不能拿离线 A/B 数字直接等价。
    运行时取 _LS._compute_fast：与搬运前在 live_server globals 查找同一入口，monkeypatch 透明。
    """
    return _LS._compute_fast(chase, last_t_seen, last_bucket, run_t, auto_fast_lag, bucket_fix)

''' + '''

def _store_stage(record: Any, res: dict[str, Any], bucket: int, fast: bool, t: Optional[float] = None,
                 input_t: Optional[float] = None) -> None:
    """结果落位（逐字搬自 _auto_worker 嵌套 _store，零逻辑改动）。

    补帧/探针的 input_t 语义（为什么/影响/离线差异）：
    - 为什么：暂停时 t±0.35s 探针帧与 0.3/0.6s 补帧用来凑“一张牌连续两帧才算数”的证据链，
      画面显示时刻 t 与模型真实输入帧时刻 input_t 不同；
    - 改这里会影响：res["t"]/["input_t"] 的 round(3)、“更晚 t 不被过时结果覆盖”守卫、40 条 history
      截断 —— 动了会造成 HUD 时间回跳或评测按 input_t 对齐失败（dt_or_alignment 假错）；
    - 与离线差异：离线一遍过全帧序，输入时刻=显示时刻，无需区分。
    """
''' + store_body + '''


def _analyze_stage(engine: Any, record: Any, frame: Any, rules: Any, fast: bool,
                   known_boxes: Optional[Sequence[Sequence[float]]] = None,
                   skip_hand: bool = False, hand_boxes_hint: Optional[Sequence[Sequence[float]]] = None,
                   roi: bool = True) -> dict[str, Any]:
    """单帧识别调用（逐字搬自 _auto_worker 嵌套 _analyze，仅 _env_flag 改运行时取 _LS，零逻辑改动）。

    known_boxes 跳过分类复核 / ROI 门控（为什么/影响/离线差异）：
    - 为什么：已锁定的桌面牌只传位置框做匹配、不再送分类（省每帧最贵的一段）；skip_hand 让手牌已锁定的
      快帧整条跳过 YOLO 手牌链路；roi 显式传值（旧代码 roi=True 时省略 → 引擎按 not fast 误关 fast 帧 ROI）；
    - 改这里会影响：extras 键（table_detect_mode/cluster_duplicates/withhold_ghost_white/roi/known_boxes/
      skip_hand/hand_boxes_hint/debug）任何增删或 TypeError 回退链换序 → vision_auto 实时与离线行为同时变，
      三个开关默认值必须原样；
    - 与离线 fast=False 的差异：离线每帧全量分类、known_boxes 恒空、roi 恒开；这里 fast=True 才叠加
      wide_once 桌面检测模式与聚类去重。
    """
''' + an_body + "\n"

assert compile(worker, "live_worker.py", "exec")

# ---- 拼接 live_server.py ----
store_shim = '''    def _store(res: dict[str, Any], bucket: int, fast: bool, t: Optional[float] = None,
               input_t: Optional[float] = None) -> None:
        # RT_arch R4：写回逻辑逐字搬至 live_worker._store_stage；此为薄委托（闭包 record 改为传参，调用点不变）
        live_worker._store_stage(record, res, bucket, fast, t, input_t)'''.split("\n")
analyze_shim = '''    def _analyze(
        frame: Any, rules: Any, fast: bool, known_boxes: Optional[Sequence[Sequence[float]]] = None,
        skip_hand: bool = False, hand_boxes_hint: Optional[Sequence[Sequence[float]]] = None,
        roi: bool = True,
    ) -> dict[str, Any]:
        # RT_arch R4：逐字搬至 live_worker._analyze_stage（engine/record 改传参；known_boxes/ROI 门控语义不变）
        return live_worker._analyze_stage(engine, record, frame, rules, fast, known_boxes,
                                          skip_hand, hand_boxes_hint, roi)'''.split("\n")
loop_caller = '''            # RT_arch R4：目标夹取/取桶/回拖重置逐字搬至 live_worker._pick_target_and_run_t
            # （时间栅格 grid_last_t 游标语义不变：回退位与 resume_reset 由本处补回，见该函数 docstring）
            t, bucket, last_target_advance_wall, last_target_t, _back_seek = (
                live_worker._pick_target_and_run_t(record, last_target_t, last_target_advance_wall))
            if _back_seek:
                # 回拖（往回拖进度条）：更晚时点的旧结果已在阶段函数内清掉，这里重置识别状态与网格游标
                resume_reset = True
                grid_last_t = None   # t 回退（拖动进度条）：网格游标重置，重新对齐当前 target 网格'''.split("\n")
fast_line = "            fast = live_worker._fast_decision(chase, last_t_seen, last_bucket, run_t, _afl, _fast_bucket_fix_enabled())"
imp_lines = [
    "# RT_arch R4：实时调度阶段层（选帧/fast 判定/识别调用/结果落位，逐字搬出，运行时仍经 live_server 命名空间取模块级名）",
    "from . import live_worker",
]

out = list(lines)
for start, end, repl in [
    (i_fast, i_fast, [fast_line]),
    (i_loop, i_loop_end, loop_caller),
    (i_an, i_an_end, analyze_shim),
    (i_store, i_store_end, store_shim),
    (i_imp, i_imp, lines[i_imp:i_imp + 1] + imp_lines),
]:
    out[start:end + 1] = repl

spliced = "\n".join(out)
compile(spliced, "live_server.py", "exec")
LSP.write_text(spliced, encoding="utf-8")
WPP.write_text(worker, encoding="utf-8")
print("R4 装配完成：live_server", spliced.count("\n") + 1, "行；live_worker", worker.count("\n") + 1, "行")
