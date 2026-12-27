# -*- coding: utf-8 -*-
from pathlib import Path

entry = """

## 7. 步骤六 R4：抽出 `mahjong/live_worker.py`（实时调度核心阶段，RT_arch，2026-12-26）

### 改了什么
- 新增 `mahjong/live_worker.py`（182 行）：`_auto_worker` 内部四个阶段**逐字**搬出——
  1. `_pick_target_and_run_t(record, last_target_t, last_target_advance_wall)`：target_t 夹取 [start, end-0.05]、整数秒 bucket、前进刷 wall、回拖（t < last-0.5）清更晚旧结果，返回 back_seek 位；
  2. `_fast_decision(...)`：薄委托 `_LS._compute_fast`（live_helpers 实现，**未重写**，运行时解析保持 monkeypatch 透明）；
  3. `_store_stage(record, res, bucket, fast, t, input_t)`：auto_result 防过时覆盖守卫 + auto_history 40 条环形，逐字搬（含原注释）；
  4. `_analyze_stage(engine, record, frame, rules, fast, known_boxes, skip_hand, hand_boxes_hint, roi)`：known_boxes 跳过分类复核、skip_hand 快帧跳手牌、roi 显式传值、三个 env 开关与 TypeError 回退链，逐字搬（唯一机械变换 `_env_flag → _LS._env_flag` 两处）。
- `mahjong/live_server.py` 3393→3332 行：嵌套 `_store`/`_analyze` 变同名薄委托（闭包 record/engine 改传参，4+1 处调用点一字未动）；循环头 14 行换成阶段调用 + `if _back_seek:` 补回退位（`resume_reset`/`grid_last_t` 原闭包语义逐字保留）；2456 直调改 `live_worker._fast_decision(同参数)`；顶部加 `from . import live_worker`（与 live_routes 同款循环安全模式）。`_run`（914 行调度主体、11 个 nonlocal）、`_aux_read`/`_embed`/`_time_grid_step`/`_grid_floor`、暂停探针与补帧循环全部留在原处未动。
- 新增 `tests/test_rt_arch_worker.py`（7 用例）。

### 核心注释（按要求）
- 模块顶部：职责总览（fast 追赶帧判定/时间栅格/known_boxes 跳过分类/ROI 门控）、与离线恒 fast=False 链路的关系、四段各自“改坏什么”的红线清单、`_LS` 运行时解析原理。
- `_fast_decision`：为什么 fast 帧（每帧推理 ~1s vs 前端 ~0.38s 推时间）、翻转判定影响（牌名过时一拍 ↔ 帧耗时爆炸追赶崩溃）、与离线差异（离线无追赶概念，fast 链路数字不能拿离线 A/B 等价）。
- `_pick_target_and_run_t`：秒桶对齐用途、0.65s wall 窗口区分播放/暂停、回拖不清会导致 _store 守卫永久挡新结果、网格游标重置原因、离线 target 恒单调无回拖。
- `_store_stage`：探针/补帧 input_t≠显示 t 的原因（“连续两帧才算数”证据链）、改动会造 HUD 时间回跳/评测 dt_or_alignment 假错、离线输入时刻=显示时刻。
- `_analyze_stage`：known_boxes 省每帧最贵分类段、roi 必须显式传（旧省略会让引擎按 not fast 误关 fast 帧 ROI）、extras 键与回退链增删会影响 vision_auto 实时+离线双端、三个开关默认值不许动。

### 等价性证据
- `test_store_analyze_bodies_ast_identical`：live_worker 的 `_store_stage`/`_analyze_stage` 函数体与 `live_server.py.bak_r4` 里对应嵌套函数**AST 级逐字一致**（去 docstring、`_LS._env_flag→_env_flag` 归一后 unified diff 为空）。
- `test_live_server_shims_are_thin`：live_server 侧 shim 仅 1 条委托调用；`_auto_worker` while 循环与 `_run` 签名原样；主循环已无 `_compute_fast` 直调。
- `test_fast_decision_grid_identical_and_patch_transparent`：41472 组参数网格与 `_compute_fast` 完全等值（含双侧同异常）；monkeypatch `live_server._compute_fast` 后 `_fast_decision` 同步跟随（运行时解析证明）。
- `_pick_target_and_run_t`/`_store_stage`/`_analyze_stage` 语义单测：夹取上下界、前进刷 wall、0.5s 回拖阈值两侧、auto_result 清除守卫两侧、t/input_t round(3)、更旧不覆盖、40 条截断、extras 全键、MAHJONG_FAST_TABLE_MODE=default 不传、TypeError 回退链、roi=True 显式传。
- 例行：fast 网格（LS vs LH）0 差异；过滤链位序 history→drop_stale→dead→hand_band→fp→meldzone→table_history 校验 OK；双向 import 顺序实测安全。

### 验证结果
- 守卫 7 passed；全量 `.venv/Scripts/python.exe -X utf8 -m pytest -q --tb=short --basetemp=outputs/handoff_1226/_pt_rtarch4` → **1258 passed, 0 failed**（基线 1239 + 本轮 7 + 并行同事新增 12；无定时类偶发失败，test_live*/test_saved_mode 驱动 `_auto_worker` 线程的用例全绿）。

### 回退方法
删除（移出）`mahjong/live_worker.py` 与 `tests/test_rt_arch_worker.py`，把 `outputs/handoff_1226/RT_arch/live_server.py.bak_r4` 复制回 `mahjong/live_server.py` 即整步还原。勿用 git checkout（工作区含他人未提交改动）。

### 下一步候选（需确认）
可选 A：消除 live_routes/live_worker 的 `_LS` 惰性环（依赖注入或下沉共享常量到 live_helpers）；
可选 B：R5 `_run` 内部再分阶段（风险最高一档，建议先做 A 或停在当前三层结构）。
"""

p = Path("D:/AI-Projects/mahjong_ai_v1/docs/解耦重构执行日志_20261226.md")
t = p.read_text(encoding="utf-8-sig")
assert "步骤六 R4" not in t
p.write_text(t.rstrip() + entry, encoding="utf-8")
print("log ok")
