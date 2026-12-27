# -*- coding: utf-8 -*-
from pathlib import Path

entry = r"""

## 10. 步骤九 R7：抽出 `mahjong/live_correct.py`（识别结果纠正/表格行修补簇，RT_arch，2026-12-26）

### 改了什么
- 新增 `mahjong/live_correct.py`（293 行）：8 个模块级函数**逐字**搬入——
  `_boxes_near`、`_collapse_overlapping_table_rows`、`_exclude_meldzone_ledger_rows`、
  `_find_track_for_correction`、`_patch_auto_rows_for_correction`、`_find_track_for_item`、
  `table_marks`、`discard_conflict`。`_exclude_meldzone_ledger_rows` 体内延迟 import
  （`from .table_regions import meld_zone_of_box`）随块原样搬移。
- `mahjong/live_server.py` 2766→2543 行：8 个 def 原位置留指针注释；尾部 `from . import live_correct as _live_correct`（只按模块 import）；8 个原名由 live_correct 尾部回填进 live_server globals（等效 re-export，调用点零改动）。
- `_auto_worker` / `_make_handler` / `LiveServer` 按任务要求本轮未动。
- 新增 `tests/test_rt_arch_correct.py`（7 用例）；适配本团队 `tests/test_rt_arch_records.py::test_r1_only_one_exclude_meldzone_definition`（R1“全仓唯一 def”不变式不因搬运失效——断言从 live_server 单文件改为 live_server+live_correct 跨两文件恰 1 个且 LS 名字解析到唯一份，非放宽、是同一不变式的新架构表述）。
- 附带：`outputs/handoff_1226/RT_arch/append_log_r6.py` 的 entry 字符串改 raw（消除上轮 `invalid escape` SyntaxWarning，任务强制项完成）。

### 判据与审计（SOP-1，r7_audit.py）
- 8 个函数全部零模块全局写、零 global 声明、零模块级可变对象变异 → **无一因写全局被排除**。
  `discard_conflict`/`_patch_auto_rows_for_correction` 写的是**传入的 events 派生排序/auto dict/record 参数对象**（搬运前就如此，同对象同写法）。
- 默认参数全部为字面量（`''`/`0.0`/`2.5`/`15.0`/`None`）——**无 def 期名字求值**，双向 import 顺序天然安全。
- 外部自由名（`_LS.<name>` 调用期解析）：`_parse_box_safe`、`tile_distance`、`UNKNOWN_ZONE`、`MELD_ACTIONS` + 同簇 `_boxes_near`。
- 全仓引用面：live_server 内 3 处（_auto_worker 域）；live_routes 4 个 `_LS.` 引用；tests 5 个文件顶层 from-import（回填后全部指向同一对象）；outputs 下 14 个历史评测脚本按 `live_server._exclude_meldzone_ledger_rows` 属性访问（回填后解析不变）。

### 装配机制
沿用 R5/R6：live_server 尾部只按模块 import live_correct；live_correct 模块尾 `_LS.X = X` 回填 8 个原名到 live_server.__dict__（同一全局槽位，LOAD_GLOBAL/setattr 语义不变）。

### 等价性证据
- `test_ast_bodies_identical_vs_bak`：8 个函数体（含 docstring）与 `live_server.py.bak_r7` AST unparse 逐字一致（`_LS.` 归一后）。
- `test_identity_and_constants`：`live_server.X is live_correct.X` 8/8 True；UNKNOWN_ZONE / MELD_ACTIONS 与 bak 逐值相等。
- `test_import_order_subprocess`：子进程 LS→LC、LC→LS 双向顺序均过。
- `test_parity_fixed_inputs`：45 组固定输入（_boxes_near 容差边界/坏框；_collapse 重叠 85% 阈值两侧/user_fixed 豁免/非 list；_exclude 带内外×user/marked/meld/source 矩阵 + table_regions.meld_zone_of_box 同源 fake；_find_track_for_correction 唯一命中/双候选拒判/hidden/max_age/坏框/None memory；_find_track_for_item tile/zone 加成/无框行；table_marks confirmed/action 过滤；discard_conflict duplicate/turn_violation/中间吃碰/未确认事件）两侧各 patch 自己解析域的 fake 后逐条相等（含异常类型）。
- `test_patch_auto_rows_state_parity`：4 组改写场景 + 非 dict auto 场景，两侧“返回值 + record.auto_result 终态”deepcopy 隔离逐字段一致（该函数就地变异 auto，测试用等值 fresh 副本防污染）。
- `test_env_constants_patch_transparent`：LS.MELD_ACTIONS 切换使 discard_conflict 在 None/turn_violation 间翻转（运行时解析证明）。
- `test_call_sites_counts_unchanged`：live_server 外部引用计数改前后一致；live_routes 4 处 `_LS.` 在位。
- 例行：fast 网格 LS↔LH 0 差异；过滤链位序校验 OK。

### 验证结果
- 守卫 7 passed；R1 records 守卫适配后 7 passed。
- 全量第一轮出现 18（后一轮 9）失败：`test_perc_arch_*`/`test_vision_readability`/`test_hand_analysis`/`test_project`（pyc PermissionError）等——**取证全部为队友并行改写 vision_auto.py（-2177 行重构中）与同机 pytest 互抢 pyc 的窗口撞车**（抽 3 个失败用例单跑立即通过）；与本步无关（失败断言对象均为 vision_auto 源码，未涉及 live_correct 域）。最终全量 → **1317 passed, 0 failed**（≥1298 基线，基线又被并行同事推高，全绿；除 R1 守卫的跨文件适配外未改任何既有测试）。

### 回退方法
删除（移出）`mahjong/live_correct.py` 与 `tests/test_rt_arch_correct.py`，把 `outputs/handoff_1226/RT_arch/live_server.py.bak_r7` 复制回 `mahjong/live_server.py`，并把 `tests/test_rt_arch_records.py::test_r1_only_one_exclude_meldzone_definition` 恢复为单文件计数版本，即整步还原。勿用 git checkout（工作区含他人未提交改动；且队友可能已再改 live_server，回退时只还原本簇相关段落）。

### 下一步候选（需确认）
A) `_make_handler` 内 `LiveHandler` 响应组装方法簇（_glasses_payload/_serve_* 分阶段，类方法外提需谨慎保 `self`/`server` 语义）；
B) 消除五模块 `_LS` 惰性环（共享常量+env 助手下沉 live_helpers）；
C) `_auto_worker._run` 分阶段（R4 遗留的最后一块硬骨头）。
"""

p = Path("D:/AI-Projects/mahjong_ai_v1/docs/解耦重构执行日志_20261226.md")
t = p.read_text(encoding="utf-8-sig")
assert "步骤九 R7" not in t
p.write_text(t.rstrip() + entry, encoding="utf-8")
print("log ok")
