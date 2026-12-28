# 重构任务 G（TABLE_arch）：等价拆分 `mahjong/table_memory.py`（2205 行）

> 项目根：`D:\ai\majiang_ai`；Python：`.venv\Scripts\python.exe -X utf8`。
> **纯等价重构**：在**不改动任何既有守卫、不改动测试、不改变行为**的前提下，把 `table_memory.py` 中守卫允许移动的部分拆成单一职责模块。这是全场守卫最密的文件之一，必须严格按红线操作。

## 0. 硬边界（违反即失败）
1. **绝不能搬出 `TableMemory.__dict__` 的方法**（4 个 `tests/test_main_arch_tm_*.py` 的 `STAY` 联合名单）：
   `update`(489L), `_decide`(369L), `_observe`(109L), `_chain`(17L), `_new_track`(59L), `_prune_duplicates`(66L)。
   这 6 个方法连同其内部代码**一字不动留在主类**。
2. **绝不能改动已搬到现有 Mixin 的方法归属**：`TableMemoryLabelsMixin` / `TableMemoryStaleMixin` / `TableMemoryTransferMixin` / `TableMemoryUserMixin` 的 `MOVED` 名单与 AST 逐字守卫继续全过（不要修改任何 `tm_*.py` 既有文件）。
3. 只允许新建/修改：
   - 新建 `mahjong/tm_init.py`、`mahjong/tm_live_flags.py`、`mahjong/tm_hand_lock.py`（如需更细可新建 `mahjong/tm_*.py`）；
   - 修改 `mahjong/table_memory.py`：保留 `TableMemory` 主类（含 6 个 STAY 方法）与新 Mixin 组装 + re-export 全部原有顶层符号；
   - 新建 `tests/test_table_arch_guards.py` 与 `docs/并行重构G_TABLE_arch牌桌记忆核心拆分_20261228.md`。
4. 严禁修改任何其他现有文件（尤其 `mahjong/live_server.py`、`mahjong/live_records.py`、`mahjong/river_ledger.py`、任何已有 `tests/*.py`、`.gitignore`、`README.md`）。另有模型正在拆 `mahjong/live_records.py`，协调者正在拆 `mahjong/live_server.py`，**文件边界零重叠**。
5. 严禁 git 写操作；严禁加载 ONNX/解码视频/跑 1x/占用 `outputs/pkg_live/_cpu_slot/MAIN.lock`。
6. 拆前源码只从 `git show 01beb4a912049ce15b4aada227742c7432bff83f:mahjong/table_memory.py` 读到系统临时目录作对照，不写入仓库、不提交备份。

## 1. 建议拆分方案（逐字搬移，不重写逻辑）

- **`mahjong/tm_init.py`（`TableMemoryInitMixin`）**：从 `TableMemory` 搬出 `__init__`(96-409), `_reset`(418-455), `_reset_keep_ledger`(457-489), `_call_lookup`(531-554), `_apply_saved`(556-593), `_restore`(595-610), `_restore_by_tile`(612-618)。方法体连同注释原样搬；顶部补齐实际需要的 import（从原 `table_memory.py` import 列表复制，不新增全局状态）。
- **`mahjong/tm_live_flags.py`（`TableMemoryLiveFlagsMixin`）**：搬出 `_lock_ready`(680-703), `_is_duplicate_detection`(706-730), `_resolve_live_flags`(732-794)。职责：锁定就绪判定与实时标志解析。
- **`mahjong/tm_hand_lock.py`**：搬出文件尾部的两个独立类 `HandStabilizer`(1878-1972) 与 `HandLock`(1979-2205)（共 ~322 行），连同它们依赖的 import（如 `time`/`math`/`Counter` 等按需补齐）。`table_memory.py` re-export 这两个类，保证 `from mahjong.table_memory import HandStabilizer, HandLock` 身份 `is` 不变。
- **`mahjong/table_memory.py`**：`class TableMemory(TableMemoryInitMixin, ..., <原有8个Mixin>, TableMemoryLiveFlagsMixin)` 组装（新 Mixin 放 MRO 前部或尾部均可，但必须保证 6 个 STAY 方法仍在 `TableMemory.__dict__` 且解析顺序不变——由于新旧 Mixin 方法名无交集，MRO 中原有 8 个 Mixin 的先后顺序**不要改变**，只在末尾追加新 Mixin 即可）；re-export 全部原有顶层符号（含 `TileTrack`, `ZONES`, `TENTATIVE`, `ACTIVE`, `OCCLUDED`, `warp_box`, `estimate_motion` 等全部导入可见名）。

> 如果 `__init__` 内使用了模块级常量/函数，请在 `tm_init.py` 中同样 import 或 re-export 依赖；绝不要在主类留重复定义（既有守卫检查全仓唯一 def）。

## 2. 等价性验收（`tests/test_table_arch_guards.py`）
1. 从 `01beb4a:mahjong/table_memory.py` 取拆前 AST：
   - 断言 6 个 STAY 方法仍在 `TableMemory.__dict__`，且归一化 AST 与拆前逐字一致；
   - 断言 `__init__` 与 9 个可搬方法的归一化 AST 与拆前逐字一致，且按 MRO 解析到的函数对象归属预期新 Mixin；
   - 断言 `HandStabilizer` / `HandLock` 与拆前归一化 AST 一致，且 `mahjong.table_memory.HandStabilizer is mahjong.tm_hand_lock.HandStabilizer`（`HandLock` 同理）；
   - 断言拆前全部顶层符号（含导入可见名）在 `mahjong.table_memory` 均存在，函数/类对象身份 `is` 归属模块一致。
2. 行为冒烟：`mem = TableMemory()` 可正常初始化并 `update` 若干帧；`HandLock()` / `HandStabilizer()` 可实例化并调用 `summary`/`reset`。
3. 回归测试（全部必须通过，**不得跳过任何既有守卫**）：
   ```bash
   .venv/Scripts/python.exe -X utf8 -m pytest -q \
     tests/test_table_arch_guards.py \
     tests/test_main_arch_tm_labels.py tests/test_main_arch_tm_stale.py \
     tests/test_main_arch_tm_transfer.py tests/test_main_arch_tm_user.py \
     tests/test_table_memory.py tests/test_memory_v2.py tests/test_project.py
   ```
   （若某测试文件不存在则去掉并在报告注明；另建议跑 `tests/test_river_ledger.py`、`tests/test_strict_causal_river.py`、`tests/test_strict_lock_v2.py`、`tests/test_rt_arch_records.py`。）

## 3. 报告要求（`docs/并行重构G_TABLE_arch牌桌记忆核心拆分_20261228.md`）
拆分前后行数、新 Mixin 职责与方法清单、MRO 顺序、6 个 STAY 方法为何必须保留、守卫与等价性证据、回归测试通过数、有无行为差异（必须为「无」）、后续速查表。

完成后简短回报：新建文件、各模块行数、回归通过数、等价性结论、遗留风险。
