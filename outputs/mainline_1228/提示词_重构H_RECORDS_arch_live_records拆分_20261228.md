# 重构任务 H（RECORDS_arch）：等价拆分 `mahjong/live_records.py`（697 行）

> 项目根：`D:\ai\majiang_ai`；Python：`.venv\Scripts\python.exe -X utf8`。
> **纯等价重构**：把 `live_records.py` 拆成单一职责模块，且必须满足 `tests/test_rt_arch_records.py` 的**字节码级等价守卫**（`co_code`/`co_names`/`co_varnames`/`co_flags`/`co_consts` 与 bak 一致）。

## 0. 硬边界
1. 只允许新建/修改：
   - 新建 `mahjong/live_hand_helpers.py`、`mahjong/live_session_record.py`、`mahjong/live_hand_evidence.py`（如需更细可新建 `mahjong/live_records_*.py`）；
   - 修改 `mahjong/live_records.py` 仅作为纯门面 re-export 全部原有顶层符号（含下划线私有符号、常量与两个类），不留 `def`/`class` 实现体；
   - 新建 `tests/test_records_arch_guards.py` 与 `docs/并行重构H_RECORDS_arch实时会话记录层拆分_20261228.md`。
2. 严禁修改任何其他现有文件（尤其 `mahjong/table_memory.py`、`mahjong/live_server.py`、`mahjong/live_routes.py`、任何已有 `tests/*.py`、`.gitignore`、`README.md`）。另有模型正在拆 `mahjong/table_memory.py`，协调者正在拆 `mahjong/live_server.py`，**文件边界零重叠**。
3. 严禁 git 写操作；严禁加载 ONNX/解码视频/跑 1x/占用 `outputs/pkg_live/_cpu_slot/MAIN.lock`。
4. 拆前源码只从 `git show 01beb4a912049ce15b4aada227742c7432bff83f:mahjong/live_records.py` 读到系统临时目录作对照，不写入仓库、不提交备份。

## 1. 目标模块划分（逐字搬移，保证字节码一致）

```
live_hand_helpers.py（7 个纯函数）  ←  live_hand_evidence.py（HandEvidenceTracker）
live_session_record.py（LiveSessionRecord）  ←  live_records.py（纯门面 re-export）
```

- `mahjong/live_hand_helpers.py`：7 个顶层纯函数**逐字原样搬移**（不可改一个字符，否则 `co_consts`/`co_names` 变）：
  `_hand_v2_enabled`, `_hand_rest_count`, `_hand_tile_sort_key`, `_order_tiles_by_box`, `_stabilize_hand_display_order`, `_should_run_hand`, `_record_runtime_config`，以及它们所需的 import。
  注意：`test_rt_arch_records.py` 对这 7 个函数做 `bak` 与 `live_server` 导出的 `co_code/co_names/co_varnames/co_flags/_norm_consts(co_consts)/__doc__` 逐位比对，并断言 `LS.<n> is LR.<n>`；逐字搬移 + 门面 re-export 可全部满足。
- `mahjong/live_session_record.py`：`LiveSessionRecord` 类（215-306，含 `meta` 与 `is_simulated`）+ 所需 import。
- `mahjong/live_hand_evidence.py`：`HandEvidenceTracker` 类（309-697，9 个方法含 269L 的 `update`）+ 所需 import；`_hand_v2_enabled` 等 7 个 helper 从 `live_hand_helpers` 导入到本模块命名空间，保证 `update` 内裸名解析与拆前完全一致（字节码 `co_names` 不变）。
- `mahjong/live_records.py`（门面）：re-export 上述全部 7 个 helper + 2 个类 + 所有原有常量（`HAND_V2_CONFIRM_OBS`, `HAND_V2_FULL_WINDOW`, `HAND_V2_REST_COUNTS`, `HAND_V2_REST_MAP`, `HAND_V2_SETTLED_OBS`, `HAND_V2_RESET_OBS`, `HAND_V2_RESET_MIN_S`, `HAND_V2_LOW_WINDOW`, `HAND_V2_LOW_RECENT`, `HAND_V2_DRAW_GRACE_S`, `HAND_V2_RECHECK_GAP_S`, `HAND_V2_CONFIRM_LONG_S` 等）与原模块导入可见名；0 个 `def`/`class`。

## 2. 等价性验收（`tests/test_records_arch_guards.py`）
1. 从 `01beb4a:mahjong/live_records.py` 取拆前 AST 与源码：
   - 断言 7 个 helper 归一化 AST 与拆前逐字一致，且 `co_code/co_names/co_varnames/co_flags/co_consts` 与拆前一致；
   - 断言 `LiveSessionRecord` / `HandEvidenceTracker` 归一化 AST 与拆前逐字一致；
   - 断言门面对拆前全部顶层名字具备属性，且 `getattr(LR, n) is getattr(owner, n)`；
   - 断言门面无 `def`/`class`，子模块无 `from .live_records import`。
2. 回归测试（全部必须通过，**特别是既有的字节码守卫**）：
   ```bash
   .venv/Scripts/python.exe -X utf8 -m pytest -q \
     tests/test_records_arch_guards.py tests/test_rt_arch_records.py \
     tests/test_rt_arch_sync.py tests/test_rt_arch_correct.py \
     tests/test_rt_arch_saved.py tests/test_project.py
   ```
   另建议加跑 `tests/test_live.py`、`tests/test_strict_lock_v2.py`。

## 3. 报告要求（`docs/并行重构H_RECORDS_arch实时会话记录层拆分_20261228.md`）
拆分前后行数、每个新模块职责与符号清单、依赖方向、字节码级等价性证据、回归测试通过数、有无行为差异（必须为「无」）、后续速查表。

完成后简短回报：新建文件、各模块行数、回归通过数、等价性结论、遗留风险。
