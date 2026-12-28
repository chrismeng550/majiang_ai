# 并行重构 H（RECORDS_arch）：实时会话记录层拆分（2026-12-28）

## 1. 结论与范围

对 `mahjong/live_records.py`（拆前 697 行）执行**纯等价拆分**：7 个纯函数与 12 个常量、2 个类逐字搬移到 3 个单一职责子模块，`live_records.py` 变为 0 个 `def`/`class` 的纯门面。拆前源码只通过 `git show 01beb4a912049ce15b4aada227742c7432bff83f:mahjong/live_records.py` 内存读取，未写入仓库备份；未修改任何其他现有文件，未做 git 写操作。

**行为差异：无。**

## 2. 行数对照

| 文件 | 拆前 | 拆后 | 职责 |
| --- | ---: | ---: | --- |
| `mahjong/live_records.py` | 697 | 45 | 纯门面 re-export（0 `def` / 0 `class`） |
| `mahjong/live_hand_helpers.py` | — | 193 | 12 个 `HAND_V2_*` 常量 + 7 个纯函数 |
| `mahjong/live_session_record.py` | — | 111 | `LiveSessionRecord` |
| `mahjong/live_hand_evidence.py` | — | 418 | `HandEvidenceTracker`（9 个方法，含 269L `update`） |
| 生产代码合计 | 697 | 767 | +70 行为模块头/导入/docstring，实现体逐字未改 |
| `tests/test_records_arch_guards.py` | — | 200 | 新增等价性守卫测试 |

## 3. 符号清单与归属

- `mahjong/live_hand_helpers.py`（21 个顶层自有定义）
  - 常量：`HAND_V2_CONFIRM_OBS`, `HAND_V2_CONFIRM_LONG_S`, `HAND_V2_FULL_WINDOW`, `HAND_V2_REST_COUNTS`, `HAND_V2_REST_MAP`, `HAND_V2_SETTLED_OBS`, `HAND_V2_RESET_OBS`, `HAND_V2_RESET_MIN_S`, `HAND_V2_LOW_WINDOW`, `HAND_V2_LOW_RECENT`, `HAND_V2_DRAW_GRACE_S`, `HAND_V2_RECHECK_GAP_S`
  - 7 个纯函数：`_hand_v2_enabled`, `_hand_rest_count`, `_hand_tile_sort_key`, `_order_tiles_by_box`, `_stabilize_hand_display_order`, `_should_run_hand`, `_record_runtime_config`
  - 依赖：`contextlib`、`collections.Counter`、`typing`、`capabilities`、`flags`（`env_flag as _env_flag`）
- `mahjong/live_session_record.py`
  - `LiveSessionRecord`（dataclass，含 `meta` 与 `is_simulated`）
  - 依赖：`threading`、`time`、`dataclasses`、`typing`、`live`（`LiveAnalysisSession`, `SIM_MODE`）、`rules.get_tile_spec`、`live_hand_helpers._record_runtime_config`
- `mahjong/live_hand_evidence.py`
  - `HandEvidenceTracker`（`__init__`, `band`, `_clear_pending`, `reset`, `_trim_full`, `_record_full`, `_result`, `change_pending`, `update`）
  - 依赖：`collections.Counter/deque`、`typing`、`live_helpers._filter_hand_rows`；从 `live_hand_helpers` 导入全部 7 个 helper 与所需常量到本模块命名空间，保证 `update` 内裸名解析与拆前完全一致（字节码 `co_names` 不变）
- `mahjong/live_records.py`（门面）
  - 逐一 re-export 拆前全部 21 个自有顶层符号 + 原有 12 个导入可见名（`contextlib`, `threading`, `time`, `Counter`, `deque`, `dataclass`, `field`, `Any`, `Optional`, `Sequence`, `RuntimeConfig`, `runtime_config_from_env`, `_env_flag`, `LiveAnalysisSession`, `SIM_MODE`, `_filter_hand_rows`, `get_tile_spec`）

## 4. 依赖方向

```
live_hand_helpers.py        ← live_hand_evidence.py
live_hand_helpers.py        ← live_session_record.py
live_hand_helpers.py / live_session_record.py / live_hand_evidence.py ← live_records.py（门面）
```

子模块无任何 `from .live_records import` / `from mahjong.live_records import` 反向导入；`live_server.py` 的 `from .live_records import ...` 与所有外部导入路径零变化。

## 5. 字节码级等价性证据

- `tests/test_records_arch_guards.py`：
  - `git show 01beb4a:mahjong/live_records.py` 拆前 AST 与门面/子模块自有定义的**归一化 AST 逐字一致**（21/21 符号）；
  - 7 个 helper 的 `co_code / co_names / co_varnames / co_flags / _norm_consts(co_consts) / __doc__` 与内存加载的拆前模块逐位一致；
  - `LiveSessionRecord`（4 个代码对象）、`HandEvidenceTracker`（9 个代码对象）的全部方法字节码与 `__doc__` 逐位一致；
  - 门面具备拆前全部顶层名字且与唯一归属子模块 `is` 同一对象；门面命名空间键集合与拆前一致（diff 为空），非自有外部导入名 `is` 同一对象；
  - 门面无 `def`/`class`，子模块无反向导入。
- 既有 `tests/test_rt_arch_records.py` 的 `co_code/co_names/co_varnames/co_flags/_norm_consts/__doc__` 守卫、`LS.<n> is LR.<n>`、`_should_run_hand` 全网格与 tracker 序列对照全部通过。

## 6. 回归测试

指定回归命令（38 passed）：

```bash
.venv/Scripts/python.exe -X utf8 -m pytest -q \
  tests/test_records_arch_guards.py tests/test_rt_arch_records.py \
  tests/test_rt_arch_sync.py tests/test_rt_arch_correct.py \
  tests/test_rt_arch_saved.py tests/test_project.py
```

附加回归（40 passed）：`tests/test_live.py`、`tests/test_strict_lock_v2.py`、`tests/test_tile_vote.py`、`tests/test_live_time_grid.py`。合计 **78 passed, 0 failed**。

## 7. 后续速查表

| 想改什么 | 去哪个文件 |
| --- | --- |
| `HAND_V2_*` 常量、手牌排序/物理显示顺序/静息张数/运行开关 | `mahjong/live_hand_helpers.py` |
| 会话记录字段、`meta()`、`is_simulated` | `mahjong/live_session_record.py` |
| 手牌证据跟踪器 `HandEvidenceTracker.update` 及状态机 | `mahjong/live_hand_evidence.py` |
| 对外部导入路径（如 `live_server` re-export） | 不动 `mahjong/live_records.py` 门面即可 |
| 等价性守卫 | `tests/test_records_arch_guards.py` + `tests/test_rt_arch_records.py` |

遗留风险：无。并发期间观察到协调者正在编辑 `mahjong/live_server_flags.py`，曾出现一次短暂 `NameError`；协调者修复后全部回归通过，与本拆分无关。
