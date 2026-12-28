# 并行重构 E（LIVE_arch）：实时仿真层 `mahjong/live.py` 等价拆分

> 日期：2026-12-28；拆前基线提交：`01beb4a912049ce15b4aada227742c7432bff83f`。
> 性质：**纯等价重构**，只搬代码，不重写任何逻辑、签名、默认值、异常文本或注释。

## 1. 拆分前后行数

| 文件 | 拆前行数 | 拆后行数 | 说明 |
| --- | ---: | ---: | --- |
| `mahjong/live.py` | 792 | 70 | 纯门面：文档串 + 原有顶层导入 + 逐字 re-export，0 个 `def`/`class` |
| `mahjong/live_sim.py` | — | 304 | 新建：模拟事件生成与文档构造 |
| `mahjong/live_records_io.py` | — | 81 | 新建：出牌记录构造与 CSV/JSON 序列化 |
| `mahjong/live_analysis.py` | — | 415 | 新建：启发式分析与 `LiveAnalysisSession` |
| **合计** | **792** | **870** | 净增 78 行为各模块头、必需 import 与门面 re-export；所有定义体原样搬移 |

新增守卫测试：`tests/test_live_arch_guards.py`（245 行）；新增本报告。

## 2. 模块职责与符号清单

拆前 `live.py` 共 **28 个顶层定义符号**（8 常量 + 19 函数 + 1 类；任务书所称「30 个」为概数，守卫以拆前 AST 实际集合为准，做到 100% 覆盖）：

### `mahjong/live_sim.py` — 模拟事件生成与文档构造（14 个）
- 常量：`SIM_EVENT_NOTE`, `SIM_DOC_NOTE`, `SIM_MODE`, `DOC_MODE`, `SYNC_MODE`, `MAX_SIM_TURNS`, `PUBLIC_RECORD_ACTIONS`
- 函数：`_shape_score`, `_discard_bias`, `_choose_discard`, `_base_tiles`, `generate_simulated_events`（含内部 `nonlocal seq` 全函数逐字搬移）, `build_simulated_document`, `build_replay_document`

### `mahjong/live_records_io.py` — 公开出牌记录与导出（5 个）
- 常量：`CSV_HEADERS`
- 函数：`_is_simulated_event`, `build_discard_records`, `discard_records_csv_bytes`, `discard_records_json_bytes`

### `mahjong/live_analysis.py` — 启发式分析与会话视图（9 个）
- 函数：`_tile_group`, `_is_terminal_or_honor`, `_tenpai_hint`, `_player_tags`, `_danger_tiles`, `_rebuild_rivers`, `_meld_dict`, `analyze_state`
- 类：`LiveAnalysisSession`（`__init__`, `_clamp`, `_doc_stamp`, `_sync_cache`, `state_at`, `analysis_at`, `full_records`）

### `mahjong/live.py` — 纯门面
- 从三个子模块逐一 re-export 上述 28 个符号；并保留拆前全部顶层导入名（`csv`, `io`, `json`, `math`, `random`, `Counter`, `Any`, `Iterable`, `Mapping`, `Optional`, `Sequence`, `ACTION_LABELS`, `MELD_ACTIONS`, `PLAYERS`, `Event`, `GameDocument`, `ReplaySession`, `_as_config`, `get_initial_hand_size`, `get_tile_spec`, `get_turn_order`, `HONOR_TILES`, `SUITS`, `format_tiles`, `tile_rank`, `tile_sort_key`），顶层命名空间与拆前一致。

## 3. 依赖方向（单向无环）

```
                       ┌──────────────┐
                       │  live.py     │  纯门面 re-export
                       └─┬────┬────┬──┘
                         │    │    │
          ┌──────────────┘    │    └──────────────┐
          ▼                   ▼                   ▼
  live_sim.py  ◀──  live_records_io.py  ◀──  live_analysis.py
   (基础常量)         (PUBLIC_RECORD_ACTIONS)   (SIM_MODE, PUBLIC_RECORD_ACTIONS,
                                                 build_discard_records)
```

- `live_sim` 无内部子模块依赖；
- `live_records_io` → `live_sim`（`PUBLIC_RECORD_ACTIONS`）；
- `live_analysis` → `live_sim`（`SIM_MODE`, `PUBLIC_RECORD_ACTIONS`）、`live_records_io`（`build_discard_records`）；
- 三个子模块均**无** `from .live import` / `from mahjong.live import` 反向导入；无环。

## 4. 守卫与等价性证据（`tests/test_live_arch_guards.py`）

1. **符号身份**：拆前 AST 收集 28 个顶层函数/类/常量，逐一断言 `mahjong.live.<name> is <owner>.<name>`（28/28 通过）；另断言拆前顶层命名空间键集合完全相等，外部依赖导入名与拆前为同一对象。
2. **门面纯净与无反向导入**：门面 `FunctionDef`/`AsyncFunctionDef`/`ClassDef` 数量 = 0；三个子模块反向 `from .live import` 数量 = 0。
3. **归一化 AST 逐字比对**：对拆前 28 个顶层函数/类/常量赋值以 `ast.dump(..., include_attributes=False)` 与归属子模块比对，**0 差异**（包括 `generate_simulated_events` 的 `nonlocal seq`、全部签名/默认值/异常文本/注释位置结构）。
4. **代表性 API 拆前/拆后输出逐位对照**：从 `git show 01beb4a:...` 在内存中以 `mahjong` 包上下文加载拆前 bak 模块（不落盘、不改仓库），固定 seed 对照：
   - `build_simulated_document(seed=20261217)` 与 `build_replay_document` 三种模式（`simulated` / `document` / `sync`）：除每次运行随机的 `event_id` 外逐位一致；
   - `build_discard_records`（含 `include_draws`）、`discard_records_csv_bytes`（UTF-8 BOM 字节）、`discard_records_json_bytes`（UTF-8 字节）：逐位一致；
   - `analyze_state`（`ReplaySession` t=30.0）：除 `event_id` 外逐位一致；
   - `LiveAnalysisSession`（`state_at` 状态快照、`analysis_at` t=0/3.5/30/60 及缓存命中身份、`full_records`）：逐位一致。

## 5. 回归测试通过数

- 任务书必跑命令 `pytest -q tests/test_live_arch_guards.py tests/test_live.py tests/test_project.py`：**21 passed**。
- 扩展回归（另加 `test_game_io.py`, `test_replay.py`, `test_rt_arch_records.py`）：**53 passed, 0 failed**。

## 6. 行为差异

**无。** 逻辑、返回值、异常文本、外部导入符号身份与序列化字节均保持不变。

## 7. 后续「改哪里」速查表

| 想改的功能 | 直接修改文件 |
| --- | --- |
| 模拟事件生成、牌墙/轮转、出牌偏好、模拟文档/回放文档构造 | `mahjong/live_sim.py` |
| `PUBLIC_RECORD_ACTIONS`、`CSV_HEADERS`、出牌记录字段、CSV/JSON 导出 | `mahjong/live_records_io.py` |
| 牌河重建、副露字典、偏好标签、危险牌/听牌提示、`analyze_state`、`LiveAnalysisSession` 缓存与切片 | `mahjong/live_analysis.py` |
| 对外新增/删除顶层符号 | 同步调整 `mahjong/live.py` re-export 与 `tests/test_live_arch_guards.py` 的 AST 基线断言 |
| `live_records.py` / `live_server.py` / `app.py` 的既有导入 | **无需改动**，仍从 `mahjong.live` 获取同一对象 |

## 8. 边界遵守

未修改任何其他现有文件（含 `state.py`、`dead_ledger.py`、`live_records.py`、`live_server.py`、`app.py`、既有 `tests/*.py`、`.gitignore`、`README.md`）；未执行任何 git 写操作；未加载 ONNX、未解码视频、未跑 1x、未占用 `outputs/pkg_live/_cpu_slot/MAIN.lock`。
