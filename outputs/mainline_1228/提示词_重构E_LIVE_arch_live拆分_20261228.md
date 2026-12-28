# 重构任务 E（LIVE_arch）：等价拆分 `mahjong/live.py`（792 行）

> 项目根：`D:\ai\majiang_ai`；Python：`.venv\Scripts\python.exe -X utf8`。
> **纯等价重构**：把 `live.py` 按职责拆成单一职责模块，严禁改变任何现阶段逻辑、输出、异常、签名与外部导入路径。

## 0. 硬边界
1. 只允许新建/修改：
   - 新建 `mahjong/live_sim.py`、`mahjong/live_records_io.py`、`mahjong/live_analysis.py`（如需更细可新建 `mahjong/live_*.py`）；
   - 修改 `mahjong/live.py` 仅作为纯门面 re-export 全部原有顶层符号（含下划线私有符号与 `LiveAnalysisSession` 类），不留 `def`/`class` 实现体；
   - 新建 `tests/test_live_arch_guards.py` 与 `docs/并行重构E_LIVE_arch实时仿真层拆分_20261228.md`。
2. 严禁修改任何其他现有文件（尤其 `mahjong/state.py`、`mahjong/dead_ledger.py`、`mahjong/live_records.py`、`mahjong/live_server.py`、`app.py`、任何已有 `tests/*.py`、`.gitignore`、`README.md`）。另有模型正在拆 `mahjong/state.py`，协调者正在拆 `mahjong/dead_ledger.py`，**文件边界零重叠**。
3. 严禁 git 写操作；严禁加载 ONNX/解码视频/跑 1x/占用 `outputs/pkg_live/_cpu_slot/MAIN.lock`。
4. 拆前源码只从 `git show 01beb4a912049ce15b4aada227742c7432bff83f:mahjong/live.py` 读到系统临时目录用于对照，不写入仓库、不提交备份。

## 1. 目标模块划分（依赖单向无环）

```
live_sim.py / live_records_io.py / live_analysis.py  ←  live.py（纯门面 re-export）
```

- `live_sim.py`：模拟事件生成与文档构造。
  - 常量：`SIM_EVENT_NOTE`, `SIM_DOC_NOTE`, `SIM_MODE`, `DOC_MODE`, `SYNC_MODE`, `MAX_SIM_TURNS`, `PUBLIC_RECORD_ACTIONS`
  - 函数：`_shape_score`, `_discard_bias`, `_choose_discard`, `_base_tiles`, `generate_simulated_events`（含内部 `nonlocal seq`，整函数原样搬移）, `build_simulated_document`, `build_replay_document`
- `live_records_io.py`：出牌记录构造与 CSV/JSON 序列化。
  - 函数/常量：`_is_simulated_event`, `build_discard_records`, `CSV_HEADERS`, `discard_records_csv_bytes`, `discard_records_json_bytes`
- `live_analysis.py`：启发式分析、危险牌/向听提示与会话视图。
  - 函数/类：`_tile_group`, `_is_terminal_or_honor`, `_tenpai_hint`, `_player_tags`, `_danger_tiles`, `_rebuild_rivers`, `_meld_dict`, `analyze_state`, `class LiveAnalysisSession`
- `live.py`（门面）：逐字 re-export 上述全部 30 个顶层符号（含所有下划线私有符号与 `LiveAnalysisSession`），保证 `from mahjong.live import LiveAnalysisSession, SIM_MODE, ...`（`live_records.py:24`、`live_server.py:158`、`app.py:45` 的既有导入）身份 `is` 不变；不写 `def`/`class` 实现体。

**逐字搬移纪律**：所有函数体、签名、默认值、注释原样搬走，不重写逻辑；各子模块顶部补齐自身实际使用的 import（复制自原 `live.py`），不新增全局状态或反向导入 `live.py`。

## 2. 等价性验收（写进守卫测试与报告）
1. `tests/test_live_arch_guards.py`：
   - 从拆前提交 `01beb4a` 取 `live.py` 的 AST，收集全部顶层函数/类/常量；
   - 断言门面 `mahjong.live.<name> is <owner_module>.<name>` 对**每一个**符号成立；
   - 断言门面 AST 中 `FunctionDef`/`ClassDef` 数量为 0，子模块无 `from .live import`；
   - 对拆前全部函数与类做归一化 `ast.dump(..., include_attributes=False)` 逐字比对（0 差异）。
2. 代表性 API 等价（临时目录/纯内存，不碰用户游戏数据）：`build_simulated_document` / `build_replay_document`(固定 seed) / `build_discard_records` / `discard_records_csv_bytes` / `discard_records_json_bytes` / `analyze_state` / `LiveAnalysisSession`（`state_at`, `analysis_at`, `full_records`）在拆前 bak 模块与新模块输出逐位一致。
3. 回归测试全过：
   ```bash
   .venv/Scripts/python.exe -X utf8 -m pytest -q \
     tests/test_live_arch_guards.py tests/test_live.py tests/test_project.py
   ```
   （另建议跑 `tests/test_game_io.py`、`tests/test_replay.py`、`tests/test_rt_arch_records.py`。）

## 3. 报告要求（`docs/并行重构E_LIVE_arch实时仿真层拆分_20261228.md`）
拆分前后行数、每个新模块职责与符号清单、依赖方向、守卫与等价性证据、代表性 API 对照结果、回归测试通过数、有无行为差异（必须为「无」）、后续「改哪里」速查表。

完成后简短回报：新建文件、各模块行数、回归通过数、等价性结论、遗留风险。
