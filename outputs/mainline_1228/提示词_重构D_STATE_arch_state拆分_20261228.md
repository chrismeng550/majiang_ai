# 重构任务 D（STATE_arch）：等价拆分 `mahjong/state.py`（695 行）

> 项目根：`D:\ai\majiang_ai`；Python：`.venv\Scripts\python.exe -X utf8`。
> **纯等价重构**：把 30 方法的 `GameState` 按职责拆成 Mixin 模块，严禁改变任何现阶段逻辑、行为、异常、MRO 语义与外部导入路径。

## 0. 硬边界
1. 只允许新建/修改：
   - 新建 `mahjong/state_core.py`、`mahjong/state_events.py`、`mahjong/state_claims.py`（如需更细可新建 `mahjong/state_*.py`）；
   - 修改 `mahjong/state.py` 仅作为 `GameState` 组装类 + re-export `MELD_HAND_COST` / `GameState`（不留任何被搬走的方法体）；
   - 新建 `tests/test_state_arch_guards.py` 与 `docs/并行重构D_STATE_arch状态机拆分_20261228.md`。
2. 严禁修改任何其他现有文件（尤其 `mahjong/live.py`、`mahjong/dead_ledger.py`、`mahjong/game_io.py`、`mahjong/replay.py`、`mahjong/__init__.py`、`app.py`、任何已有 `tests/*.py`、`.gitignore`、`README.md`）。另有模型正在拆 `mahjong/live.py`，协调者正在拆 `mahjong/dead_ledger.py`，**文件边界零重叠**。
3. 严禁 git 写操作；严禁加载 ONNX/解码视频/跑 1x/占用 `outputs/pkg_live/_cpu_slot/MAIN.lock`。
4. 拆前源码只从 `git show 01beb4a912049ce15b4aada227742c7432bff83f:mahjong/state.py` 读到系统临时目录用于对照，不写入仓库、不提交备份。

## 1. 目标模块划分（`state.py` 无 `super()`，Mixin 无循环依赖）

```
state_core.py / state_events.py / state_claims.py  ←  state.py（GameState 组装 + re-export）
```

- `state_core.py`（`GameStateCoreMixin`）：常量 `MELD_HAND_COST`；方法 `__init__`, `reset`, `next_player`, `previous_player`, `public_tiles`, `visible_tiles`, `identified_tiles`, `wall_remaining`, `conservation_report`, `assert_conserved`, `_warn`, `_fatal`, `_soft`, `snapshot`, `from_events`, `__repr__`。
- `state_events.py`（`GameStateEventsMixin`）：方法 `apply_events`, `apply_event`, `_apply_event`, `_check_turn`, `_apply_draw`, `_apply_discard`, `_remove_river_tile`, `_claim_river_tile`。
- `state_claims.py`（`GameStateClaimsMixin`）：方法 `_apply_claim`, `_apply_an_gang`, `_apply_bu_gang`, `_apply_legacy_gang`, `_apply_flower`, `_apply_win`。
- `state.py`：定义 `class GameState(GameStateCoreMixin, GameStateEventsMixin, GameStateClaimsMixin):`，带简短类 docstring 说明组合顺序；re-export `MELD_HAND_COST` 与 `GameState`，保证 `mahjong.state.GameState`、`mahjong.GameState`、`mahjong.game_io.GameState`、`mahjong.replay.GameState` 仍是同一对象。

**逐字搬移纪律**：每个方法体连同注释、签名、默认值原样搬到对应 Mixin，不重写逻辑；各 Mixin 文件顶端补齐自身实际使用的 import（从原 `state.py` 的 import 列表中按需复制），不新增任何全局状态。

## 2. 等价性验收（写进守卫测试与报告）
1. `tests/test_state_arch_guards.py`：
   - 从拆前提交 `01beb4a` 取 `state.py` 的 AST，收集 `GameState` 全部 30 个方法与 `MELD_HAND_COST` 常量；
   - 断言拆后 `GameState.__mro__` 包含三个新 Mixin，且每个方法在 MRO 中解析到的函数对象与拆前对应方法**归一化 AST 逐字一致**（`ast.dump(..., include_attributes=False)`）；
   - 断言按方法名找到的 owner 恰是预期 Mixin，`state.py` 中 `GameState` 类体除了 docstring 外无方法定义；
   - 断言 `mahjong.state.GameState is mahjong.GameState is mahjong.game_io.GameState is mahjong.replay.GameState`，`mahjong.state.MELD_HAND_COST` 与拆前一致。
2. 回归测试全过：
   ```bash
   .venv/Scripts/python.exe -X utf8 -m pytest -q \
     tests/test_state_arch_guards.py tests/test_state.py tests/test_game_io.py \
     tests/test_replay.py tests/test_project.py
   ```
   （若某个测试文件不存在则从命令中去掉并在报告注明；另建议跑 `tests/test_events.py`、`tests/test_rules.py`、`tests/test_rt_arch_records.py`。）

## 3. 报告要求（`docs/并行重构D_STATE_arch状态机拆分_20261228.md`）
拆分前后行数、每个 Mixin 职责与方法清单、MRO 与依赖方向、守卫与等价性证据、回归测试通过数、有无行为差异（必须为「无」）、后续「改哪里」速查表。

完成后简短回报：新建文件、各模块行数、回归通过数、等价性结论、遗留风险。
