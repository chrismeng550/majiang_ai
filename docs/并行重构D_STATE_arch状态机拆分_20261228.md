# 并行重构 D（STATE_arch）：`mahjong/state.py` 等价拆分报告（2026-12-28）

> 基线提交：`01beb4a912049ce15b4aada227742c7432bff83f`
> Python：`.venv\Scripts\python.exe -X utf8`
> 性质：**纯等价重构**，仅搬移代码，不重写任何逻辑。

## 1. 拆分前后行数

| 文件 | 拆分前 | 拆分后 | 说明 |
| --- | ---: | ---: | --- |
| `mahjong/state.py` | 695 | 17 | 仅 `GameState` 组装类 + `MELD_HAND_COST`/`GameState` re-export，类体 0 方法 |
| `mahjong/state_core.py` | — | 274 | `GameStateCoreMixin`（16 方法）+ `MELD_HAND_COST` |
| `mahjong/state_events.py` | — | 218 | `GameStateEventsMixin`（8 方法） |
| `mahjong/state_claims.py` | — | 221 | `GameStateClaimsMixin`（6 方法） |
| 合计（4 个模块） | 695 | 730 | 增量 35 行全部为模块头、docstring 与按需 import |
| `tests/test_state_arch_guards.py` | — | 260 | 新增等价性守卫测试 |

原 `state.py` 的 30 个方法按行区间逐字剪切搬移，方法体、签名、默认值、异常文本与注释均保持原样；各 Mixin 只从原 import 列表按需复制自身实际使用的符号（原文件中未使用的 `Counter`、`CLAIM_ACTIONS`、`CONCEALED_ACTIONS` 未复制），未新增任何全局状态。

## 2. 各 Mixin 职责与方法清单

### `state_core.py` / `GameStateCoreMixin`（16 方法 + 常量）
职责：状态初始化与重置、座位轮转、公开/已识别牌张视图、数量守恒校验、警告与严格模式、快照与事件流构造。

- 常量：`MELD_HAND_COST`（`chi=2, peng=2, ming_gang=3, an_gang=4, bu_gang=1`，含原注释）
- 初始化/重置：`__init__`, `reset`
- 座位与轮转：`next_player`, `previous_player`
- 牌张视图（property）：`public_tiles`, `visible_tiles`, `identified_tiles`, `wall_remaining`
- 守恒校验：`conservation_report`, `assert_conserved`
- 警告与严格模式：`_warn`, `_fatal`, `_soft`
- 快照与构造：`snapshot`, `from_events`, `__repr__`

### `state_events.py` / `GameStateEventsMixin`（8 方法）
职责：事件重放与单条应用（校验/回滚/历史记录）、动作分发、摸打与牌河弃牌定位。

- 事件应用：`apply_events`, `apply_event`
- 各动作实现：`_apply_event`, `_check_turn`, `_apply_draw`, `_apply_discard`, `_remove_river_tile`, `_claim_river_tile`

### `state_claims.py` / `GameStateClaimsMixin`（6 方法）
职责：鸣牌、各类杠、补花与胡牌结算；`MELD_HAND_COST` 由 `state_core` 导入。

- `_apply_claim`, `_apply_an_gang`, `_apply_bu_gang`, `_apply_legacy_gang`, `_apply_flower`, `_apply_win`

### `state.py`（门面）
`class GameState(GameStateCoreMixin, GameStateEventsMixin, GameStateClaimsMixin)`，类体仅 docstring；re-export `MELD_HAND_COST` 与 `GameState`（`__all__ = ["GameState", "MELD_HAND_COST"]`）。

## 3. MRO 与依赖方向

```
state.py (GameState)
  ├── .state_core.GameStateCoreMixin
  ├── .state_events.GameStateEventsMixin
  └── .state_claims.GameStateClaimsMixin
        └── 仅 state_claims -> state_core（MELD_HAND_COST）
```

MRO：`GameState -> GameStateCoreMixin -> GameStateEventsMixin -> GameStateClaimsMixin -> object`。三 Mixin 方法集互不相交，无 `super()` 调用、无循环依赖、无任何 Mixin 反向 import `state`。

## 4. 守卫与等价性证据

`tests/test_state_arch_guards.py` 以 `git show 01beb4a912049ce15b4aada227742c7432bff83f:mahjong/state.py` 为基线（仅落系统临时目录，不写入仓库），共 8 项断言测试：

1. `test_baseline_has_30_methods_and_constant`：拆前 `GameState` 恰有 30 方法，与预期归属清单完全吻合。
2. `test_mro_contains_three_mixins_in_order`：MRO 顺序精确匹配。
3. `test_facade_class_body_has_no_method_definitions`：`state.py` 中 `GameState` 类体除 docstring 外无方法定义、无常量定义。
4. `test_all_30_methods_match_baseline_ast_and_expected_owner`：逐一沿 `GameState.__mro__` 解析 30 个方法（property 取 `fget`，classmethod 取 `__func__`），核对 owner 恰为预期 Mixin，并断言 `ast.dump(node, include_attributes=False)` 与拆前**逐字一致**。
5. `test_meld_hand_cost_identity_and_ast`：`MELD_HAND_COST` AST 与拆前一致，且 `state.MELD_HAND_COST is state_core.MELD_HAND_COST is state_claims.MELD_HAND_COST`。
6. `test_cross_module_symbol_identity`：`mahjong.state.GameState is mahjong.GameState is mahjong.game_io.GameState is mahjong.replay.GameState`。
7. `test_no_mixin_imports_facade`：三个 Mixin 均无对门面 `state` 的 import。
8. `test_runtime_snapshot_equivalence`：把拆前 `state.py` 动态加载到系统临时目录，以 10 条覆盖 draw/discard/chi/flower/an_gang/dianpao 的事件流分别重放，断言 `snapshot()`、`history`、`conservation_report()`、`repr()` 完全一致。

## 5. 回归测试

必需命令（5 个文件均存在，无删减）：
```
.venv/Scripts/python.exe -X utf8 -m pytest -q \
  tests/test_state_arch_guards.py tests/test_state.py tests/test_game_io.py \
  tests/test_replay.py tests/test_project.py
```
结果：**70 passed**（守卫 8 + 既有 62）。

附加建议测试（`tests/test_events.py`、`tests/test_rules.py`、`tests/test_rt_arch_records.py`）合并运行：
**141 passed, 0 failed**。

## 6. 行为差异

**无。** 30 个方法 AST 逐字一致、常量与模块符号身份一致、事件重放运行期结果一致。

## 7. 后续「改哪里」速查表

| 要改什么 | 去哪个文件 |
| --- | --- |
| 初始化参数、重置字段、座位/轮转、牌张视图、守恒口径、`snapshot`/`from_events` | `mahjong/state_core.py` |
| `MELD_HAND_COST` 各动作暗手消耗数 | `mahjong/state_core.py` |
| 警告/严格模式 `_warn`/`_fatal`/`_soft` | `mahjong/state_core.py` |
| 事件排序/确认过滤/校验/回滚/历史记录、`_apply_event` 分派 | `mahjong/state_events.py` |
| 摸牌、出牌、牌河移除、鸣牌来源定位 | `mahjong/state_events.py` |
| 吃/碰/明杠、暗杠、补杠、旧版 `gang`、补花、胡牌结算 | `mahjong/state_claims.py` |
| 调整 Mixin 组合顺序或新增全局导出 | `mahjong/state.py` |
| 校验拆分等价性 | `tests/test_state_arch_guards.py` |

> 说明：`mahjong/__init__.py`、`game_io.py`、`replay.py`、`live.py` 等外部导入路径均无需变更；若新增方法，须同步更新守卫测试中的 `EXPECTED_OWNERS` 与基线断言。
