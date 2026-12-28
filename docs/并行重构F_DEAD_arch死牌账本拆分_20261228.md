# 并行重构 F（DEAD_arch）：`dead_ledger.py` 按模型/引擎等价拆分（2026-12-28）

> 原则：**只搬代码，不改逻辑**。原 `mahjong/dead_ledger.py`（596 行）拆为 2 个单一职责子模块 + 1 个纯门面；所有既有导入路径、符号身份、视图过滤行为与 `DeadLedger` 四不变契约保持不变。

## 1. 拆分前后

| 项 | 拆分前 | 拆分后 |
|---|---:|---:|
| `mahjong/dead_ledger.py` | **596 行**（4 类 + 11 顶层函数 + 9 个导入可见名） | **35 行**（纯门面，0 个 `def`/`class`） |
| 子模块 | — | 2 个文件，共 **593 行** |

| 模块 | 行数 | 职责 | 承载符号 |
|---|---:|---|---|
| `mahjong/dead_ledger_models.py` | 105 | 死牌账本领域模型与几何/投票权重纯函数 | `_NO_NAME`, `DeadLedgerConfig`, `_Candidate`, `_DeadRow`, `_center`, `_dist`, `_box_w`, `_row_vote_weight` |
| `mahjong/dead_ledger_engine.py` | 488 | 增量死牌账本引擎 + 牌河视图准入过滤 | `DeadLedger`, `filter_dead_history_rows`, `dedup_near_history_rows` |
| `mahjong/dead_ledger.py`（门面） | 35 | re-export 全部 11 个原有定义 + 全部 9 个导入可见名（含 `math`, `warp_box` 等） | 全部上述符号 |

## 2. 依赖方向（单向无环）

```
dead_ledger_models.py（仅标准库）← dead_ledger_engine.py（+ table_memory.warp_box / table_regions.meld_zone_of_box）
                                ← dead_ledger.py（纯门面 re-export）
                                ← live_server.py（既有 from .dead_ledger import filter_dead_history_rows）
```

- 子模块顶层无 `from .dead_ledger import`，无循环依赖；门面同时 re-export 原模块所有导入可见名，避免任何 `dead_ledger.math` / `dead_ledger.warp_box` 之类访问方式变化。
- `DeadLedger` 的「不改名、不删除、不换序、不被副本上限顶掉」四不变与 `user_fix` 唯一人工通道完全未动。

## 3. 等价性守卫与回归结果

新增 `tests/test_dead_arch_guards.py`（4 项）：
1. 从拆分前提交 `01beb4a912049ce15b4aada227742c7432bff83f` 取 `dead_ledger.py` AST，逐一断言拆前全部定义与导入可见名在门面存在且 `getattr(DL, n) is getattr(owner, n)`。
2. 门面 AST 中 `FunctionDef`/`ClassDef` 数量为 0，子模块无反向 `from .dead_ledger import`。
3. 拆前全部函数与类归一化 `ast.dump(..., include_attributes=False)` 逐字一致（0 差异）。
4. 冒烟：`live_server.filter_dead_history_rows is dead_ledger.filter_dead_history_rows`、`filter_dead_history_rows` 隐藏 occluded/未命名行、`dedup_near_history_rows` 25px 极近去重、`DeadLedger.snapshot()` 空账本。

回归测试命令与结果：

```bash
.venv/Scripts/python.exe -X utf8 -m pytest -q \
  tests/test_dead_arch_guards.py tests/test_dead_slot_default_off.py \
  tests/test_river_ledger.py tests/test_strict_causal_river.py \
  tests/test_rt_arch_records.py tests/test_rt_arch_sync.py
# 41 passed
```

> 说明：并行期间模型 D/E 正在编辑 `state.py` / `live.py`，故本路回归不含 `test_project.py`（它会编译全仓 py 文件）；待三路交付后统一跑全量回归。

## 4. 后续定位/扩展速查

| 需求 | 去改哪个文件 |
|---|---|
| 死牌账本配置字段、候选/死牌数据结构、几何与投票权重 | `mahjong/dead_ledger_models.py` |
| `DeadLedger.update` 增量差集、入帐/确认/用户修正、snapshot/river_rows/stats | `mahjong/dead_ledger_engine.py` |
| `filter_dead_history_rows` / `dedup_near_history_rows` 视图准入过滤 | `mahjong/dead_ledger_engine.py` |
| 仅兼容旧导入路径 | `mahjong/dead_ledger.py`（只加 re-export，不写实现） |
