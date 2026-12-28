# 并行重构 G（TABLE_arch）：`mahjong/table_memory.py` 牌桌记忆核心拆分

> 日期：2026-12-28 · 基线：`01beb4a912049ce15b4aada227742c7432bff83f` · 性质：**纯等价重构，无行为差异**

## 1. 拆分前后行数

| 文件 | 拆前 | 拆后 | 说明 |
| --- | ---: | ---: | --- |
| `mahjong/table_memory.py` | 2205 | 1210 | 保留主类 6 个 STAY 方法 + 原导入 re-export + 新 Mixin 组装 |
| `mahjong/tm_init.py` | — | 496 | 新增 `TableMemoryInitMixin` |
| `mahjong/tm_live_flags.py` | — | 131 | 新增 `TableMemoryLiveFlagsMixin` |
| `mahjong/tm_hand_lock.py` | — | 341 | 新增 `HandStabilizer` / `HandLock` 独立模块 |
| `tests/test_table_arch_guards.py` | — | 184 | 新增等价性护栏 |

合计新增 1168 行（不含护栏与本报告），主类减少 995 行；被搬移的方法与类均按源码原文逐字切片，未重写任何逻辑。

## 2. 新模块职责与方法清单

### `mahjong/tm_init.py` — `TableMemoryInitMixin`（18–496 行）
职责：参数装配、状态复位、学习库查询与用户纠正恢复。

- `__init__`（原 96–409）：全部构造参数与环境变量门控，逐字搬移
- `_reset`（原 418–455）：整桌复位
- `_reset_keep_ledger`（原 457–489）：保留账本的内部状态复位
- `_call_lookup`（原 531–554）：兼容旧两参数回调的学习库查询
- `_apply_saved`（原 556–593）：套用学习库纠正记录
- `_restore`（原 595–610）：按 bbox / tile 恢复纠正
- `_restore_by_tile`（原 612–618）：身份转移后按牌名恢复纠正

依赖导入（与原模块同源，保证身份一致）：`os`、`threading`、`typing(Any, Callable, Mapping, Optional, Sequence)`、`.capabilities(env_flag_truthy, env_release_hits)`、`.tm_geometry(_size)`、`.tm_models(ZONES, TileTrack)`。

### `mahjong/tm_live_flags.py` — `TableMemoryLiveFlagsMixin`（15–131 行）
职责：锁定就绪判定与实时标志解析。

- `_lock_ready`（原 680–703）
- `_is_duplicate_detection`（原 706–730）
- `_resolve_live_flags`（原 732–794）

依赖导入：`typing(Any, Mapping, Sequence)`、`.tm_geometry(_area, tile_distance)`、`.tm_models(TENTATIVE, TileTrack)`。

### `mahjong/tm_hand_lock.py`（14–341 行）
职责：本家手牌稳定器与手牌锁定，两个独立类整体搬移（含段注释）。

- `HandStabilizer`（原 1878–1972）：`__init__ / reset / _result / _accept / update`
- `HandLock`（原 1979–2205）：`__init__ / reset / _locked_result / _contradicts / update / apply_discard / apply_draw / apply_meld / summary`

依赖导入：`threading`、`collections.Counter`、`typing(Any, Mapping, Optional, Sequence)`。
`table_memory.py` 以 `from .tm_hand_lock import HandLock, HandStabilizer` re-export，身份 `is` 保持不变。

## 3. MRO 顺序

```
TableMemory
  -> TableMemoryStateMixin
  -> TableMemoryTurnMixin
  -> TableMemoryMeldsMixin
  -> TableMemoryHistoryMixin
  -> TableMemoryUserMixin
  -> TableMemoryLabelsMixin
  -> TableMemoryTransferMixin
  -> TableMemoryStaleMixin
  -> TableMemoryInitMixin       # 新增，追加到原 8 个 Mixin 之后
  -> TableMemoryLiveFlagsMixin  # 新增，追加末尾
  -> object
```

原 8 个 Mixin 相对顺序完全未变；新方法名与既有 Mixin 无交集，MRO 解析顺序不变；`TableMemory.__dict__` 中每个方法仅定义一次。

## 4. 6 个 STAY 方法为何必须保留

`tests/test_main_arch_tm_labels.py / _stale.py / _transfer.py / _user.py` 的 `STAY` 联合名单锁定 `update`、`_decide`、`_observe`、`_chain`、`_new_track`、`_prune_duplicates` 必须留在 `TableMemory.__dict__`。其中 `update` 是逐帧跟踪主入口，`_decide` 是归属/轮转/碰撞/副露判定中枢，`_observe` 是单条轨迹证据更新，`_chain` 为牌河顺序源，`_new_track` 建账本条目，`_prune_duplicates` 合并重复轨迹——它们共同构成跟踪主链，被 4 个既有守卫文件逐项断言。本次均一字不动留在主类。

## 5. 守卫与等价性证据

`tests/test_table_arch_guards.py` 通过 `git show 01beb4a912049ce15b4aada227742c7432bff83f:mahjong/table_memory.py` 读取拆前源码（只读，不写仓库），归一化 AST 后断言：

1. 6 个 STAY 方法仍在 `TableMemory.__dict__`，归一化 AST 与拆前逐字一致；
2. 10 个搬移方法（`__init__` + 9 个）的归一化 AST 与拆前逐字一致，且 MRO 解析到的函数对象分别归属于 `TableMemoryInitMixin` / `TableMemoryLiveFlagsMixin`；
3. `HandStabilizer` / `HandLock` 类 AST 与拆前逐字一致，且跨模块 `is` 身份一致；
4. 拆前 48 个顶层符号（含 `TileTrack`、`ZONES`、`TENTATIVE`、`ACTIVE`、`OCCLUDED`、`warp_box`、`estimate_motion` 等全部导入可见名）在 `mahjong.table_memory` 全部存在且对象身份一致；
5. 原 8 个 Mixin MRO 顺序不变、新 Mixin 追加末尾、整条 MRO 无重复定义；
6. 行为冒烟：`TableMemory()` 初始化并 `update` 4 帧、`HandLock()` / `HandStabilizer()` 实例化与 `summary` / `reset`。

## 6. 回归测试通过数

指定命令（含新护栏）全部通过：**124 passed / 0 failed**：

```bash
.venv/Scripts/python.exe -X utf8 -m pytest -q \
  tests/test_table_arch_guards.py \
  tests/test_main_arch_tm_labels.py tests/test_main_arch_tm_stale.py \
  tests/test_main_arch_tm_transfer.py tests/test_main_arch_tm_user.py \
  tests/test_table_memory.py tests/test_memory_v2.py tests/test_project.py
```

扩展验证：
- 其余 4 个 `test_main_arch_tm_*.py` + `test_river_ledger.py` / `test_strict_causal_river.py` / `test_strict_lock_v2.py` / `test_rt_arch_records.py`：**54 passed**。
- 全量引用 `table_memory` 的 46 个测试文件：**508 passed, 3 failed**；3 个失败均为既有环境缺失（`test_ml_r9/r10/r11_*` 的快照脚本硬编码读取 `D:\AI-Projects\mahjong_ai_v1\outputs\pkg_live\cache_dyn_40_100_s3_v5.pkl`，与本次拆分无关）。

## 7. 行为差异

**无。** 所有搬移内容逐字切片，依赖从同源模块导入；外部导入路径、MRO 解析结果与跨模块对象身份均保持等价。

## 8. 后续速查表

| 要改什么 | 去哪个文件 |
| --- | --- |
| 构造参数、环境变量开关、`_reset` / `_reset_keep_ledger` | `mahjong/tm_init.py` |
| 学习库查询、纠正恢复 `_call_lookup` / `_apply_saved` / `_restore*` | `mahjong/tm_init.py` |
| 锁定就绪 `_lock_ready`、重复框、假歧义/碰撞解除 | `mahjong/tm_live_flags.py` |
| 本家手牌稳定器 / 手牌锁定 | `mahjong/tm_hand_lock.py` |
| 逐帧主链 `update` / `_decide` / `_observe` / `_chain` / `_new_track` / `_prune_duplicates` | `mahjong/table_memory.py`（不可搬出） |
| 状态/轮转/副露/历史/用户/标签/转移/陈旧 | 既有 `tm_state` / `tm_turn` / `tm_melds` / `tm_history` / `tm_user` / `tm_labels` / `tm_transfer` / `tm_stale` |
| 等价性与 MRO 守卫 | `tests/test_table_arch_guards.py` |
