# M1 死牌账本整合报告与视图准入 A/B（主会话，2026-12-25）

## 1. 结论摘要

M1（模型 A）交付的 `DeadLedger` **作为通用「只增不删」数据结构是合格的**（12 单测通过、`update` 均耗 <1ms、内部四不变与 `user_fix` 通道完整），但**不能直接吃原始检测行、也不能原样替换生产牌河历史**：

| 方案（40-100 稠密全量快照口径，GT 仅中间出牌区） | P | R | Top1 | 逆序对 inv |
|---|---:|---:|---:|---:|
| 生产基线 `baseline_frames`（`mm=8`） | **0.7402** | **0.8104** | 0.9397 | 86 |
| M1 原始 `DeadLedger` 直喂原始行（M1 报告实测） | 0.3613 | 0.3945 | — | 0 |
| 槽位 sticky 牌名 + exit_s=4s 复活迟滞（最佳） | 0.23–0.35 | 0.37–0.47 | — | 10–40 |
| 槽位 follow + enter_min_n=2（不隐藏 occluded，mp=42） | 0.7692 | 0.7951 | — | **11** |
| `max_misses` 由 8 收紧到 3 | 0.7904 | 0.8073 | 0.9496 | 79 |
| **采纳：生产链路不变 + 视图出口隐藏 `occluded` 态行（`MAHJONG_DEAD_LEDGER_VIEW=1`）** | **0.7688** | **0.8135** | **0.9466** | 81 |

**采纳方案三缓存完整指标（无状态纯函数 `filter_dead_history_rows(hide_occluded=True)`）：**

| 缓存 | 基线 P | 过滤后 P | 基线 R | 过滤后 R | 基线 Top1 | 过滤后 Top1 |
|---|---:|---:|---:|---:|---:|---:|
| 40-100 稠密 | 0.7402 | **0.7688 (+2.86pp)** | 0.8104 | **0.8135 (+0.31pp)** | 0.9397 | **0.9466** |
| 40-100 稀疏 | 0.6235 | **0.6795 (+5.60pp)** | 0.6483 | **0.6483 (0.00pp)** | 0.8689 | **0.8760** |
| 280-320 留出（未参与选参外的重拟合，仅最终核对） | 0.8132 | **0.8202 (+0.70pp)** | 0.8605 | 0.8488 (-1.17pp，74→73/86) | 0.9867 | 0.9865 |

根因解释：`TableMemory` 的 `track_state == 'occluded'` 表示轨迹正在连续漏检、框位置靠外推/缓存维持。此前把 39 个稠密全量快照的 `history_rows` 按 `track_state` 拆解发现：`stable` 行 **103 对 9 错（92% 对）**，而 `occluded` 行 **1 对 11 错（92% 错）**。`_drop_stale_occluded_history(max_misses=8)` 要等到 `misses > 8` 才摘除，中间约 2~3 秒里这些错位行一直在「未归属」和牌池扣除里充当假死牌。隐藏它们只在**出口视图与牌池扣除**层生效，不修改 `TableMemory` 内部追踪/投票/锁名，一旦重新观测到立刻恢复显示（`MAHJONG_DEAD_LEDGER_VIEW=0` 可一键回退旧行为）。

## 2. 已排除的方向（负面结果，后续不要重走）

1. **早期幽灵一旦入帐永不删 = 占位灾难**：早期按钮灯/边缘框/错位框占住位置与 4 张副本名额，还会按 45px 匹配「先抢 GT」把后续真牌挤成 FP。因此「只增不删」的前提是**入帐源本身极准**——当前原始检测远未到此水平，而生产 `TableMemory` 的确认+stale 淘汰机制本身比纯增量账本可靠。
2. **牌名 sticky（一旦显示永不再改）必崩 P**：错名一次永久挂住，稠密 P 跌到 0.22–0.66。玩家「同一位置牌名会变」主要是追踪绑到了别的轨迹/位置漂移，不是简单的显示防抖能解决的。
3. **外层退出迟滞（`exit_s>0`）外挂复活生产已淘汰行会掉 P**：生产内部已有 misses 淘汰，外面再保留 1~4s 只会保留死位置幽灵。
4. **全局收紧匹配 `gate`（0.36/0.38）是场景过拟合**：40-100 提升明显，但 280-320 留出 P 从 0.8132 跌到 0.7303/0.7674，`v3_all` 从 0.8557 跌到 0.7938/0.8247，**坚决不改全局 `gate`**。
5. **单独禁掉 `strong_refresh` 会掉 P**（P 0.7402→0.7095~0.7374）：`strong_refresh` 纠错的收益大于误改，不能一刀切禁。

## 3. 代码改动与清理

- `mahjong/dead_ledger.py`：
  - 保留 M1 `DeadLedger` 与 `DeadLedgerConfig`；
  - 修复 `_admission_debug` 的 `top_obs` 引用了循环泄漏变量 `named_obs` 的 bug（现按候选随 `admit_ids` 传入各自的 `top_obs`）；
  - 移除主会话此前未验证、无 `motion` 补偿且无单测的实验类 `TrackedDeadLedger` / `TrackedDeadLedgerConfig`（离线网格稠密 P 仅 0.28，属废弃实验）；
  - 新增 `filter_dead_history_rows(hist_rows, *, hide_occluded=True, hide_unnamed=True) -> list[dict]` 纯函数。
- `mahjong/live_server.py`：`res["table_history"]` 在 `_drop_stale_occluded_history` 之后接入 `filter_dead_history_rows`，环境变量 `MAHJONG_DEAD_LEDGER_VIEW` 默认 `'1'`，`=0` 回退。
- `tests/test_dead_ledger.py`：新增 3 例（跨候选 `top_obs` 不串号、`filter_dead_history_rows` 过滤与不修改原对象、env 开关语义），`15 passed`。

## 4. 复现脚本

- `outputs/pkg_live/main_view_extract.py`：缓存带完整轨迹字段的每帧 `history_rows` 到 `main_view_cands.pkl`（带 `SANITY OK` 断言）。
- `outputs/pkg_live/main_max_misses_sweep.py`：在不可变逐帧轨迹快照上扫 `max_misses` 与 `hide_occluded`，自检 `mm=8` 与 `L.baseline_frames` 完全一致。
- `outputs/pkg_live/main_view_policy_ab.py` / `main_view_admit_test.py`：迟滞槽位与分级准入负面/权衡数据。
