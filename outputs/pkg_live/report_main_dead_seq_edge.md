# 主模型第二轮工作：未归属顺序规则澄清 + 端边死牌增量账本适配器

## 1. 做了什么
1. **`mahjong/glasses.py` 未归属列表顺序与身份透出**（环境变量 `MAHJONG_UNOWNED_SEQ_ORDER` 默认 `1`，设 `0` 完全回退旧行为）：
   - 旧逻辑：把 `rivers` 中的 auto 项和 `pending` 项合并后按 `(t, seq)` 排序，且 `pending` 项的 `seq` 一律硬编码为 `0`，`ordered` 项没有 `track_id`（实测旧列表里 `pending` 外的条目 `track_id=None`）。
   - 新逻辑：直接按 `table_history`（账本 `seq`）原顺序构建 `unowned` 项，每条带上真实 `track_id` 与 `seq`，不再产生 `seq=0` 伪键，顺序只随 `table_history` 的原顺序变化。
2. **`mahjong/edge_link/server.py` 新增 `FilteredHistoryLedgerAdapter`**（已从 `mahjong.edge_link` 导出）：
   - 包装 `TableMemory` 的死牌视图（`filter_dead_history_rows(hide_occluded=True)` + `apply_fp_filter`），不再把未过滤的原始 `history_rows()` 直接推给眼镜端；
   - 按 `ledger_id = track_id` 维护上次快照与本次视图的真实差集，输出标准增量 `{version, added, claimed, updated_ids, removed_ids}`；**死牌没变时返回全空增量，`BoxWorker` 据此发送 `noop`**；
   - `external_memory=True`（默认）时只读已更新的 memory，不重复驱动 `memory.update`；也可设 `False` 独立回放。

## 2. 验证数字（如实区分“有改善”与“持平”）
- 单测：新增 `tests/test_unowned_seq_order.py`（3 项，含回退）、`tests/test_edge_link_dead_adapter.py`（4 项，含 `BoxWorker` 无变化发 `noop` 联调）。
- **同一份 1x 原始快照的公平对比**（用 45px 位置身份算 HUD 闪烁，排除 `track_id=None` 干扰）：
  - 4 轮共 120 次相邻帧切换：旧 `(t,seq)` 排序的 removed/renamed/order_inversions = **54 / 11 / 1**，新 seq 排序 = **54 / 11 / 1** —— 在 1x 这段 `first_t` 与 `seq` 高度一致的片段上，**位置闪烁本身持平**（没有把闪烁夸大成改善）；
  - 真正变化是：`ordered` 现在每条都带稳定 `track_id` 与 `seq`，按 `track_id` 对齐时有身份可追踪（旧列表缺 `track_id`），供下游 HUD 渲染与端边增量同步直接复用。
- 端边增量效果：旧适配器每次送整份快照 diff，而当前新适配器在无变化帧输出全空 delta（单测 `test_box_worker_emits_noop_when_ledger_unchanged` 已证）。
