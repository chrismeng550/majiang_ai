# DS R9 勘误附记：R6/R7 dense 0-grab"间隔配额"归因表述更正

> 2027-01-02 DS 第九轮任务②。不改历史产物（append-only 附记）；引用 R6/R7 结论时以本附记与
> RT R8 报告（docs/交付报告/RT_20270102_0955.md §2）为准。

## 更正内容

| 位置 | 原表述 | 更正 |
|---|---|---|
| `r6_dense_reconcile_verdict.json` r5_zero_grab_lag.口径 | "0-grab 主因为相邻事件已占用 2.0s 全局间隔配额（PLAY_DENSE_MIN_INTERVAL）" | **表述作废**：triggered 事件的 0-grab 不可能由间隔配额造成 |
| `r7_dense_reconcile_verdict.json` 三方数字对齐解释.DS_R5 | "4 事件 0-grab（MIN_INTERVAL 配额占用，非 lag 拒绝）" | 同上；0-grab 成因=跟随帧滞后记账（锚点错位）+轮间 CPU 波动的偶发，非三类 break 机制 |
| R6/R7 交付报告对应行 | "0-grab 主因间隔配额" | 同上 |

## 复核依据（两层）

1. **代码逻辑（live_server.py:1487-1493，本轮回读核实）**：dense 触发条件链中
   `run_t - last_play_dense_t >= PLAY_DENSE_MIN_INTERVAL`（配额）位于
   `_has_new_discard_track(res, run_t)`（nd 判定）**之前**——配额未过时短路，
   nd 根本不被调用，事件不会被记为 triggered（RT 探针 dense_triggered 只在
   nd 返回 True 时记，rt_e2e_beat_probe.py:237-241）。故
   **nd=True ⇒ 配额已过**：间隔配额在逻辑上就不可能造成"已触发"事件的 0-grab。
   配额归因只适用于**未触发**事件（连触发都没发生的帧）。
2. **RT R8 实测（两遍全段逐 gap 打点）**：63 事件×2 档=126 档全 attempted+ok，
   0-grab=0、seek_fail=0、lag_break=0；事件间隔最小 2.09/2.11s 全部 ≥2.0s 配额；
   R7 的 9 个 0-grab（含归因"间隔配额"的 252.89）在 R8 两遍中同窗事件全部
   grabbed=2——**间隔配额归因被实测否定**（RT R8 报告 §2 表格逐行）。

## 保留正确的部分

- R5/R6/R7 的"lag 均低于 2.3 预算线"实测数字本身正确（lag 拒绝确实没发生）；
  错在把"不是 lag"直接归因到"就是配额"——二选一不成立，第三选项（锚点记账
  错位+轮间波动）才是实测结论。
- 三层计量口径（gap档位≥aux尝试≥grabbed）与档位归属对账方法不受影响。

## 对 DS 数字的影响

- DS R6"0-grab 主因间隔配额"→ 更正为"0-grab=锚点记账错位+轮间波动偶发"；
- R5 的 4 个 0-grab 事件与 8 触发数：跨轮运行变异，归因表述同步作废；
- 判据数字（aux_total=grabs+residual、档位对齐、零未来帧违规）全部不受影响。
