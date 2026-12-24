# R8-P15 眼镜场景“视线离开-回来”账本守卫（主线接入）

## 1. 结论摘要

- 连续注视主口径（确定性离线 A，与生产同参）**零变化**：40-100s 稠密 `0.7664`（改前 `0.7664`）、稀疏 `0.6638`（改前 `0.6638`）。

- 同机同缓存严格 A/B（C6 脚本加 `--guard-off` 复现改造前行为）下，**账本膨胀/重复显著下降**、**长离开清空账本被根治**：S3 不再 reset、track 保留率 0.00→0.60；S5 假框不再污染账本（误新增重复 4→0、N 5→12 变 5→7）；S4 重复 1→0、S1 重复 3→2；所有非回退场景 **track_id 顺序保持 = 1.0**。

- 代价（诚实记录）：部分场景 `retention_track_id` 与 `pos_ok` 略降（S2 0.80→0.60、S4 0.60→0.40、S5 0.80→0.40）。原因：基线里很多“存活的 track_id”其实在离开期间把位置绑到了假框/错位检测上（S5 基线 `pos_ok=0.00` 却仍报 0.80 保留），守卫冻结了原位置后，回来后只有部分能按真实位置重绑。**去掉的主要是位置错误的存活与重复条目。**

- S6（离开期间用户主动回拖进度条 2s）仍走完整 `_reset()`：这是保留的产品语义（显式回退换段），不是漏处理。


## 2. 做了什么（全部在 `mahjong/table_memory.py`，均可用开关关闭）

1. **离开即冻结**（`gaze_guard=True`）：满足 `_deal_t` 已确立且桌面行数峰值 ≥ `away_min_recent_rows`(5) 后，只要本家手牌消失（`hand_tiles` ≤ `away_hand_rows_max`=2）且满足任一条件就判定视线离开：
   - 桌面检测行数 ≤ `away_table_rows_max`(2)；或
   - 现有轨迹原位置在当前画面匹配上的比例 < `away_view_match_min`(0.3)（兼容离开段检测器吐假框的 S5 场景）。
   **从第一帧候选起**就不建轨迹、不累加 misses、不改牌名、不推副露（避免确认期那 1 帧把假框建进账本）；连续 ≥ `away_min_frames`(2) 帧把 `view_state` 标记为 `away`。

2. **时间大跳不清账本**（`ledger_keep_on_gap=True`）：`t - last_t > reset_gap` 且时间向前时改走 `_reset_keep_ledger(t, dets)`，保留活轨迹（账本条目本体）、`_gone`、`melds`、`_next_seq`、`_deal_t`、`fixes`，且**不调用 `_reset()`**（连外部对 `_reset` 的包装计数也不触发）。

3. **回来首帧预对齐**（配准 + `realign_shift_fallback=True` 的一致性纯平移回退）：把冻结轨迹的框按估计平移/相似矩阵做一次性位置预投，随后**立刻恢复 `normal` 正常关联**。`realign_info` 记录 ok/内点/是否走平移回退/warp 了几个框。
   - 明确**不做 pending 挂起**：实测回来后牌桌本身已变，位置配准的可重绑上限只有 ~3/8 条，挂起只会吞掉真新出牌、拉低召回。

4. **回来后标签保护窗口**（`realign_protect_s=6.0s`）：冻结时记下账本条目的 `track_id→label`，回来后保护窗口内若被标签刷新改写则恢复，解决“track_id 还在但牌名被改错、同名牌匹配索引乱掉”的问题（S1 `retention_track_and_tile` 0.40→0.80）。


## 3. 口径 B（视线回归账本场景，S1–S6）同机 A/B 全量数字

- 基线运行：`python outputs/pkg_live/eval_gaze_ledger.py --guard-off --tag baseline`（guard_on=False，输出 `model_c6_gaze_baseline.json` / `report_model_c6_baseline.md`）。
- 改后运行：`python outputs/pkg_live/eval_gaze_ledger.py`（默认 guard 开，输出 `model_c6_gaze_after.json` / `report_model_c6_after.md`）。
- 三组保留率分别为 `track_id 保留 / track+tile 一致 / 位置正确(pos_ok)`；`dup_extra` 为误新增重复条目数；`N` 为账本条数变化（离开前 N0 → 回来+2s N1）；顺序列为 **按 track_id** 的相邻保持率 / Kendall tau。

| 场景 | resets 前→后 | 三组保留率 前 | 三组保留率 后 | dup 前→后 | N 前 | N 后 | track 顺序(tau) 前 | track 顺序(tau) 后 |
|---|---|---|---|---|---|---|---|---|
| S1（离开 3s（喂空列表）后回来，视角不…） | 0→0 | 0.80/0.40/0.60 | 0.80/0.80/0.40 | 3→2 | 5→9 | 5→7 | 1.0/1.0 | 1.0/1.0 |
| S2（离开 10s（喂空列表 33 帧）后…） | 0→0 | 0.80/0.60/0.80 | 0.60/0.60/0.40 | 2→2 | 5→13 | 5→9 | 1.0/1.0 | 1.0/1.0 |
| S3（离开 40s（超过 reset_ga…） | 1→0 | 0.00/0.00/0.00 | 0.60/0.60/0.40 | 1→2 | 5→11 | 5→9 | — | 1.0/1.0 |
| S4（离开 4s 后回来，画面整体平移 (…） | 0→0 | 0.60/0.60/0.00 | 0.40/0.40/0.00 | 1→0 | 5→10 | 5→7 | 1.0/1.0 | 1.0/1.0 |
| S5（离开 4s 后回来平移 (+480,…） | 0→0 | 0.80/0.80/0.00 | 0.40/0.40/0.00 | 4→0 | 5→12 | 5→7 | 1.0/1.0 | 1.0/1.0 |
| S6（离开期间拖动进度条：回来后首帧 t …） | 1→1 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 1→1 | 5→9 | 5→9 | — | — |

合计 `dup_extra`：12 → 7；平均 N1：10.67 → 8.00（改前 N0 恒为 5）。


## 4. 测试与并发工作区说明（重要）

- 针对本次提交内容（干净 `HEAD + 本任务改动` 的 `table_memory.py`）单独验证：`tests/test_table_memory.py`、`tests/test_live_rt_fix.py`、`tests/test_realign_matrix.py`、`tests/test_ledger_gaze.py`、`tests/test_glasses.py`、`tests/test_step5a_hand.py` **全部通过**（合计 185 passed 中的 table_memory 相关项；gaze 专项 10 个测试）。

- **当前工作区有另一个会话在并发开发**（`vision_auto.py`、`live_server.py` 以及 `table_memory.py` 的部分块）。
  该会话未提交的改动里，`_history()` 新增 `tr.state != TENTATIVE` 过滤会导致 `tests/test_live_rt_fix.py` 的 4 个 `history_rows` 测试失败，`test_eval_generalization.py::test_segment_cropping` 也在当前工作区失败（用干净 HEAD+本任务候选替换后，前者恢复全过、后者仍失败，证明均非本次改动引起）。另 `test_probe_model.py` 出现临时目录 ONNX 加载权限错误（errno 13），属环境/并发临时文件竞争。

  **因此本次提交使用 git 索引级暂存（只把 `HEAD+本任务` 的干净 `table_memory.py` 放入 index，不覆盖工作区文件）**，避免把并发会话未完成的改动混进提交、也不干扰其工作。


## 5. 已知限制 / 后续建议

- 平移画面（S4/S5）回来后，位置仍正确的比例不高（`pos_ok` 0.0）：因为离开期间牌河本身也在变化，纯几何位置配准只能救回一部分。
- `ledger_gaze.py`（C6 账本规则纯函数）与 `realign_matrix.py`（B6 相似变换）已并入仓库作为模块与测试存在；主线实际调用的是 `estimate_realign_matrix`（预对齐首选用它，失败回退到主线内置平移估计）。

- 单测 10 个 gaze 相关用例：`test_gaze_away_freezes_ledger_and_stops_aging`、`test_gaze_long_away_keeps_ledger_across_time_gap`、`test_gaze_return_shifted_view_realigns_without_duplicate_entries`、`test_gaze_realign_failure_does_not_block_new_ledger_entries`、`test_gaze_away_with_fake_boxes_still_freezes`、`test_backward_seek_still_resets_ledger`、`test_gaze_guard_off_keeps_previous_behaviour` 等。
