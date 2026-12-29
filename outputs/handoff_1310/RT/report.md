# RT 第十轮报告（2026-12-29）：稳定器复验 + 纯显示墓碑

执行模型 RT。基线 HEAD `22e2997`。**未做任何 git 写操作；未读留出段 `cache_dyn_280_320.pkl`；未改预设（`cpu_river_fast_rel_preset_env` 保持 `MAHJONG_RIVER_STABILIZER=0`）；两个新开关均保持默认关。**

## 结论（先说）

- **① 稳定器在 R12 预设下仍伤准确率，不建议进预设**：配对均值 dP **-19.18pp** / dR -11.21pp / dTop1 -19.62pp（sd 5.7/8.4/5.0，4 对配对）；blink 只从 13.0 ± 4.0 降到 8.0 ± 1.0（-5 次，-38%），代价过大。
- **③ 纯显示墓碑真机门禁未过（反而变差）**：blink 配对均值 d_blinks **+23.0 ± 4.3**（14.5 ± 2.5 → 37.5 ± 3.5），churn removed +22.0 ± 5.4、order_inversions 11.0 ± 2.0 → 96.0 ± 6.0。机制：灰显行被 `eval_frames` 的 45px 匹配当作预测行，且 `table_history` 末端视图的顺序（`view_assemble` 按 seq 排序）被灰显行按插入顺序打乱，order_inversions 暴增。**不建议接入**，开关保持默认关。
- **测试**：`test_display_tombstone.py` 4 passed；全量 pytest **1616 passed, 3 skipped, 1 failed**（`test_edge_link.py::test_14_script_cli_smoke_mock` 子进程超时，全量并行下 flaky，单跑 1 passed）。

## 1. 阶段①：稳定器复验（2 臂 4 趟 + warmup，60–100s）

`ab_stab_1x.py`：rel_r12（生产现状，预设 `MAHJONG_RIVER_STABILIZER=0`）vs rel_r12_stab（+`MAHJONG_RIVER_STABILIZER=1`），持 `RT.lock`，`subprocess.run` + timeout，聚合先读已落盘 JSON。blink 口径：从 pass JSON 的 `frames` 按 `track_id` 逐帧算，tid 消失 ≥0.45s 又出现记 1 次。

| 趟 | 臂 | P | R | Top1 | lag | n_raw | churn [rem, ren, inv] | blinks |
|---|---|---|---|---|---|---|---|---|
| 0（warmup） | rel_r12 | — | — | — | — | — | — | 20 |
| 1 | rel_r12_stab | — | — | — | — | — | — | 9 |
| 2 | rel_r12 | — | — | — | — | — | — | 9 |
| 3 | rel_r12_stab | — | — | — | — | — | — | 7 |
| 4 | rel_r12 | — | — | — | — | — | — | 17 |

同臂均值 ± sd（干净轮，剔除 warmup）：

| 臂 | P | R | Top1 | lag_mean | n_raw | removed | renamed | order_inv | blink | banner_new | river_unique_ids |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rel_r12 | 0.6250 ± 0.0536 | 0.5015 ± 0.0734 | 0.6986 ± 0.0504 | 0.7695 ± 0.0625 | 79.5 ± 1.5 | 38.5 ± 0.5 | 7.0 ± 5.0 | 19.0 ± 4.0 | 13.0 ± 4.0 | 33.5 ± 0.5 | 33.5 ± 0.5 |
| rel_r12_stab | 0.4360 ± 0.0236 | 0.3980 ± 0.0310 | 0.5055 ± 0.0096 | 0.8650 ± 0.0620 | 79.5 ± 1.5 | 33.5 ± 4.5 | 5.0 ± 2.0 | 19.0 ± 5.0 | 8.0 ± 1.0 | 22.5 ± 3.5 | 22.5 ± 3.5 |

配对均值（4 对，dedup_gt m45）：**dP -19.18 ± 5.69 / dR -11.21 ± 8.36 / dTop1 -19.62 ± 4.95**（raw_gt 一致）。判定：**仍伤 P/R（远超噪声），blink 下降 -38% 不足以抵偿**——稳定器的 slot_id 恒定顺序会把已消失的牌冻结在旧位置，GT 快照里已无该牌时计 FP、位置错位计 FN；预设保持 `MAHJONG_RIVER_STABILIZER=0`。

## 2. 阶段③：纯显示墓碑（新文件，默认关）

`mahjong/display_tombstone.py`：`DisplayTombstone` 只在 `table_history` 末端视图给消失 ≥0.45s 且 <ttl（默认 3.0s）的行加灰显占位（`display_ghost=True`，牌名/框/seq 冻结），零 TableMemory 交互、零牌名回填。`live_server.py` `_apply_river_tail_view` 末端按 `MAHJONG_DISPLAY_TOMBSTONE`（默认 0）调用；`flags.py` 登记。单测 4 例全过（开关关逐字返回输入；gap 后灰显、超 ttl 删除；重现刷新计时）。

真机 2 臂 4 趟 + warmup（`ab_tomb_1x.py`，blink 门禁）：

| 趟 | 臂 | P | R | Top1 | lag | n_raw | churn [rem, ren, inv] | blinks |
|---|---|---|---|---|---|---|---|---|
| 0（warmup） | rel_r12 | — | — | — | — | — | — | — |
| 1 | rel_r12_tomb | — | — | — | — | — | — | — |
| 2 | rel_r12 | — | — | — | — | — | — | — |
| 3 | rel_r12_tomb | — | — | — | — | — | — | — |
| 4 | rel_r12 | — | — | — | — | — | — | — |

同臂均值 ± sd（干净轮）：

| 臂 | P | R | Top1 | lag_mean | n_raw | removed | renamed | order_inv | blink | river_unique_ids |
|---|---|---|---|---|---|---|---|---|---|---|
| rel_r12 | 0.6539 ± 0.0614 | 0.5627 ± 0.0826 | 0.7470 ± 0.0614 | 0.8825 ± 0.2165 | 75.0 ± 7.0 | 39.0 ± 5.0 | 6.5 ± 2.5 | 11.0 ± 2.0 | 14.5 ± 2.5 | 30.0 ± 2.0 |
| rel_r12_tomb | 0.6246 ± 0.0388 | 0.6431 ± 0.0204 | 0.7897 ± 0.0397 | 0.8320 ± 0.0960 | 78.0 ± 4.0 | 61.0 ± 2.0 | 11.0 ± 7.0 | 96.0 ± 6.0 | 37.5 ± 3.5 | 30.5 ± 1.5 |

blink 门禁（4 对配对）：**d_blinks +23.0 ± 4.30、d_removed +22.0 ± 5.39** —— 判定**未过**。机制：灰显行没有 `seq` 排序保护（`_emit` 才赋 slot_id 顺序），视图末端追加的灰显行在 `view_assemble` 排序后插到错误位置，order_inversions 从 11 暴增到 96；且灰显行被 45px 匹配当作真实预测行，消失位置无 GT 时计 FP、removed 事件随之增加。**不建议接入**，`MAHJONG_DISPLAY_TOMBSTONE` 保持默认关。

## 3. 全量测试

`./.venv/Scripts/python.exe -X utf8 -m pytest tests/ -q -p no:cacheprovider --basetemp=/tmp/rt1310_full`：**1616 passed, 3 skipped, 1 failed**（420.17s）。唯一失败 `tests/test_edge_link.py::test_14_script_cli_smoke_mock`（subprocess.TimeoutExpired，全量并行下 flaky），单跑 1 passed。

## 4. 交付与合规

- 未提交、未推送（主线统一提交）；未读留出段；未改预设；未碰 `MAHJONG_DEAD_SLOT_LEDGER` / `RIVER_DISPLAY_HOLD` / 检测调度 / R14 / dead_tile_rebind。
- 证据：`outputs/handoff_1310/RT/ab_stab_1x.py`、`ab_stab_1x/pass_*.json`、`ab_stab_1x_summary.json`、`ab_tomb_1x.py`、`ab_tomb_1x/pass_*.json`、`ab_tomb_1x_summary.json`。
- 结论：身份层已达标（`river_label_flip_tids` 两轮均为 0），闪烁的根因在视图层单帧漏检剔除；稳定器与纯显示墓碑两条视图层路线均以真机数据否决（稳定器伤 P/R、墓碑伤顺序与 blink）。后续若继续，应在 `RiverHistoryStabilizer` 的 exit_grace（1.8s）与 `_drop_stale_occluded_history` 之间协调（先桥接后剔除），而非再加视图层灰显。
