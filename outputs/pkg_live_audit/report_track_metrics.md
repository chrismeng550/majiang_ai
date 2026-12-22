# 动态视频 track 级指标与错误环节分解（离线只读分析）

> 零 ONNX 推理、零核心代码改动。输入仅为既有 `bench_*.json` 的 `results_dump` 与 `labels_v3.jsonl`。

> 生成脚本：`outputs/pkg_live_audit/analyze_track_metrics.py`（纯函数库 `track_metrics_lib.py`）。


## 1. 口径说明

- **GT**：与 `bench_dynamic.py::_load_gt` 一致——排除 `zone=="我手牌"`、`tile in ("","未知")`；45px 最近邻、一对一。
- **去重快照**：每个 `gt_t_ms` 只取时间最近的 1 个 `results_dump` 帧，`|dt|<=0.45s`（与 A1 `analyze_dynamic_errors.py` 同口径）。
- **track_switches**：相邻结果帧（间隔≤1.8s）用 `(cx,cy)` 45px 一对一最近邻追踪同一实体，`first_t(ft)` 变化 >0.05s 记 1 次。
- **wrong_merges**：轨迹身份 `(ft, tile)` 在同一帧解释两个相距 >45px 或牌名不同的 GT；或相邻帧同一 `(ft,tile)` 中心位移≤45px（非移动）却换成另一相距 >45px 的 GT。冷启动多牌共享 `ft`，故用 `(ft,tile)` 而非单 `ft` 作身份。
- **duplicate_events**：相邻帧同一位置（≤45px）同牌名以更新的 `ft` 再次出现且 `ft` 增量≤1.5s（同一物理牌被重复计为新牌）。
- **occlusion_recovery**：GT 实体（按 45px 位置追踪）在标注帧消失后重现，是否恢复到原 `ft` 与原牌名；分子/分母。
- **confirm_latency**：GT 首次出现 → 该位置行稳定（`hits>=2 且 src 非空`）的墙钟差；仅统计 8s 内稳定者。备用口径 `unc==False` 见脚本输出，不在 CSV 列内。
- **error_stage 互斥优先级**：`detection_miss`（未配对到任何预测框）> `dt_or_alignment`（`dt>0.2s`）> `stale_lock_or_track`（`det==GT` 但牌名错，或 `ft` 年龄≥4s 且沿用检测标签）> `crop_or_cls`（位置配对成功但 `tile!=GT` 且 `det!=GT`）> `owner_or_state`（牌名对但归属待确认/状态异常）。`ratio` 分母为该段**错例总数**，不含正确行。
- 说明：动态回放帧间隔约 0.4–1.5s，GT 取最近帧常带来 `dt>0.2s`，故 `dt_or_alignment` 含“采样对齐”成分，不等同于模型错误。

## 2. 跳过项

- `bench_baseline.json` 的 40-100s 段无 `results_dump`（baseline 为早期基准，未产出逐帧快照）→ 跳过全部 track 指标
- `bench_baseline.json` 的 280-320s 段无 `results_dump`（baseline 为早期基准，未产出逐帧快照）→ 跳过全部 track 指标

## 3. 四份基准 track 指标对比

| tag | 段 | track_switches | wrong_merges | duplicate_events | occlusion 恢复 | 确认延迟 p50/p90 (s) | GT Top1 / 召回 |
|---|---|---:|---:|---:|---:|---:|---:|
| p0b | 40-100s | 9 | 86 | 0 | 3/17 (0.1765) | 2.366 / 7.589 | 0.586 / 0.585 |
| p0b | 280-320s | 7 | 1 | 0 | 2/2 (1.0) | 0.625 / 2.797 | 0.543 / 0.623 |
| p1_turn | 40-100s | 4 | 41 | 0 | 7/15 (0.4667) | 1.644 / 7.417 | 0.609 / 0.498 |
| p1_turn | 280-320s | 8 | 0 | 0 | 4/7 (0.5714) | 0.016 / 7.213 | 0.695 / 0.488 |
| p2_live | 40-100s | 10 | 114 | 0 | 6/14 (0.4286) | 1.01 / 2.751 | 0.641 / 0.577 |
| p2_live | 280-320s | 16 | 2 | 0 | 1/3 (0.3333) | 0.016 / 2.891 | 0.677 / 0.586 |

## 4. 错误环节分解（占错例比例）

| tag | 段 | 错例数 | detection_miss | crop_or_cls | stale_lock_or_track | dt_or_alignment | owner_or_state |
|---|---|---:|---:|---:|---:|---:|---:|
| p0b | 40-100s | 258 | 109 (0.4225) | 11 (0.0426) | 19 (0.0736) | 91 (0.3527) | 28 (0.1085) |
| p0b | 280-320s | 70 | 26 (0.3714) | 6 (0.0857) | 4 (0.0571) | 17 (0.2429) | 17 (0.2429) |
| p1_turn | 40-100s | 265 | 134 (0.5057) | 10 (0.0377) | 9 (0.034) | 83 (0.3132) | 29 (0.1094) |
| p1_turn | 280-320s | 76 | 38 (0.5) | 3 (0.0395) | 7 (0.0921) | 7 (0.0921) | 21 (0.2763) |
| p2_live | 40-100s | 303 | 128 (0.4224) | 24 (0.0792) | 10 (0.033) | 120 (0.396) | 21 (0.0693) |
| p2_live | 280-320s | 77 | 33 (0.4286) | 13 (0.1688) | 2 (0.026) | 18 (0.2338) | 11 (0.1429) |

## 5. Top 错例（按互斥环节归因，含牌名对但状态/对齐错）

### p0b · 40-100s

| GT | 输出 tile | 当前 det | 环节 | 次数 |
|---|---|---|---|---:|
| 发财 | 发财 | 发财 | dt_or_alignment | 8 |
| 西风 | 南风 | 南风 | dt_or_alignment | 7 |
| 北风 | 西风 | 北风 | dt_or_alignment | 6 |
| 西风 | 西风 | 西风 | dt_or_alignment | 5 |
| 1条 | 1条 | 1条 | dt_or_alignment | 5 |

### p0b · 280-320s

| GT | 输出 tile | 当前 det | 环节 | 次数 |
|---|---|---|---|---:|
| 9筒 | 9筒 | 9筒 | owner_or_state | 3 |
| 5万 | 红中 | 5万 | stale_lock_or_track | 2 |
| 西风 | 西风 | 北风 | owner_or_state | 2 |
| 9条 | 9条 | 7筒 | owner_or_state | 2 |
| 9万 | 6万 | 7筒 | crop_or_cls | 2 |
| 红中 | 红中 | 红中 | owner_or_state | 2 |

### p1_turn · 40-100s

| GT | 输出 tile | 当前 det | 环节 | 次数 |
|---|---|---|---|---:|
| 西风 | 西风 | 西风 | owner_or_state | 8 |
| 发财 | 发财 | 发财 | dt_or_alignment | 7 |
| 白板 | 白板 | 白板 | dt_or_alignment | 7 |
| 发财 | 发财 | 发财 | owner_or_state | 6 |

### p1_turn · 280-320s

| GT | 输出 tile | 当前 det | 环节 | 次数 |
|---|---|---|---|---:|
| 红中 | 红中 | 红中 | owner_or_state | 4 |
| 9筒 | 9筒 | 9筒 | owner_or_state | 4 |
| 5万 | 北风 | 5万 | stale_lock_or_track | 2 |
| 9条 | 9条 | 7筒 | owner_or_state | 2 |
| 9万 | 9万 | 6万 | owner_or_state | 2 |
| 北风 | 红中 | 北风 | stale_lock_or_track | 2 |

### p2_live · 40-100s

| GT | 输出 tile | 当前 det | 环节 | 次数 |
|---|---|---|---|---:|
| 北风 | 北风 | 北风 | dt_or_alignment | 9 |
| 1条 | 1条 | 1条 | dt_or_alignment | 8 |
| 白板 | 白板 | 白板 | dt_or_alignment | 7 |
| 西风 | 西风 | 西风 | dt_or_alignment | 6 |

### p2_live · 280-320s

| GT | 输出 tile | 当前 det | 环节 | 次数 |
|---|---|---|---|---:|
| 9条 | 9条 | 9条 | owner_or_state | 3 |
| 西风 | 西风 | 南风 | owner_or_state | 2 |
| 9条 | 北风 | 1万 | crop_or_cls | 2 |
| 红中 | 红中 | 红中 | owner_or_state | 2 |
| 北风 | 9万 | 北风 | stale_lock_or_track | 2 |

### 代表性 track 事件案例（p2_live）

- **40-100s** ft 切换：t=79.188 发财 ft 67.391→78.282; t=83.735 西风 ft 75.547→51.907; t=85.563 西风 ft 72.828→59.172; t=85.563 北风 ft 69.203→72.828
- **40-100s** 错误合并：{"t": 81.016, "ft": 79.19, "gt": [{"tile": "白板", "cx": 477.0, "cy": 335.0}, {"tile": "白板", "cx": 426.0, "cy": 372.0}, {"tile": "白板", "cx": 419.0, "cy": 300.0}]}; {"t": 81.922, "ft": 79.19, "gt": [{"tile": "白板", "cx": 473.0, "cy": 330.0}, {"tile": "白板", "cx": 436.0, "cy": 369.0}, {"tile": "白板", "cx": 419.0, "cy": 300.0}]}; {"t": 83.735, "ft": 79.19, "gt": [{"tile": "白板", "cx": 482.0, "cy": 326.0}, {"tile": "白板", "cx": 420.0, "cy": 367.0}, {"tile": "白板", "cx": 422.0, "cy": 300.0}]}
- **40-100s** 遮挡恢复：t=69.268 西风 ok=True ft 59.172→59.172; t=69.768 1筒 ok=False ft 40.0→69.203; t=72.0 发财 ok=True ft 67.391→67.391
- **280-320s** ft 切换：t=294.547 南风 ft 280.3→293.641; t=295.469 北风 ft 286.375→280.0; t=295.469 9筒 ft 290.0→280.0; t=295.469 红中 ft 292.735→286.375
- **280-320s** 错误合并：{"t": 300.016, "ft": 286.38, "gt": [{"tile": "红中", "cx": 926.0, "cy": 376.0}, {"tile": "9条", "cx": 818.0, "cy": 369.0}]}; {"t": 311.813, "ft": 280.0, "gt_from": "9条", "gt_to": "发财"}
- **280-320s** 遮挡恢复：t=311.0 9万 ok=False ft 291.829→292.735; t=311.95 红中 ok=False ft 292.735→310.891; t=311.95 9万 ok=True ft 283.641→283.641

## 6. 结论：动态瓶颈分布与 P0→P2 变化

### 40-100s

- **检测瓶颈** `detection_miss`：42.2% → 42.2%；
  **分类/裁剪** `crop_or_cls`：4.3% → 7.9%；
  **跟踪/锁死** `stale_lock_or_track`：7.4% → 3.3%；
  **状态机** `owner_or_state`：10.8% → 6.9%；
  **采样对齐** `dt_or_alignment`：35.3% → 39.6%。
- 确认延迟 p50：2.366s → 1.01s；p90：7.589s → 2.751s。
- `track_switches` 9→10、`wrong_merges` 86→114；
  遮挡恢复 3/17 → 6/14。
- GT 行数 261→341、正确 87→136（P2 快照帧更密，绝对数不可直接当准确率比；比例见第 3 节）。

### 280-320s

- **检测瓶颈** `detection_miss`：37.1% → 42.9%；
  **分类/裁剪** `crop_or_cls`：8.6% → 16.9%；
  **跟踪/锁死** `stale_lock_or_track`：5.7% → 2.6%；
  **状态机** `owner_or_state`：24.3% → 14.3%；
  **采样对齐** `dt_or_alignment`：24.3% → 23.4%。
- 确认延迟 p50：0.625s → 0.016s；p90：2.797s → 2.891s。
- `track_switches` 7→16、`wrong_merges` 1→2；
  遮挡恢复 2/2 → 1/3。
- GT 行数 70→97、正确 27→43（P2 快照帧更密，绝对数不可直接当准确率比；比例见第 3 节）。

- 判定：P2 的主要收益在**状态机/归属确定率**与**帧率滞后**；检测漏检仍是最大单一错误来源，
  密集牌堆的身份交换（`track_switches`）与重叠牌的裁剪/分类错误仍是跟踪与分类层的残余瓶颈。
- 口径限制：280–320s 仅 7 个标注帧，Top1 与环节占比单次波动较大；`wrong_merges` 同帧白板副露簇会计入多条身份碰撞，需结合案例解读。

## 7. bench_dynamic.py 改动冒烟（只读核对）

- 文件：`bench_track_smoke.json`，tag=`track_smoke`，段数=1。
- 注意：该 10s 段冷启动滞后较大，`gt_frames_hit=0`（未命中任何标注帧），因此 track 指标全为 0/null；
  冒烟只用于验证**新字段存在、旧字段语义与集合不变**，不用于评价指标有效性。
- `[40.0, 50.0]`：含 `track_metrics` = {"track_switches": 0, "wrong_merges": 0, "duplicate_events": 0, "confirm_latency_p50": null, "confirm_latency_p90": null}；per_class 类数=0。
  旧字段仍在：True；
  顶层段键数=35（相对旧基准仅多 1 个 `track_metrics`）。
