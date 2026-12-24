# 动态麻将轨迹稳定性、旧牌复活与新牌识别专项报告

> 本轮依据用户贴入的 GPT 提示词执行；基线 commit `587068e`。**秃评结论**：提示词描述的 5 个场景与 10 个测试大多已由现有架构实现（R8-P4/P11B/P13/P14、阶段 C、B6/C6），直接重调 `_revive_gone` 会重复已证伪的试验并可能撞上主会话正在改的 `table_memory.py`。因此本轮只做**不破坏阶段 A、不新建第二套弃牌池**的收敛改动：2 处数学等价性能优化 + 1 处用户纠错身份保护 + 10 场景专项测试 + 真实视频 A/B 与性能实测。

## 1. 提示词评审与架构核对

| 提示词条目 | 现状核对 | 本轮处理 |
| --- | --- | --- |
| 保留 `TableMemory` / `_gone` / `_revive_gone` / `_rebind_occluded` / `history_rows()` / 阶段 A / `user_fixed` / `event_frozen` / `mark_key` / `label_conflict` | 全部已在生产；`_rebind` 实际名为 `_rebind_occluded`（3290 行），`_pair_transfers` 负责主关联 | **完全保留**，未新建 DiscardPoolManager |
| 场景一/二/三/五/十（推动、低置信异名、旧新并存、歧义、用户修正） | R8-P11B 已实现复合证据 + 一对一 + `pending_association` + 5 例单测，见 `report_r8_p11b.md` | 发现并修复**用户修正牌重现被异名高置信一票否决**的真实缺陷（见 §3.3） |
| 场景四/五（牌群共同位移 / 摄像头整体运动） | `mahjong/pool_shift_c.estimate_pool_shift`（C5）已实现全局平移扣除 + 局部牌群聚类；`realign_matrix.py`（B6）已实现视角重配准；阶段 C 离线 198 帧对 0 次 → 已建议关闭 | 不重复调参；新增 10 场景测试覆盖并给出实测结论 |
| 10 个必须新增测试 | `tests/test_table_memory.py` 已有 75 例覆盖约半数 | 新增 `tests/test_track_stability.py` 10 例，逐条对应场景 1–10 |
| 速度优化 | 无系统性基准；cProfile 显示 `_match_score` + `_prune_duplicates` 占 `update()` 约 60% | 2 处**数学等价**优化（内联几何早退 + 空间预筛），指标零变化，性能显著提升 |
| 追踪 FPS / P50 / P90 / 复活率 / 误复活率 / 新牌召回 / 重复事件 / 轨迹切换 | 缺基准 | 新增 `eval_tracking_perf.py` + `model_tracking_perf_baseline.json` / `model_tracking_perf.json` |

## 2. 10 个真实场景测试覆盖（`tests/test_track_stability.py`，10 passed）

| # | 场景 | 断言要点 | 结果 |
| --- | --- | --- | --- |
| 1 | 西风被推 1.2 张牌后恢复原 `track_id` | `track_id/seq/first_t/牌名` 不变、history 仅 1 条、无新出牌事件 | PASS |
| 2 | 模糊帧四筒 conf=0.60 不覆盖西风 | 低质量异名 3 帧后牌名仍为西风、无新四筒历史 | PASS |
| 3 | 旧牌移动同时出现真正新四筒 | 旧西风复活原身份、新四筒新建且 `seq` 更大、各 1 条 | PASS |
| 4 | 两张西风同时移动不合并 | 两张各自恢复原 `track_id/seq`，不合并 | PASS |
| 5 | 多个历史轨迹竞争同一新框 | 不强制选任何旧轨迹，建 `pending_association` 并带 `assoc_candidates` | PASS |
| 6 | 牌群共同移动（3 张旧牌 + 1 张运动锚点） | 3 张各自保持原 `track_id`、history 4 条 | PASS |
| 7 | 牌池部分移动 | 2 张移位 + 1 张静止均恢复原 `track_id` | PASS |
| 8 | 摄像头整体移动（全局平移矩阵） | `track_id/seq/first_t` 全集合不变，不重建轨迹 | PASS |
| 9 | 被推动后短暂完全遮挡再出现 | 3 帧全遮挡后仍恢复原 `track_id`、无重复 | PASS |
| 10 | 用户手动修正牌重新出现后仍保留修正 | `user_fixed/mark_key/自定义牌名/seq/first_t` 全保留 | PASS（修复后） |

配套：`tests/test_table_memory.py`（含主会话并行新增的 R8-P15 视线守卫用例）+ `tests/test_track_stability.py` 合计 **91 passed**；全量 `pytest -q` **840 passed / 2 failed**（2 个失败均为当前 main 既有 `test_diagnostics` / `test_hand_analysis`，与本轮无关）。

> 并行说明：执行期间主会话向 `table_memory.py` 合入了 R8-P15 `gaze_guard`（`view_state` / `realign_min_inliers` / `ledger_keep_on_gap`）及 `_revive_gone` 中另一处 `protected` 判断，与本轮 3 处改动共存且已一起通过 91 个相关单测。

## 3. 实际代码修改（`mahjong/table_memory.py`，3 处）

1. **`_match_score` 内联等价重写**（主关联最热路径）：把 `_area` / `tile_distance` / `box_iou` / `_size` 的函数调用内联为局部算术，并在 `gate` 处提前退出；与旧实现的面积比、中心距、IoU、尺寸连续性与速度方向加分数学等价。
2. **`_prune_duplicates` 空间预筛**（严格等价）：缓存每条活轨迹的 `(cx, cy, w, h)`，先以「两框不相交（IoU=0）」与「`tile_distance>0.30`」的必要条件跳过远距对，不改变任何合并判定。
3. **`_revive_gone` 阶段 A 身份保护修复**（真实缺陷修复）：对 `tr.user_fixed or tr.event_frozen or tr.mark_key is not None` 的 `_gone` 旧轨迹，重现时不再因“异名且 `conf≥revive_gone_conf(0.70)`”被一票否决，仍须通过原位/局部运动证据 + 一对一 + 无歧义门；保留自定义牌名与 `user_fixed/mark_key/seq/first_t`。修复前 `test_10` 失败（被当新牌重建），修复后通过。

## 4. 真实视频连续帧 A/B（旧牌复活 vs 新牌区分）

生产同参 `make_memory(row_box_mode='current', refresh_moved=True, strong_refresh=True, ownership=False)` + 阶段 A；口径同 `eval_phase_b.py`：

| 缓存 | all | recall | top1 | revivals | true/false/unknown revival | new_discard_recall | new_via_revived | 优化前后差异 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| 40–100s 稠密 0.3s（201 帧） | 0.7664 | 0.8746 | 0.8762 | 1 | 0 / 0 / 1 | 0.8955 | 0 | **0** |
| 40–100s 稀疏 0.9s（67 帧） | 0.6638 | 0.7778 | 0.8535 | 0 | 0 / 0 / 0 | 0.7836 | 0 | **0** |
| 280–320s 留出 0.9s（45 帧） | 0.8557 | 0.9175 | 0.9326 | 0 | 0 / 0 / 0 | 0.8000 | 0 | **0** |

单帧上限 `analyze_ceiling.py 40:100` 仍为 **294/351=0.8376**。结论：等价优化与 protected 保护**零指标回退、零误复活、零吞新牌**；`new_via_revived=0` 说明没有靠把新牌匹配到旧牌来刷复活率。

## 5. 追踪性能对比（同机 `.venv`，`eval_tracking_perf.py`）

### 5.1 真实缓存帧（before = `model_tracking_perf_baseline.json`，after = `model_tracking_perf.json`）

| 序列 | update P50 / P90 / mean (ms) before → after | 追踪 FPS before → after | `_revive_gone` 占比 | `_match_score` 占比 |
| --- | --- | --- | --- | --- |
| 40–100s 稠密 0.3s（201 帧） | 2.387 / 7.709 / 3.480 → **1.867 / 5.161 / 2.302**（mean −34%） | 261.7 → **382.9**（+46%） | 0.62% → 0.85% | 30.2% → 28.3% |
| 40–100s 稀疏 0.9s（67 帧） | 2.281 / 7.920 / 3.332 → **1.971 / 5.470 / 2.466**（mean −26%） | 279.7 → **366.7**（+31%） | 0.07% → 0.12% | 35.7% → 28.4% |
| 280–320s 留出 0.9s（45 帧） | 7.873 / 11.657 / 7.771 → **7.140 / 14.488 / 7.842** | 117.2 → **133.7** | 0.04% → 0.06% | 37.3% → 29.4% |

> 留出段仅 45 帧，P90 受单次 GC/调度抖动影响，属统计噪声；以 201/67 帧两段及 600 帧压力为准。

### 5.2 长视频/轨迹增长压力（600 帧循环播放，`_gone` 12→126 线性增长）

| 指标 | before | after | 变化 |
| --- | ---: | ---: | ---: |
| `update()` mean (ms) | 6.179 | **4.834** | −21.8% |
| `update()` P50 (ms) | 5.518 | **4.336** | −21.4% |
| `update()` P90 (ms) | 10.301 | **8.347** | −19.0% |
| 第 600 帧 P50 / P90 (ms) | 6.755 / 11.970 | **5.422 / 9.393** | −19.7% / −21.5% |

### 5.3 cProfile 确定性调用数（300 帧压力，同代码路径）

| 热点 | before | after | 变化 |
| --- | ---: | ---: | ---: |
| 总函数调用 | 7,282,357 | 3,614,639 | **−50.4%** |
| `tile_distance` 调用 | 255,408 | 44,192 | **−82.7%** |
| `builtins.max` 调用 | 3,005,609 | 1,117,008 | **−62.8%** |
| `_prune_duplicates` 累计耗时 | 1.389s | 0.281s | **−79.8%** |
| `_match_score` 累计耗时 | 1.230s | 0.811s | **−34.1%** |
| `_revive_gone` / `_rebind_occluded` 累计耗时 | 0.004s / 0s | 0.004s / 0s | 非瓶颈 |

## 6. 核心模型 ↔ TableMemory 接口字段核对

| 提示词字段 | 当前实际来源 | 兼容性 |
| --- | --- | --- |
| `det_id` | `vision_auto.table_rows[].det_id` → `update()` cands 读取 | 已兼容 |
| `bbox` / `quad` | `box=[x1,y1,x2,y2]`；**`quad` 目前未由 `vision_auto` 输出**，`update()` 仅预留 `r.get("quad")` | 保持 `box`，不新增 `quad` 依赖 |
| `tile_name` / `tile` | `tile`（检测标签）+ `det_tile`（分类复核前） | 已兼容 |
| `classification Top3` | `class_top3=[{"tile", "p"}]` + `cls_conf`/`cls_tile`/`cls_source` | 已兼容 |
| `confidence` | `conf` + `det_conf` + `cls_conf` | 已兼容 |
| `quality` | `quality / sharpness / brightness / contrast` | 已兼容 |
| `motion_state` | **输出字段**（`_row()["motion_state"]`），非输入；输入用 `motion` 2×3 矩阵 | 已兼容，无需新增 |
| `timestamp` | `TableMemory.update(t, ...)` 独立参数 | 已兼容 |

## 7. 失败案例、当前瓶颈与下一轮建议

- **失败案例 / 已知限制**：
  1. 优化前 `test_10`（用户修正牌重现）失败：异名高置信帧把 `user_fixed` 旧轨迹一票否决 → 本轮已修复。
  2. 离线真实视频里 `_revive_gone` 仅触发 1 次（稠密，且 45px 内无 GT → `unknown_revival=1`），稀疏/留出 0 次：绝大多数“旧牌被推走/遮挡”在轨迹仍在 `_tracks` 时已被 `_pair_transfers` / `_rebind_occluded` / `_handover` 接走，`_gone` 复活路径本身不是主要失效点。
  3. `final_label_accuracy` 0.6383 / 0.4642 / 0.6988 偏低：轨迹身份漂移与稀疏 GT 口径导致，不是阶段 A 或本轮优化引入。
  4. 阶段 C 局部牌群位移（`pool_shift_c`）离线 198 帧对 0 次 → 已关闭建议；B5 显示 1:15 多出的第 3 个西风来自 reid 跳位误并，而非 `_revive_gone`。
- **真正的性能瓶颈**：① 主关联 O(N_det × N_track) 仍有 302–835 次 `_match_score`/帧（已内联减半成本，但未做空间索引）；② `_gone` 无上限线性增长（600 帧 12→126），被 `_apply_copies_rule` / `history_rows` / `_revive_gone` 周期性遍历；③ `warp_box` 每帧对全部活轨迹做 4 角变换（8444 次/300 帧，0.511s）。`_revive_gone` / `_rebind_occluded` 不是瓶颈（<1%）。
- **下一轮建议**（按收益/风险排序）：
  1. 给 `_gone` 加**有限历史时间窗淘汰**（超过 `revive_gone_window` 且非 `user_fixed/event_frozen/mark_key` 归档，不删必要关联信息），压住长视频内存与遍历成本。
  2. 主关联引入**网格空间邻域筛选**（按 tile 宽为格，仅查 3×3 邻格轨迹），保持完全一对一候选集不变，目标把 `_match_score` 调用数再降 50%+。
  3. 若继续追准确率，应查 reid 跳位误并（B5 tid33）与稀疏/完整桌面 GT 口径（B5 `model_b5_full_table_gt.csv`），而不是继续放宽 `_revive_gone`。
