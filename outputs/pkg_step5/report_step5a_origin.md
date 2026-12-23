# Step 5A 报告：手来向（origin）证据增强 + 播放中出牌追拍

> 执行模型：Step 5A 并行模型之一（只改 `mahjong/live_server.py`、`tests/test_step5a_*.py`、`outputs/pkg_step5/`）。
> 未触碰 `mahjong/table_memory.py`、`outputs/pkg_live/bench_dynamic.py`、`outputs/pkg_live_audit/`、`outputs/pkg_step4/` 下评测脚本（由另一并行模型负责）。
> 报告中的在线基准数字受并行推理负载影响，**耗时仅作参考**；所有“未知”处不臆测。

---

## 1. 只读诊断：播放态为什么“看不见谁在出牌”

### 1.1 口径与方法

- 输入：`outputs/pkg_step4/replay_detection_cache.jsonl`（112 帧检测缓存，段 `40–100s` 与 `280–320s`），用与在线一致的 `TableMemory` 参数回放，取「本帧新出现的轨迹」（`|first_t - t| <= 0.06`，非副露/非被拿走）作为出牌事件，共 **235** 条（`40–100s` 112 条、`280–320s` 123 条）。
- 对每个事件，用 `VideoFrameReader.read_at()` 取对应时刻的 640 宽缩略图，在 4 个候选窗口分别计算：
  - `sparse_play`：`[0.0]`（当前播放态实际可用的帧：单帧）；
  - `dense_paused`：`[-0.35, 0, +0.35]`（暂停探针窗口，3 帧）；
  - `dense_post`：`[0, +0.3, +0.6]`（Step 5A 播放追拍窗口，3 帧）；
  - `dense_ref`：`[-0.45, -0.3, -0.15, 0, +0.15, +0.3]`（6 帧高密参考口径，**不是人工真值**，只是更密的估计）。
- 同时对比旧实现 `detect_hand_origin`（v1）与 Step 5A 增强实现 `_estimate_origin_enhanced`（v2）。
- 脚本：`outputs/pkg_step5/diagnose_origin.py`；明细 `origin_diagnosis.csv`；汇总 `origin_diagnosis_summary.json`；日志 `diagnose.log`。

### 1.2 诊断结果（覆盖率 / 置信度 / 与高密参考一致率）

| 段 | 窗口 | 事件数 | v1 可用率 | v2 可用率 | v1 conf p50 | v2 conf p50 | v2 可用者与 dense_ref 一致 |
|---|---|---:|---:|---:|---:|---:|---:|
| 40–100s | sparse_play `[0]` | 112 | 0.0% | 0.0% | — | — | — |
| 40–100s | dense_paused `t±0.35` | 112 | 8.9% (10) | **40.2% (45)** | 0.648 | 0.534 | 19/82（占 v2 可用 42.2%） |
| 40–100s | dense_post `t,t+0.3,t+0.6` | 112 | 17.9% (20) | **60.7% (68)** | 1.0 | 0.663 | 19/82（占 v2 可用 27.9%） |
| 40–100s | dense_ref 6 帧 | 112 | 25.0% (28) | **73.2% (82)** | 0.866 | 0.663 | —（参考自身） |
| 280–320s | sparse_play `[0]` | 123 | 0.0% | 0.0% | — | — | — |
| 280–320s | dense_paused `t±0.35` | 123 | 22.8% (28) | **61.8% (76)** | 0.944 | 0.663 | 37/88（占 v2 可用 48.7%） |
| 280–320s | dense_post `t,t+0.3,t+0.6` | 123 | 22.0% (27) | **56.1% (69)** | 1.0 | 0.663 | 23/88（占 v2 可用 33.3%） |
| 280–320s | dense_ref 6 帧 | 123 | 27.6% (34) | **71.5% (88)** | 0.699 | 0.667 | —（参考自身） |

说明：
- 「v2 可用者与 dense_ref 一致」分母为 `dense_ref` 在 v2 下可用的全部事件（82 / 88），分子要求窗口 v2 可用且玩家一致；因此“占 v2 可用”一列更能反映窗口内可用样本的对齐程度（28%–49%）。
- v1 在 `sparse_play` 下 0 条有 `samples`（`samples0 = 112/123` 全部为 0），即**当前播放态 origin 可用率为 0%**。
- v2 在 `sparse_play` 下也 0%（单帧无运动差分，无法构成向量），这是设计使然：v2 必须搭配第 2 节的追拍/密帧窗口才有意义。
- v2 可用样本的玩家分布存在明显偏斜（如 `280–320s dense_post`：下家 47 / 上家 14 / 对家 8 / 我 0；`40–100s dense_post`：下家 41 / 对家 20 / 我 5 / 上家 2），偏向“下家（画面右侧）”。这是后续需要校准的风险点（见第 5 节局限）。

### 1.3 证据缺失原因定位（结论）

1. **播放态密帧门控凑不满帧**：`_run` 第 4 步构造 `frames_list` 时要求 `recent_frames` 末尾存在**连续相邻间隔 ≤0.45s 的 ≥3 帧**；播放时调度约 1 帧/秒（`roi_now` 门控 + 追拍），`recent_frames` 里帧间隔 ~1s，`len(frames_list) >= 3` 恒不成立 → **`detect_hand_origin` 在播放态根本没被调用**（诊断中 `sparse_play` 的 `samples=0` 与此一致）。
2. **旧实现要求手单调接近牌**：`detect_hand_origin` 要求 `len(sides)>=2` 且 `hand_distances[0]-hand_distances[-1] >= 0.035*diag`；暂停补帧窗口 `t→t+0.3→t+0.6` 拍到的是**放牌后手回收**，距离递增 → 即使凑满 3 帧也直接判空（单测 `test_old_detect_hand_origin_returns_empty_on_receding_window` 复现）。
3. **已锁定轨迹被 `_in_known` 跳过**：高置信首帧（`lock_min_hits=2` 或首帧锁定）下一帧就进 `known`，追拍帧轮不到它算 origin；而 origin 只在轨迹早期（`TableMemory` 未 decided）被采信。
4. **裁片/画质**：诊断中大量事件在 `dense_ref` 下仍不可用（约 27–29%），主因是手部运动区域过小/未进入画面或与牌落点距离超限；非本轮改动范围（属检测召回/拍摄角度问题）。

---

## 2. 播放中出牌时刻补帧（追拍）

### 2.1 行为

- 触发条件（`_auto_worker`，`mahjong/live_server.py`）：
  - 开关开（默认开，`MAHJONG_PLAY_DENSE=0` 回退）；
  - 处于播放态 `playing`（`t - last_t_seen >= 0.10`）、非 `fast`、未停止；
  - 距上次追拍 ≥ `PLAY_DENSE_MIN_INTERVAL = 2.0s`（全局频率上限）；
  - 目标未落后：`record.target_t - t <= PLAY_DENSE_MAX_LAG = 1.5s`（不追赶已落后的目标）；
  - 本帧结果里存在**新出现在桌面的轨迹**：`_has_new_discard_track(res, t)`（`|first_t - t| <= 0.06`，跳过 `meld` / `claimed` / `zone_source == "meld_zone"`）。
- 追拍：按 `PLAY_DENSE_GAPS = (0.3, 0.6)` 读 `t+0.3`、`t+0.6` 两帧（每事件最多 `PLAY_DENSE_MAX_FRAMES = 2` 帧），若 `tt > target_t + 0.45` 或目标已跑远（`target_t - t > MAX_LAG + 0.8`）则停止。
- **轻量抓拍（第一版曾对追拍帧跑整帧检测，实测会额外占用 ~2 帧模型推理、压低 `result_fps`，已改为轻量方案）**：
  - 追拍帧只做 `reader.read_at(tt)` + 缩到 640 宽后追加进 `recent_frames`（不调用 `_run`、不跑检测/分类模型）；
  - 随即用 `_dense_frames_tail(recent_frames)` 取末尾连续密帧窗口（本帧 `t` + `t+0.3` + `t+0.6`，间隔 ≤0.45s），对 `res["table_tracks"]` 中本帧新出现的出牌轨迹（`_is_new_discard_row`，跳过 `meld/claimed/meld_zone`）调用 `_estimate_origin_enhanced`（`MAHJONG_ORIGIN_V2=0` 时回退 `detect_hand_origin`）；
  - 结果写入 `pending_origins`（含 `t / box / origin_zone / origin_conf / origin_side / origin_ambiguous`，最多保留 8 条、TTL `PENDING_ORIGIN_TTL = 2.0s`），下一帧 `_run` 第 4 步按框中心距离（≤0.6×框宽）匹配回填到 `table_rows` 行上，再交给 `TableMemory`；
  - 追拍不产生额外检测结果、不改 `_store`/显示时间，因此不增加模型推理预算；只增加 2 次视频读帧 + 一次 3 帧 origin 估计（毫秒级）。
- 暂停时的旧补帧逻辑（`not playing` 的 `t+0.3/t+0.6`，会调用 `_run`）保持不变；`probes_left = 0 if (fast or did_dense or playing)` 保持不变。
- 其它辅助：`_is_new_discard_row` / `_has_new_discard_track`（触发与候选行共用同一判定）、`_dense_frames_tail`、`_pop_pending_origin`；`resume_reset`/`jumped` 重置时清空 `pending_origins`。

### 2.2 回退

- `MAHJONG_PLAY_DENSE=0`（或 `false/off/no/空`）→ 不追拍，行为回到“只在暂停补帧”。

---

## 3. 手来向证据增强（origin v2）

### 3.1 行为

- 新函数 `_estimate_origin_enhanced(frames, tile_box, min_area_frac=0.0006)`（`mahjong/live_server.py`），与 `detect_hand_origin` 同 schema（`player/side/confidence/samples/votes/ambiguous`）：
  1. 逐帧用 `skin_mask` + 灰度帧差>12 取运动中肤色区域，选离牌落点最近的轮廓作为手部样本（`samples`）；
  2. 找离落点最近的一帧 `k`（放置时刻）；
  3. 向量票：「放置时刻→更早手位」= 伸手向量（权重 1.0）、「放置时刻→更晚手位」= 收手向量（权重 0.85），侧别由 `_side_from_origin_vector(dx, dy, nx, ny, short_side)` 判断（向量太小退回手位置最靠哪条边）；
  4. 手区位置票：手最早/最晚位置最靠哪条边（各 0.35），与向量侧别一致时加票、冲突时形成歧义；
  5. 置信度 `= share × sample_q × shape_q`：`sample_q = min(1.0, 0.78 + 0.22*(len(samples)-2))`（3 帧窗口最多 2 个运动样本 → 0.78；4 样本起 1.0），`shape_q = 1.0`（先接近后回收）或 `0.85`（只在端点）；`ambiguous = 第二名票 >= 0.35×总票`。
- `_run` 第 4 步手来向块：
  - `fresh_boxes`：`memory.rows()` 中 `first_t` 在 `ORIGIN_FRESH_WINDOW = 1.2s` 内的轨迹框；`_in_known` 先判新鲜框（中心距离 ≤0.6×框宽 → 不跳过），使已锁定的新鲜轨迹仍能算 origin（origin 是否采信仍由 `TableMemory` 侧决定）；
  - 优先用 v2；v2 可用则写 `origin_zone/origin_conf/origin_side`；v2 标 `ambiguous` 时保留歧义（`origin_ambiguous=True`，`origin_conf` 取 max），否则回退旧 `detect_hand_origin`。
- 阈值语义不变：`ORIGIN_CAPTURE_MIN_CONF = 0.60`、`ORIGIN_CAPTURE_MIN_SAMPLES = 2`、`TableMemory` 侧 `origin_min_conf=0.60 / origin_strong_conf=0.72` 未改；`_origin_hint_usable` 仍要求 `player` 非空、`samples>=2`、`confidence>=0.60`、非 `ambiguous`。
- 回退：`MAHJONG_ORIGIN_V2=0` → 只调用旧 `detect_hand_origin`（fresh 框逻辑仍在，但旧实现判空条件不变，相当于行为回退）。

### 3.2 未做（可选第 4 项）

- 周期 ROI 扩到副露带（下家副露带召回 81.3%）**未实现**：本轮优先保证延迟预算与主链路零回归；且 `bench_dynamic.py` 正在被并行模型修改，ROI 调整需要与评测口径一起验证。如需后续做，建议单独一轮并复测 `lag_p90 / result_fps`。

---

## 4. 对照表

### 4.1 离线确定性（同一检测缓存、同一回放参数）

| 指标 | 旧（v1） | Step 5A（v2） |
|---|---:|---:|
| 播放态 `sparse_play` origin 可用率（40–100s / 280–320s） | 0% / 0% | 0% / 0%（单帧无运动样本，设计如此） |
| 追拍窗口 `dense_post` 可用率（40–100s / 280–320s） | 17.9% / 22.0% | **60.7% / 56.1%** |
| 暂停探针窗口 `dense_paused` 可用率（40–100s / 280–320s） | 8.9% / 22.8% | **40.2% / 61.8%** |
| 6 帧高密参考 `dense_ref` 可用率（40–100s / 280–320s） | 25.0% / 27.6% | **73.2% / 71.5%** |
| `dense_post` 可用样本与 `dense_ref` 一致（40–100s / 280–320s） | 4/28、6/34（注：v1 分母为 v1 参考可用数） | 19/82（占可用 27.9%）、23/88（占可用 33.3%） |
| `dense_paused` 可用样本与 `dense_ref` 一致 | 5/28、11/34 | 19/82（42.2%）、37/88（48.7%） |

### 4.2 确定性轨迹回放（`outputs/pkg_step4/replay_track_switches.py`）

- 实测（`replay_detection_cache.jsonl`，112 帧）：`events = 16`（40–100s 8 + 280–320s 8，即 `track_switches = 16`）、`dup_events = 1`、`fixes = 20`。
- 满足要求：`track_switches <= 16`、`dup_events <= 1`；与 Step 4 修复版结果一致（本轮 `live_server` 改动不影响回放的 `TableMemory` 链路）。
- 输出：`outputs/pkg_step4/track_switch_replay_summary.json`（由回放脚本重写）。

### 4.3 在线 1x 基准（`bench_dynamic.py --tag p5a --segments 40:100,280:320`）

**重要前提**：执行期间另一并行模型在同一台机器上反复跑 `pytest` / `ab_step5b.py` / 自己的基准，`frame_ms_full` 在 436–917ms 之间剧烈波动（安静基线约 465–477ms），且 `mahjong/table_memory.py` 含并行模型的未提交改动（`origin_conflict` / `origin` 等归属逻辑由其消费）。因此**在线绝对指标不能单独归因于 Step 5A**；下表给出：
- 要求的 `bench_p5a.json`（16:36 跑，含并行负载；`p5a` 行）；
- 同环境下开关 A/B（`p5a_on2` 默认开 vs `p5a_off2` 同时设 `MAHJONG_PLAY_DENSE=0 MAHJONG_ORIGIN_V2=0`，均为 40–100s、`frame_ms_full` 450/476ms，接近安静基线）；
- 基线 `p3_fix`。

| 指标（40–100s） | p3_fix 基线 | p5a（含并行负载，全段） | p5a_on2（安静 A/B 开） | p5a_off2（安静 A/B 关） |
|---|---:|---:|---:|---:|
| `result_fps` | 1.0 | 1.033 | 1.067 | 1.067 |
| `lag_p50` / `lag_p90` | 1.09 / 1.8 | 1.36 / 2.06 | 1.08 / 1.48 | 1.09 / 1.58 |
| `frame_ms_full` | 465 | 651 | 450 | 476 |
| `n_full` / `results` | 60 / 60 | 59 / 61 | 64 / 64 | 64 / 64 |
| `owner_unknown_ratio` | 0.366 | 0.653 | **0.522** | 0.560 |
| `zone_certain_ratio` | 0.645 | 0.335 | **0.493** | 0.445 |
| `gt_top1` | 0.723 | 0.549 | 0.532 | 0.622 |
| `gt_recall` | 0.678 | 0.711 | 0.728 | 0.706 |
| `uncertain_sources` | det/collision/turn/meld_zone/turn_recovered | 含 `origin_conflict 847`、`origin 274` | 含 `origin_conflict 534`、`origin 35` | 无 origin 来源（有 `origin_ambiguous 422`，来自 table_memory 侧/暂停探针） |

| 指标（280–320s） | p3_fix 基线 | p5a（含并行负载） | p5a_on（含并行负载） | p5a_off |
|---|---:|---:|---:|---:|
| `result_fps` | 1.05 | 0.95 | 0.825 | 1.05 |
| `lag_p50` / `lag_p90` | 1.11 / 1.7 | 1.28 / 2.73 | 1.70 / 3.20 | 1.14 / 1.72 |
| `frame_ms_full` | 477 | 627 | 917 | 521 |
| `n_full` / `results` | 43 / 42 | 37 / 38 | 29 / 33 | 44 / 44 |
| `owner_unknown_ratio` | 0.357 | 0.403 | 0.469 | 0.436 |
| `zone_certain_ratio` | 0.780 | 0.627 | 0.584 | 0.659 |
| `gt_top1` | 0.412 | 0.478 | 0.531 | 0.601 |
| `gt_recall` | 0.761 | 0.821 | 0.698 | 0.688 |

**解读（严格区分可归因与不可归因）**：
- **追拍成本**：轻量抓拍版在 40–100s 安静 A/B 中 `n_full = 64 = results`（开/关完全相同），证明追拍帧**不产生额外检测/分类调用**；`result_fps`（1.067 vs 1.067）与 `lag_p90`（1.48 vs 1.58）**无恶化**。第一版「追拍帧跑 `_run`」在 280–320s 实测 `n_full` 明显高于 `results` 且 fps 掉到 0.75，因此改为轻量抓拍。
- **origin 证据生效**：开的运行里 `uncertain_sources` 出现 `origin`（35–847）与 `origin_conflict`（52–847），关的运行没有 `origin` 来源；说明 origin v2 + 追拍证据确实进入了 `TableMemory` 的归属判定（该消费逻辑在并行模型的 `table_memory.py` 改动里）。
- **owner_unknown / zone_certain**：安静 A/B（40–100s）开着时 `owner_unknown` 0.522 < 关 0.560、`zone_certain` 0.493 > 关 0.445，方向略好；但均差于 `p3_fix` 基线（0.366 / 0.645），主因是并行模型让 `TableMemory` 开始用 origin 证据并在冲突时标 `origin_conflict`（790–847 次）——这是其 5B 归属策略的一部分，不在本模型改动范围。
- **gt_top1 不可归因**：同一代码多次运行在 0.478–0.747 间大幅波动（`gt_matched` 1246–1407 变化），安静 A/B 中开 0.532 vs 关 0.622 的差异无法排除采样噪声与并行 `table_memory` 改动；本轮不宣称 Top1 改善或退化。
- **280–320s 延迟**：`p5a` / `p5a_on` 的 `frame_ms_full` 627/917ms 明显高于基线，且当时确有并行进程；`p5a_off`（521ms）也高于基线 477ms，说明主要是环境负载 + 并行 `table_memory` 改动。安静 40–100s A/B 显示 Step 5A 本身不增加延迟。**280–320s 安静复测未取得，延迟结论标“未知”**。
- **在线 origin 覆盖率**：`bench_dynamic.py` 的 `results_dump` 把行压成 `tile/zone/unc/tid/cx/cy/...`，不落 `origin_zone` 字段（`origin_zone` 只在 `tracks` 明细里，而 dump 又把 `tracks` 压成计数），因此**在线 origin 覆盖率无法从 `bench_p5a.json` 直接统计（未知）**；只能从 `uncertain_sources`/`uncertain_flags` 的 `origin*` 计数确认 origin 证据在生效（`ev_origin` 569–1441、`origin_conflict` 52–847）。

---

## 5. 局限与风险

1. **`dense_ref` 不是人工真值**：它只是 6 帧窗口下 v2 的估计，一致率仅能说明“窗口越密估计越稳定”，不能当作准确率；真实来向准确率需人工标注（本模型未做人工标注，数字标“未知”）。
2. **v2 玩家分布偏向“下家/右侧”**：可用样本中“下家”占比最高（最高 47/69），可能因为画面右侧手部运动更明显/更常入镜；这会放大“下家”误判，需在 TableMemory 侧或后续校准中约束。
3. **v2 一致率仍偏低**（占可用 28%–49%）：当前 v2 只适合作为“可用但非强”的证据（conf p50≈0.663，低于 `origin_strong_conf=0.72`）；不能单独替代轮转，需依赖 TableMemory 现有的多证据融合与 `owner_unknown` 兜底。
4. **在线 origin 覆盖率基线未知**：`bench_p3_fix.json` 未记录 origin 字段，只能从确定性回放的 `sparse_play=0%` 推断旧版播放态几乎无 origin 证据。
5. **在线基准受并行负载污染**：执行期间另一模型反复跑 `pytest` / `ab_step5b.py` / 基准，`frame_ms_full` 在 436–917ms 间波动（安静基线 465–477ms），同一代码多次运行 `gt_top1` 0.478–0.747、`owner_unknown` 0.283–0.653；280–320s 未取得安静 A/B，其延迟结论标“未知”。A/B 产物：`bench_p5a_on2.json` / `bench_p5a_off2.json`（40–100s 安静）、`bench_p5a_on.json` / `bench_p5a_off.json`（两段）、`bench_p5a.json`（要求产物）。
6. **回放缓存不含 origin 字段**：`replay_detection_cache.jsonl` 只有检测结果，origin 相关结论全部来自本报告第 1 节的帧重取诊断，非在线实跑。
7. **可选第 4 项未做**：ROI 未扩副露带。
8. **在线 origin 覆盖率统计缺失**：`bench_dynamic.py` dump 未保留 `origin_zone` 字段，覆盖率只能离线诊断（第 1 节）或看 `origin*` 计数，不能直接报在线覆盖率百分比（未知）。

## 6. 回退开关

| 开关 | 默认 | 关闭效果 |
|---|---|---|
| `MAHJONG_PLAY_DENSE` | 开 | `=0` 关闭播放中出牌追拍，回到只在暂停补帧 |
| `MAHJONG_ORIGIN_V2` | 开 | `=0` 关闭手来向增强，只用旧 `detect_hand_origin` |

## 7. 对 TableMemory 的接口需求（未改 `table_memory.py`）

- 目前 origin 只在轨迹早期被采信；本轮通过 `live_server` 侧 `fresh_boxes`（`first_t` 1.2s 内仍算 origin）绕过 `_in_known`，**无需 TableMemory 新参数**。
- 若后续希望把“手来向只作弱证据（0.60–0.72 区间不直接决定归属、仅降低轮转置信度）”显式化，需要 TableMemory 侧暴露类似 `origin_weak_mode` 的参数；本轮未改其阈值语义，仅记录为需求。

## 8. 改动与测试清单

- `mahjong/live_server.py`：Step 5A 改动（常量、`_origin_v2_enabled/_play_dense_enabled/_side_from_origin_vector/_estimate_origin_enhanced/_has_new_discard_track`、`_run` origin 块、`_auto_worker` 追拍块）。
- `tests/test_step5a_origin.py`：15 项回归测试（方向向量、v2 回收窗口、2 样本校准、旧版判空对照、左右来向、多手歧义、样本/落点框前置条件、阈值语义、追拍触发条件、预算常量、密帧窗口、pending origin 匹配/过期、环境回退）。
- `outputs/pkg_step5/diagnose_origin.py`、`origin_diagnosis.csv`、`origin_diagnosis_summary.json`、`diagnose.log`：第 1 节诊断产物。
- 全量测试（最终代码，`pytest -q --tb=no --junitxml=outputs/pkg_step5/pytest_step5a.xml`）：**596 tests，594 passed，2 failed，0 errors**；2 个失败均为已知存量（`tests/test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、`tests/test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models`），无新增失败。新增 `tests/test_step5a_origin.py` 15 passed。
  - 说明：一次在并行模型同时跑推理/测试的高负载全量中曾出现 `tests/test_tile_vote.py::test_auto_worker_hand_rows_go_through_tile_voter` 偶发失败（该测试依赖真实等待的探针时序）；单独跑 3 次均 11 passed，安静环境全量复跑通过，判定为负载时序抖动而非 Step 5A 引入。
