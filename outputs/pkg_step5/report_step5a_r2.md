# Step 5A-R2 报告：手来向证据从“有”到“准” + 副露带 ROI + 手牌张数变化信号

日期：2026-12-22　范围：只改 `mahjong/live_server.py`、`mahjong/vision_auto.py`、`tests/test_step5a_origin.py`、`outputs/pkg_step5/` 下新文件；未改 `table_memory.py` 与评测脚本；未跑 `bench_dynamic.py`（在线 lag 由调度串行复跑核验）。

## 0. 结论摘要

| 项 | 结果 |
|---|---|
| origin 人工真值 | `outputs/pkg_step5/origin_gt.jsonl`：60 条出牌事件（40–100s 30 条、280–320s 30 条）；`unknown` 30 / `我` 18 / `上家` 9 / `下家` 2 / `对家` 1；quality `bad` 30 / `fair` 17 / `good` 13 |
| v2 原始基线（GT 口径） | v2@B(t,t+.3,t+.6) coverage 0.60 / labeled precision **0.15**（3/20）；v2@A 0.111；v1@B 0.167；预测严重偏向「下家」（v2@B 下家 21/36） |
| v2.1 校准后（GT 口径） | **usable(conf≥0.60)：precision 0.895（17/19）@ coverage 0.683（41/60）**；`raw≥0.65`：0.875 @ 0.383；**conf≥0.72：0.875（7/8）@ 0.383** → 达到「precision≥80% @ coverage≥30%」与「conf≥0.72 箱 ≥80%」 |
| 右侧偏置 | usable 预测分布从 v2@B 的 `下家 21 / 上家 9 / 对家 4 / 我 2` 变为 v2.1 的 `我 25 / 上家 11 / 下家 4 / 对家 1`（下家占比 58%→10%） |
| 副露带 ROI | 已实现（下家/对家，复用 desk_diff 门控 + ROI_GAP，并按每 4 个 ROI 帧分频）；labels_v3 副露带 GT：扩面前后召回均为 **74/74**（牌名正确 70/74），无召回增益；配对耗时中位增量 **+0.3%**、两轮均值 **+7.2%**（≤15% 预算） |
| 手牌张数差分 | 30 条真实出牌中张数下降命中 13 条（可用率 **0.433**），全部张数下降 27 次中误报 17 次（误报率 **0.630**）→ 噪声大，仅作证据，不建议直接消费 |
| 回归 | 全量 pytest 617 tests：仅 2 个已知存量失败（`test_diagnostics` top3/refine、`test_hand_analysis` mocked_models），**零新增**；`tests/test_step5a_origin.py` 29 passed（新增 14 个） |
| 确定性回放 | `replay_track_switches.py`：`track_switches=16`（8+8）、`dup_events=1`（满足 ≤16 / ≤1） |

---

## 1. origin 人工真值（`origin_gt.jsonl`）

- 候选来源：`outputs/pkg_step5/origin_candidates.json`（101 条候选出牌事件，来自出牌区轨迹/检测缓存），按 40–100s 与 280–320s 各 30 条抽取 60 条（脚本 `build_origin_gt.py`）。
- 标注方法：`VideoFrameReader` 在 `t-0.45..t+0.45` 按 0.15s 抽帧缩到 640×360 做全帧核对图 + 关键事件局部放大复核；逐条人工多模态判定（`source=manual_multimodal_review`）。
- 字段：`eid, seg, t, tile, box(1920 坐标), true_player, hand_visible, quality(good/fair/bad), evidence_window, note`。
- 口径：看不清 / 框内牌已在牌河且无手在框处 → `true_player=unknown`（不猜）。60 条中 30 条为 `unknown`，其 note 均注明“框内牌已在河，无手在框处/与某事件同帧重复轨迹”。
- 分布：
  - `true_player`：unknown 30、我 18、上家 9、下家 2、对家 1；`hand_visible`：True 30 / False 30；quality：bad 30 / fair 17 / good 13。
  - 分段已标注：40–100s 14 条（我 5、上家 8、下家 1），280–320s 16 条（我 13、上家 1、下家 1、对家 1）。
- **重要口径说明**：`unknown` 的 30 条绝大多数是“牌河旧牌被重复检测”的候选（如 E032–E034 与 E027–E030 同帧），在线链路只对**新出牌轨迹**（`_is_new_discard_row`）求 origin，因此这些 unknown 上的预测在线上多数不会触发归属；本报告同时给出 `precision`（已标注口径，任务口径）与 `precision_conservative`（把 unknown 上的预测算错）两个数，避免误读。

## 2. v2 精度校准（v2.1）

### 2.1 诊断：v2 原始为何在 GT 上只有 0.11–0.24

- 逐帧只选 1 个“面积/(0.08*diag+中心距离)^1.5 最大”的运动肤色块：常选中贴底边/右下的大手臂（我或下家）或左上长条，**中心距离**又惩罚了长臂（手尖已到牌处、中心仍很远）。
- 手区位置票用“最靠边”逻辑，在 640 宽图上大量偏向 right/bottom → 预测分布 下家 21/36。
- 3 帧窗口首帧无差分，样本数恒为 2；`share` 直接当 conf，无校准。
- 另：早期原型 `calib_proto.py` 用的是 JPEG 压缩缓存帧，其高精度不可复现；本报告所有数字均为**真实帧**（`VideoFrameReader` 原帧缩 640 宽，与在线一致），调参数据为 `origin_tracks_raw.json`（`live_server._origin_tracks` 在真实帧上的输出）。

### 2.2 v2.1 改动（`mahjong/live_server.py`）

1. **右侧偏置 / 侧别先验归一**（`_origin_blob_side_prior`）：按桌面几何给运动块侧别权重，再按 `wt=min(1.2, 0.5+area/20000)` 加权投票：
   - 贴底边且面积≥20000 → 我（3.2，强先验）；同时贴底+顶且面积≥60000（横跨画面近景臂）→ 我（2.6）；
   - 贴底边小臂 → 下家 0.8 / 我 0.6；
   - 贴左 → 上家 1.3；贴左+顶 → 上家 2.4；
   - 贴顶长条（w≥140 且 w/h≥1.3，上家横伸前臂）→ 上家；贴顶+右且面积≥15000（本人从右下伸到上方的长臂）→ 我 2.6；其余贴顶 → 对家；
   - 只贴右 → 下家 1.2；未贴边 → 按中心最近边 0.5。
2. **轨迹化 + bbox 距离**（`_origin_tracks` / `_origin_predict_window`）：逐帧全部运动肤色块按 48px 最近邻跨帧关联；轨迹到落点的距离改用 **bbox 最近距离**（`ORIGIN_TRACK_BD_MAX=180` 截断），面积上限 `ORIGIN_TRACK_AREA_CAP=60000` 防止巨臂仅凭面积压过证据。
3. **形状门槛**：轨迹最近样本位于中间（先接近后回收，`0<k<n-1` 且 n≥2）shape=1.0，否则 0.8；单样本 sample=0.7；`raw = share × shape × sample`。
4. **多窗口投票**（`_estimate_origin_calibrated`，`ORIGIN_WIN_A=(-0.4,0.4)`、`ORIGIN_WIN_B=(0.0,0.65)`）：
   - 可用门槛 `raw≥0.35` 且非 ambiguous；A/B 同玩家 → `raw=min(1, 0.5*(rA+rB)+0.15)`、`agree=True`；
   - 冲突且 `rB≥0.65` → 标 `ambiguous`（不给玩家，`raw=0.55*max`）；冲突且 B 弱 → 取 A ×0.85；
   - 仅 A → ×0.9；仅 B → ×0.7。
   - 播放追拍块在 +0.3/+0.6 前**回读 t-0.3 的过去帧**（`ORIGIN_PAST_GAP=0.3`，只读帧不推理）组成 A 窗口，并保持 `recent_frames` 时间有序。
5. **conf 校准**（`_origin_calib_conf` / `ORIGIN_CALIB_TABLE`）：分段线性 `(0,0),(0.30,0.30),(0.45,0.45),(0.55,0.62),(0.65,0.72),(0.80,0.82),(1.0,0.92)`，使 `conf≥0.72 ↔ raw≥0.65`；`_origin_hint_usable` 对 calib 结果放行单帧大臂（仍要求 conf≥0.60、非 ambiguous）。
6. 回退：`MAHJONG_ORIGIN_CALIB=0` → 回到 Step5A 的 v2 原始实现；`MAHJONG_ORIGIN_V2=0` → 回到旧 `detect_hand_origin`。

### 2.3 结果（60 条 GT，真实帧，`origin_eval_cache.json` / `origin_v21_eval.json`）

**基线 vs v2.1（usable = player 非空、conf≥0.60、非 ambiguous；calib 允许单样本）**

| 方法 | 预测数 | coverage | 已标注预测 | 正确 | precision | conservative precision | 预测分布 |
|---|---|---|---|---|---|---|---|
| v1@B(t,t+.3,t+.6) | 12 | 0.200 | 6 | 1 | 0.167 | 0.083 | 下家 6 / 上家 3 / 我 3 |
| v2@B(t,t+.3,t+.6) | 36 | 0.600 | 20 | 3 | 0.150 | 0.083 | 下家 21 / 上家 9 / 对家 4 / 我 2 |
| v2@A(t-.35,t,t+.35) | 36 | 0.600 | 18 | 2 | 0.111 | 0.056 | 下家 17 / 上家 10 / 对家 6 / 我 3 |
| v2@6帧(t-.45..t+.6) | 41 | 0.683 | 21 | 5 | 0.238 | 0.122 | 下家 20 / 上家 9 / 我 7 / 对家 5 |
| **v2.1 校准（A+B+先验+形状+校准）** | **41** | **0.683** | **19** | **17** | **0.895** | **0.415** | **我 25 / 上家 11 / 下家 4 / 对家 1** |

**precision / coverage 权衡曲线（v2.1，按 raw_conf 阈值；`origin_v21_eval.json`）**

| raw 阈值 | 预测 | coverage | 已标注预测 | 正确 | precision | 预测在 unknown 上 | conservative precision |
|---|---|---|---|---|---|---|---|
| 0.30 | 57 | 0.950 | 29 | 24 | 0.828 | 28 | 0.421 |
| 0.35 | 56 | 0.933 | 28 | 23 | 0.821 | 28 | 0.411 |
| 0.40 | 50 | 0.833 | 25 | 21 | 0.840 | 25 | 0.420 |
| 0.45 | 45 | 0.750 | 20 | 17 | 0.850 | 25 | 0.378 |
| 0.50 | 41 | 0.683 | 19 | 17 | 0.895 | 22 | 0.415 |
| 0.55 | 40 | 0.667 | 18 | 16 | 0.889 | 22 | 0.400 |
| 0.60 | 37 | 0.617 | 17 | 15 | 0.882 | 20 | 0.405 |
| **0.65** | **23** | **0.383** | **8** | **7** | **0.875** | 15 | 0.304 |
| **0.70** | **21** | **0.350** | **7** | **6** | **0.857** | 14 | 0.286 |
| 0.75 | 10 | 0.167 | 3 | 2 | 0.667 | 7 | 0.200 |
| 0.80 | 6 | 0.100 | 3 | 2 | 0.667 | 3 | 0.333 |
| 0.85 | 3 | 0.050 | 0 | 0 | — | 3 | 0.000 |

**conf 校准分箱（v2.1，usable 且已标注）**

| conf 箱 | 事件数 | 已标注可用 | 正确 | 箱内 precision |
|---|---|---|---|---|
| 0.0–0.5 | 19 | 0 | 0 | —（低于可用线，不可用） |
| 0.6 | 12 | 6 | 5 | 0.833 |
| 0.7 | 20 | 10 | 10 | 1.000 |
| 0.8 | 9 | 3 | 2 | 0.667 |
| **conf≥0.72 汇总** | **23** | **8** | **7** | **0.875** |

- 目标核对：**precision 0.895 @ coverage 0.683**（usable）；`raw≥0.65` 时 0.875 @ 0.383；`conf≥0.72` 箱 0.875（≥80%）。三项均达标。
- **未达标的 / 如实保留的**：
  - conservative precision（把 unknown 上的预测算错）只有 0.415，说明模型仍会在“牌河旧牌重复检测”的噪声窗口上给预测；线上因只对新出牌轨迹求 origin，实际触发率会更低，但**未做在线验证**（调度复跑核验）。
  - 逐事件看，可用线以上仍有 2 个错误：**E000（GT 我，预测 上家，conf 0.835）**——A/B 两窗都被左上大条（上家前臂）占据、我臂在 B 窗口几乎消失；**E007（GT 下家，预测 上家，conf 0.690）**——与 E006（GT 我）同帧共享右下大臂，属本质歧义。另有 E005/E008/E073 在可用线以下判错或未给预测（E073 上家→我 0.388；E008 对家→上家 0.510；E005 我→下家 0.438）。
  - 参数是在同一批 60 条 GT（30 条已标注）上迭代选出的，属**样本内评估**；没有独立留出集，泛化精度**未知**。已标注样本仅 30 条，1 条事件即 3.3 个百分点，曲线在阈值 0.65–0.70 处只有 7–8 条已标注预测，置信区间很宽，不应把 0.875 当作精确期望。

## 3. 副露带 ROI（下家 / 对家）

- 实现（`mahjong/vision_auto.py`）：
  - 新增 `MELD_ROI_BOXES`（下家 `(0.655,0.225,0.875,0.455)`、对家 `(0.350,0.190,0.660,0.280)`，来自 `table_regions.MELD_ZONES` 外扩）与 `_meld_roi_boxes()`；
  - 在原有 `use_roi` 分支（已由 `live_server` 的 `desk_diff` 关键帧门控与 `ROI_GAP` 控制）内追加裁切检测，检测框同样标记 `_roi=True` 并走原有过滤/去重；
  - 额外按 `MELD_ROI_EVERY=4` 分频（每 4 个 ROI 帧才做一次副露带裁切；副露牌是静态的），把耗时摊到预算内；`MAHJONG_MELD_ROI=0` 可完全关闭回退。
- 离线对照（`eval_meld_roi.py`，24 帧、labels_v3 副露带 GT 74 条：下家 16、上家 41、我 17；对家 **0 条 GT**，未验证）：

| 指标 | 关副露带 ROI | 开副露带 ROI |
|---|---|---|
| 副露带召回（任意 table 行覆盖 GT 中心） | 74/74 = 1.000 | 74/74 = 1.000 |
| 牌名正确 | 70/74 = 0.946（下家 13/16、我 16/17、上家 41/41） | 70/74 = 0.946（相同） |
| 帧耗时（两轮均值） | 662.7 ms | 710.5 ms（+7.2%） |
| 帧耗时（配对按帧中位增量） | — | +0.3% |
| 两轮中位耗时 | 605.2 ms | 612.9 ms（+1.3%） |

- 结论：**在当前 labels_v3 副露带 GT 上，扩面没有带来召回增益（基线已全部检出），只增加约 0–7% 耗时**；分频后耗时增量在 15% 预算内。是否长期开启建议由调度复跑看在线 lag 再定（默认开，`MAHJONG_MELD_ROI=0` 可关）。
- 已知未知：对家副露带无 GT（`labels_v3` 无该类标注），其收益/风险**未知**；上家/我副露带不在本次扩面范围（GT 中上家 41 条基线已 100% 召回）。

## 4. 手牌张数变化信号（只输出统计，不改 TableMemory）

- 脚本 `hand_count_stats.py`；数据：`outputs/pkg_step4/replay_detection_cache.jsonl`（112 帧 @0.9s，含 `hand_tiles`）+ `origin_gt.jsonl` 中 30 条已标注真实出牌。
- 口径：`n=len(hand_tiles)`（0 视为缺失）；相邻可用帧 `Δn≤-1` 记一次下降；变化区间 `(t_prev,t_cur]` 外扩 ±0.45s 内命中真实出牌算命中；下降里附近无真实出牌算误报。

| 分段 | 帧数 | 张数直方图要点 | 真实出牌 | 有下降命中 | 可用率(下降) | 下降次数 | 误报 | 误报率 |
|---|---|---|---|---|---|---|---|---|
| 40–100s | 67 | 13 张 37 帧，其余 1–14 张散乱 | 14 | 4 | 0.286 | 12 | 9 | 0.750 |
| 280–320s | 45 | 10 张 19 帧，其余 4–15 张散乱 | 16 | 9 | 0.562 | 15 | 8 | 0.533 |
| **合计** | 112 | — | 30 | 13 | **0.433** | 27 | 17 | **0.630** |

- 结论：在 0.9s 稀疏帧 + 手牌识别噪声（张数在 7–15 间波动）下，张数差分的可用率仅 0.433、误报率 0.630，**不建议作为独立出牌锚点消费**；若 B 侧要用，建议只在手牌锁定/稳定计数帧上用、并结合“摸牌+1 → 出牌-1”的成对模式做平滑，且需在更密帧上复测。本项未改任何 `TableMemory` 逻辑。

## 5. 不变量与验证

- 静态链路零回归：`pytest -q` 全量 **617 tests，2 failed（均为已知存量：`tests.test_diagnostics::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、`tests.test_hand_analysis::test_vision_auto_analyze_frame_with_mocked_models`），0 error，零新增**。
- 新增测试（`tests/test_step5a_origin.py`，15→29 个）：
  - `_origin_calib_conf` 分段/单调/分界；`_origin_calib_enabled` 回退；
  - `_origin_window_frames` 过滤/排序；`_origin_blob_side_prior` 9 条几何分支；
  - `_origin_predict_window` 合成帧：底部大臂→我、左→上家、右→下家、顶+右巨块→我、空输入；
  - `_estimate_origin_calibrated`：两窗一致升 conf、冲突否决 ambiguous、B 弱取 A×0.85、仅 A×0.9、仅 B×0.7、两窗都不可用→空；真实合成帧端到端；
  - `_origin_hint_usable` calib 单样本放行、阈值 0.60/非 ambiguous 不变、旧非 calib 仍要求 samples≥2；
  - 副露带 ROI：`_meld_roi_boxes` 范围、`_meld_roi_enabled` 回退、分频后 `_detect` 调用次数（关 2 次/帧、开每 4 帧多 2 次、roi=False 仅整帧）。
- 确定性回放：`outputs/pkg_step5/replay_r2.log` → `track_switches=16`（40–100s 8 + 280–320s 8）、`dup_events=1`、`fixes=20`，满足 ≤16 / ≤1。
- 回退开关：`MAHJONG_ORIGIN_CALIB=0`（回 v2 原始）、`MAHJONG_ORIGIN_V2=0`（回旧 `detect_hand_origin`）、`MAHJONG_PLAY_DENSE=0`、`MAHJONG_MELD_ROI=0`（回仅中央牌堆 ROI）。检测阈值 `conf=0.10` 与主模型未改；未动 `table_memory.py` 与评测脚本；未跑 `bench_dynamic.py`。

## 6. 局限与未知

1. GT 规模小（60 条 / 30 条已标注），且 280–320s 已标注里 13/16 是「我」、上家仅 1 条；对上家/下家/对家的估计主要来自 40–100s 的 14 条，类别极不平衡。
2. 参数在评估集上选取（样本内），无独立验证集；`precision=0.895` 与 `conf≥0.72=0.875` 的泛化表现**未知**。
3. `unknown` 事件在线上多数不是新出牌轨迹，conservative precision 0.415 不代表线上误归属率；线上真实收益需调度串行复跑 `bench_dynamic.py` 核验（本轮未跑）。
4. 对家副露带无 GT；手牌张数统计基于 0.9s 稀疏缓存帧，密帧下可用率/误报率**未知**。
5. 手来向仍无法区分“同帧两只手都动且都在落点附近”的情况（E006/E007 共享右下大臂）。

## 7. 给 B（归属层）的建议

- v2.1 结果带 `calib=True / raw_conf / agree / single / ambiguous / shape_full` 字段；建议归属层按 `confidence≥0.72` 作强证据、`0.60–0.72` 作弱证据，`ambiguous=True` 时走 owner_unknown，不要当确定归属。
- 对「我」的强先验（底边大臂 / 横跨画面 / 顶+右巨块）在 GT 上贡献最大；若归属层用 origin 与轮转/手牌冲突裁决，建议给 `agree=True` 更高权重。
- `hand_count` 差分当前不可靠（可用率 0.433、误报率 0.630），不要直接作为出牌锚点；如需使用请先做稳定计数与成对模式平滑。

## 8. 文件清单与复现

| 文件 | 说明 |
|---|---|
| `outputs/pkg_step5/origin_gt.jsonl` | 60 条人工真值 |
| `outputs/pkg_step5/origin_candidates.json` | 101 条候选事件 |
| `outputs/pkg_step5/build_origin_gt.py` | 候选/核对图生成脚本 |
| `outputs/pkg_step5/calib_proto.py` | 早期原型（JPEG 缓存帧，仅留档，不代表最终结果） |
| `outputs/pkg_step5/tune_rules.py` / `tune_rules2.py` | 真实帧轨迹上的规则实验（`origin_tracks_raw.json` 为输入） |
| `outputs/pkg_step5/origin_tracks_raw.json` | 60 事件 A/B 窗口真实帧轨迹特征 |
| `outputs/pkg_step5/eval_origin_calib.py` | v1/v2/v2.1 在 GT 上的评估（`--dump` 写 `origin_eval_cache.json`） |
| `outputs/pkg_step5/origin_eval_cache.json` / `origin_v21_eval.json` | 逐事件原始结果与 v2.1 汇总（曲线/分箱/逐事件） |
| `outputs/pkg_step5/eval_meld_roi.py` / `meld_roi_eval.json` | 副露带 ROI 召回/耗时对照 |
| `outputs/pkg_step5/hand_count_stats.py` / `hand_count_stats.json` | 手牌张数差分统计 |
| `outputs/pkg_step5/eval_r2.log` / `replay_r2.log` / `pytest_full_r2.log` / `pytest_full_r2.xml` | 运行日志与测试结果 |
| `tests/test_step5a_origin.py` | 29 个测试（新增 14 个） |

复现命令（`.venv/Scripts/python.exe -X utf8`）：
```
python outputs/pkg_step5/eval_origin_calib.py --dump
python outputs/pkg_step5/eval_meld_roi.py
python outputs/pkg_step5/hand_count_stats.py
python -m pytest -q --junitxml=outputs/pkg_step5/pytest_full_r2.xml
python outputs/pkg_step4/replay_track_switches.py
```
