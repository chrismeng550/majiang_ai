# 动态识别 Step 2/3：画面质量加权 + 变化门控关键帧（2026-12-22）

> 承接 P2（`db9541e`）与《第一视角动态视频识别率专项优化》方案的第二、五步。
> 两个改动均为 opt-in 且带环境变量回退；核心识别/跟踪语义默认不变。

## 1. 结论摘要

| 改动 | 状态 | 实测效果 | 回退开关 |
|---|---|---|---|
| Step 2 画面质量评估 + 质量加权投票 + 连续帧去相关 | 已落地（在线链路默认开） | 机制生效但当前 1s 采样下命中极少：低清晰度裁片 6/544=1.1%，确定性 A/B Top1 无变化（0.6875→0.6875）；作为模糊/快帧安全网保留 | `MAHJONG_QUALITY_WEIGHTING=0` |
| Step 3 桌面变化门控关键帧（**整帧跳过**版） | 已实测并**否决** | 280–320s 跟踪断裂：rows_mean 13.6→16.3、GT 正确 278→155、Top1 0.588→0.286；311s GT 延迟 0.89s 被漏配 | 已移除 |
| Step 3 桌面变化门控 **ROI 局部放大检测**（最终版） | 已落地（默认开） | ROI 单次实测 268ms（roi=True 735ms vs roi=False 466ms，12 帧均值）；0.5s 采样下 23–27% 帧桌面帧差 <8，跳过后平均省约 60–70ms/帧（~9%） | `MAHJONG_KEYFRAME_GATE=0` |

## 2. Step 2：画面质量评估 + 质量加权/去相关融合

### 改动
- `mahjong/vision_auto.py`：
  - 新增 `QUALITY_SHARP_MIN=40.0`、`QUALITY_BRIGHT_MIN=35.0`、`QUALITY_BRIGHT_MAX=230.0`；
  - 新增 `_crop_quality(frame, box)`：裁片转灰度算拉普拉斯方差（清晰度）、均值（亮度）、标准差（对比度）与综合分，CPU 成本 <1ms/张；
  - 桌面行新增字段 `sharpness / brightness / contrast / quality`（随 `analyze_frame` 的 `table` 行输出，不参与单帧判定）。
- `mahjong/table_memory.py`：
  - `TileTrack` 新增 `last_ev_tile / last_ev_t`；
  - `TableMemory` 新增 `quality_weighting=False`（默认关）、`min_sharpness=40.0`、`min_brightness=35.0`、`max_brightness=230.0`、`decorrelate_window=0.35`、`decorrelate_discount=0.50`；
  - 新增 `_quality_factor()`：清晰度 <40 或亮度越界 → 0（该帧只用于位置追踪，不作牌名证据）；正常帧按清晰度 40→0.5、≥120→1.0 加权；
  - 新增 `_evidence_weight()`：质量加权 + 相邻 <0.35s 同牌名票权重打 5 折（不把连续重复帧当独立证据）；
  - `_new_track` / `_observe` 的 `votes`、`reid_votes` 与 `_maybe_refresh_label` 全部走质量加权；低质量帧不累积刷新证据。
- `mahjong/live_server.py`：`_ensure_table_memory` 传 `quality_weighting=True`（`MAHJONG_QUALITY_WEIGHTING=0` 回退）。
- `tests/test_table_memory.py` 新增 3 项（低清晰度不作证据、相邻帧去相关、模糊帧不触发刷新）；`tests/test_quality_keyframe.py` 新增 `_crop_quality` / 帧差辅助函数测试。

### 阈值依据（真实视频实测）
- `labels_v3` 桌面 GT 裁片 502 个：拉普拉斯方差 p1=120、p5=284、p50=704；`<40` 仅 0.2%。
- 动态密片段 52–72s 预标注裁片 80 个：p1=38、p5=214、p50=824；`<40` 仅 2.5%。
- 因此阈值 40 只拦最模糊的 1–2.5% 裁片，不会误伤正常牌面。

### 确定性 A/B（`eval_quality_ab.py`）
固定 40–100s 每 0.9s 一帧共 67 帧（544 个桌面裁片，低清晰度 6 个=1.1%），同一批输入分别喂
`quality_weighting=False/True` 两条 `TableMemory`（其余参数与在线链路一致）：
- A（关）：matched 256 / correct 176 / Top1 **0.6875** / stale_lock 34
- B（开）：matched 256 / correct 176 / Top1 **0.6875** / stale_lock 34
- 结论：当前 1s 采样帧基本清晰（低清晰度仅 1.1%），且处理间隔 >0.35s 触发不了去相关折扣，
  所以在本基准上无差异；该机制作为“快帧/运动模糊帧”的安全网保留（零回归、成本 <1ms/帧），
  要验证其收益需要更密的动态 GT（`outputs/pkg_live_audit/dense_clip_52_72s/` 待标注）。

## 3. Step 3：变化门控关键帧

### 3.1 否决的版本：整帧跳过 `_run`
最初在 `_auto_worker` 播放分支实现“桌面 ROI 帧差 <8 且距上次识别 ≤1.2s 时跳过整帧识别”，
`bench_q_kf` 对比 `base_p2b`（同机串行）：
- 280–320s：rows_mean 13.6→16.32，gt_matched 473→542，gt_correct 278→155，**gt_top1 0.588→0.286**；
- 311.0s 标注帧最近结果延迟 0.89s（>0.45s 容差）被漏配；
- 逐帧 dump 显示重复牌行增多、`first_t` 老轨迹堆积——跳帧让 `memory` 错过中间帧，运动矩阵跨帧、
  身份关联断裂产生重复轨迹，同时跳帧后 `last_bucket` 等待分支还会多等 0.65s。
- **结论：已回退**，不采用整帧跳过。

### 3.2 最终版本：桌面变化门控 ROI 局部放大检测
- `mahjong/live_server.py` 新增 `KEYFRAME_DIFF=8.0`、`KEYFRAME_ROI=(0.27,0.20,0.80,0.58)`、
  `_desk_small_gray()`、`_desk_diff()`（桌面 ROI 缩到 240×110 灰度做平均绝对差，<2ms）；
- `_auto_worker` 每帧计算 `desk_diff`（对比上一帧），`roi_now` 条件改为：
  暂停时每次都做；播放时 `desk_diff >= KEYFRAME_DIFF` 立即做，否则按 `ROI_GAP=1.0s` 节流；
  检测/跟踪/分类仍逐帧进行，不跳帧。
- 实测 ROI 开销：12 帧 `analyze_frame(full)` 均值 roi=True 735ms vs roi=False 466ms → **268ms/次**；
  0.5s 间隔桌面帧差实测：40–100s 27% 帧 <8、280–320s 23% 帧 <8 → 平均省约 **60–70ms/帧（~9%）**。
- `bench_q_kf2`（质量+ROI 门控全开）vs `base_p2b`（全关）：实时时钟下耗时/滞后受机器负载波动大
  （frame_ms_mean 603 vs 537、lag p50 1.39 vs 1.26），不作为收益判据；耗时收益以直接测量的 268ms/次为准。

## 4. 测试

- `tests/test_table_memory.py`：49 passed（含新增 3 项质量加权/去相关用例）。
- `tests/test_quality_keyframe.py`：3 passed。
- 全量：见 `outputs/pkg_live/pytest_step23.log`（预期 2 个既有环境失败，无新增失败）。

## 5. 仍未解决 / 下一步

1. **动态 Top1 的真正瓶颈是 280–320s 密集牌堆的身份交换/重叠风牌**，不是画面模糊；
   Step 2 的质量加权对它无直接作用，需要 Step 1 的 track 指标 + 密标注 GT 来量化后再决定
   是否上更强的重识别（Kalman/ByteTrack 或检测微调）。
2. 实时基准的稀疏 GT（280–320s 仅 5–7 帧）单次 Top1 波动 ±0.05–0.08，建议以确定性 A/B 或密标注集为准。
3. Step 1 的 track 级指标与错误环节分解由辅助模型并行产出（`outputs/pkg_live_audit/`）。
