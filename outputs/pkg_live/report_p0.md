# 动态视频识别 P0 改动与回放基准（2026-12-22）

> 针对“动态视频里识别确认慢、满屏 `东风 ·待确认`”的 P0 方案落地。
> 基准脚本：`outputs/pkg_live/bench_dynamic.py`（按 1x 时钟驱动真实 `_auto_worker`，模拟前端每 0.9s 推一次 `target_t`，采样 `auto_result` 与 `table_tracks`）。
> 原始结果：`bench_baseline.json`（改动前 HEAD `e997970`）、`bench_p0.json`、`bench_p0b.json`（改动后，含已知框污染修复）。

## 1. 改了什么

| 文件 | 改动 | 作用 |
|---|---|---|
| `mahjong/live_server.py` | 播放感知调度：`playing = t - last_t_seen >= 0.30`；同整数秒内目标前进也直接识别新画面，不再按“画面停住”去 sleep 0.4s + 回看 t±0.35s；暂停补帧（t+0.3/0.6）与 `probes_left` 只在暂停时启用 | 基线 30s 只出 11 个结果（0.37fps），一半时间浪费在同秒回看/补帧 |
| `mahjong/live_server.py` | 手来向加“密帧”门控：只有末尾连续 ≥3 帧、相邻间隔 ≤0.45s 才跑 `detect_hand_origin`；稀疏帧（动态播放 ~1s/帧）不喂手来向 | 稀疏帧多手运动被误判成“手来向有歧义”→ 整条轮转链被带成待确认 |
| `mahjong/live_server.py` + `mahjong/vision_auto.py` | 手牌锁定后跳过整条手牌分支（YOLO 手牌检测 + 聚类 + 分类，~0.45s/帧）：`skip_hand=True`，仅在 `fast` 帧或距上次完整识别 ≥ `HAND_RECHECK_GAP=2.0s` 时复核；用上一帧手牌框（按 `motion` 变换）作 `hand_boxes_hint` 继续做手牌横带过滤；跳过的帧把手牌状态回填锁定手牌 | 完整帧 1009→627ms，快速帧 ~250–430ms |
| `mahjong/live_server.py` | `TableMemory(..., fast_weight=0.25)`（原 0.5）：快速帧只有检测牌名，需 6 帧快速票或 2 帧完整票才锁定牌名 | 避免追赶帧里检测模型把 `西风` 认成 `南风` 抢先锁定 |
| `mahjong/table_memory.py` | `locked_boxes()` 只返回 `misses==0` 且非遮挡的轨迹 | 被挡住/离开桌面的旧牌框不再把落在同一位置的新牌吞掉（新牌不送分类复核 → 直接沿用错检测牌名） |
| `mahjong/glasses_page.py`（辅助模型） | 学习模式桌面框 label 只显示牌名，不再拼 `·待确认`；归属未定行加 `.recog-box.uncertain`（中性灰虚线 + 灰底），tooltip 提示“归属待确认：点击选择是谁打的”；底部 toast / 待确认条文案不变 | 拆开“牌名已确认”和“归属待确认”，不再满屏“·待确认” |
| 测试 | `tests/test_vision_filters.py::test_analyze_frame_skip_hand_skips_hand_branch_and_uses_hint_band`、`tests/test_glasses.py::test_glasses_page_learn_boxes_separate_tile_and_zone_uncertainty`；顺手修正 `tests/test_probe_model.py` 仍拿 v1 `head_weights.npz` 比对（部署已是 v3）导致的历史失败 | 覆盖新行为 |

## 2. 动态回放基准（1x 时钟，1920×1080 HEVC 实拍视频）

两段：`40–100s`（batch2/3 密集出牌区，桌面行 5~6 张）、`280–320s`（batch1 难例段，桌面行 ~12 张）。同一台机器、同一模型（探针头 v3）。

| 指标 | 基线 40–100s | 改动后 40–100s | 基线 280–320s | 改动后 280–320s |
|---|---|---|---|---|
| 结果帧数（60s / 40s） | 28 | 57–60 | 23 | 30–41 |
| 结果帧率（帧/视频秒） | 0.467 | 0.95–1.00 | 0.575 | 0.75–1.03 |
| 滞后 p50（s） | 2.84 | **1.42–1.64** | 2.24 | **1.36–1.73** |
| 滞后 p90（s） | 6.13 | **2.31–2.47** | 3.70 | **2.02–2.67** |
| 滞后 max（s） | 10.37 | 4.67–4.97 | 5.00 | 4.75–4.84 |
| 滞后 >1.5s 占比 | 96.2% | 43.4–57.5% | 84.8% | 38.9–60.8% |
| 滞后 >3s 占比 | 44.7% | **3.1–3.5%** | 21.4% | **4.7–6.3%** |
| 可见桌面行均值 | 4.74 | 5.33–5.42 | 11.39 | 11.80–11.97 |
| 单帧 analyze 耗时（ms） | 1009 | 627–682 | 863 | 620–740 |
| 快速帧 / 完整帧 | 15 / 31 | 10–11 / 56–57 | 12 / 27 | 5–14 / 28–43 |
| tentative 轨迹占比 | — | 23–29% | — | 15–26% |
| 归属确定占比 | 11.8% | 7.7% | 0 | 0 |

结论：
- **滞后大幅下降**：p50 2.2–2.8s → 1.4–1.7s，p90 3.7–6.1s → 2.0–2.7s，>3s 的“明显过时”从 21–45% 降到 3–6%；结果产出翻倍（≈1 帧/秒，跟得上 1x 播放）。
- 单帧耗时降约 35–40%（手牌锁定后跳过手牌分支）。
- `tentative`（只看到一帧、还没显示）轨迹占比降到 15–29%，新牌更快“落地”。

## 3. 仍然存在的问题（下一步）

1. **归属待确认仍是 100%（`zone_uncertain` / `owner_unknown`）**：这是 `TableMemory` 的保守语义——没有“本家手牌少一张”或“密帧手来向强证据”做锚点时，轮转链从第一张起全部标待确认；动态播放 ~1s/帧下手牌证据很难触发（`HandStabilizer.stable_min=2`），一次 `origin_ambiguous`/`collision` 就会把链打回冷启动。本轮用 UI 拆分（牌名正常显示，灰色虚线框 + tooltip）和更快帧率缓解；后续要做“轮转链恢复/锚点”语义（live 专用开关，默认不动，避免影响既有测试与静态评测口径）。
2. **动态回放牌名准确率偏低**：稀疏标注帧（`labels_v3` 里 43–70s 桌面标注只有 1–3 张/帧）按 45px 最近邻配对，Top1 约 60%（基线与改动后同口径均约 60%，改动后未回退；静态帧 `eval_frames.py` 98% 不变）。错例集中在风牌（西风/北风/南风）与 reid 误判，且匹配受“预测行比标注多”影响。需要带密集桌面标注的动态片段做准确率基准后再定位（建议下一步先做密标注，而不是继续调阈值）。
3. **batch3 人工标注（19 帧）未找到导出文件**：`Downloads` 仍只有 `labels.jsonl` / `labels (1).jsonl` / `labels (2).jsonl`（batch1+batch2）；Chrome 默认配置 LocalStorage 里 `mahjong_eval_bench_labels_v1` 只有 45 帧/698 条（= batch1+batch2），不含 batch3 的 19 帧。需要用户从标注页面再导出一次（或告知导出路径），才能并入 v4 探针头重训。

## 4. 测试

- 相关专项（live / saved_mode / vision_filters / table_memory / identity_events / pending_regression / glasses 等）143 passed；全量 `pytest -q`：**523 passed / 2 failed**（2 个既有环境失败：`test_diagnostics::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、`test_hand_analysis::test_vision_auto_analyze_frame_with_mocked_models`；`test_probe_model` 已改为比对 v3 权重并通过）。
