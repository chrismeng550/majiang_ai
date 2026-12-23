# Step 4 修复实施报告：轨迹关联 / 遮挡恢复 / 时间对齐 / 评测口径（2026-12-22）

> 按 `report_step4_diag.md` 4.3 节优先级实施。不改检测阈值/模型、不改锁定牌名机制、
> 不降确认门槛；静态链路（`live_tracking=False`）零回归。

## 1. 代码改动

| 文件 | 改动 |
|---|---|
| `mahjong/table_memory.py` | ① `_match_score` 动态链路加入**框尺寸连续性**（宽高比相似度，最高 +0.30）与**运动方向连续性**（位移方向与 `vel` 一致最高 +0.25，只加分不否决）；② 新增 `_rebind_occluded`：连续漏检 ≥2 帧的旧轨迹在 ≤1.0 张牌、≤4s 内重现时按 位置+尺寸+牌名+方向 重绑原 `track_id`（唯一候选才绑；多候选→`pending_association`；高置信 ≥0.70 异牌名不绑）；③ 新参数 `rebind_dist=1.0`、`rebind_window=4.0` |
| `mahjong/live_server.py` | ① `_store` 新增 `input_t`（模型实际输入帧时间）：暂停探针 `t±0.35` 记 `input_t=alt`、密集补帧 `t+0.3/0.6` 记 `input_t=tt`，显示时间 `t` 语义不变（防旧覆盖/TileVoter 兼容）；② 在线链路 `occlude_after=4`（0.9s 采样下遮挡保留 ~3.6s 才移出 rows()，原 2 帧 1.8s 偏激进；`MAHJONG_LIVE_TRACKING=0` 回退 2） |
| `outputs/pkg_live/bench_dynamic.py` | 采样与 `results_dump` 补 `track_id`(tid) 与 `input_t`（只读导出）；dump 去重键改 `(t, input_t)`（探针 alt 帧不再被吞）；GT 对齐改按 `input_t` |
| `outputs/pkg_live_audit/track_metrics_lib.py` | 对齐时间优先 `input_t`（旧 dump 回退 `t`）；`track_switches`/`wrong_merges`/`duplicate_events`/`occlusion_recovery` 身份优先真实 `track_id`（旧 dump 回退 ft/(ft,tile)） |
| `outputs/pkg_step4/replay_track_switches.py` | ① 检测结果落盘缓存 `replay_detection_cache.jsonl`（有缓存无需模型/视频，可复跑基线）；② 快照匹配先按同 `track_id` 配对再做最近邻（修复贪心抢配造成的单向 coexist 假切换）；③ 参数与在线一致（`occlude_after=4`） |
| `tests/test_track_rebind.py`（新增） | 8 个回归：遮挡重现重绑原 id、转移窗口内解除保守待确认、多候选保持 pending、高置信异牌名不绑、静态模式零回归、尺寸/方向评分项、occlude_after 保留时长 |
| `tests/test_tile_vote.py` | 探针集成测试补断言：`t=1.0` 时 `input_t ∈ {0.65, 1.35}` |

## 2. 验证

### 2.1 单元测试
全量 `pytest -q`：**571 通过，2 失败**。两个失败（`test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、`test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models`）在 HEAD 干净 worktree 上同样失败——**存量问题，与本次改动无关**。

### 2.2 确定性回放（同一检测缓存、同一分析器，112 帧）
先修分析器口径：原 39 次切换中约一半是贪心最近邻把同 id 行抢配给相邻轨迹的**假切换**（9 次 coexist 全为单向、旧轨迹仍存活）。同 id 优先配对后：

| 段 | 基线(HEAD) | 修复后 |
|---|---:|---:|
| 40–100s 切换 | 9 | **8** |
| 280–320s 切换 | 10 | **8** |
| 合计 / 牌名变化 | 19 / 18 | **16 / 15** |
| recreated_or_swap | 13 | **10** |
| pending_association 行 | 186 | **160** |
| collision 行 | 371 | **305** |
| 归属不确定行 | 641 | **594** |

重绑机制实际触发：90 次调用、3 次重绑（多数重现已被增强后的主关联/换框逻辑接住，重绑是兜底）。

### 2.3 在线 1x 基准（同测量代码，基线=HEAD 核心，`bench_p3_base` vs `bench_p3_fix`）

| 指标 | 40–100s 基线→修复 | 280–320s 基线→修复 |
|---|---|---|
| 牌名 Top1 | 0.551 → **0.723** | 0.403 → **0.412** |
| 待确认/owner_unknown 占比 | 0.487 → **0.366** | 0.459 → **0.357** |
| 归属确定率 | 0.522 → **0.645** | 0.605 → **0.780** |
| track_switches（真实 tid） | 10 → **4** | 14 → **9** |
| 确认延迟 p90 | 3.32s → **1.51s** | 0.30s → 0.63s |
| stale_lock 占 GT 行 | 5.9% → **4.9%** | 15.5% → **13.4%** |
| 单帧均值 ms | 411 → 442 | 567 → **477** |

注意：与旧 `bench_p2_live.json` 直接对比会误导（旧口径 ft 身份 + t 对齐）；本表为同测量代码下的公平对照。

### 2.4 已知权衡与局限
- `wrong_merges`（40–100s）99→134：案例形态两版一致（同位置 GT 标注随时间换牌 + 45px 最近邻指派的口径假象为主），修复版因保留探针 alt 帧、相邻帧对更多而计数偏高，属测量暴露差异；后续可给该指标加"GT 同位换牌豁免"。
- `occlusion_recovery` 分母小（11/16 vs 2/11），单次运行波动大，不作结论。
- 速度：本轮未提速（诊断已确认检测配置性价比最优，瓶颈是 CPU ~1fps 推理）。提速需提高结果帧率（更轻模型/硬件加速），超出本轮"不动模型"边界。
- 在线 1x 基准受墙钟调度影响，单次运行存在帧采样差异；方向性结论以多指标一致改善为准。

## 3. 产物
- `outputs/pkg_live/bench_p3_fix.json`（修复版在线基准，含 tid/input_t 的 results_dump）
- `outputs/pkg_step4/track_switch_replay_events.csv` / `track_switch_replay_summary.json`（修复版回放）
- `outputs/pkg_step4/track_switch_replay_*_step4base.*`（Step 4 原始基线备份）
- `outputs/pkg_step4/replay_detection_cache.jsonl`（检测缓存，基线复跑无需模型）
- `tests/test_track_rebind.py`