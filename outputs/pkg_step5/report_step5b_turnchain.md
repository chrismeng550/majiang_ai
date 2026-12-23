# Step 5B：修“分不清谁打的牌”（归属轮转链）实施报告

> 本任务只改 `mahjong/table_memory.py`、`outputs/pkg_live_audit/*`、`outputs/pkg_live/bench_dynamic.py`、
> `outputs/pkg_step5/*`、`tests/test_step5b_*.py`；`mahjong/vision_auto.py` / `mahjong/live_server.py`
> 由另一模型并行负责，本任务未触碰。新参数默认关闭、live 门控，静态链路零回归。

## 1. 只读审计：归属判定与链断裂

### 1.1 归属真值（新建）

`outputs/pkg_step5/owner_events_gt.jsonl`：41 条事件（38 条归属已知），证据来源：
- `data/learning/corrections.db` 的人工“桌面牌纠正”17 条、`recognition_events` 10 条、`marks` 4 条
  （用户人工确认的 player/tile/action，`zone` 为纠正后归属）；
- `labels_v3` 的副露带标注 7 条（zone 直接给出“哪家副露”，同帧 ≥3 张判碰）；
- 3 条人工抽帧核对事件因无法可靠辨认出牌人/牌名，标 `unknown`，**不猜**。

时间窗：40–100s 34 条、280–320s 6 条（另 1 条 119s 为手工事件，报告注明）。

### 1.2 归属基线（bench_p3_fix.json，事件级新指标）

| 段 | 可评估事件 | 匹配 | owner_top1 | wrong_owner_rate | owner_unknown_rate | chain_break_count |
|---|---:|---:|---:|---:|---:|---:|
| 40–100s | 34 | 23 | **0.087**（2/23） | 0.391（9/23） | 0.522（12/23） | 12 |
| 280–320s | 3 | 3 | 0.333（1/3） | 0.333（1/3） | 0.333（1/3） | 8 |

> 280–320s 仅 3 条可评估事件，单次波动极大，不作结论；40–100s 也不足 30 条，数字仅作方向性基线。
> 口径：GT 事件最近 1.5s 内的结果帧中找同牌名且 45px 内的输出行；预测归属须 `zone` 为四家且 `unc==False`，
> 否则记 unknown。同一时刻不同框的用户纠正可能对应同名不同牌，评测会取同一行，此为 GT 口径局限。

### 1.3 `zone_source` 与链断裂分布

| 来源 | 40–100s 不确定行 | 280–320s 不确定行 |
|---|---:|---:|
| `det` | 626 | 344 |
| `collision` | 461 | 156 |
| `turn` | 235 | 217 |
| **`meld_zone`** | **142** | **1525（68%）** |
| `turn_recovered` | 26 | 0 |

不确定标志：40–100s `collision`1017 / `pending_association`483 / `conflict`58；280–320s `collision`450 / `pending`115。

结论：**280–320s 的主要链断裂原因是副露带牌长期停在 `meld_zone` 待确认**（68% 不确定来源），
而 40–100s 以 `det`/`collision` 为主。两条具体代码级根因（只读核对）：

1. **`_next_override` 会被无条件清空**：`_decide` 末尾 `self._next_override = None`（table_memory.py:1702），
   即使本张牌不是“副露后第一张弃牌”也会清；`_reattribute` 起始同样清空（:2080），
   末尾只从 `claimed` 恢复（:2143 附近），**不读 `melds`**。因此上家碰白板确认后，只要同帧发生任何
   `_need_reattribute`（live 下很常见），副露者继续出牌的 override 就丢失，仍按逆时针猜 → 与截图“上家碰白板后
   轮转未正确切到副露者”一致。
2. **副露带牌不进轮转链**：`_decide` 对 `meld_zone` 直接 return（:1487-1497），`_chain()` 也跳过
   `zone_source=="meld_zone"` 的牌（:906 附近）；若 `_detect_melds` 未凑齐 3 张（漏检/框抖动），
   这些牌会长期停留在待确认并成为下游链的 `meld_zone` 断点（`_advance_turn`/`_reattribute` 都跳过它取 prev）。

### 1.4 副露识别本身核对

`_detect_melds` 的 live 长期扫描已覆盖“副露带内三张同牌/顺子”，但要求
`len(candidates)==1`（:1924）；多候选时整组跳过。GT 中上家碰白板（79.1s 起同帧 3 张）与下家碰南风（94–97s）
均属可识别形态；本任务不改检测输入，只修“识别后的轮转接线”与“未成组时的链传递”。

## 2. 修复实施

全部改动集中在 `mahjong/table_memory.py`，新参数**默认关闭**，仅在 `live_tracking` 或
`live_turn_recovery` 打开时可由环境变量启用；静态链路（`live_tracking=False`）改动路径不执行。

| 参数 | 默认 | 环境变量 | 作用 |
|---|---|---|---|
| `live_meld_turn` | `False` | `MAHJONG_LIVE_MELD_TURN=1` | 副露确认后“下一张由副露者打”的 override 独立保存，不被普通 `_decide` 清掉 |
| `live_ambiguity_pass` | `False` | `MAHJONG_LIVE_AMBIGUITY_PASS=1` | 单张歧义（collision/pending/副露带候补）降级传递；**只有强锚点**（hand/user/mark/meld/turn_recovered/origin 或 `owner_locked`）才允许传，牌本身仍 `owner_unknown` |
| `live_flag_release_hits` | `0`（旧 2 帧） | `MAHJONG_LIVE_FLAG_RELEASE_HITS=3` | 高置信已确认轨迹可单帧解除假 collision/pending |

具体修复：
1. **副露接棒**：新增 `_meld_override/_meld_override_t` 与 `_set_meld_override()`。
   `_detect_melds` 确认副露时写入；`_decide` 的 `expected` 优先用它；`_reattribute` 结束时从它恢复
   `_next_override`（原实现只从 `claimed` 恢复，不读 `melds`——截图主诉的根因）；
   仅当下一张牌确实等于接棒玩家、或超过 12s 才清除。冷启动副露（无上一家）也走轮转分支，不再 `det` 猜测。
2. **歧义降级传递**：`collision/pending/origin_ambiguous/meld_zone` 分支给轨迹打 `ambiguity_passed`，
   牌本身 `zone_uncertain=True/owner_unknown=True`（**不洗白**）；只有前一张是强锚点时才保留
   `_last_player/_turn_certain`，下游 `chain_uncertain` 跳过 `ambiguity_passed` 的牌；
   `meld_zone` 候补超过 6s 未成组时重新进入 `_chain()`，不再永久卡住。
   > 第一版对任意上一家都传递，确定性 A/B 显示 40–100s `wrong_owner_rate` 0.214→0.286；
   > 收紧为强锚点后 A/B 中 40–100s 完全不变（不再恶化）。
3. **快速解除**：`_resolve_live_flags` 的 `need_stable` 在高置信时降为 1 帧。
   （`results_dump` 未新增字段，`ambiguity_passed/owner_locked` 仅存在于 `TableMemory` 内部轨迹，
   在线 dump 仍沿用旧字段集合，向后兼容。）

**在线接线需求**：`_ensure_table_memory()` 位于 `live_server.py`（另一模型所有），本任务未修改。
调度侧需按上表把三个参数传入 `TableMemory(...)`；当前可用环境变量临时接线，默认仍全关。

## 3. 验证

### 3.1 测试

- 新增 `tests/test_step5b_turnchain.py`（8 例）：上家碰白板后下一张归属=上家（含开关对照）、
  `_reattribute` 后 override 保留、12s 超时、歧义降级传递（自身 unknown 但链不断）、
  关闭时旧语义、快速解除开关对照、静态零回归、旧 dump 归属指标兼容。
- 全量 `pytest -q`：**594 passed, 2 failed**（两个既有环境失败：`test_diagnostics::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、
  `test_hand_analysis::test_vision_auto_analyze_frame_with_mocked_models`），无新增失败。
- 核心相关专项：`test_table_memory/test_live_turn_recovery/test_track_rebind/test_transfer_collision/
  test_pending_regression/test_memory_v2` 共 96 passed。

### 3.2 确定性回放（`replay_track_switches.py`，112 帧、同一检测缓存）

| 段 | track_switches | dup_events |
|---|---:|---:|
| 40–100s | 8 | 1 |
| 280–320s | 8 | 0 |

满足 `track_switches ≤16`、`dup_events ≤1` 的验收线。

### 3.3 确定性 A/B（同一回放缓存，只切本修复开关；`outputs/pkg_step5/ab_step5b.json`）

| 段 | 指标 | 基线(关) | 修复(开) |
|---|---|---:|---:|
| 40–100s | owner_top1 | 0.0357 | 0.0357（持平） |
| 40–100s | wrong_owner_rate | 0.2143 | 0.2143（持平，收紧后不再恶化） |
| 40–100s | chain_break_count | 32 | 32 |
| 280–320s | owner_top1 | 1.000 | 0.667（3 条样本，1 条翻转） |
| 280–320s | chain_break_count | 8 | **7** |

> 诚实结论：本修复在**单元测试层面**确证了“碰后出牌人=副露者”与“重排不丢 override”；
> 但在现有 41 条真值（40–100s 仅匹配 28/34 条）上，事件级 owner_top1 没有整体提升，
> 280–320s 还因样本仅 3 条出现 1 条翻转。**不能据此宣称整体归属准确率已提高**。

### 3.4 在线 1x（`bench_p5b.json`，两段 100s）

统一口径重算（GT 事件匹配）对照：

| 段 | 指标 | p3_fix（旧代码） | p5b（新代码+开关） |
|---|---|---:|---:|
| 40–100s | owner_top1 | 0.087 | 0.0385 |
| 40–100s | wrong_owner_rate | 0.391 | 0.115 |
| 40–100s | owner_unknown_rate | 0.522 | 0.846 |
| 40–100s | chain_break_count | 12 | 3 |
| 280–320s | owner_top1 | 0.333 | 1.000 |
| 280–320s | wrong_owner_rate | 0.333 | 0.000 |
| 280–320s | chain_break_count | 8 | 12 |

> **不可直接归因**：p5b 运行时另一模型已并行改动 `vision_auto.py`/`live_server.py`
> （`uncertain_sources` 新出现 `origin_conflict` 669/504，p3_fix 无此项），
> 且 `result_fps` 1.0/1.05→0.7/0.925、`gt_top1` 0.723/0.412→0.554/0.484 均受并行改动与
> 墙钟调度影响。40–100s 错归属下降但 unknown 上升（更多牌被标待确认）；280–320s 3 条样本
> 全对但链断裂数上升。最终对照应由调度统一复跑。

## 4. 产物清单

- `outputs/pkg_step5/owner_events_gt.jsonl`（41 条归属事件真值）、`build_owner_gt.py`
- `outputs/pkg_step5/report_step5b_turnchain.md`（本报告）、`ab_step5b.json`、`ab_step5b.py`、
  `bench_p5b.log`、`frames/`
- `outputs/pkg_live/bench_p5b.json`（含 owner 指标）
- `outputs/pkg_live_audit/track_metrics_lib.py`（`load_owner_gt` / `compute_owner_metrics`）
- `outputs/pkg_live/bench_dynamic.py`（`--owner-gt` 参数 + 4 个段顶层 owner 字段，旧字段不变）
- `tests/test_step5b_turnchain.py`（8 例）

## 5. 已知局限与下一步

1. **归属真值太小**：40–100s 34 条可评估事件（匹配 28），280–320s 仅 3 条；
   且同一时刻不同框的用户纠正可能对应同名不同牌，评测会取同一行，存在口径误差。
   下一步应扩 GT 到 100+ 条、逐张绑定 track_id/框，而非只靠时间戳+牌名。
2. **副露识别漏检**：GT 中 7 条副露事件里只有 1 条（上家碰白板）达到 “同帧 3 张” 高置信；
   其余 6 条为单张标注，`_detect_melds` 要求 `len(candidates)==1`，多候选时整组跳过，
   会漏掉部分副露 → 接棒锚点未建立。需检测/分类侧配合，本任务不改模型。
3. **`owner_unknown` 上升**（40–100s 0.522→0.846）：更多牌被标待确认而非错判，安全但影响可读性；
   需要更强的人工锚点（手牌减少/手来向）或更大标注覆盖来消化。
4. 未改 `mahjong/vision_auto.py`、`mahjong/live_server.py`；未 commit、未 push。
