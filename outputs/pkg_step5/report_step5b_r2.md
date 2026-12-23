# Step 5B-R2：弱证据降级融合 / 副露召回 / GT 扩建

> 只改 `mahjong/table_memory.py`、`outputs/pkg_live_audit/*`、`outputs/pkg_live/bench_dynamic.py`、
> `outputs/pkg_step5/*`、`tests/test_step5b_turnchain.py`。`mahjong/vision_auto.py` / `mahjong/live_server.py`
> 由另一模型负责，本任务未触碰。**未跑在线 1x 基准**（按调度要求串行复跑），全部验证为确定性/离线。
> 新参数默认关闭、live 门控；静态链路零回归。

## 1. 本轮改动总览

| 项 | 参数 / 开关 | 默认 | 作用 |
|---|---|---|---|
| 弱证据降级融合 | `origin_weak_mode`（env `MAHJONG_ORIGIN_WEAK_MODE=1`） | 关 | 弱 origin 与轮转冲突时保留轮转 zone + `uncertain=True` + `zone_conf=0.4`，不再留空洪水；强 origin 仍留空 |
| 强证据门槛 | `origin_strong_samples=3` | 3 | 强 origin 需 conf≥0.72 且 samples≥3 且非 ambiguous；缺 samples 按 0 视为弱证据 |
| 副露召回增强 | `meld_recall_v2`（`meld_candidate_margin=0.5`） | 开(live) | 多候选不再整组跳过，取最高分候选且分差≥margin |
| 两牌 pending 锚点 | `meld_pending_pairs` | 开(live) | 副露带两张同牌记 pending 锚点（不确认、不进牌河），第三张转正 |
| dump 补 origin 字段 | `origin_zone/origin_conf/origin_side` | — | `results_dump` 行新增三字段，旧 dump 兼容（缺省空/0） |

## 2. 弱证据降级融合（任务 1）

### 2.1 口径

`_decide` 中，origin 可用但强度不足时（`conf<0.72` 或 `samples<3`，A 本轮校准精度仅 30–50%），
与轮转 `expected` 冲突**不再留空**：保留 `expected` 的 zone、`source="turn"`、`uncertain=True`、
`zone_conf=0.4`（显著低于确定轮转 0.85），牌本身仍 `owner_unknown`，供用户快速确认。
强 origin（conf≥0.72 且 samples≥3 且非 ambiguous）冲突仍 `source="origin_conflict"` 留空，保持旧语义。
与轮转一致时照常加分（source=origin、确定度沿用旧逻辑）。

> 试验记录：曾尝试"弱冲突后强制下游确定"（`_turn_certain=True`），确定性 A/B 中 280–320s
> `chain_break` 从 4 恶化到 9（确定/不确定振荡），已放弃；曾尝试"弱一致时加分"，因
> `_turn_certain=True` 时 `not(True or ...)` 恒为 False，属死代码，已回滚。最终采用不强制下游的简洁版。

### 2.2 确定性 A/B（同回放缓存，只切开关；`ab_step5b_r2.json`）

| 段 | 配置 | owner_top1 | wrong_owner | owner_unknown(strict) | 留空率 | 不确定率 | chain_break |
|---|---|---:|---:|---:|---:|---:|---:|
| 40–100s（28 匹配） | base(R1) | 0.0357 | 0.0 | 0.9643 | 0.4643 | 0.5000 | 3 |
| 40–100s | fix(R2) | 0.0357 | 0.0 | 0.9643 | **0.3571** | 0.6071 | 4 |
| 280–320s（1 匹配） | base(R1) | 0.0 | 0.0 | 1.0 | 1.0 | 0.0 | 4 |
| 280–320s | fix(R2) | 0.0 | 0.0 | 1.0 | **0.0** | 1.0 | 6 |

结论：`wrong_owner_rate` 未上升（两段均 0），**留空率明显下降**（40–100s 0.464→0.357，
280–320s 1.0→0.0），符合"弱证据不再留空、改为有 zone 但待确认"的目标。代价是 strict unknown
（`zone` 非空但 `unc==True` 也计 unknown）未下降——这是同一批事件从"留空"转成"待确认"的口径迁移，
并非新增错误。280–320s 仅 1 条匹配事件，owner_top1 无统计意义。

## 3. 副露识别召回（任务 2）

- `_detect_melds` 多候选由"整组跳过"改为"取最高分候选 + 分差≥`meld_candidate_margin`(0.5)"。
  评分 `_meld_candidate_score`：有"消失的弃牌"补全 +1.0，同副露带比例 +1.0×比例，origin 票一致 +0.5×占比。
- 副露带两张同牌 → `pending_melds` 锚点（TrackTrack.pending_meld=True，不确认、不进牌河）；第三张出现转正为 meld。
- 离线验证（`verify_meld_anchors.py`，回放缓存 + 120/180s 标注合成帧）：
  **8 条副露 GT 中 6 条建立锚点（6/8），6 条明确碰/吃全部命中（6/6）**；2 条未命中为遮挡/单张低置信，标 unknown 不猜。
- `test_meld_override_assigns_next_discard_to_melder` 等 R1 用例全部保持通过。

## 4. GT 扩建与评测匹配（任务 3）

`owner_events_gt.jsonl`：**112 条**（R1 为 41 条）：
- 分段：40–100s 73 / 100–280s 20 / 280–320s 19；归属已知 39 条、副露 8 条、绑 track_id/box 52 条。
- 生成脚本 `build_owner_gt_r2.py`：标注按"同牌名 + 45px 位置聚类"定义物理牌事件（改用聚类而非 track_id，
  因回放 track_id 会随身份交换换牌名），学习库人工纠错/标记合并，回放缓存绑最近 track_id/box。
- 评测匹配（`track_metrics_lib.compute_owner_metrics`）改为**框优先、牌名+时间兜底**：有 `tid`/`cx,cy` 的 GT
  先在 ±1.5s 帧内按 45px 中心距离找同一 track_id 或最近框，再回退牌名匹配，消除同名不同牌歧义。

## 5. dump 补 origin 字段（任务 4）

`bench_dynamic.py` 的 `results_dump` 行从 `rows()` 增写 `origin_zone/origin_conf/origin_side`；
旧 dump 无这些字段时 `track_metrics_lib` 按空串/0 兼容。调度可据此在线统计 origin 精度。

## 6. 链断残余审计（任务 5）

`chain_break_audit.json`（R2 最终配置回放，逐帧对比相邻帧"确定→不确定/留空"转换）：

| 段 | 链断 | 原因分布 |
|---|---:|---|
| 40–100s | 2 | `other:turn` 2（turn_recovered→turn 1、turn→turn 1） |
| 280–320s | 3 | 弱 origin 降级 3（其中 2 条源自 meld_zone→turn） |

关键发现：**残余链断的归属人全部未变**（zone_from==zone_to，如"对家→对家""我→我"），
仅确定度从"确定"降为"待确认"——这是 R2 弱证据降级的**预期副作用**，不是 meld_zone 卡死或 claim 接棒错误。
R1 最大项（280–320s meld_zone 占不确定来源 68%）经副露召回已大幅消化（副露带未确认行显著减少、
3 个副露转正）。未对残余降级再做强制修复：强制下游确定会引发振荡（见 2.1 试验记录），
强行消除降级会回到 owner_unknown 洪水，两者均违背任务目标。

## 7. 验证与不变量

- **全量 pytest**：`601 passed, 2 failed`，2 个失败为已知存量（`test_diagnostics` top3/refine、
  `test_hand_analysis` mocked_models），**无新增失败**。
- **Step5B 回归**：`tests/test_step5b_turnchain.py` 15 例全过（含弱证据降级 4 例、两牌 pending、
  三牌转正、副露接棒、开关零回归、旧 dump 兼容）。
- **确定性回放**（`replay_track_switches.py`）：`track_switches` 8+8=**16**（≤16）、`dup_events` **1**（≤1）。
- **stale_lock**：本轮未改 tracking/lock 逻辑，回放 `old_track_replaced`/`recreated_or_swap` 分布与 R1 一致，未回升。
- **静态链路零回归**：新参数默认关，`test_static_zero_regression_with_new_params_off` 通过。

## 8. 接线需求与未决项

- 调度侧 `_ensure_table_memory()`（另一模型所有）需传入 `origin_weak_mode=origin_strong_samples` 等参数；
  当前可用 `MAHJONG_ORIGIN_WEAK_MODE=1` 环境变量临时接线（仅 live 门控开启时生效）。
- **未跑在线 1x 基准**：按调度要求，最终前后对照由调度统一串行复跑。本报告的 A/B 为确定性回放隔离结果。
- owner_top1 绝对值仍低（40–100s 仅 0.036）：GT 的 39 条已知归属事件中大量为副露/手牌锚点，
  真正逐张弃牌归属样本不足，且 `zone` 是空间区域而非出牌人，逐事件真值仍需扩到 100+ 绑定 track_id 的高置信样本。
  本轮 112 条 GT 中仅 39 条归属已知、52 条绑框，后续需继续提高可评估比例。

## 9. 交付文件

- `outputs/pkg_step5/report_step5b_r2.md`（本报告）
- `outputs/pkg_step5/owner_events_gt.jsonl`（112 条）、`build_owner_gt_r2.py`
- `outputs/pkg_step5/ab_step5b.py`、`ab_step5b_r2.json`
- `outputs/pkg_step5/verify_meld_anchors.py`、`audit_chain_break.py`、`chain_break_audit.json`
- `mahjong/table_memory.py`、`outputs/pkg_live_audit/track_metrics_lib.py`、`outputs/pkg_live/bench_dynamic.py`
- `tests/test_step5b_turnchain.py`（15 例）
