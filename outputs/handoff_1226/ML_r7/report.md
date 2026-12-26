# ML R7：关联层「一框一轨迹独占 + 双身份抑制」取证与离线验证报告

**结论先行：不建议主线接入生产。** 全部 12 组参数（含预关联门控）在稠密+稀疏双口径上，**没有任何一组能让 R5 双身份计数 `spawned_new_track` / `taken_by_other_track` 明显下降**；最保守的 `c7` 仅让稀疏 P/R/Top1 各 +0.45/+0.31/+0.52pp（约 3–4 条），稠密完全不变且 churn/3s 重现不变，同时仍抑制 5+5 条 GT 真牌（其中 1+1 条相邻误并）。放宽门限的 `c3_loose` 虽把双身份降 1 条，但稠密 R −0.92pp、抑制 38+22 条 GT 真牌、相邻真牌误并 11+4 条，明确不达门槛。R7 所假设的「同位置重复认领」不是 `no_det` 双身份的主要成因，支点仍在陈旧错名行替换/标签刷新。

- 角色：ML（关联层候选），HEAD=`4e840bb`；**未改任何已跟踪文件**，只新增 `ml_r7_*` 文件；未提交、未接入生产、未跑 1x、未碰 280–320 留出段。
- 测试时 `mahjong/table_memory.py` sha256=`dc520fd97f83701e4b2db90f57bc5b8fc9312547c69d4504f75df80cb507531d`（全程未变）。
- 锁：全程使用 `outputs/handoff_1226/safe_lock.py::safe_lock("ML_r7_*", 1800)`；收工时锁已释放。
- 评测口径：`outputs/pkg_annot/labels_v4.jsonl`，45px 一对一匹配；稠密 `cache_dyn_40_100_s3_v5.pkl`、稀疏 `cache_dyn_40_100_v5.pkl`（40–100s），生产同参 `E.make_memory` + `L.eval_frames` + R5 `stale_forensics` / `dupbox_forensics`。

## 1. 问题回顾（R4/R5 已采信的归因）
- 1x 实测：记忆层可见行 P=74.3%/R=72.4%/Top1=88.0%，但原始 `history_rows` 掉到 P=48.5%/R=60.4%；严准入（hits≥2/3/4）+ 入河后永久保留虽把闪烁 71→17，牌名精确率却 0.885→0.531，因为轨迹漂移/串牌会保留错误身份。
- R5 取证：`no_det` 稠密 4 案（spawned_new_track 1 / taken_by_other_track 3）、稀疏 13 案（10 / 2）；`wrong_det_gt_nearby` 14 案中 14/14 有重叠框（IoU 0.3~0.6 或中心距 <0.5 张牌），10 次 GT 牌名检测被另一条轨迹认领。
- 本轮目标：同物理位置检测只能被一条轨迹独占，双身份保留证据强方并把弱方置 `pending_association`；弱方被覆盖才抑制、强方移开且有独立观测必须释放，禁止靠吃掉相邻真牌换 P/R。

## 2. 候选设计（`mahjong/ml_r7_exclusive_bind_cand.py`，纯函数/默认不接入）
- **判据**：以「按牌宽归一的中心距」为主（实测中位牌宽 113px；相邻真牌中心距 ≈0.85–1.0 张牌，重复/碎框 ≤0.35 张牌），**不以 IoU 单独判同牌**。证据强度 = 用户/事件保护 > 已确认 + hits − misses + settled + cls_conf/det_conf + votes margin − collision − pending_association；强/弱分差需 ≥`min_margin`，同分按 seq/track_id 稳定打破。
- **覆盖门**：`cover_tiles=0.20`、`cover_current_tiles=0.35`、`release_tiles=0.45`（`c7` 定稿）；弱方中心必须落在强方当前位置或短时轨迹 `recent_boxes` 的覆盖半径内，且离强方当前位置不超 `cover_current_tiles`。双方高置信异名（`label_conf≥0.70`）直接不并。
- **释放**：`should_release` 在强方消失（`STRONG_GONE`）或强方离弱方 >`release_tiles` 且弱方在 `weak_obs_tiles=0.45` 内有 ≥1 条**远离强方**的独立观测（`STRONG_MOVED_AWAY_WITH_WEAK_OBS`）时释放；否则保持 `WEAK_STILL_COVERED` / `WEAK_NO_INDEPENDENT_OBS`。
- **原因码**：`NO_BOX`、`ADJACENT_TILE_KEEP`、`WEAK_NOT_COVERED`、`DIFFERENT_LABEL_NO_BIND`、`INSUFFICIENT_EVIDENCE_MARGIN`、`SUPPRESS_COVERED_WEAK`；释放 `STRONG_GONE`、`STRONG_MOVED_AWAY_WITH_WEAK_OBS`、`WEAK_STILL_COVERED`、`WEAK_NO_INDEPENDENT_OBS`。
- **主要 API**：`snapshot`、`evidence_strength`、`exclusive_bind_decision`、`pre_det_decision`、`should_release`、`ExclusiveBindState(release_frame/suppress_frame/apply_frame)`。
- **离线接入方式**：`outputs/handoff_1226/ML_r7/ml_r7_eval.py` 用运行时 monkeypatch（不改生产）：`before` 调 `release_frame` 清释放、`after` 调 `suppress_frame` 设弱方 `pending_association=True`；`--pre-det` 另测关联前检测门控。
- **单测**：`tests/test_ml_r7_exclusive_bind.py` 10 个全过（强方保留、相邻真牌高 IoU 不误并、覆盖才抑制、强方移开释放、异名不并、用户/事件冻结保护、状态机抑制→释放、空/无框/边界、预关联门控、cfg 默认合并）。

## 3. 双身份计数前后对比（R5 `stale_forensics`，no_det 归因）
| 口径 | 基线 | c7（最保守） | c5 | c3_loose |
|---|---|---|---|---|
| 稠密 `spawned_new_track` / `taken_by_other_track` | 1 / 3 | **1 / 3** | 1 / 3 | 1 / 2 |
| 稀疏 `spawned_new_track` / `taken_by_other_track` | 10 / 2 | **10 / 2** | 10 / 2 | 9 / 2 |
| 稠密 `no_det` 案例数 | 4 | 4 | 4 | 3 |
| 稀疏 `no_det` 案例数 | 13 | 13 | 13 | 11 |

只有 `c3_loose` 降了 2 条（且伴随稠密 R 下跌与大量真牌被抑制）；所有保守参数双身份计数完全不变。

## 4. 稠密+稀疏 P/R/Top1/churn 全表
churn = `[removed_events, renamed_at_pos_events, order_inversions]`；revive3s = 同 track_id 消失后 3s 内重现次数。

| 候选 | 稠密 P/R/Top1 | 稠密 churn / revive3s | 稀疏 P/R/Top1 | 稀疏 churn / revive3s | 抑制GT / 相邻误并(稠密) | 抑制GT / 相邻误并(稀疏) | 释放(稠/稀) |
|---|---|---|---|---|---|---|---|
| **baseline** | 0.8689 / 0.8104 / 0.9636 | 71-34-35 / 37 | 0.7387 / 0.5015 / 0.8542 | 37-19-6 / 18 | — | — | — |
| c1_default | 0.8656 / 0.8073 / 0.9635 | 73-35-44 / 41 | 0.7432 / 0.5046 / 0.8594 | 38-19-6 / 19 | 24 / 6 | 16 / 2 | 14 / 8 |
| c2_strict | 0.8689 / 0.8104 / 0.9636 | 71-34-35 / 37 | 0.7432 / 0.5046 / 0.8594 | 37-19-6 / 18 | 8 / 2 | 10 / 1 | 4 / 3 |
| c3_loose | 0.8733 / 0.8012 / 0.9632 | 75-31-22 / 40 | 0.7713 / 0.5260 / 0.8776 | 38-20-5 / 19 | 38 / 11 | 22 / 4 | 22 / 11 |
| c4_mid | 0.8684 / 0.8073 / 0.9635 | 70-34-38 / 38 | 0.7432 / 0.5046 / 0.8594 | 37-19-6 / 18 | 19 / 7 | 12 / 1 | 9 / 3 |
| c5 | 0.8689 / 0.8104 / 0.9636 | 71-34-35 / 37 | 0.7432 / 0.5046 / 0.8594 | 37-19-6 / 18 | 6 / 2 | 6 / 0 | 4 / 1 |
| c6 | 0.8684 / 0.8073 / 0.9635 | 70-34-38 / 38 | 0.7432 / 0.5046 / 0.8594 | 37-19-6 / 18 | 17 / 7 | 12 / 1 | 9 / 3 |
| **c7**（最优保守） | **0.8689 / 0.8104 / 0.9636** | **71-34-35 / 37** | **0.7432 / 0.5046 / 0.8594** | **37-19-6 / 18** | **5 / 1** | **5 / 1** | **2 / 2** |
| c8 | 0.8689 / 0.8104 / 0.9636 | 71-34-35 / 37 | 0.7387 / 0.5015 / 0.8542 | 37-19-6 / 18 | 5 / 1 | 5 / 0 | 4 / 0 |
| pd_default（`--pre-det`） | 0.8656 / 0.8073 / 0.9635 | 73-35-44 / 41 | 0.7432 / 0.5046 / 0.8594 | 38-19-6 / 19 | 24 / 6 | 16 / 2 | 14 / 8 |
| pd_strict（`--pre-det`） | 0.8689 / 0.8104 / 0.9636 | 71-34-35 / 37 | 0.7432 / 0.5046 / 0.8594 | 37-19-6 / 18 | 8 / 2 | 10 / 1 | 4 / 3 |
| pd_loose（`--pre-det`） | 0.8733 / 0.8012 / 0.9632 | 75-31-22 / 40 | 0.7713 / 0.5260 / 0.8776 | 38-20-5 / 19 | 38 / 11 | 22 / 4 | 22 / 11 |

`--pre-det` 额外统计：pd_strict 在关联前就置 1264 条（稠密，其中 GT 646、相邻误并 8）/ 290 条（稀疏，GT 162、相邻误并 4）检测为 pending_association，但 P/R/Top1 与仅做轨迹级抑制的 c2_strict **完全一致** —— 这些重复框生产链路本来就能吸收，预关联门控是纯风险、零收益。

## 5. 被抑制弱方 GT 真牌与释放检查
- `c7`：稠密抑制事件 12 次、稀疏 12 次；其中 GT 真牌 5 / 5，相邻真牌误并 1 / 1；释放 2 / 2（均 `STRONG_MOVED_AWAY_WITH_WEAK_OBS`）。
- 查看 `ml_r7_c7.json` 的 `suppressed_samples`：被抑制弱方多为**同一张牌的碎框/半高框**（如 t=71.2 weak `[958,322,1067,399]` vs strong `[958,322,1066,364]`，同为发财位），属于合理重复框抑制；但确实存在 1 次/口径强方为另一张 GT 牌的相邻误并。
- `c3_loose` 的 38/22 条 GT 抑制与 11/4 条相邻误并说明：放宽覆盖半径后开始吃掉相邻真牌，正是纪律禁止的「靠吃掉相邻真牌换 P/R」。

## 6. 为什么双身份计数不变（机制解释）
R5 的 `spawned_new_track` / `taken_by_other_track` 定义基于 **GT 位置上的正确牌名检测**：稠密 4 案、稀疏 12 案的这些检测中心通常与「当前错名旧行」相距 ≥0.55 张牌（旧行已漂移/陈旧），并不满足「同物理位置被强轨迹覆盖」的抑制前提。因此「一框一轨迹独占」只能清掉本来就会被引擎吸收的共位重复框（suppress 12 次），无法把错名旧行替换为 GT 位置的新检测。这也解释了为什么 R5 stage B「进关联前并框择一」被证伪（稠密 R −4.28~−10.09pp），而本候选同样只能在保守参数下得到稀疏 +0.3~0.5pp 的边际收益。

## 7. 接入点建议与回退开关（供主线参考，本轮未改生产）
当前 HEAD 接入点行号（已 grep 核对）：
- `_observe`：`mahjong/table_memory.py:3371`（证据字段更新；若接入需喂 `recent_boxes` 短时轨迹）
- `_prune_duplicates`：`mahjong/table_memory.py:1672`（最强接入点：合并前先跑 `suppress_frame`，把弱方标 `pending_association`）
- 关联第 1 步 `prim` 贪心 + `ambiguous_dets`：`mahjong/table_memory.py:3060–3130`（`pre_det_decision` 对应位置，但实测零收益，不建议）
- `_rebind_occluded`：`mahjong/table_memory.py:3658`、`_revive_gone`：`mahjong/table_memory.py:3753`（释放条件可在这两处前置，避免同 track_id 3s 内重现）

若主线仍打算试接入：只用 `c7` 参数，加 `MAHJONG_ML_R7_EXCLUSIVE_BIND=0` 默认关闭的环境开关；`pending_association` 的释放必须在每帧 `update` 前调用 `release_frame`（否则 `_history()` 永久排除弱方）。回退即置开关 0，不改变任何账本结构。

## 8. 结论与下一步建议
- **是否建议主线接入：不建议**。理由：核心双身份计数未降；收益仅稀疏 +0.3~0.5pp（3–4 条）且稠密零变化；仍抑制 5+5 条 GT 真牌（1+1 相邻误并）；`--pre-det` 更是纯风险。
- **下一步**：R7 的真正支点不是共位重复框抑制，而是「陈旧错名行在 GT 位置出现正确新检测时如何释放旧身份并替换行」——这属于 `strong_refresh` / `label_conflict` / 行替换策略，需与 C_perc 的单帧分类改进联合评估；不要在关联层再加几何惩罚（R4 全局牌名权重已证伪留出 P −9.59pp/R −5.81pp）。

## 9. 本轮新增文件清单
- `mahjong/ml_r7_exclusive_bind_cand.py`（纯函数候选模块）
- `tests/test_ml_r7_exclusive_bind.py`（10 个单测）
- `outputs/handoff_1226/ML_r7/ml_r7_forensics_lib.py`（R5 取证库副本，修正路径/指向 v5 缓存，新增 hook 参数）
- `outputs/handoff_1226/ML_r7/ml_r7_eval.py`（离线 A/B 回放与统计脚本）
- `outputs/handoff_1226/ML_r7/ml_r7_*.json`（baseline + 11 组候选原始结果 + `ml_r7_summary.json`）
- `outputs/handoff_1226/ML_r7/report.md`（本报告）
