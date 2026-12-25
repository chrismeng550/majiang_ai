# 模型 B：`known_boxes` 分类跳过现状量化与扩展策略评估报告

> 范围与红线：纯离线缓存回放 + `TableMemory.update` 纯 Python 计算；未加载 ONNX、未调用 `engine.analyze_frame`、未跑 1x 实时推理。
> 首次跑缓存回放前已确认 `outputs/pkg_live/.cpu_free` 存在（10:35 出现后开始跑）。
> 调参只用 `cache_dyn_40_100_s3.pkl`（dense）与 `cache_dyn_40_100.pkl`（sparse），seg=(40,100)；留出集 `cache_dyn_280_320.pkl`（seg=(280,320)）在方案定稿后**只跑了 1 次**验收（3 个配置各一次）。
> 交付：`b_known_boxes_eval.py`（含纯函数 `plan_known_boxes` 与回放器）、`b_known_boxes_results.json`（全部数值）、本报告、`tests/test_b_known_boxes_plan.py`（9 项纯函数单测全部通过）。

---

## 1. 核心结论（先说人话）

1. **现状 `known_boxes` 已经把“能安全跳过分类”的行几乎全跳完了。** 保护复核预算（`respect_recheck=True`）时，无论怎么放宽稳定轨迹参数（`hits>=3/5`、`agree_streak>=1/3`），扩展 `known_boxes` **每帧多跳过的分类框数都是 0**，三缓存指标自然也不变。
2. 未被 `known_boxes` 覆盖、但属于 `history_rows()` 中 `hits>=5 & confirmed & state=="active" & misses==0` 稳定轨迹的行，每帧约 **2.55～3.87 行**，其中 **70.7%～84.8% 是 `pick_recheck_ids` 故意挑出来做分类复核的轨迹**（`exclude_ids` 主动排除出 `locked_boxes`）。剩余的是移动中（`moving`）、尚未锁名/非 active、刚遮挡后漏检，以及少量几何未命中（`geom_or_other`：dense **0.075 行/帧**、sparse **0.098 行/帧**、holdout **0.31 行/帧**；即便全跳过也就省这么多，而且多为框漂移/新位置）。
3. **强行把复核预算里的稳定轨迹也塞进 `known_boxes`（`respect_recheck=False`）收益极小且略伤精度：**
   - dense：代表分类框 4.80 → 4.48 张/帧（-0.32，-6.7%），P -0.36pp / R -0.62pp / Top1 -0.38pp（correct 261→259）；
   - sparse：代表分类框 5.79 → 5.60 张/帧（-0.19，-3.3%），P/R/Top1 持平；
   - 留出集（memory_label 口径）：9.51 → 9.40 张/帧（-0.11，-1.2%），P/R/Top1 持平（0 个快照变化）。
4. **缩减间歇复核预算（`MAHJONG_LOCK_RECHECK` 4→2/1/0）确实能少分类，但会明显掉点并放大“错名锁死”风险**，强烈不建议：
   - 预算 4→2：dense 分类代表框 4.80→3.75/帧（-1.05），R -2.14pp；sparse 5.79→4.76/帧，P -1.48pp / R -3.36pp / Top1 -1.79pp（correct 207→196）。
   - 预算 4→0：dense P/R/Top1 分别 -10.05/-13.46/-12.54pp；sparse 分别 -15.88/-15.29/-17.81pp。
5. **上线建议：不开启扩展 `known_boxes`，保持 `MAHJONG_LOCK_RECHECK=4`（默认）与现有 `locked_boxes` 不变。** 若主模型仍想留一个灰度开关备查，本文第 7 节给出可直接照抄的 `live_server.py` 包装代码（默认关，`MAHJONG_KNOWN_EXTRA_STABLE=1` 才生效，且强制保护 `recheck_ids`）。

---

## 2. 源码口径核查（真实生产逻辑）

### 2.1 `locked_boxes` 与 `pick_recheck_ids`（`mahjong/table_memory.py`）
- `locked_boxes(motion, exclude_ids=None)`（4187–4216 行）：
  - **`max_miss = 2 if self.live_tracking else 0`**（4202 行）。注意 docstring 写“只返回 `misses==0` 且非遮挡”，但**代码实际允许 `misses<=2` 且 `live_tracking=True` 时包含 `OCCLUDED` 轨迹**（4205、4209 行：`tr.state == OCCLUDED and not self.live_tracking` 才跳过）。
  - 始终排除：`tr.label is None`、`tr.removed`、`tr.moving`、`track_id in exclude`。
  - 输出框为 `warp_box(tr.box, motion)`（`motion` 为 None 时用 `tr.box`），取的是**上一帧更新后的轨迹位置**经运动矩阵投影到当前帧的框。不额外排除 `claimed` / `meld_id` / `user_fixed`。
- `pick_recheck_ids(t, budget)`（4218–4244 行）：
  - 排除：`label is None`、`removed`、`moving`、`user_fixed`、`event_frozen`、`mark_key is not None`、`claimed`、`meld_id is not None`、`state != ACTIVE`、`misses > 1`。
  - 排序优先级：`prio=0` 给 **`det_tile != label`（检测标签与锁定名不一致）** 的轨迹（4238 行），`prio=1` 按 `_recheck_last` 轮转；返回前 `int(budget)` 个并**副作用更新 `_recheck_last[tid]=t`**。

### 2.2 预算环境变量与 `live_server.py` 接线（`mahjong/live_server.py`）
- `_lock_recheck_budget()`（1369–1376 行）：真实环境变量名是 **`MAHJONG_LOCK_RECHECK`**（不是 `MAHJONG_LOCK_RECHECK_BUDGET`），**默认值 `"4"`**（解析失败回退 4，负数截为 0）。
- 2668–2678 行：
  - 非 fast 帧：`budget = _lock_recheck_budget()`，`budget > 0` 时 `recheck_ids = memory.pick_recheck_ids(t, budget)`，`known = memory.locked_boxes(motion, exclude_ids=recheck_ids)`。
  - fast 帧：`known = memory.locked_boxes(motion)`（**不排除 recheck_ids，且 `pick_recheck_ids` 不调用**）。
- `_analyze`（2548–2594 行）：默认 `MAHJONG_CLUSTER_DUP=1` → 传 `cluster_duplicates=True`；**未传 `cls_cascade`**（`vision_auto.py:715` 默认 `False`）；传 `withhold_ghost_white=True`。随后 2738 行还有 `_collapse_overlapping_table_rows`（离线 `baseline_frames` 参考链路不含这一步，本评测与 `baseline_frames` 对齐）。

### 2.3 分类跳过与分类张数怎么算（`mahjong/vision_auto.py`）
- 非 fast（或 debug）且 `known_boxes` 非空时（1030–1049 行）：`_box_in_known(r["box"], known)` 为真的行打 `cls_skipped=True`，不进 `todo`（即不做 `_refine_table_rows`），行的 `tile` 保持检测标签 `det_tile`、`conf` 保持 `det_conf`（1007–1015 行）。之后 `TableMemory._observe`（3381/3453 行）以 `skip_label_evidence = cls_skipped and tr.label is not None and label_source != "user"` 阻止这些行给已锁轨迹投牌名票/触发刷新，但**仍会更新 `tr.det_tile`**（3379–3380 行）。
- fast 帧（1050–1060 行）：`MAHJONG_FAST_NEW_CLS` 默认开（1547 行默认 `"1"`），对非 `known` 行调 `_refine_table_rows(..., rotations=(0,))`，即**单方向 1 张裁剪/代表框**（多方向投票接受规则不适用，走 1485–1496 的单方向分支）。
- `_box_in_known`（1676–1704 行）：与任一已知框 **IoU ≥ 0.30**，或中心偏移 `dx<=0.25, dy<=0.25`（按宽高归一）且面积比 `0.55<=ratio<=1.8`。历史教训（1679–1681 行 docstring）：旧版只看中心落在外扩 15% 框内会把相邻牌整排误判成已识别、只能沿用错误检测名——**不要放宽 `_box_in_known` 阈值**。
- `TABLE_CLS_ROTATIONS = (0, 90, 180)`（81 行）：非 fast 每个代表框 **3 个方向裁剪**；`cls_cascade=False` 时无早停，固定 3 次分类推理。
- `cluster_duplicates` 聚类（`_refine_table_rows` 1380–1409 行、`_rows_likely_same` 1157–1180 行）：
  - **只在 `todo`（非跳过行）内部**按分类前 `conf`（即 `det_conf`）降序贪心分簇；`label = det_tile or tile`；
  - 归一中心最大偏移 `dist = max(|dx|/max(aw,bw), |dy|/max(ah,bh))`：同 `det_tile` 且 `dist<=0.42`，或任意标签 `dist<=0.28`，或同 `det_tile` 且中心互落对方框内且面积比 `<=0.72` → 同簇；
  - 每簇只分类代表框 `g[0]`，其余成员直接复制 `tile/conf/class_top3/cls_conf/cls_tile/cls_source` 等键。

---

## 3. 离线模拟方法与“反作弊”真实性口径

- **轨迹记忆与基线对齐**：`TableMemory` 用 `E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True, strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, meld_zone_lookup=meld_zone_of_box)`，与 `dead_ledger_eval_lib.baseline_frames` 完全同参；非 fast 回放，`mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)`。输出指标走 `history_rows()` → `_drop_stale_occluded_history(max_misses=8)` → `_filter_hand_band_history` → 去 meld/claimed/predeal → `L.filter_output_rows` → `L.eval_frames`（labels_v4 全量快照，45px 一对一贪心匹配）。
- **跳过分类的行绝不沿用缓存里的分类结果**：
  - 缓存行在生成时跑过完整分类（`cls_tile/class_top3` 都在里面），直接拿缓存 `tile` 或 `cls_tile` 给跳过行就是作弊。
  - 本评测对**所有被 `known_boxes` 覆盖的行**执行剥离：`tile` 先回 `det_tile`、`conf` 回 `det_conf`、删除 `class_top3/cls_conf/cls_tile/cls_source`、置 `cls_skipped=True`；主对比口径（`strip_mode="memory_label"`）再按任务要求把输入 `tile` 替换为该命中 known 框所属 memory 轨迹的**锁定 label**（模拟“跳过分类后行 label 沿用 memory label、位置保留”，并对万一误匹配到新轨迹 `tr.label is None` 的情况也不给新分类标签证据）。
  - **未被跳过的行（含 `pick_recheck_ids` 挑出的复核行）保留缓存真实分类结果**（`tile/cls_tile/cls_conf/class_top3`），因为生产对这些行会真正执行 `_refine_table_rows`。
- **两套基线同时报告、严格对照**：
  - `A_prod_detstrip`：`det_tile` 输入（与生产 `analyze_frame` + `baseline_frames` 逐行一致）。已验证 dense/sparse/holdout 三缓存上 P/R/Top1、correct、churn 与 `L.baseline_frames` **完全一致（`a_prod_exact_match_ref=True`）**。
  - `A_mem_label`：跳过行 label 换成 memory 锁定 label。与 `A_prod_detstrip` 的差别只来自 `_box_in_known` 命中了框但 `TableMemory` 把该行配到了**另一条 `label is None` 的新轨迹**（此时 `cls_skipped` 不豁免投票，`locked_label` 与 `det_tile` 给新轨迹投的第一票不同），所以 P/R/Top1 略有差异。为公平比较，**所有扩展方案 B 的 ΔP/ΔR/ΔTop1 均以 `A_mem_label` 为同口径基线**，同时列出 `A_prod_detstrip` 供主模型对照线上真值。
- **分类张数估算口径**：统计每帧 `todo` 行经 `count_cluster_cls`（严格复刻上述 `_refine_table_rows` 聚类，仅排序键用 `det_conf` 代替分类前 `conf`，已避免用分类后 conf 排序）得到的**代表框分类张数 `cls_reps`**（生产 `cluster_duplicates=True` 下真正送分类的框数）；同时给出无聚类的 `len(todo)` 与 `3 × cls_reps` 的 3 方向 crop 推理次数。注意缓存生成时 `cluster_duplicates=False`，非跳过行直接沿用各自缓存分类结果（代表框与缓存原分类一致，差异口径已在上面说明）。

---

## 4. 每帧负载、跳过比例与“稳定但仍分类”来源分解

### 4.1 分类负载与跳过比例

`cls_reps` = 聚类后实际送分类代表框数（mean / P90 / max）；`cls_no_cluster` = 不聚类时需分类的 `todo` 行数（mean）；`crops` = `3 × cls_reps` 方向裁剪数均值。

| 缓存 | 方案 | 桌面行/帧 mean | 跳过行/帧 mean (P90) | 跳过行比例(pooled) | cls_no_cluster mean | cls_reps mean (P90/max) | 3方向 crops mean |
|---|---|---|---|---|---|---|---|
| dense (40-100_s3) | A_prod_detstrip（生产精确） | 8.36 | 3.37 (9) | 40.3% | 5.00 | **4.64 (8 / 13)** | 13.9 |
| dense | A_mem_label（同口径基线 A） | 8.36 | 3.25 (9) | 38.9% | 5.11 | **4.80 (9 / 14)** | 14.4 |
| dense | B 保护复核 extra_stable (`*_rg`) | 8.36 | 3.25 (9) | 38.9% | 5.11 | **4.80 (9 / 14)** | 14.4 |
| dense | B 吃复核 `norg` (h5,s3) | 8.36 | 3.61 (9) | 43.1% | 4.76 | **4.48 (8 / 14)** | 13.4 |
| dense | B + recheck预算 4→2 | 8.36 | 4.40 (11) | 52.6% | 3.96 | **3.75 (7 / 12)** | 11.2 |
| dense | B + recheck预算 4→1 | 8.36 | 5.14 (11) | 61.5% | 3.22 | **3.06 (6 / 12)** | 9.2 |
| dense | B + recheck预算 4→0 | 8.36 | 5.97 (13) | 71.4% | 2.39 | **2.27 (5 / 9)** | 6.8 |
| sparse (40-100) | A_prod_detstrip（生产精确） | 8.31 | 2.21 (6) | 26.6% | 6.10 | **5.78 (10 / 16)** | 17.3 |
| sparse | A_mem_label（同口径基线 A） | 8.31 | 2.16 (6) | 26.0% | 6.15 | **5.79 (10 / 16)** | 17.4 |
| sparse | B 保护复核 extra_stable (`*_rg`) | 8.31 | 2.16 (6) | 26.0% | 6.15 | **5.79 (10 / 16)** | 17.4 |
| sparse | B 吃复核 `norg` (h5,s3) | 8.31 | 2.37 (7) | 28.5% | 5.94 | **5.60 (9 / 16)** | 16.8 |
| sparse | B + recheck预算 4→2 | 8.31 | 3.27 (8) | 39.3% | 5.04 | **4.76 (8 / 14)** | 14.3 |
| sparse | B + recheck预算 4→1 | 8.31 | 3.82 (8) | 46.0% | 4.49 | **4.24 (8 / 12)** | 12.7 |
| sparse | B + recheck预算 4→0 | 8.31 | 4.64 (10) | 55.8% | 3.67 | **3.45 (7 / 12)** | 10.3 |
| holdout (280-320) | A_prod_detstrip（生产精确） | 17.91 | 8.09 (15) | 45.2% | 9.82 | **9.33 (12 / 16)** | 28.0 |
| holdout | A_mem_label（同口径基线 A） | 17.91 | 7.91 (15) | 44.2% | 10.00 | **9.51 (13 / 16)** | 28.5 |
| holdout | B 吃复核 `norg` (h5,s3) | 17.91 | 8.04 (16) | 44.9% | 9.87 | **9.40 (13 / 16)** | 28.2 |

（`*_rg` 三组参数 `h5_s3 / h5_s1 / h3_s1` 结果完全相同；`norg` = `respect_recheck=False`；全部参数与未四舍五入的统计值见 `b_known_boxes_results.json`。）

补充说明 fast 帧：本离线回放按任务指定复现 `baseline_frames` 的 `fast=False` 口径。生产 fast 追赶帧本身已用 `locked_boxes(motion)`（不排除 recheck 轨迹）且只对非 known 新牌做 **1 方向**分类，因此 fast 帧单框分类成本已是 1 而非 3，扩展 extra_stable 在 fast 帧上能再省的空间只会更小。

### 4.2 未被 known 覆盖的稳定轨迹行（`hits>=5, confirmed, active, misses==0` 且在 `history_rows()`）来源分解

以下为本口径基线 `A_mem_label` 下统计（单位：占总计数比例；括号内为每帧均值）：

| 缓存（帧数） | 每帧稳定未跳过行 mean (P90) | 原因总数合计 | recheck 故意排除（占比） | was_moving（占比） | tentative/未锁名/漏检合计（占比） | 几何/其他 geom_or_other（占比、每帧） |
|---|---|---|---|---|---|---|
| dense (201帧) | 2.95 (5) | 592 | 501（84.6%） | 44（7.4%） | 32（5.4%） | 15（2.5%，**0.075行/帧**） |
| sparse (61帧) | 2.55 (6) | 171 | 145（84.8%） | 12（7.0%） | 8（4.7%） | 6（3.5%，**0.098行/帧**） |
| holdout (45帧) | 3.87 (6) | 174 | 123（70.7%） | 23（13.2%） | 14（8.0%） | 14（8.0%，**0.31行/帧**） |

> 注：上表三个缓存的帧数分别为 201（dense，step≈0.3s）、61（sparse，step≈1s）、45（holdout，40s 窗口）。“几何/其他 geom_or_other”还包括 `_box_in_known` 因框宽高/中心抖动（warp 后 IoU<0.30 或中心偏移>0.25）未匹配上的行，即便强行多给框去吞也只有 0.08～0.31 行/帧空间，且扩展策略在 `agree/refresh` 过滤下实测根本捕不到它们（净增跳过为 0）。

**解读**：`extra_stable` 在保护复核预算时之所以新增跳过恒为 0，是因为“已锁名、非 moving、`misses<=max_miss`、位置在 `tr.box` 附近”的轨迹本来就已经被 `locked_boxes` 收录；剩下没收进去的，不是故意留的复核轨迹，就是正在移动/刚要锁名/正在改判或位置漂移的轨迹——**这些恰恰是分类复核最应该看的轨迹**。`geom_or_other` 那点零头在 dense/sparse 仅 0.03–0.08 行/帧，为它放宽几何阈值风险远大于收益。

---

## 5. 三缓存 P/R/Top1（labels_v4, 45px）与方案对比

### 5.1 调参缓存（seg=(40,100)）

Δ 列均相对同口径基线 `A_mem_label`：

| 缓存 | 方案 | P | R | Top1 | correct | ΔP / ΔR / ΔTop1 (pp) | Δ分类代表框/帧 | churn 改名/摘牌差 |
|---|---|---|---|---|---|---|---|---|
| dense | A_prod_detstrip（生产精确参照） | 0.7402 | 0.8104 | 0.9397 | 265 | （对 A_mem：-1.20/+1.22/+0.76） | -0.16 | — |
| dense | **A_mem_label（基线 A）** | **0.7522** | **0.7982** | **0.9321** | 261 | 基线 | 0 | 0 / 0 |
| dense | B_extra_h5_s3_rg / s1_rg / h3_s1_rg | 0.7522 | 0.7982 | 0.9321 | 261 | 0.00 / 0.00 / 0.00 | **0.00** | 0 / 0 |
| dense | B_extra_h5_s3_norg（吃复核） | 0.7486 | 0.7920 | 0.9283 | 259 | **-0.36 / -0.62 / -0.38** | -0.32 | 见JSON |
| dense | B_extra_h5_s1_rb2（预算2） | 0.7628 | 0.7768 | 0.9304 | 254 | +1.06 / **-2.14** / -0.17 | -1.05 | 见JSON |
| dense | B_extra_h5_s1_rb1（预算1） | 0.7425 | 0.7584 | 0.9084 | 248 | -0.97 / **-3.98** / **-2.37** | -1.74 | 见JSON |
| dense | B_extra_h5_s1_rb0（预算0） | 0.6517 | 0.6636 | 0.8067 | 217 | **-10.05 / -13.46 / -12.54** | -2.53 | 见JSON |
| sparse | A_prod_detstrip（生产精确参照） | 0.6235 | 0.6483 | 0.8689 | 212 | （对 A_mem：+0.56/+1.53/+1.70） | -0.01 | — |
| sparse | **A_mem_label（基线 A）** | **0.6179** | **0.6330** | **0.8519** | 207 | 基线 | 0 | 0 / 0 |
| sparse | B_extra_h5_s3_rg / s1_rg / h3_s1_rg | 0.6179 | 0.6330 | 0.8519 | 207 | 0.00 / 0.00 / 0.00 | **0.00** | 0 / 0 |
| sparse | B_extra_h5_s3_norg（吃复核） | 0.6179 | 0.6330 | 0.8519 | 207 | 0.00 / 0.00 / 0.00 | -0.19 | 0 / 0 |
| sparse | B_extra_h5_s1_rb2（预算2） | 0.6031 | 0.5994 | 0.8340 | 196 | **-1.48 / -3.36 / -1.79** | -1.03 | 见JSON |
| sparse | B_extra_h5_s1_rb1（预算1） | 0.4941 | 0.5138 | 0.7434 | 168 | **-12.38 / -11.92 / -10.85** | -1.55 | 见JSON |
| sparse | B_extra_h5_s1_rb0（预算0） | 0.4591 | 0.4801 | 0.6738 | 157 | **-15.88 / -15.29 / -17.81** | -2.34 | 见JSON |

（注：pure 函数 `_box_in_known_pure` 与生产 `_box_in_known` 在三缓存回放中 0 不一致。`churn` 详细 diff 与逐快照变化 `changed_snapshots` 均已写入 `b_known_boxes_results.json` 的 `pairs_vs_A_mem_label`。）

### 5.2 留出集验收（`cache_dyn_280_320.pkl`, seg=(280,320)，方案定稿后只跑 1 次）

| 留出集方案 | P | R | Top1 | correct | pos_matched | Δ分类代表框/帧 | ΔP/ΔR/ΔTop1 |
|---|---|---|---|---|---|---|---|
| A_prod_detstrip（与 `L.baseline_frames` 完全一致） | 0.8132 | 0.8605 | 0.9867 | 74 | 75 | 比 A_mem 少 0.18 | — |
| A_mem_label（基线 A） | 0.7470 | 0.7209 | 0.9254 | 62 | 67 | 基线（9.51） | 0 |
| B_extra_h5_s3_norg（唯一非空扩展代表） | 0.7470 | 0.7209 | 0.9254 | 62 | 67 | **-0.11（-1.17%）** | **0.00 / 0.00 / 0.00** |

留出集也确认：保护复核的扩展是恒等 no-op；不保护复核的扩展几乎不省分类（1%），也没有收益。综合调参集 dense 上 `norg` 的 P/R/Top1 三掉，**没有任何支持上线扩展的理由**。

---

## 6. 风险检查：扩大跳过范围会不会让错牌名更难刷新？

结论：**会，而且离线数据直接给出了机制证据。**

1. **被 known 跳过的行里，确实有大量“检测名 ≠ 锁定名”的轨迹，它们只能靠间歇复核拿分类证据：**
   - 基线 A 下，被跳过行中 `det_tile != locked_label` 的每帧平均行数：dense **0.87**（P90=3，max=5）、sparse **1.10**（P90=3，max=7）、holdout **3.22～3.40**（每帧平均 3 行以上跳过行的检测标签与锁定名不一致）。
   - 若把预算砍掉（`rb2/rb0`），每帧“被跳过且检测名≠锁定名”的行数从 dense 0.87 暴涨到 **1.61（rb2）→ 3.25（rb0）**，稀疏也从 1.10 涨到 **1.79 → 3.16**。也就是说，越来越多“画面已经不像锁定名”的牌被挡在分类器之外。
2. **为什么只靠 `det_tile` 不一致不够刷新**：`TableMemory._maybe_refresh_label`（`table_memory.py:1104-1109`）明确规定 **live_tracking 下只认 `cls_tile` 分类证据**（`if self.live_tracking and not d.get("cls_tile"): ... return`），因为检测标签 Top1 只有约 38%。`pick_recheck_ids` 虽然用 `det_tile != label` 排 `prio=0` 优先挑这些嫌疑轨迹去复核，但**只有它们不在 `known_boxes` 里、真正跑了 `_refine_table_rows` 产生 `cls_tile` 后才能触发 `strong_refresh` / `refresh`**。`cls_skipped=True` 的行在 `_observe` 里还会跳过刷新累积。
3. **基线改判活动本身很活跃**：基线 dense 有 74 次轨迹 label 变化（其中 `strong_refresh` 23 次、`refresh` 4 次），sparse 有 56 次（`strong_refresh` 17–18 次、`refresh` 5 次），holdout 基线也有 14 次 `strong_refresh`。一旦把 `recheck_ids` 吞进 `known_boxes`（`respect_recheck=False`）或砍预算（`rb`），这些证据链就被切断：dense 上 `norg` 立即由对转错（correct 261→259、Top1 -0.38pp）；`rb0` 时 dense `strong_refresh` 从 23 掉到 15 次，正确数 261→217，大面积错名永久冻结。sparse 对预算缩减更敏感（5s 间隔采样，每条轨迹能被挑中复核的绝对次数比 0.3s 稠密缓存少得多），预算 1 就崩盘（Top1 0.852→0.743）。
4. **两类额外风险**：
   - `locked_boxes` 在 `live_tracking=True` 下已包含 `misses<=2` 的 `OCCLUDED` 轨迹；若再叠加上“不区分遮挡/位置的 `history_rows()` 框”（例如用 `history_rows()` 里未被移动的冻结框直接塞入），历史锁定框极易覆盖刚落桌或补位的新牌，新牌因 `_box_in_known` 命中而 `cls_skipped=True` 直接继承旧牌名。
   - `user_fixed/event_frozen` 轨迹本不需要分类刷新；非保护性扩展若把不确定/碰撞区相邻牌一起纳入，会进一步放大邻牌误吞（`_box_in_known` 注释里的老坑）。

---

## 7. 给主模型的精确生产接入建议与代码草案

### 7.1 建议（明确结论）

- **推荐：不上线扩展 `known_boxes`，保持现状（`locked_boxes` + `MAHJONG_LOCK_RECHECK` 默认 4）。** 若新加开关，**默认关（`MAHJONG_KNOWN_EXTRA_STABLE` 默认 `"0"`）**。理由：
  1. 保护复核预算时，扩展对已知框集合、分类张数、三缓存 P/R/Top1 **完全零影响**（纯死代码开销）；
  2. 不保护复核预算时，只能少分类 0.11–0.32 代表框/帧（约 1%–6.7%），换来 dense P/R/Top1 同步微掉与错名刷新通道被挤压，性价比极差；
  3. 调低 `MAHJONG_LOCK_RECHECK`（4→2 或更低）在 sparse 与 dense R/Top1 上均有明显回退，**不建议动**。
- 若主模型想省的是**分类耗时**：当前非 fast 帧每张代表框跑 3 方向（`TABLE_CLS_ROTATIONS=(0,90,180)`），单框分类成本的大头来自“必须保留的新牌分类 + 4 张复核”本身；相比扩展 `known_boxes`，更快也更安全的方向是确保线上 `MAHJONG_CLUSTER_DUP=1` 生效（已在 `_analyze` 默认开）或评估 `cls_cascade` 早停（这属于另一项改动，本次未测，不混入本结论）。

### 7.2 包装层代码草案（若主模型仍要留灰度开关；**不改 `table_memory.py`**）

最干净的接法是只在 `mahjong/live_server.py` 的 **2668–2678 行**替换 `known` 计算块，不碰 `locked_boxes` 签名（不引入跨文件回归）。下面草案自包含、默认关闭，且强制保留 `exclude_ids=recheck_ids`（`respect_recheck=True`，保护错名刷新预算）：

```python
        known: list[list[float]] = []
        with contextlib.suppress(Exception):
            if not fast:
                recheck_ids = []
                budget = _lock_recheck_budget()
                if memory is not None and budget > 0:
                    recheck_ids = memory.pick_recheck_ids(t, budget)
                known = memory.locked_boxes(motion, exclude_ids=recheck_ids)
                # 可选灰度（默认关）：离线评测收益≈0，仅备查；绝不吞 recheck_ids，绝不加 moving/refresh 冲突轨迹。
                if memory is not None and _env_flag("MAHJONG_KNOWN_EXTRA_STABLE", "0"):
                    min_hits = int(os.environ.get("MAHJONG_KNOWN_EXTRA_MIN_HITS", "5") or 5)
                    known = _append_extra_stable_known(
                        memory, motion, known, exclude_ids=recheck_ids, min_hits=min_hits,
                    )
            else:
                # fast 帧也传已锁定框：新牌做单方向分类复核时跳过这些位置（MAHJONG_FAST_NEW_CLS=0 时不影响结果）
                known = memory.locked_boxes(motion)
```

配套的模块级纯函数（放在 `live_server.py` `_lock_recheck_budget` 附近，约 1377 行之后；逻辑与离线 `plan_known_boxes` 等价；`track_rows` 快照在锁内拷贝，避免遍历中途被识别/记忆锁改动）：

```python
def _append_extra_stable_known(
    memory: Any, motion: Any, base_known: Sequence[Sequence[float]], *,
    exclude_ids: Sequence[int] = (), min_hits: int = 5,
) -> list[list[float]]:
    """在基线 known 基础上只追加“已锁名、active、misses==0、连续>=3帧 det==label、无 refresh 累积”的非复核轨迹框。

    纯读取快照 + 纯函数过滤；默认不会被调用（MAHJONG_KNOWN_EXTRA_STABLE 默认 0）。
    """
    from mahjong.table_memory import ACTIVE, warp_box
    excl = {int(x) for x in (exclude_ids or ())}
    out = [list(b[:4]) for b in (base_known or ()) if b is not None and len(b) >= 4]
    seen_keys = {tuple(round(float(v), 4) for v in b) for b in out}
    with memory._lock:
        snap = [
            (int(tr.track_id), tr.label, int(tr.hits), bool(tr.confirmed), str(tr.state),
             int(tr.misses), bool(tr.moving), bool(tr.removed), str(tr.det_tile or ""),
             str(tr.refresh_tile or ""), list(tr.box))
            for tr in memory._tracks.values()
        ]
    for tid, label, hits, confirmed, state, misses, moving, removed, det_t, ref_t, box in snap:
        if tid in excl or not label or not confirmed or hits < min_hits:
            continue
        if state != ACTIVE or misses > 0 or moving or removed or ref_t or det_t != label:
            continue
        # 离线已验证：只要 exclude_ids 保留复核轨迹，附加 agree_streak 连胜条件与否结果完全等价（均零增量）
        b = warp_box(box, motion) if motion is not None else list(box[:4])
        if b is None:
            continue
        k = tuple(round(float(v), 4) for v in b)
        if k in seen_keys:
            continue
        seen_keys.add(k)
        out.append(b)
    return out
```

> 说明：上面草案中若去掉外部 `agree_streak` 状态（生产里维护一个 `dict[track_id, streak]` 或挂在 `memory` 上的非侵入字典即可，每帧按 `det_tile==label and misses==0` 递增、否则清零），离线已经验证**只要 `exclude_ids=recheck_ids` 保留，有没有 `agree_streak`（3 或 1）结果都是完全相同的零增量**。若主模型不想加任何状态，直接把 `agree_streak` 条件省掉即可，结论不变。

如果主模型更倾向改 `table_memory.locked_boxes` 签名（不推荐，改动面更大）：加关键字参数 `extra_stable: bool = False` 时也必须把 `exclude_ids` 的判断放在所有分支之前，并继续排除 `tr.moving`、`tr.label is None`、`tr.state != ACTIVE` 与 `tr.refresh_tile`，否则就会测出 `norg`/`rb` 那样的错名冻结回退。

---

## 8. 复现方式

```bash
# 纯函数单测（9 项通过，不读缓存、不加载模型）
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -B -X utf8 -m pytest -p no:cacheprovider tests/test_b_known_boxes_plan.py -q

# 调参缓存回放（需 outputs/pkg_live/.cpu_free 存在）
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -B -X utf8 outputs/pkg_live/b_known_boxes_eval.py --phase tune

# 留出集（已在定稿后跑过 1 次；请勿重复用留出集调参）
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -B -X utf8 outputs/pkg_live/b_known_boxes_eval.py --phase holdout --holdout-configs A_prod_detstrip,A_mem_label,B_extra_h5_s3_norg
```
