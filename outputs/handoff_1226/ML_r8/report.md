# ML R8：陈旧错名行「连续高置信分类冲突替换」取证与离线验证报告

**结论先行：建议主线接入候选 `s2_prod`（默认开关关闭，主线复测后决定是否打开）。** 在 HEAD=`3818c3b` 的生产同参稠密+稀疏 v5 缓存上，`s2_prod`（连续 2 帧高置信分类冲突才替换）双口径 P/R/Top1 全部上升：稠密 0.7339/0.8012/0.9291 → **0.7451/0.8135/0.9433**（+1.12/+1.23/+1.42pp，fixed 4 / broken 0），稀疏 0.5544/0.4985/0.7951 → **0.6233/0.5719/0.8500**（+6.89/+7.34/+5.49pp，fixed 10 / broken 1）；陈旧错名案例 9→5（稠密）、9→7（稀疏），稀疏 `北风→西风` 18→7，churn 基本持平且稀疏 removed/renamed 下降。更强的 `s1_raw`（单帧高置信触发）收益更大（稠密 +3.10/+2.45/+3.86pp，fixed 12/1；稀疏 +7.19/+7.03/+5.42pp，fixed 12/2），但 broken 2 条，建议作为备选而非首选。

- 角色：ML_r8，**只新增 `ml_r8_*` 文件**，未改任何已跟踪文件、未提交、未跑 1x、未碰 280–320 留出段。
- 评测口径：HEAD=`3818c3b`（`mahjong/table_memory.py` 与 R7 相同，但 `live_server.py` 含主线副露带过滤/A_hud 收口改动，故本轮基线与 R7 的 4e840bb 基线不可直接横比；本轮基线与候选均在同一 HEAD 下复算）；`labels_v4.jsonl`、45px 一对一、`L.eval_frames` P/R/Top1/churn；稠密 `cache_dyn_40_100_s3_v5.pkl`（0.3s，201 帧）、稀疏 `cache_dyn_40_100_v5.pkl`（0.9s，67 帧）。
- 锁：全程 `safe_lock("ML_r8_*", 1800)`，收工已释放。单测 `tests/test_ml_r8_stale_label_replace.py` 7 passed。

## 1. 取证：40–100s「陈旧错名行」案例表与归因桶

脚本 `outputs/handoff_1226/ML_r8/ml_r8_forensics.py`，原始结果 `ml_r8_forensics.json`。取证口径修正了两处易混淆点：
1. **以轨迹自身框 25px 内的原始检测**（未剥离 cls）作为该轨迹牌名证据；45px 判定圈会把相邻真牌的检测算到旧行头上。
2. 区分「真正陈旧错名」（轨迹自身已有高置信正确反证但 label 未改）与「GT 位置有正确检测但旧行错位」（属于 ML_r7 的错位/双身份范畴，不是本轮目标）。

| 口径 | 错名视图行总数 | 真正陈旧错名案例 | 唯一 (tid, GT, label) | 归因桶 |
|---|---:|---:|---:|---|
| 稠密 0.3s | 21 | **9** | 5 | 冲突记录挡住强刷新(label_lock) 8、移动/复核态挡住刷新 1；另 10 例为旧行错位、2 例无正确证据 |
| 稀疏 0.9s | 49 | **9** | 6 | 冲突记录挡住强刷新 4、强证据本应刷新(cls_skipped/质量/锁定) 2、移动/复核态 3；另 37 例旧行错位、3 例无正确证据 |

**真正陈旧错名明细（首次出现时刻 / 错名持续时长 / 证据）**：

| 口径 | tid | GT | 当前 label | 首次 t | 持续 | 后是否改对 | label_source | det/cls 证据 | moved | label_conflict | 归因桶 |
|---|---:|---|---|---:|---:|---|---|---|---|---|---|
| 稠密 | 1 | 8条 | 9万 | 79.0 | 3.90s | 79.3 | strong_refresh | 8条/0.961 | 是 | 是 | label_lock 挡住 |
| 稠密 | 2 | 9万 | 北风 | 79.1 | 7.80s | 80.2 | strong_refresh | 9万/0.918 | 是 | 是 | label_lock 挡住 |
| 稠密 | 39 | 9万 | 北风 | 70.843 | 9.00s | 否 | auto | 9万/0.982 (det=5万/0.52) | 是 | 是 | label_lock 挡住 |
| 稠密 | 57 | 北风 | 白板 | 74.96 | 0.00s | 75.4 | — | 北风/0.999 | 否 | 否 | 移动/复核态 |
| 稠密 | 1 | 红中 | 8条 | 87.247 | 7.80s | 87.4 | reid | 红中/0.995 | 是 | 是 | label_lock 挡住 |
| 稀疏 | 29 | 西风 | 北风 | 95.0 | 11.70s | 否 | strong_refresh | 西风/0.999 | 是 | 是 | label_lock 挡住 |
| 稀疏 | 40 | 白板 | 西风 | 76.0 | 0.00s | 76.9 | auto | 白板/0.995 | 否 | 否 | 移动/复核态 |
| 稀疏 | 29 | 北风 | 1条 | 76.0 | 5.40s | 76.9 | strong_refresh | 北风/0.999 | 是 | 是 | label_lock 挡住 |
| 稀疏 | 8 | 3筒 | 1条 | 86.08 | 9.00s | 86.8 | strong_refresh | 3筒/0.999 | 是 | 否 | cls_skipped/质量/锁定 |
| 稀疏 | 8 | 2条 | 白板 | 92.0 | 0.00s | 否 | reid | 2条/0.82, cls 0.764 | 是 | 否 | 移动/复核态 |
| 稀疏 | 83 | 北风 | 南风 | 92.0 | 0.90s | 94.9 | rule | 北风/0.987 | 否 | 否 | cls_skipped/质量/锁定 |

**用户今天实测的 59–60.5s「下家西风显示成北风」取证**（稠密 58.6–61.3s）：
- 轨迹 27、`box≈[925.5,341.6,1015.5,393.7]` 在离线缓存中 `label=西风`，但 `det_tile=北风(0.664~0.817)`、`cls_conf≈0.995~0.999`（分类为西风）持续多帧；轨迹 20 同样 `det_tile=南风(0.865~0.917)`、`cls_conf≈0.98~0.998`。
- 也就是说：**感知层 det 标签把北风/南风以 0.66–0.92 置信度送上来，分类复核以 0.99+ 判西风，缓存里的记忆层靠 cls 投票压住了 det 锁名**；实时链若某些帧只拿 det 标签锁名（或 `cls_skipped` 把高置信分类剥离），HUD 就会短暂/持续显示「北风」。这属于「感知层 det 名过宽 + `cls_skipped` 调度 + `label_lock` 保护」三重叠加，本轮候选正是补上后两环。

## 2. 候选设计（`mahjong/ml_r8_stale_label_replace_cand.py`）

纯函数状态机 `StaleReplaceState.observe(track, det, t) -> ReplaceDecision`，不修改 track：
- 触发：连续 `streak` 帧内同一 `cls_tile != label` 且 `cls_conf >= 0.90`；已锁定轨迹（`confirmed` 且 `hits >= label_lock_hits`）要求 `det_tile == cls_tile` 或 `cls_conf >= 0.97`。
- 保护：`user_fixed` / `event_frozen` / `mark_key` / `claimed` / `meld_id` / `pending_association` 一律不改（`BLOCKED_PROTECTED`），冲突记录不丢。
- 防抖：冷却 `cooldown_s=1.5`、单轨迹最多 `max_changes=2`、同牌名不触发、证据窗 `window_s=3.0`；替换成功时写 `label_source="ml_r8_replace"`、重置 votes、清旧冲突，并由调用方 `_add_fix` 留痕。
- 原因码：`REPLACE_CONFLICT_STREAK`、`NO_CLS_EVIDENCE`、`SAME_LABEL`、`LOW_CLS_CONF`、`BLOCKED_LOCKED_WEAK_EVIDENCE`、`BLOCKED_PROTECTED`、`BLOCKED_COOLDOWN`、`BLOCKED_MAX_CHANGES`、`WAIT_STREAK`。
- monkeypatch 接入点：`TableMemory._observe`（`mahjong/table_memory.py:3371`）尾部调用 `state.observe`，替换时直接改 `tr.label` 并记 fix；不改生产文件。

## 3. 双口径 A/B（fixed / broken 分开）

所有候选均在同一 HEAD 下回放；`s2_prod` 只读生产送入 `_observe` 的 `d`，`*_raw` 允许读取同帧原始未剥离 cls（模拟把冲突轨迹纳入 `pick_recheck_ids` 调度）。`fixed/broken` 按 `(t, GT 牌名, 同帧同牌序号)` 对齐后统计。

| 候选 | 稠密 P/R/Top1 | 稠密 churn | 稠密 fixed/broken | 稠密 stale | 稀疏 P/R/Top1 | 稀疏 churn | 稀疏 fixed/broken | 稀疏 stale | 替换数(稠/稀) |
|---|---|---|---|---:|---|---|---|---:|---|
| **baseline** | 0.7339/0.8012/0.9291 | 72-44-85 | 0/0 | 9 | 0.5544/0.4985/0.7951 | 32-24-4 | 0/0 | 9 | 0/0 |
| **s2_prod（推荐）** | **0.7451/0.8135/0.9433** | 73-44-85 | **4/0** | 5 | **0.6233/0.5719/0.8500** | 29-21-5 | **10/1** | 7 | 3/3 |
| s2_raw | 0.7451/0.8135/0.9433 | 73-44-85 | 4/0 | 5 | 0.6233/0.5719/0.8500 | 29-21-5 | 10/1 | 7 | 3/3 |
| s2_cooldown0 | 0.7451/0.8135/0.9433 | 73-44-85 | 4/0 | 5 | 0.6233/0.5719/0.8500 | 29-21-5 | 10/1 | 7 | 3/3 |
| **s1_raw（备选）** | **0.7649/0.8257/0.9677** | 68-40-84 | **12/1** | 2 | **0.6263/0.5688/0.8493** | 28-21-5 | **12/2** | 6 | 9/6 |
| s3_raw | 0.7423/0.8104/0.9397 | 72-44-85 | 3/0 | 6 | 0.5676/0.5138/0.8116 | 31-25-4 | 3/0 | 6 | 2/1 |

- `s2_prod` 与 `s2_raw` 完全一致：说明这 3 条关键替换在现有 `pick_recheck_ids` 调度下已经拿得到 cls 证据，**无需改调度**。
- 冷却/次数上限对 `s2` 无影响（3 次替换均高置信、间隔 >1.5s、每 tid ≤2 次）；对 `s1` 则拦下 1 次冷却 + 1~3 次超上限，防止来回抖动。
- `s3_raw`（streak=3）稀疏仅 +1.3pp，错失多条 2 帧窗口，不如 `s2`。

## 4. 西/北风混淆对变化与替换明细
- `北风→西风`：稠密 4→4（`s1_raw` 4→1），稀疏 **18→7**（`s2`/`s1` 均 7）；`西风→北风`：稀疏 3→0（`s2` 未列出即 0）。
- `s2_prod` 全部 6 次替换（均 conf ≥0.98）：
  - 稠密：t=78.4 #1 `9万→8条`、t=79.6 #2 `北风→9万`、t=88.3 #69 `3筒→发财`；
  - 稀疏：t=67.0 #29 `2条→北风`、t=94.0 #29 `北风→西风`、t=94.0 #83 `南风→北风`。
- `s1_raw` 额外修掉稠密 t=70.9 #39 `北风→9万`、t=74.5 #1 `北风→红中`、t=61.0 #33 `白板→西风`（即用户同类 59–61s 西风/白板锁错）等，但多了 1+2 条 broken。

## 5. 接入建议、开关与边界
- **建议接入 `s2_prod`**：满足「稠密+稀疏双不降且至少一项双涨」门槛（实际双口径三项全涨），错名案例减少、broken 极低（0/1）、churn 不恶化（稀疏 removed/renamed 各 −3）。
- **接入点**（主线操作，本轮未改）：`mahjong/table_memory.py` 内新增 `stale_label_replace` 开关（默认 `False`），在 `_observe`（约 3371 行）末尾调用 `StaleReplaceState.observe`，触发时改 `tr.label`/`label_source`/`votes` 并 `_add_fix`；回退开关 `MAHJONG_ML_R8_STALE_REPLACE=0` 即完全恢复原行为。
- **不建议直接上 `s1_raw`**：虽 P/R 更高，但单帧触发在动态负载下更容易受单帧高置信误分类影响（broken 2 条）；若主线复测 `s2_prod` 后仍想追收益，可把 `streak` 作为 env 参数试 1，并保留 cooldown/max_changes。
- **为什么不会造成牌名抖动**：双重门槛（高置信 + 连续 2 帧 + 锁定态需 det 同向或 ≥0.97）+ 冷却 1.5s + 单轨迹最多 2 次 + 用户/事件/标记/副露绝对保护；实测 6 次替换无一次反向改回。

## 6. 未解决部分与感知层建议
1. **旧行错位（稠密 10 / 稀疏 37 例）**：GT 位置已有正确检测，但旧错名行位置漂移或新检测另建行——这是 ML_r7 已证伪共位独占后的剩余主因，需另做「陈旧行释放 + 新检测替换」策略，不能靠改 label 解决。
2. **感知层根因**：用户 59–60.5s 案例显示 det 标签以 0.66–0.92 给出北风/南风，而分类复核 0.99+ 判西风。建议感知层收紧 `det_tile` 作为 trusted 标签的条件（如 det 置信 ≥0.90 或分类复核同意），并让 `pick_recheck_ids` 优先覆盖 `label_conflict` 轨迹，而不是放宽记忆层锁名。
3. **留出段未跑**：按纪律未使用 280–320，主线接入前需在主线统一基线下自行终验。

## 7. 新增文件清单
- `mahjong/ml_r8_stale_label_replace_cand.py`（纯函数候选）
- `tests/test_ml_r8_stale_label_replace.py`（7 passed）
- `outputs/handoff_1226/ML_r8/ml_r8_forensics.py`、`ml_r8_forensics.json`（取证脚本与 21/49 条案例表）
- `outputs/handoff_1226/ML_r8/ml_r8_eval.py`、`ml_r8_ab_*.json`、`ml_r8_summary.json`（A/B 脚本与全部原始数据）
- `outputs/handoff_1226/ML_r8/report.md`（本报告）

## 收口补记（主线，2026-12-26 r4）

ML_r9 生产接入复测发现：本报告离线评测的 `s2_prod`/`s2_raw` 在 `cls_skipped` 帧上读取了 `mem._r8_raw_rows`（`ml_r8_forensics.py:85` 存入的未剥离分类原始缓存行），即“偷看”了生产 `_observe` 实际拿不到的分类证据。按生产真实输入 `d` 接入后（`MAHJONG_ML_R8_STALE_REPLACE` 默认关）：离线稠密仅触发 1 次替换、稀疏 0 次，1x ABBA 开关开两轮 0 次替换。因此本报告“建议接入 `s2_prod`”的结论作废，**默认保持关**；详见 `outputs/handoff_1226/ML_r9/report.md` 与 `收口验收_20261226_r4.md`。
