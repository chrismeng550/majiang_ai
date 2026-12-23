# Step 5A-R3：把“本家手牌少了一张”做成铁锚点（手牌出牌证据 v2）

日期：2026-12-23　基线：`299834c`（R2 完成后）　范围：`mahjong/live_server.py`（仅手牌/出牌证据部分）+ `tests/test_step5a_hand.py` + `outputs/pkg_step5/` 下 R3 自建数据/评估脚本。
未改 `mahjong/table_memory.py`（B 模型负责）、未改任何评测基准脚本、未跑在线 1x 基准（`bench_dynamic.py`）。

---

## 1. 手牌出牌真值（GT）与现状诊断

### 1.1 GT 构建：`outputs/pkg_step5/hand_discard_gt.jsonl`

来源：`data/learning/corrections.db`（`recognition_events` 用户人工录入事件、`corrections` 桌面牌纠正、`marks` HUD 人工标记）+ `outputs/pkg_step5/origin_gt.jsonl`（手来向人工核对过的出牌事件，E000–E100）。
筛选条件：纠正/事件把归属改成“我”（`对家→我`、`空→我`、`我→我` 等）或 origin_gt 判定为“我打出的牌”的时刻；`|Δt|<=1.0s` 的记录归为一个时刻簇（`gid`）。

- 共 **33 条记录 / 21 个时刻簇**，两段：40–100s（gid1–13）、280–320s（gid14–21）。
- 严格口径（`scoring=include`，单牌事件）**19 簇**；另 2 簇（gid14、gid21）是同一帧手覆盖多张牌的 `ambiguous` 多牌记录，单独统计不混入严格口径。
- 每簇可带多个候选牌名（如 gid1 5筒/2筒、gid2 白板/西风、gid5 2筒/西风×4、gid20 9万/8万），命中判定允许落在簇内任一牌名。
- 字段：`t, tile, source, evidence, tile_verified, confidence, note, gid, scoring, seg`。
- 构建脚本：`build_hand_discard_gt.py`；帧缓存：`build_hand_frames.py` → `hand_frames_cache.jsonl`（40–100s 每 0.3s、280–320s 每 0.3s，共 334 帧，仅手牌行 `tile/conf/box`，未过 TileVoter）。
- **GT 质量标注（必须如实说明）**：
  - 19 个严格簇中仅 7 簇 `tile_verified=true & high`；其余 12 簇是 `confidence=medium / tile_verified=false`（来源多为“对家→我”的人工纠正，或 origin_gt 的“触牌后回收”弱证据）。
  - 多个簇的牌名与同刻手牌画面**不一致**：如 gid7（64.58 1万）、gid8（65.63 西风）——60.4–65.2 的 13 张手牌里既没有 1万 也没有 西风；gid10（74.2 北风）、gid11（80.5 红中）、gid12（85.9 1条）——同刻手牌画面里同样不出现这些牌。因此这些簇在手牌差分口径下**物理不可观测**（见 1.4），不应算作证据层的漏报。
  - 画面与 GT 冲突的典型：65.5 摸 7筒 → 66.4 手牌变 13 张少“发财”（v2 报 67.0 发财），GT 记 69.24 发财（gid9）；75.7 白板→3条 的换牌（v2 报 78.1 白板），GT 在 74.2/80.5/85.9 记 北风/红中/1条；82.6 画面明确打出 9筒，GT 无此记录。此类冲突无法仅凭离线数据裁决，标 **未知**。

### 1.2 评估口径：`hand_discard_eval.py`

- 命中：`|t_pred - t_gt| <= 1.5s` 且牌名 ∈ 簇牌名集合（另报 `w3=3.0s` 宽松口径，覆盖 GT 时间戳偏差与确认耗时）。
- 指标：`prec_ev = 命中事件数 / 输出事件数`（事件级精确率）、`recall = 命中簇数 / 19`、`tile_acc`（命中里牌名等于簇主牌名的比例）。
- 两种观测节奏：
  - `dense`：每帧（0.3s）都观测手牌——衡量证据层本身质量；
  - `live`：复刻线上节奏——手牌锁定后只在每隔 `HAND_RECHECK_GAP=3.5s` 的复核帧观测，其余帧 `skip_hand`（`observe=False`）。
- 误报再按 `origin_gt.jsonl` 分类：落在别家出牌事件附近（`near_other_player`）/ 落在 unknown 事件附近（`near_unknown`）/ 附近无事件（`no_origin_event`）。

### 1.3 基线现状（旧 `TileVoter → HandStabilizer → HandLock`）

| 配置 | 输出事件 | 命中(1.5s) | prec_ev | 命中(3.0s) | prec_ev(w3) |
|---|---|---|---|---|---|
| baseline_dense | 5 | 0 | 0.000 | 1 | 0.200 |
| baseline_live | 3 | 1 | 0.333 | 2 | 0.667 |

基线事件（dense）：66.7 发财、76.0 白板、302.8 发财、310.3 2条、315.7 发财。问题：
1. **张数被遮挡帧污染**：`HandStabilizer` 把 9/10 张的遮挡帧当新基线（302.8 只剩 9 张仍报“发财”），随后恢复 10 张又被当成“摸牌/出牌”反复抖动（310.3、315.7 连环误报）；
2. **摸牌瞬时抖动**：摸牌被看到 1 帧又消失直接判出牌；
3. **顺序敏感**：换手/重排导致整手牌集合被当成变化；
4. **live 节奏下复核帧太少**：3.5s 采样经常正落在手臂遮挡帧上（只看到 10 张或 0 张），大量出牌窗口完全错过。

### 1.4 诊断统计（`diag_hand_frames.py`，结果见 `diag_r3.log`）

手牌帧统计（0.3s 采样，过滤后）：

| 时段 | 帧数 | 空帧 | 完整帧（n≥静息张数） | 遮挡帧（0<n<静息张数） |
|---|---|---|---|---|
| 40–100s | 200 | 6（3.0%） | 161（80.5%） | 33（16.5%） |
| 280–320s | 134 | 8（6.0%） | 105（78.4%） | 21（15.7%） |

v2 dense 逐帧 reason 占比（两段合计）：`stable 42.2%`、`occlusion 35.0%`、`confirming 9.6%`、`init_wait 4.5%`、`empty_obs 4.2%`、`discard 1.8%`、`draw 1.2%`、其余（init/reshuffle/state_reset/discard_tsumogiri）<1%。
→ **遮挡/残缺帧合计约 40%**，且高度集中在出牌时刻（手伸入出牌时正好挡住手牌），这是漏报与误报的主要来源。

GT 簇“可观测性”上限（GT 牌名是否在 ±窗口 内出现在识别到的手牌里）：

| 窗口 | 窗口内出现过该牌 | 出现且随后消失（手牌差分可见） |
|---|---|---|
| ±2.0s | 4 / 21 簇 | 1 / 21 簇（gid18 东风） |
| ±3.5s | 8 / 21 簇 | 4 / 21 簇（gid3/4 西风为 14 张摸牌态残留，实际有效仅 gid9 发财、gid18 东风） |

→ **在现有 40–100s / 280–320s 帧缓存与 GT 下，手牌差分能命中的簇上限约 3–4 个（≈15–20% recall）**，与“正确率 ≥80%”的目标不在同一分母上：多数 GT 簇的牌在画面手牌里根本不存在（GT 归属/牌名存疑或出牌时刻被遮挡）。该限制如实标为 **未知/受 GT 与遮挡限制**，不是 v2 逻辑能补的。

---

## 2. v2 手牌出牌证据层（`HandEvidenceTracker`）

仅改 `mahjong/live_server.py` 的手牌证据部分；不碰检测阈值、主模型、`table_memory.py`、归属判定逻辑。开关：`MAHJONG_HAND_V2=0` 回退旧 `HandStabilizer` 链路（`_hand_v2_enabled()`，默认开）。

### 2.1 更稳的手牌行集合：横带过滤 `_filter_hand_rows`

- 去掉无框/无牌名/`?`/`conf < 0.40` 的行；
- 手牌框横带：框中心 y 必须低于画面高度 55%；相对手牌横带基准（中位中心 y / 牌高 / 牌宽，`_hand_band_ref`）的中心 y 偏离 ≤0.42×牌高、牌高 0.55–1.80×、牌宽 0.50–1.90×；基准跨帧继承（行数 <3 时沿用旧基准，防止噪声帧带偏）；
- 同位置 IoU≥0.5 的重复框只保留置信度最高的一行；
- **牌名用 `tile_raw` 优先**（TileVoter 改写前）：新牌落在旧牌位置时跨帧多数票会把新牌压回旧牌名约 1.1s，改用单帧原始值 + 证据层的“整手集合连续确认”来保证一致性；
- 输出 `(保留行, 丢弃数, 新基准)`，供 `hand_evidence.rejected_rows` 与测试使用。

### 2.2 顺序无关 + 只信完整帧

- 手牌集合按 `_hand_tile_sort_key`（万→筒→条→风→箭）规范排序后用 `Counter` 比较 → 换手/重排不产生任何变化；
- 静息张数 `HAND_V2_REST_COUNTS=(1,4,7,10,13)`（13−3×副露），`_hand_rest_count(n)` 取“不小于 n−1 的最小静息张数”（14→13、12→13、9→10…），`full_n` 由最近 60s 窗口内看到的最大张数还原（遮挡只会变少、摸牌只短暂多一张）；
- `n < full_n` 的帧判 `occlusion`：不计入变化、不清 `_pending`；只有“同一残缺状态是静息张数、被完整看到 ≥3 次（或 ≥2 次且持续 ≥2s）、持续 ≥1.2s 且观测 ≥3 帧”才接受为新基线 `state_reset`（副露后 13→10 / 长期固定遮挡），**不产出出牌**；遮挡缝隙里闪一下的 10 张不会被当基线（修复了早期把 `full_n` 污染成 10 导致 61.0 误报“西风”的问题）。

### 2.3 状态机与去抖

`init_wait`（n<10 不建状态）→ `init` → `stable` / `draw`（纯增加立即采用，`_draw={"tile","t","obs"}`）/ `confirming`（完整帧上的变化需 `pending_obs>=3` 或 `>=2 且持续≥1.0s`）/ `occlusion` / `state_reset` / `empty`（连续空观测≥8 清空）。

出牌判定（仅完整帧 + 旧状态已稳定）：
- `discard_tsumogiri`：摸到的牌被完整看到 ≥2 帧后消失，`quality = 0.72 + 0.10·min(1, persist/0.6)`；摸牌只看到 1 帧就消失 → `draw_jitter`（不产出）；
- `discard`：1 换 1（旧状态稳定 ≥3 帧）或 14→13 净少一张（旧状态稳定 ≥2 帧），`quality = 0.55 + 0.15·min(3, obs) + 0.10·min(1, persist/0.6) + 0.05(净少一张) + 0.05(full_n≥13)`，上限 0.95；
- 13→12 无摸牌过程 → 视为遮挡不产出；多张缺失/整体换手持续 ≥4 帧且 ≥1.2s → `state_reset` 接受为新基线不产出。

### 2.4 与 `HandLock` / `memory` 的衔接

- 完整帧才喂 `HandLock`；`state_reset` 时 `hand_lock.reset(hs["tiles"], locked=True)`（避免 HandLock 仍持旧手牌导致后续误判）；
- `hs["discard"]` 仍按旧接口传给 `memory.update(..., hand_discard=...)`，不改 `TableMemory` 任何逻辑；
- `res["hand_evidence"]` 新增：`{"v2": True, "reason", "quality", "discard", "rejected_rows", "full_n", "pending"}`（旧链路为 `{"v2": False}` 字段缺失时不影响旧逻辑）；
- **线上提前复核**：`need_hand` 增加一条——v2 处于 `change_pending()`（完整帧待确认变化，或刚摸牌还没看到打牌）且距上次完整手牌识别 ≥`HAND_V2_RECHECK_GAP_S=0.6s` 时，提前做一次手牌复核；`MAHJONG_HAND_V2=0` 时该条完全不生效，旧节奏不变。只增加“手牌变化窗口内”的少量复核帧，不改变逐帧检测/跟踪/ROI 主链路。

---

## 3. 结果（`hand_discard_eval.py --detail`，`win=1.5s`，GT 19 簇）

| 配置 | 输出事件 | 命中簇 | recall | prec_ev | tile_acc | 命中(3.0s) | prec_ev(w3) |
|---|---|---|---|---|---|---|---|
| baseline_dense | 5 | 0 | 0.000 | 0.000 | – | 1 | 0.200 |
| baseline_live | 3 | 1 | 0.053 | 0.333 | 1.000 | 2 | 0.667 |
| **v2_dense** | 7 | 2 | 0.105 | 0.286 | 1.000 | 3 | 0.429 |
| **v2_live** | 4 | 2 | 0.105 | **0.500** | 1.000 | 2 | **0.500** |

v2_dense 事件：61.0 西风(q0.75, 命中 gid6 62.03)、67.0 发财(q0.75, w3 命中 gid9 69.24)、78.1 白板(q0.70, add 3条)、82.6 9筒(q0.82, discard_tsumogiri)、296.2 东风(q0.65, 命中 gid18)、307.6 发财(q0.65, add 7条)、319.6 1筒(q0.65, add 3条)。
v2_live 事件（含提前复核）：62.2 西风（命中 gid6）、67.9 发财（命中 gid9）、85.6 白板、310.0 发财。

要点：
1. **精度与召回均优于基线**：dense 事件级精确率 0→0.286（w3 0.429），live 0.333→0.500；漏报从 live 的 18/19 降到 17/19（严格口径下 GT 可观测上限内：gid9 发财、gid18 东风、gid6 西风 均被 v2 抓到）。
2. **误报性质（按 `origin_gt.jsonl` 分类）**：v2_dense 的 5 个未命中事件中 4 个附近只有 unknown 事件、1 个（67.0 发财）附近是下家 67.9 发财（`near_other_player=1`，`near_unknown=4`）；v2_live 的 2 个未命中中 1 个附近只有 unknown、1 个（85.6 白板）紧邻 origin_gt 记录的“我 85.9 1条”（时间对但牌名/延迟不一致）。基线 dense 的 302.8/310.3/315.7 遮挡连环误报（9–10 张残缺帧当基线 + 恢复后再抖动）在 v2 全部消失；v2_dense 未命中事件数 5（与基线持平），但事件总数 7 vs 5、命中 2 vs 0，且未命中事件都是“画面手牌确实持续变化”的真实差分（见第 4 点）。
3. **仍未达“正确率 ≥80%”**：根因是 1.4 的可观测性上限（±3.5s 仅 4/21 簇手牌差分可见，其中 2 簇还是 14 张摸牌态残留）——不是阈值问题，而是 GT 多数簇的牌不在画面手牌里 + 出牌瞬间手臂遮挡。**未达标如实记录，不调参凑数**。
4. 剩余 4 个未命中事件（78.1/85.6 白板、82.6 9筒、307.6/310.0 发财、319.6 1筒）都是“画面手牌确实发生了持续变化”的事件，只是 GT 未在 ±1.5/3.0s 记同一张牌（如 82.6 9筒 放大图确认打出 9筒，GT 无记录）；属于 GT 覆盖/冲突，标 **未知**。
5. 线上节奏提升明显来自“提前复核”：`v2_live` 从 3 事件 1 命中（prec 0.333）提升到 4 事件 2 命中（prec 0.500），且命中时间更贴近 GT（62.2/67.9 vs 64.6/71.8）。

---

## 4. 不变量与验证

- **全量 pytest**：`2 failed, 636 passed`——仅 2 个已知存量失败（`test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、`test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models`），无新增失败（日志 `pytest_full_r3.log` / `pytest_full_r3.xml`）。
- **新增回归**：`tests/test_step5a_hand.py` 21 个测试全过（横带过滤/置信度/去重/`tile_raw` 优先、静息张数映射、排序键、初始化门槛、顺序无关、摸切、摸牌抖动、14→13 净少一张、1 换 1 需稳定、遮挡帧不产出且不清 pending、残缺帧不触发、多张缺失不产出不出基线、换手 `state_reset`、副露后 10 张基线、临时低张数不当基线、`observe=False` 保状态、`change_pending` 覆盖摸牌窗口、quality 随确认递增、reset/empty）。
- **确定性回放** `outputs/pkg_step4/replay_track_switches.py`：`frames=112, events=16, dup_events=1`，与 R2 完全一致（`replay_r3.log`）。
- **静态链路零回归**：`tests/test_step5a_origin.py`、`tests/test_tile_vote.py` 与 R3 手牌测试合计 61 passed；旧 `MAHJONG_HAND_V2=0` 链路代码路径保留，`test_tile_vote.py::test_auto_worker_hand_rows_go_through_tile_voter` 通过。
- **延迟预算**：未跑在线基准（任务禁止）。新增开销仅限 v2 待确认/摸牌待打窗口内的提前手牌复核（每 ≥0.6s 最多一次，通常每次出牌多 1–2 帧 × ~0.45s）；无 v2 变化时不触发，`MAHJONG_HAND_V2=0` 时零开销。实际 `lag_p90` 影响 **未知**（需在线基准复跑确认，预计 <0.3s 预算内，但未实测不下结论）。

---

## 5. 给 TableMemory 侧（B 模型）的接口与建议

- `memory.update(..., hand_discard=hs.get("discard"))` 接口不变；v2 额外给出 `res["hand_evidence"]`：
  - `reason`：`discard` / `discard_tsumogiri` / `draw_jitter` / `state_reset` / `occlusion` / `stable` / `draw` / `empty`；
  - `quality`（0.55–0.95，`discard_tsumogiri` 0.72–0.92）：确认帧数、持续时长、是否净少一张、是否满手牌（13 张）的加权，建议在 `ev_hand` 融合时按 quality 做门控（如 <0.65 仅作弱证据）；
  - `full_n`、`rejected_rows`、`pending`：`full_n` 可辅助判断副露后静息张数，`pending` 表示变化尚未确认（此时 `discard=None`）。
- 建议：`ev_hand` 只应把 `reason in ("discard","discard_tsumogiri")` 且 `quality>=0.65` 的 `hand_discard` 当“我打出的牌”锚点；`state_reset`/`draw_jitter`/`occlusion` 仅更新手牌张数上下文，不可当出牌。
- 若要进一步提高召回：受 1.4 遮挡限制，需提升出牌瞬间的手牌可见性（提高复核频率只部分有效，live 已加提前复核），或把 `hand_discard` 与牌河/手来向证据联合，而不是继续放宽手牌差分阈值（会更早误报）。

## 6. 局限与未知

- GT 33 条 / 21 簇规模偏小且 12/19 严格簇置信度 medium，部分牌名与手牌画面冲突（gid7/8/10/11/12 等），限制评估结论的强度；
- 帧缓存只覆盖 40–100s 与 280–320s 两段，其余时段（0–40s、100–280s、320s+）未纳入离线评估，表现 **未知**；
- 78.1/85.6 白板、82.6 9筒、307.6 发财、319.6 1筒 与 GT 的冲突（画面变化真实但 GT 未记同牌）**未知**归属；
- 在线 `lag_p90` 与真实回放节奏下提前复核的收益 **未知**（未跑在线基准）；
- 摸切判定依赖“摸牌被完整看到 ≥2 帧”，若线上复核帧间隔仍为 3.5s 且未触发提前复核（如摸牌瞬间正好被遮挡），会退化为漏报而非误报（符合“误报比漏报更糟”的取舍）。
