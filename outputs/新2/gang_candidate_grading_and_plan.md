# C 线 杠候选证据链 · 置信分级定义（v1, 2027-01-01, 新2 影子探索，不接生产）

> 一切数字出处：`outputs/新2/gang_evidence_stats.json`（脚本 `gang_evidence_stats.py`）与
> `outputs/新2/f8_diagnostics_stats.json`（脚本 `f8_diagnostics_stats.py`）。
> 代码实现（纯函数、无生产调用点）：`mahjong/gang_candidate.py`。开关：`MAHJONG_GANG_CANDIDATE_SHADOW`（默认 0）。

## 0. 背景与目标

- 暗杠（4 张扣牌）/ 加杠（碰后补第 4 张）的牌面**不进检测、实时识别不出** → 只能靠间接证据推断。
- 账本侧（DD 1610）：真暗杠若被标成 `ming_gang`，`meld_ledger_rows()` 按 claim 型副露记 1 笔吸收打牌
  （无 prev 证据时落 1 行 unknown, owner=None）→ **多记 1 行**。
- F8（DS 1400 审计）：我方弃牌漏检（牌没检出落桌）→ hint 照常设置 → 下家同名牌被锚成「我」，
  origin_side 错一家。
- 本轮目标：**只做定义 + 离线统计**，不接管轮转锚、不接生产。A 级精确率 ≥95% 才「议接管」。

## 1. 间接证据清单（证据码 → 强度，见 `mahjong/gang_candidate.py::EVIDENCE`）

| 证据码 | 强度 | 语义 | 数据来源 / 可得性 |
|---|---|---|---|
| `hand_same_tile_drop4` | strong | 本家手牌多重集一次少 4 张同名牌（无对应新弃牌行）→ 暗杠 | 本家手牌可见（HandStabilizer / stable_tiles）；他家手牌不可见 |
| `meld_zone_group4` | strong | 某副露带出现同带同牌 4 张（**框去重后**）→ 4 张明牌面 | cache rows / ledger melds；注意本测试集去重后 4 组=0 |
| `peng_upgrade_3to4` | strong | 同玩家同牌已有 3 张组（碰）→ 变 4 张 → 加杠/补杠 | melds 前后对照 |
| `claimed_discard_evidence` | strong | 4 张组有被拿走的同牌弃牌证据（from_track_id 非空 或 claimed 列表命中）→ 真明杠 | ledger from_track_id / claimed |
| `hand_total_drop_ge3` | weak | 本家手牌张数单步掉 ≥3（含识别抖动）| 手牌计数差分（噪声大）|
| `turn_skip` | weak | 出牌轮转跳位 / 摸牌节奏异常（杠后补牌再打）| 轮转锚（本轮不接管）|
| `same_player_double_discard` | weak | 同一玩家连续两次打牌 | 轮转锚 |
| `track_first_t_span_small` | weak | 同组 4 条同牌 track 首现时刻跨度 ≤0.5s（同刻出现）| ledger slots |
| `same_time_peng_duplicate` | **contradiction** | 同一时刻同玩家同牌另有 peng 记录（重复副露/双记账）→ 判 C | ledger melds |
| `track_first_t_span_large` | **contradiction** | 同组 4 条同牌 track 首现时刻跨度 >2s（跨时间拼接）→ 判 C | ledger slots |

判据阈值（代码常量）：`TRACK_SPAN_SAME_T=0.5s`、`TRACK_SPAN_LARGE_T=2.0s`。

## 2. 置信分级（`grade_gang_evidence`）

- **A 级**：≥2 条 `strong` 且无 `contradiction` → 可议接管。
- **B 级**：1 条 `strong`（或 strong + weak）→ 仅记录，不接管。
- **C 级**：只有 `weak`，或出现任一 `contradiction` → 仅记录 / 否决。
- 空：`tier=""`（无任何证据，不是候选）。

**A 级精确率判据**：`A_TIER_PRECISION_GATE = 0.95`。`a_tier_precision_gate(n_a, n_a_true)`：
`precision = n_a_true/n_a >= 0.95` 才算 pass；**n_a=0 不得算 pass**（`pass=False, note="no_samples"`）。
本轮只定义，**不接管**（`gate.note="gate_defined_not_taken_over"`）。

## 3. 离线证据统计（数字，脚本见 `outputs/新2/gang_evidence_stats.py`）

### 3.1 判据段：真机 60–160s 两趟内部账本（ledger_pass_00/01，GEMMA 1610）

- 副露总数 **15**（pass0 6 + pass1 9），action 分布：`peng 10 / chi 3 / gang 1 / ming_gang 1`。
- 4 张的杠类记录 **2 条**（13.3% of melds），逐条：
  - pass0 id5：`gang 南风` t=98.766 下家，source=meld_guard，uncertain=True，`from_track_id=None`，
    `from_player=''`，claimed 无匹配；**同刻同玩家同牌另有 peng 记录 id2**；track[81,52,61,104] 的
    首现时刻跨度 **13.859s**（>2s → contradiction）。
  - pass1 id1：`ming_gang 白板` t=78.875 上家，source=meld_zone，uncertain=False，`from_track_id=None`，
    `from_player=''`，claimed 无匹配；**同刻另有 peng 记录 id4**，且与 peng 共享 track_ids **[41,43]**。
- 两条杠类记录：`claimed_discard_evidence` 0/2；`same_time_peng_duplicate` 2/2；`track span>2s` 1/2。
  → 按分级均为 **C（contradiction）**；A 级候选 **0 条**（样本 n_a=0 → 精确率无法算，不通过判据）。
- 对照：15 条副露里 `from_track_id` 非空 3 条（全在 pass1 的 peng/chi），得到 claimed 证据的是
  非杠副露（正常明副露）。杠类 0/2 有 claimed 证据。

### 3.2 判据段：GT 60–160s 副露带标注（labels_v4）

- 60–160s 内有副露带标注的帧 **25**；每帧同(带,牌)最大组大小分布：`1:3, 2:1, 3:21`，**4+ 的帧 = 0**。
- 副露带组：上家副露带 白板×3、下家副露带 南风×3（与真机 ledger 的量级一致）；另有单张 1。
- 结论：**GT 60–160s 没有出现 4 张同带同牌组** → 可见面口径不支持「4 张明牌杠」的存在；
  与 3.1 的两条真机 gang 记录均被 GT 判 3 张控件（peng）一致（→ 重复副露/误标形态）。

### 3.3 回归/探索段：离线缓存（**不作判据**，按纪律只作回归）

| 缓存 | 帧数 | 手牌总降≥3 | 手牌同牌降≥4 | 副露带-原始4组帧 | 去重后4组帧 | 去重后3组帧 |
|---|---|---|---|---|---|---|
| dense_40_100_s3 | 201 | 15 | 0 | 9 | 0 | 4 |
| sparse_40_100_v5 | 67 | 9 | 0 | 3 | 0 | 1 |
| dense_100_145_s3 | 151 | 8 | 0 | 82 | 0 | 134 |

关键观察：
- **「副露带 4 张同牌」原始框信号在 100–145 出现 82 帧（54%），框去重（同带同牌中心距 ≤0.5 张牌
  视为同一张）后归 0** → 这类 4 组是同一张牌的重复检测框，不是真杠。去重是必做前提。
- 手牌「同牌一次 -4」在 3 缓存均为 0（真实暗杠样本为 0）。
- 手牌总降 ≥3 有 15/9/8 次，但几乎都不同牌（噪声）→ 只能当 weak 证据。

### 3.4 与已知副露的对照 + 真暗杠 vs ming_gang 误标区分特征

- 已知副露（真机 15 条）中 4 张杠类 2 条，**2/2 都与同刻同玩家同牌 peng 记录共存**；
  pass1 与 peng 的 track_ids 重叠 [41,43] → 同组重复副露（双记账），不是真杠。
- 区分特征（可用于 `gang_source` 判别）：
  1. `same_time_peng_duplicate`：同刻同玩家同牌另有 peng → `duplicate_of_peng`（应去重，不记账）；
  2. `from_track_id/claimed` 有无人为杠提供「明杠」的硬证据（claim 型）；
  3. `track_first_t_span` >2s → 跨时刻拼凑（不是同一刻 4 张）；
  4. 本家 `hand_same_tile_drop4` → 暗杠（他家不可见，不编造牌名）。

## 4. gang_source 证据链方案（给 DD 账本多记问题）

`gang_source_of(meld, claimed_tiles, has_prior_peng_same_tile, same_time_peng_duplicate, hand_same_tile_drop4)`
返回 5 值之一，`gang_ledger_effect` 给出账本影响：

| gang_source | 判定 | 账本效果 |
|---|---|---|
| `claimed_discard` | 有 claim 弃牌证据（from_track_id 非空或 claimed 命中） | `discard_kept=True`，记 1 笔打牌 |
| `hand_self_drawn` | 本家手牌同牌 -4 | `discard_kept=False`，0 笔 |
| `peng_upgrade` | 已有同牌 peng → 3→4 | `discard_kept=False`，0 笔 |
| `duplicate_of_peng` | 同刻同牌同玩家另有 peng | `discard_kept=False`，0 笔（去重）|
| `unknown_no_discard_evidence` | 4 张明牌无任何证据 | `discard_kept=False`，0 笔 |

→ 直接把「真暗杠被误标 ming_gang → 多记 1 行 unknown」收回：非 `claimed_discard` 的 4 张组
一律 `discard_kept=False`（0 笔打牌），不再产生吸收打牌行。建议 DD 在 `meld_ledger_rows()` 里
把 claim 型副露的吸收记账条件从「action in (chi/peng/ming_gang)」改为
「action in (chi/peng/ming_gang) **且** `gang_source == 'claimed_discard'`（对 4 张组）」。

## 5. 他家暗杠牌名未知显式建模（不编造）

- `unknown_posterior()` → `{}`（空分布 = 未知）；`is_unknown_posterior({}) == True`。
- `make_gang_candidate_event(...)` 返回 dict 与 Qwen 1710 `CandidateEvent` **字段同名同序**
  （17 字段：ceid/t_first/t_last/kind/posterior/evidence/status/track_id/seq/box/anchor_oid/source/
  confirmed_names/closed_reason/hand_provenance/obs_frames/anchor_source），
  扩展字段只增 `gang_kind/gang_tier/evidence_codes/tile_unknown`。
- 约定：`posterior == {}` + `tile_unknown=True` 表示「他家暗杠扣牌牌名未知」，**不得用剩余牌池猜牌名**。

## 6. F8 diagnostics：hint 无对应 discard 候选的超时降权（影子侧）

- `hint_timeout_weight(age_s)`：`age<=0.8s → 1.0`；`0.8..3.0s` 线性衰减；`>=3.0s → 0.0`；负 age → 0（不许未来 hint）。
- `hint_should_anchor(age_s, weight_floor=0.3)`：权重低于阈值只留诊断、不再作锚（不把下家牌锚成我）。
- 离线触发频次（Qwen 1710 shadow 三缓存）：hints 总 **7**，consumed **6**，expired（无对应候选）**1**（14.3%）；
  消费时 age（link_t - hint_t）：`[0, 0, 3.0, 0, 0, 0]` → 按降权曲线将降权 **1/6**（3.0s 那条）。
- 缓存段探索（不作判据）：手牌单张消失事件 38/15/19，其中 5s 内无桌面同牌匹配（漏检形态）18/8/7
  （rate 47.4%/53.3%/36.8%）。

---

## 7. v2 增补（2027-01-01 第三轮 · 影子候选生成器，不接生产）

- 代码：`mahjong/gang_candidate.py::GangCandidateGenerator` / `run_shadow`；开关
  `MAHJONG_GANG_CANDIDATE_SHADOW` 默认 `"0"`（关时 `run_shadow` 直接返回空、不迭代帧流；零生产消费、
  不接管轮转锚；唯一生产引用是 DD 在 `tm_melds.py` 的默认关闸门 `MAHJONG_GANG_SOURCE_LEDGER='0'` 内，
  只调 `gang_source_of`/`gang_ledger_effect` 两个纯函数，不调生成器）。
- 输入：帧流（`t / hand / rows`）与账本流（`melds / claimed / slots`）。
- 触发与分级（与 §1/§2 同一套 `EVIDENCE` 与 `grade_gang_evidence`）：
  - 强证据：`hand_same_tile_drop4`（本家手牌同牌单步 −4）、`meld_zone_group4`（副露带同牌框去重后 ≥4）、
    `peng_upgrade_3to4`（先见 3 张碰再 4 张 / 账本先碰后杠）、`claimed_discard_evidence`（from_track_id 或
    claimed 命中）；
  - 弱证据：`hand_total_drop_ge3`（手牌单步总降 ≥3）、`track_first_t_span_small`（≤0.5s）；
  - 矛盾：`same_time_peng_duplicate`（±1s）、`track_first_t_span_large`（>2s）。
  - 候选状态：生成时 `open`；`finalize()` 后 A/B→`settled`，C→`dropped`（`closed_reason`=分级原因）。
  - 账本与帧候选同牌 ±5s 合并证据并重分级（两组强证据 → A，如实测 example：帧 4 组 + 账本 claimed）。
  - 他家暗杠（`action=="an_gang"` 且 player≠我）→ `posterior={}`、`tile_unknown=True`，不编造牌名。
- 离线触发（`outputs/新2/gang_generator_trigger_stats.json`）：
  - 判据段 60–160s：`dense_100_145` 151 帧 → 8 候选（全 C，仅 `hand_total_drop_ge3`，A=0/B=0）；
    `ledger_pass_00` 1 候选 C（same_time_peng_duplicate + track span 13.859s）；
    `ledger_pass_01` 1 候选 C（same_time_peng_duplicate + track span 0.0s）；
    `dense_40_100_s3@t≥60` 134 帧 → 4 候选 C；GT 60–160 副露带 4 张组 0 帧 → 0 候选。
  - 回归段（不作判据）：`dense_40_100_s3` 201 帧 → 15 C；`sparse_40_100_v5` 67 帧 → 9 C。
  - **A 级候选 0 条**（`a_tier_precision_gate(0, 0)` → pass=False）；不调门槛凑数。
