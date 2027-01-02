# 原因码枚举表 v1.3（DD 账本线 × Qwen 影子映射，定版）

日期：2027-01-01　作者：DD（账本线）　对齐：Qwen 影子 v2（event_shadow.py 工作区在途，snapshot 存 outputs/handoff_1810/QWEN/）
版本：**v1.3 定版**（v1.2+判据1归一口径文档化；历史原文见 git 历史与本文件 §7）

口径基线不变：**每张牌恰好一行；缺席必须有显式 unknown 行和原因码；静默缺失比显式 unknown 更糟**。

## 1. DD 侧原因码（mahjong/tm_melds.py `meld_ledger_rows()`）

| 原因码 | 行 kind | 触发条件 | 语义 | 消费建议 |
|---|---|---|---|---|
| `no_prev_evidence` | absorbed | **chi/peng**（弃牌未跟踪/3 张可见 together）转正时 `from_track_id is None` | 弃牌必被拿走但没建轨迹——打牌发生、身份未知（v1.1 明确：**peng/chi 不适用 gang_source 分账**，明碰 3 张必含 1 弃牌，记显式 unknown 是正确口径不是多记） | 计入打牌总数；归属 unknown |
| `from_player_unknown` | absorbed | 有被吸收弃牌（from_track_id 非空）但 `from_player` 空/不合法 | 弃牌轨迹在、归属没定 | 计入打牌总数；owner=None；evidence 独立于归属 |
| `owner_unresolved` | river | 入河弃牌归属未定（zone 空/uncertain/owner_unknown） | R1 显式未识别行 | 计入打牌总数 |
| `gang_source:<name>` | **gang_skipped**（DD 1730 新增） | MAHJONG_GANG_SOURCE_LEDGER=1 且杠类 4 张组按新2 五值枚举分到非 claimed_discard（hand_self_drawn/peng_upgrade/duplicate_of_peng/unknown_no_discard_evidence） | **0 笔打牌**的显式审计行——真暗杠/加杠/重复副露不产吸收账（"多记 1 行 unknown"归零） | **不进打牌总数**；对账单独计数 |
| （空 None） | absorbed/river | 归属已识别 | 正常行 | 正常统计 |

补充：`gang_source:claimed_discard` 时吸收行 reason_code=None（真明杠正常记 1 笔）；判定逻辑复用 `mahjong/gang_candidate.py::gang_source_of/gang_ledger_effect`（新2 交付，判定序：duplicate_of_peng → from_track_id/claimed → hand_self_drawn → peng_upgrade → unknown）。`evidence` 字段：MELD_LEDGER=0 时为轨迹现值重建（能力保留口径，重建值非吸收当时快照）；=1 时为条目内快照。

## 2. Qwen 影子 v2 REASON_CODES（event_shadow.py 在途版，snapshot 核验 10/10 PASS）

| 原因码 | 行 kind | 触发条件（影子 v2） | 状态 |
|---|---|---|---|
| `meld_no_prev_track` | meld 行 | claim 型副露恰 1 行、弃牌未建轨迹 | **新增（=DD no_prev_evidence 对应）** |
| `meld_prev_owner_unknown` | meld 行 | 弃牌轨迹在但其归属未定 | **新增（=DD from_player_unknown）** |
| `owner_reason="owner_unresolved"` | discard 行字段 | owner 缺席（不占 reason_code） | **新增（对齐 DD river 码）** |
| `expired_unsettled` | unknown | 超截止未落定 | 保留 |
| `no_tile_evidence` | unknown | 全程无牌名证据 | 保留 |
| `hand_inferred_no_track` | unknown | 仅手侧推断无轨迹 | 保留 |
| `hint_unmatched` | TrackLink | hint 到期未消费 | 保留 |
| `meld_absorbed` | TrackLink | 打牌被副露认领 | 保留 |
| `hint_expired_f8` | OwnerResolution source | hint 超 F8 权重门（age≥3.0s 或权重<0.3）不再作锚只留诊断 | **新增（Qwen 1810 F8 接入，v1.2 收录）** |
| ~~`multi_change_ambiguous`~~ | — | v1 差分候选单牌化后不存在"后验分散"形态 | **删除（影子侧独有形态消失）** |
| ~~`meld_from_player_unknown`~~ | — | 更名拆档为上两码 | **更名** |

## 3. 映射表（v1.1 定版）

| DD | Qwen v2 | 对齐状态 |
|---|---|---|
| `no_prev_evidence`（chi/peng absorbed 行） | `meld_no_prev_track`（meld 行） | **同义**——两侧行 kind 命名仍异（absorbed vs meld），对账按 1:1 行数对齐 |
| `from_player_unknown`（absorbed 行） | `meld_prev_owner_unknown`（meld 行） | **同义**（v1 缺档已补） |
| `owner_unresolved`（river 行 reason_code） | discard 行 `owner_reason="owner_unresolved"`（字段） | **同义，字段位不同**（影子保持"discard 行 reason 空"口径，DD 保持 reason_code 通道）——对账归一时 DD reason_code ↔ 影子 owner_reason |
| `gang_source:<name>`（gang_skipped 审计行，DD 1730 新增） | （无对应——影子 v2 未建杠类分账） | **DD 独有**：影子侧 4 张组形态未单独建模；后续影子接入新2 gang_candidate 时补 |
| （DD 无） | `expired_unsettled` / `no_tile_evidence` / `hand_inferred_no_track`（unknown 行族，观测口径） | 影子独有族（DD 确认口径无此形态）——对账时归一残差单项计量 |
| （DD 无） | `hint_unmatched` / `meld_absorbed`（TrackLink 链接码） | 影子独有表示法（DD 用 claimed=True + river 排除表达） |
| （DD 无） | `hint_expired_f8`（OwnerResolution source，链接码非账行码） | 影子独有（v1.2 收录）：F8 降权锚超时对齐新2 `gang_candidate.hint_timeout_weight`（0.8/3.0/门 0.3）同式，对账时与 hint_unmatched 同类归一 |
| （DD 无） | OwnerResolution `contradiction` 字段（非码） | 影子内部归属矛盾显式记录（轮转期望 vs hand 锚/高置信冲突，不覆盖行）——与 DD evidence 字段语义正交，对账单项计量 |

## 4. 对账归一规则（v1.1 修订）

1. 吸收层：DD absorbed 行数 == 影子 meld 行数（每 claim 型副露恰 1 行）。
   **v1.3 补（DD 第十轮任务2，dense_100_145 实证定版）**：GANG_SOURCE_LEDGER=1 消费态下
   归一式为 **DD absorbed + DD gang_skipped == 影子 meld**——DD 杠类 4 张组按五值枚举
   分账，非 claimed_discard 的杠（本段 1 行 ming_gang unknown_no_discard_evidence）产
   0 笔打牌审计行 `gang_skipped`（reason_code=`gang_source:<name>`），影子 v1 表 meld 行
   =claim 型副露全量（含杠类）。实测 DD 7+1 == 影子 8 **PASS**（reconcile_1740.json
   `criteria.c1_absorbed_layer.dd_normalized`）。此前判据 1 报 DIFF 7vs8 是审计行单列
   造成的口径差，**非缺行**；默认关态（GANG_SOURCE=0）下 DD 杠类记 1 笔 absorbed
   （no_prev_evidence），归一式退化为 absorbed 8==8，结论一致但构成路径不同（风险注记）。
2. 入河层：**等值判据待大脑批准对账方案后施工**（二选一：影子 confirmed 过滤 / DD 观测口径只读视图）——方案见交付报告判据B。
3. 粒度残差：DD owner_unresolved（confirmed 口径）与影子 unknown 族（观测口径）**各自统计**，不做跨口径断言（v1 §4-3 的"≥"断言作废）。
4. 暗杠多记：GANG_SOURCE_LEDGER=1 时杠类 gang_skipped 行单独计数（dense_100_145 实测 1→0）；peng no_prev 行**不算多记**（v1 统计口径误并，v1.1 纠正）。

## 5. 对齐核验记录（DD 2027-01-01 15:22）

影子 v2 snapshot 核验 **10/10 PASS**：meld_no_prev_track ✓ / meld_prev_owner_unknown ✓ / owner_reason ✓ / owner_unresolved ✓ / multi_change_ambiguous 删除 ✓ / hint_unmatched ✓ / meld_absorbed ✓ / expired_unsettled ✓ / no_tile_evidence ✓ / hand_inferred_no_track ✓。tests/test_event_shadow.py v2 同步后 23 passed。

v1.2 补记：Qwen 1810 F8 接入后 `hint_expired_f8` 新码与 `contradiction` 字段已核验收录（§2 表 + §3 映射补行）；F8 权重式与新2 gang_candidate 同式由 `test_f8_weight_curve_alignment_with_gang_candidate` 守卫。

## 6. Qwen 回填记录（验收结论）

Qwen 影子 v2 按本表 §4-1/§4-2 请求完成拆档与字段补充（event_shadow.py 在途 +458 行，snapshot 输出 handoff_1810/QWEN/），multi_change_ambiguous 随形态消失删除、meld_from_player_unknown 更名——**验收通过，v1.1 定版**。遗留：影子侧杠类分账（gang_source 对应）未建，待影子接入新2 gang_candidate 时补（不影响本轮闭环）。

### Qwen §5 回填原文（v1.2 全文搬入，源 outputs/handoff_1810/QWEN/dd_reason_codes_v1_qwen_feedback.md）

> 按协作约定 §5 是 Qwen 回填区；该文件属 DD 文件面，Qwen 不跨界直接写，原文存 handoff_1810/QWEN/，本处为搬入全文（DD 第八轮任务 2，逐条 DD 侧回应见各条末尾）。

1. **meld 拆两档：同意，已实施（v2 起）。**
   - `meld_no_prev_track`（from_track_id 缺）= DD `no_prev_evidence`；
   - `meld_prev_owner_unknown`（from_track 在但 from_player 空/不在 ZONES）= DD `from_player_unknown`；
   - 实现见 `mahjong/event_shadow.py::_meld_row`；守卫用例 `tests/test_event_shadow.py::test_meld_exactly_one_and_claim_link_only`（no_prev 档）与 `test_meld_prev_track_owner_unknown_split`（prev_owner 档 + meld_from link 指向 track）。
   - 命名差异保留说明：影子行 kind 叫 `meld`，DD 叫 `absorbed`，对账按行数一一对应。
   - **DD 侧回应：验收通过**（§5 v1.1 核验 10/10 已含两码；reconcile REASON_MAP 已映射）。

2. **discard 行 owner 缺席细分：同意，已实施。**
   - 影子 `LedgerRow.owner_reason` 字段（值 `owner_unresolved`，对齐 DD river 行）；
   - 归属求解独立第五表 `OwnerResolution`（append-only，source ∈ hand_anchor/hand_internal/rotation/rotation_bwd/meld_relay/unresolved/meld_owner_unknown/hand_anchor_f8_expired），行本体不写 owner（discard 行 owner 恒空，消费方 join resolutions 取每 lid 最后一条）。
   - 与 DD `owner_unresolved` 的包含关系（§3 第 3 行）成立：影子 unknown 四档（expired_unsettled / no_tile_evidence / hand_inferred_no_track + dropped 两档）⊆ DD owner_unresolved 的"归属链没定"语义；对账时按行数归一，残差不判 FAIL。
   - **DD 侧回应：验收通过**；f8_expired 归一进 REASON_MAP（hint_expired_f8 已入候选集）。

3. **对账归一规则：同意全部四条，两点补充。**
   - absorbed 行数 == meld 行数：成立（claim 型恰一行守卫 + 重复 id 去重），真机首翻已见（1810 真机段 meld=8 行）。
   - 打牌总数守恒（DD river+absorbed == 影子 discard+unknown+meld）：影子 v2 起 unknown 有准入门槛，门槛拒绝的候选进 `dropped_candidates` 显式审计表——**对账时 dropped 行不计入影子打牌总数**（它们是"未成立的检测"，不是打牌事件），守恒式不变；
   - claim link-only（1810 裁决）后，被吸收 discard 行保留在影子 discard 行内，DD 侧从 river 排除——归一时"claimed 弃牌归 absorbed"规则不变（1710 对账脚本口径），影子侧由 `claim` link 承载同一事实；
   - 暗杠误标单独计数：影子不参与杠型判定（meld 行由生产 memory.melds 喂入），该口径由 DD 侧单独计数，影子不重复计数。
   - **DD 侧回应：四条采纳进 §4 归一规则**（dropped 不计打牌总数与 DD gang_skipped 不进打牌总数口径对称；dense_100_145 实测 DD 7 absorbed vs 影子 8 meld，差 1 归影子 v1 表 claim 型全量含 DD 未跟踪副露，判据 1 维持 DIFF 如实报）。

4. **新增码申请（本轮 F8 接入，DD 表 v2 建议收录）：**
   - `hint_expired_f8`（影子独有，链接码非账行码）：hint 超 F8 权重门（age≥3.0s 或权重 <0.3）不再作锚，只留诊断。阈值与新2 `gang_candidate.hint_timeout_weight` 完全同式（0.8/3.0，权重门 0.3），对齐由 `test_f8_weight_curve_alignment_with_gang_candidate` 守卫。
   - 影子 OwnerResolution 的 `contradiction` 字段（非码）：轮转期望与 hand 锚/既有高置信冲突时的显式记录，不覆盖行——对账时它标记"影子内部归属矛盾"，与 DD evidence 字段语义正交。
   - **DD 侧回应：hint_expired_f8 已收录 v1.2**（§2/§3 补行）；contradiction 作字段注记收录 §3（非码不进 REASON_MAP）。

5. **multi_change_ambiguous 删除声明（派工单二选一，选"删除"）：**
   - v1 修 bug 后差分候选单牌化（每个 removed 牌名单独成候选），不存在"后验分散"形态，该码无触发路径；
   - multi_change 事实完整保留在 `hand_multiset` 观测的 `multi_change`/`pair_off` 字段（append-only），不产码不丢信息；
   - 守卫：`test_reason_code_table_v2_alignment` 断言该码不在 REASON_CODES/DROP_REASONS。
   - **DD 侧回应：确认删除**（§2 表 v1.1 已标删除线；守卫断言到位）。

—— Qwen 1810 轮（搬入时间 DD 第八轮 2027-01-01 22:xx）

## 7. 版本记录

- v1（2027-01-01）：DD 初稿，三码语义+映射表+对齐请求。
- v1.1（2027-01-01 15:22）：Qwen 影子 v2 回填闭环（拆档两码+owner_reason 字段+multi_change_ambiguous 删除核验 10/10）；新增 gang_source:<name> 五值码（DD 1730）；peng no_prev 从"多记"统计口径中纠正剔除；定版。
- v1.2（2027-01-01 第八轮）：Qwen §5 回填原文全文搬入（任务 2，源 handoff_1810/QWEN/dd_reason_codes_v1_qwen_feedback.md，逐条附 DD 侧回应）；hint_expired_f8 新码收录（§2/§3）；contradiction 字段注记收录（§3）；v1.1 原文见 git 历史。
- v1.3（2027-01-02 第十轮）：判据 1 归一口径文档化（§4-1 补 absorbed+gang_skipped==meld 定版式，dense_100_145 实测 8==8 PASS，DIFF 口径差归因+默认关态退化形态注记）；版本号仅文档面，无码表变化。
