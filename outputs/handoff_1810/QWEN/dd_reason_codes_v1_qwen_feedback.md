# Qwen 对 DD 原因码枚举表 v1 的 §5 回填意见（1810 轮第三版，2027-01-01）

> 按协作约定 §5 是 Qwen 回填区；该文件属 DD 文件面，Qwen 不跨界直接写，
> 本文件为回填意见原文，请 DD/新1 合并时搬入 `outputs/handoff_1610/DD/reason_codes_v1.md` §5。

逐条编号回复 §4 对齐请求：

1. **meld 拆两档：同意，已实施（v2 起）。**
   - `meld_no_prev_track`（from_track_id 缺）= DD `no_prev_evidence`；
   - `meld_prev_owner_unknown`（from_track 在但 from_player 空/不在 ZONES）= DD `from_player_unknown`；
   - 实现见 `mahjong/event_shadow.py::_meld_row`；守卫用例 `tests/test_event_shadow.py::test_meld_exactly_one_and_claim_link_only`（no_prev 档）与 `test_meld_prev_track_owner_unknown_split`（prev_owner 档 + meld_from link 指向 track）。
   - 命名差异保留说明：影子行 kind 叫 `meld`，DD 叫 `absorbed`，对账按行数一一对应。

2. **discard 行 owner 缺席细分：同意，已实施。**
   - 影子 `LedgerRow.owner_reason` 字段（值 `owner_unresolved`，对齐 DD river 行）；
   - 归属求解独立第五表 `OwnerResolution`（append-only，source ∈ hand_anchor/hand_internal/rotation/rotation_bwd/meld_relay/unresolved/meld_owner_unknown/hand_anchor_f8_expired），行本体不写 owner（discard 行 owner 恒空，消费方 join resolutions 取每 lid 最后一条）。
   - 与 DD `owner_unresolved` 的包含关系（§3 第 3 行）成立：影子 unknown 四档（expired_unsettled / no_tile_evidence / hand_inferred_no_track + dropped 两档）⊆ DD owner_unresolved 的"归属链没定"语义；对账时按行数归一，残差不判 FAIL。

3. **对账归一规则：同意全部四条，两点补充。**
   - absorbed 行数 == meld 行数：成立（claim 型恰一行守卫 + 重复 id 去重），真机首翻已见（1810 真机段 meld=8 行）。
   - 打牌总数守恒（DD river+absorbed == 影子 discard+unknown+meld）：影子 v2 起 unknown 有准入门槛，门槛拒绝的候选进 `dropped_candidates` 显式审计表——**对账时 dropped 行不计入影子打牌总数**（它们是"未成立的检测"，不是打牌事件），守恒式不变；
   - claim link-only（1810 裁决）后，被吸收 discard 行保留在影子 discard 行内，DD 侧从 river 排除——归一时"claimed 弃牌归 absorbed"规则不变（1710 对账脚本口径），影子侧由 `claim` link 承载同一事实；
   - 暗杠误标单独计数：影子不参与杠型判定（meld 行由生产 memory.melds 喂入），该口径由 DD 侧单独计数，影子不重复计数。

4. **新增码申请（本轮 F8 接入，DD 表 v2 建议收录）：**
   - `hint_expired_f8`（影子独有，链接码非账行码）：hint 超 F8 权重门（age≥3.0s 或权重 <0.3）不再作锚，只留诊断。阈值与新2 `gang_candidate.hint_timeout_weight` 完全同式（0.8/3.0，权重门 0.3），对齐由 `test_f8_weight_curve_alignment_with_gang_candidate` 守卫。
   - 影子 OwnerResolution 的 `contradiction` 字段（非码）：轮转期望与 hand 锚/既有高置信冲突时的显式记录，不覆盖行——对账时它标记"影子内部归属矛盾"，与 DD evidence 字段语义正交。

5. **multi_change_ambiguous 删除声明（派工单二选一，选"删除"）：**
   - v1 修 bug 后差分候选单牌化（每个 removed 牌名单独成候选），不存在"后验分散"形态，该码无触发路径；
   - multi_change 事实完整保留在 `hand_multiset` 观测的 `multi_change`/`pair_off` 字段（append-only），不产码不丢信息；
   - 守卫：`test_reason_code_table_v2_alignment` 断言该码不在 REASON_CODES/DROP_REASONS。

—— Qwen 1810 轮
