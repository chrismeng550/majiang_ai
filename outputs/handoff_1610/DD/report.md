# DD R29（第二十轮/1610）报告：meld_ledger 守恒账本层接线

日期：2026-12-31　角色：DD　仓库：`D:\ai\majiang_ai`，开工 HEAD=729ec43（r29），工作区在途改动 = 本角色接线本身（mahjong/tm_melds.py +95 / mahjong/flags.py +2 / tests/test_meld_ledger_1610.py 新增 10 用例）。
交付目录：`outputs/handoff_1610/DD/`。**接线轮：改 mahjong/tm_melds.py、mahjong/flags.py，新增 tests/test_meld_ledger_1610.py；零 commit（在途待主线审阅）**。

## 结论（一句话，给数字打头）
**meld_ledger 账本层已按 1510 设计稿落地：`meld_ledger_rows()` 纯读方法产三类账行（river/absorbed/meld_member），R1 三态显式 + R2 被吸收保账 + R3 每副露恰 1 笔打牌 + R5 一牌一账全过回归；守恒公式"静默丢失=0"在合成局与 conservation_audit 对账工具双验通过；两个新开关（MAHJONG_MELD_LEDGER / MAHJONG_MELD_GANG_SOURCE_MARK）默认 0，开关 0 时 update() 输出逐字节=现状。** 全量 pytest 干净重跑 **1715 passed, 3 skipped, 0 failed**（基线 1705 + 本轮新增 10）。账本层纯读不挂热路径，生产链路零行为变化——账行只有调用方显式调用时才产。

## 验收线对照（任务书 A/B/C/D）

| 验收线 | 结果 | 证据 |
|---|---|---|
| A. 开关 0 全链=现状 | ✅ | test_switch_off_produces_identical_update_output：开关 0/1 与默认环境下 update() 返回牌行逐字节一致（账本字段只进 mem.melds，不进牌行） |
| B. 开关 1 守恒公式+evidence+gang_unknown | ✅ | test_ledger_peng_absorbs_one_discard_with_evidence（absorbed 行带 evidence 字段+absorbed_track_id）、test_gang_source_mark_on_marks_unknown（4 张明牌杠 prev=None 时 gang_source="unknown"）、test_ledger_river_rows_three_states（三态显式，不许静默） |
| C. 账本喂 conservation_audit | ✅ | test_ledger_feeds_conservation_audit：账行→audit_slots 契约跑通，silent_lost=0、conservation_rate=1.0 |
| D. 全量门禁不降 | ✅ | 1715 passed, 3 skipped（基线 1705+10 新用例，5m08s 干净重跑） |

## 接线内容（file:line）

**1. mahjong/tm_melds.py（+95 行，守卫钉死改动面）**
- `_detect_melds` 转正块（:522-534）：吸收记账字段填充——`absorbed_evidence` 四级证据强度（hand > user > locked > origin > claim > turn > collision，全空 → "unknown"，落实主线 r29 裁定"账行必须带证据字段，没证据显式标 unknown"）+ `discard_kept`（chi/peng/ming_gang=1）+ `absorbed_track_id/absorbed_tile/absorbed_from_player`。
- gang 来源诚实标注（:417-424）：`prev=None` 的 4 张明牌杠在 MAHJONG_MELD_GANG_SOURCE_MARK=1 时标 `gang_source="unknown"`（1510 实测稀疏 93.1s 南风杠这种"可能实为暗杠"的形态；只加字段，action 消费链零碰——view_counter/history_sync 按 tiles 展开不受影响）。
- pending 转正清理（:574-578）：Step5B-R2 pending 锚点转正时 `pending_meld=False` + pending_melds 表清理。
- `meld_ledger_rows()`（:582-676，纯读方法）：三类账行——
  - `river`：确认入河弃牌（_chain 已排 predeal/meld_id/pending_association/meld_zone），account 三态=已识别归属（owner 非空）/未识别归属(显式)（owner=None 但账行存在，R1 不许静默）；
  - `absorbed`：每 discard_kept 的 meld 恰 1 行（R3"碰只算打出的 1 张"），account="被 {player} 的 {action} 吸收"，带 evidence/absorbed_track_id/meld_id；
  - `meld_member`：副露明牌成员行（R5：副露成员不是打牌，单独列示不入打牌账）。

**2. mahjong/flags.py（+2 行，全默认 "0"）**
- `MAHJONG_MELD_LEDGER`：账本层开关（纯读方法可调用，生产默认不挂热路径调用点）。
- `MAHJONG_MELD_GANG_SOURCE_MARK`：杠来源诚实标注开关。

**3. tests/test_meld_ledger_1610.py（新文件，10 用例）**
- flags 登记断言 + 纯读幂等 + peng 吸收 evidence + R3 1 笔账 + 牌河三态显式 + gang_source 开 0 无字段/开 1 标 unknown + 开关 0 字节级透传 + conservation_audit 喂账 + tm_melds 改动面 AST 守卫（钉基线 ef71950：新增方法只许 meld_ledger_rows，既有方法只许 _detect_melds 变化）。

## 守恒账本口径（对接 docs/目标_归属守恒原子状态_20261231.md）

- **R1 三态显式**：每张打出的牌必有账行——已识别归属/未识别归属(显式)/被副露吸收，无第四种静默。
- **R2 被吸收保账**：被碰/杠拿走的弃牌从牌河视图消失但账行保留（absorbed 行），牌名/归属/证据随行携带。
- **R3 每副露恰 1 笔打牌**：peng 3 张只记 1 笔打牌账（absorbed 行数=1），副露成员走 meld_member 行不入打牌账。
- **R5 一牌一账**：absorbed_track_id 与 river 行互斥（回归断言），一牌不重复记账。
- **gang 来源诚实**：无弃牌证据的 4 张明牌杠（暗杠或漏跟踪）按 discard_kept=0 记（宁缺勿错），开关 1 时显式标 gang_source="unknown"。

## 合成局时序要点（复现实测，给接线轮后来的角色）

peng 转正条件（tm_melds._detect_melds）：副露带 2 张同牌（pending 锚点，live_tracking=True + meld_zone_lookup）**且**牌河里那张同名牌 `_missing`（连续漏检 misses ≥ claim_miss=2）→ 第三张即被吸收弃牌。测试 `_seed_round` 时序：发牌 → 下家打白板 3 帧（中央牌河，不落副露带）→ 白板连续 2 帧消失 → 上家副露带 2 张白板出现 → peng 转正，absorbed_track_id=弃牌 track，absorbed_evidence="unknown"（弃牌 zone=对家来自纯轮转，无 hand 锚 → 按裁定显式标 unknown 而非谎称 turn 确证）。

## 与其他角色的分工边界

- **GEMMA**（全链审计）：已交付真机守恒首表（429 槽 99.5%）；本账本层是其"副露侧"对账数据源，audit_slots 契约已验证互喂。
- **RT**（提速线）：本接线零碰 known 匹配/容差链路。
- **主线**：账本字段全默认空/零，prod 不受影响；是否在 view_counter/diagnostics 挂账本消费点由主线裁决（任务书明示"生产默认不挂热路径调用点"）。

## 未竟事项（下轮候选）

1. `meld_ledger_rows()` 尚未挂任何生产消费点（诊断导出/对账工具）——任务书要求默认 0 不挂，等主线裁决挂点。
2. claimed 弃牌 label 被清空的形态（1510 解剖实测 tile=""）在账本层已由 from_tile 回填，但 track 本身 label 仍空——真机回放若发现账行 absorbed_tile 缺失，回填链路需加 from_tile 兜底。
3. an_gang/bu_gang 识别（MAHJONG_MELD_HAND_GANG 手牌 -4 事件）任务书明确排除，未接线。
