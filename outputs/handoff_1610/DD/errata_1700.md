# DD 勘误附录（2026-12-31，主线 r30 纪律修复轮）

口径修正依据：用户派工单原则纠正（**账本第一性原理 = 每张牌恰好一行、缺席必须有显式 unknown 行和原因码；静默缺失比显式 unknown 更糟**）+ 主线裁决 §3（docs/主线裁决_外援报告_20261231.md）。本文逐条列既往报告中**因口径修正需撤回或标注**的结论。

## 一、outputs/handoff_1510/DD/report.md（账本解剖与设计稿）

| # | 原结论 | 处置 | 修正说明 |
|---|---|---|---|
| 1 | "暗杠 0 张 → 按 discard_kept=False 记（**宁缺勿错**）"；"gang 来源诚实：无弃牌证据的 4 张明牌杠按 discard_kept=0 记（宁缺勿错）"（report.md 尾部口径节 + design_1510 场景 c） | **撤回** | "宁缺勿错"与账本第一性原理冲突：claim 型副露（吃/碰/明杠）必然吸收 1 张弃牌，弃牌没被跟踪到只是**归属未知**不是**没打牌**。discard_kept=False 丢行 = R1 禁止的静默丢失（主线裁决 §3 第 4 条坐实）。修正：claim 型恰 1 行 owner=None 显式 unknown 行，reason_code="no_prev_evidence"。真暗杠（4 张同刻自己摸齐）当前识别不出来，仍标 ming_gang 是**识别局限**，账本按显式 unknown 记 1 笔——这 1 笔宁可多记可审计，不可静默丢。 |
| 2 | "新字段全默认空零行为变化"（设计稿"新字段"节） | **标注** | 设计意图正确但 1610 接线执行时未做门控，字段无条件写入（见下）。设计稿本身无错，执行偏差。 |

## 二、outputs/handoff_1610/DD/report.md（meld_ledger 接线）

| # | 原结论 | 处置 | 修正说明 |
|---|---|---|---|
| 1 | "开关 0 时 update() 输出逐字节=现状……生产链路零行为变化"（验收线 A） | **撤回（关键）** | 只覆盖 update() 返回的牌行；**mem.melds 条目在开关 0 时含 6 个账本键**（discard_kept/gang_source/absorbed_track_id/absorbed_tile/absorbed_from_player/absorbed_evidence），经 live_server.py:1210 `res["melds"]=[dict(m) for m in memory.melds[-6:]]` 直进眼镜 API payload → **开关 0 时对外 API 输出形状已变**（主线裁决 §3 第 3 条加重项）。本轮修复：吸收字段受 MAHJONG_MELD_LEDGER 门控，字节级证据 byte_equiv_evidence_1700.json verdict=BYTE_IDENTICAL（peng/gang 两场景）。 |
| 2 | "R5 一牌一账：absorbed_track_id 与 river 行互斥（回归断言）" | **撤回** | 原 1610 断言写错位置（river 行恒无 absorbed_track_id 字段，断言恒真）。实际 `_chain()` 不排 claimed 轨迹 → 被吸收弃牌同时产 river 行 + absorbed 行 = **双重记账**。本轮修复：meld_ledger_rows 排除 claimed 轨迹；新断言按 track_id 集合验证（test_meld_ledger_gate_1700.py::test_absorbed_discard_not_double_counted_as_river）。 |
| 3 | "gang_source 开关 0 无字段（行为与现状一致）"（test_gang_source_mark_off_by_default_no_field 的断言 `.get("gang_source","")==""`） | **标注** | 断言措辞误导：开关 0 时旧测试断言的是"键存在且为空串"，实际本轮修复后键**不存在**（门控）。`.get(...,"")==""` 对缺失键也通过，测试未破裂但语义已由 test_meld_ledger_gate_1700.py::test_ledger_off_melds_entry_has_no_ledger_keys 取代（精确断言键不存在）。 |
| 4 | "守恒公式'静默丢失=0'在合成局与 conservation_audit 双验通过"（验收线 B/C） | **标注** | 守恒公式在**有 prev 的合成局**成立；prev=None 的 claim 型副露（meld_visual 3 张可见、4 张明牌杠）在旧口径下 0 行账——"静默丢失=0"的声称对这类形态**不成立**。本轮修复后 claim 型恒 1 行（显式 unknown），静默丢失才对所有 claim 形态成立。 |
| 5 | "全量 pytest 1715 passed, 3 skipped, 0 failed"（验收线 D） | **标注** | 该数字本身真实（当时工作区态），但其中 test_ledger_peng_absorbs_one_discard_with_evidence / test_gang_source_mark_on_marks_unknown 两个用例**未设 MAHJONG_MELD_LEDGER=1**，实际验证的是"开关 0 时条目含账本键"这一后来被裁决为违规的行为——门禁过了但门禁本身没盯住门控。本轮两用例已补 monkeypatch.setenv 并改按新口径断言。 |
| 6 | "absorbed_evidence……全空 → 'unknown'，落实 r29 裁定"（接线内容节） | **维持** | 该字段语义（弃牌归属证据强度）本轮保留；变化只在写入门控（开关 1 才写条目）与读取端反推（_evidence_tier 同判定序重建，开关 0/1 账行一致）。 |

## 三、口径变更总表（供主线合并时复核）

| 项 | 旧口径 | 新口径（本轮定稿） |
|---|---|---|
| mem.melds 条目形状 | 恒含 6 账本键 | MAHJONG_MELD_LEDGER=1 才含；=0 与基线 ef71950 逐字节等价 |
| res["melds"] API 面 | 开关 0 已变形状（违规） | 开关 0 恢复基线形状；开关 1 才带账本键 |
| claim 型副露账行 | discard_kept=False 时 0 行（静默丢失） | 恒 1 行；无 prev 证据 → owner=None + reason_code="no_prev_evidence" |
| 被吸收弃牌 river 行 | _chain 不排 claimed → 双重记账 | meld_ledger_rows 排 claimed=True（R5 真·一牌一账） |
| river 未识别行原因码 | 无 | reason_code="owner_unresolved"（显式三态） |
| absorbed_evidence 读取 | 只从条目字段 | 条目有→用；无→从 from_track_id 轨迹现值按同判定序重建（开关 0/1 账行一致） |

## 四、未受影响的既往结论

- 1510 解剖数据（ming_gang 疑似错标实例、副露 from_track 命中率 33%–100%、稀疏回溯 33%）——**不受口径修正影响，仍有效**。
- 1510 设计稿的账本层结构与守恒公式框架——**方向维持**（主线裁决 §2：D 方案修改后采纳，先修 DD1610 缺陷再并入事件层影子）。
