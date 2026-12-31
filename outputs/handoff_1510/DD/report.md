# DD R24（第十九轮/1510）报告：归属守恒"打牌↔副露"对应关系解剖

日期：2026-12-31　角色：DD　仓库：`D:\ai\majiang_ai`，开工 HEAD=9d904e4（r27续2），fce713b 为其祖先 ✅（期间主线推进 r27/r28 三提交；工作区在途 = RT 1510 K1 保守档 tm_history/flags +8 行 + test_known_supply_wide.py 7 用例，非本角色改动，未触碰）
交付目录：`outputs/handoff_1510/DD/`。**只读解剖轮：零改 mahjong/ 与 tests/，零 commit**。

## 结论（一句话，给数字打头）
**副露吸收的"账"在 melds 字典里已有完整数据（被吸收牌 100% 记 claimed_by/from_track），但账本层缺三块：被吸收牌在牌河显示上静默消失（history_rows 排除 claimed，tm_history.py:32）、暗杠/加杠根本不可能被识别（_meld_from_labels 只从可见明牌凑，扣着的 4 张不进检测 → 0 张规则是"看不见"而非"实现了"）、4 张明牌杠在无消失弃牌时硬标 ming_gang 实为来源未知。** 两缓存实测：副露 4 笔（peng 3 / ming_gang 1 / an_gang 0 / bu_gang 0）、回溯成功率 稠密 1/1=100%、稀疏 1/3=33%（2 笔无消失弃牌 → from_player 空）、被吸收牌 claimed 后 0 笔留在牌河账（全部只在 melds 字典）、错算风险 = 消费端口径（view_counter.py:65-67 把副露 tiles 全按张计入 seen——记牌器口径没错但审计若拿它当打牌账就 3 张算 3 笔）。全量 pytest 干净重跑 **1698 passed, 3 skipped, 0 failed**（基线 1691 + RT 在途 7 用例）。

## 阶段① 现状解剖（file:line，只读）

**1. 识别链走到哪一步**
- `_detect_melds`（tm_melds.py:243-540）：扫描副露带内连通分量（:298-315 同带+≤1.35 张牌距离扩张）→ `_meld_from_labels` 凑 chi/peng/gang（:151-187）→ 两类候选：完整可见 3-4 张（:338-370）或"2 可见+1 消失弃牌补全"（:371-394，prev 从 `_history()` 里 `_missing` 且 6s 内的轨迹找，:326-331）→ 多候选用 `_meld_candidate_score` 择优（:396-406）→ 转正。
- `meld_id` 打在**明牌轨迹**上（:491-502，zone_source="meld"、confirmed=True）；**被吸收弃牌**（prev）不打 meld_id，打 `claimed=True + claimed_by=玩家`（:505-507）。
- **执行玩家有记录**：四级证据 `meld_zone > origin > claim > meld_visual`（:416-450），写入 `melds[i].player`（:511）；**用了哪张打牌有记录**：`from_player`（prev.zone，:515）+ `from_tile`（:516-517）+ `from_track_id`（:520）。**但 2/3 缺口**：prev 找不到时 from_* 全空（R4 的"用了哪张打牌"就缺了）。

**2. `_set_meld_override` 优先级**（:189-199 + table_memory.py:260/452-456）
- 副露者接棒锚 `_meld_override`（12s 过期，table_memory.py:256-259）在 expected 链中优先级：`_next_override > _meld_override > _next_turn（轮转计数器）> _next_of(_last_player)`。即**副露接棒 > hand 锚**（hand 锚与 expected 冲突时只有 `_turn_certain` 时才被压回 turn，table_memory.py:458-462；轮转计数器 `_rot_advance` 对 meld_id 轨迹不消耗槽位 tm_turn.py:101-102）。

**3. 明杠 vs 暗杠 vs 加杠**
- 代码**有概念**（events.py:41-43 MELD_ACTIONS/CONCEALED_ACTIONS、state_events/rules/view_counter 全家族都认 an_gang/bu_gang），但 **TableMemory 识别层产不出来**：`_meld_from_labels` 只从可见明牌凑；`_detect_melds` 唯一的杠区分是 :409-412「有消失弃牌补全的 gang → ming_gang」。暗杠（扣着的 4 张）不进检测、加杠（peng+1）无查重升级路 → **缺的信息 = 第四张来源（弃牌补全证据）+ 手牌 -4 事件（HandStabilizer net=-4）**。

**4. 1 张 vs 3 张**
- TableMemory 链内**没有**把 3 张全记成打牌：轮转槽位只被"入河弃牌"消耗（meld_id/claimed 都不占槽，tm_turn.py:101），打牌账天然 1 张。**错算风险在消费端**：`view_counter.py:65-67` 副露 event.tiles 逐张计入 seen（记牌器口径=桌上 3 张，没错）；`history_sync.py:61` `_meld_tiles` 也按 3/4 张展开——**审计口径若拿这两个当"打牌账"就会 3 张算 3 笔**；打牌记账必须走 §3 账本层（每 meld 1 行）。

**5. 被吸收牌的去向**
- `history_rows()` 显式排除 claimed（tm_history.py:32 `not tr.claimed`）→ **牌河账静默消失**；确认轨迹离开画面进 `_gone`（table_memory.py:1024-1027，注释明说"被吃/碰/杠拿走：留着重推归属用"）；`_apply_copies_rule` 不改副露引用的牌名（tm_melds.py:123-125）；明牌轨迹 `meld_id` 非空后也从 history_rows 消失（转正时 zone_source="meld"，实测 meld_tiles_still_in_river_rows=0/25+6）。**R2 违约实锤：吸收只活在 mem.melds 字典，牌河账无归宿标记**。

## 阶段② 两缓存定量（meld_ledger_anatomy_1510.py/.json，B 臂口径）

| 指标 | 稠密 40_100_s3 | 稀疏 40_100 |
|---|---:|---:|
| 副露事件（去重） | 1（peng 白板/上家） | 3（peng 白板/上家 + **ming_gang 南风/下家无弃牌证据** + peng 南风/下家无弃牌证据） |
| 能回溯"哪张牌谁打的" | **1/1 = 100%** | **1/3 = 33%**（2 笔 from_player 空） |
| 被吸收牌 claimed 轨迹 | 3（全部 owner_locked，zone 已知） | 2（collision 来源，zone_source=collision 非锁定） |
| claimed 牌保账（牌河可见） | **0**（只在 melds 字典） | **0** |
| 明牌 meld_id 轨迹留牌河 | 0/6 | 0/25 |
| 暗杠/加杠识别 | 0（不可能产出） | 0 |
| an_gang/bu_gang 可判性 | 分不清——手牌 -4 事件未接、第四张来源无证据层 | 同左 |

- 错算风险实测：两缓存 TableMemory 链内 0 处把 3 张算 3 笔打牌（轮转/账本口径）；风险集中在消费端（view_counter seen 口径 + history_sync 展开口径），以及**稀疏 93.1s 那笔"ming_gang"实为来源不明的 4 张明牌**——若它实为暗杠（自己摸齐），R3 口径应算 0 张而非 1 张，当前账面把它当有打牌的明杠 → **错算风险 1 笔/稀疏**。
- 附：claimed 轨迹的 label 被清空（稠密 3 笔 tile=""）——被吸收后牌名证据也丢了，账本只能记"某张被吸收"，牌名要靠 melds[i].tile 回填（from_tile 有值的 2 笔可回填）。

## 阶段③ 规则实现方案（meld_ledger_design_1510.md，给接线轮）

- **新字段**（melds[i] + TileTrack，全默认空零行为变化）：`absorbed_track_id/absorbed_tile/absorbed_from_player/absorbed_evidence/discard_kept/account_status`——filled 点全在 `_detect_melds` 尾部既有赋值处旁（:503-522）。
- **账本层** `meld_ledger_rows()`：每 meld（discard_kept=True）1 行 + 每张未入副露的入河弃牌 1 行；行 account 三态=已识别归属/未识别归属(显式)/被 X 的 peng 吸收。**守恒公式**：静默丢失 = 打牌总数 − 牌河可见 − 副露吸收（目标 0）；双账违规 = absorbed_track_id 再现 history_rows（目标 0）。
- **三场景落账**：a) 我打 1 条被碰 → absorbed_from_player="我"+evidence="hand"（prev 是 hand 锚锁定时），账行"被 上家 的 peng 吸收"；b) 碰 3 张只算 1 张 → 账本每 meld 恰 1 行（回归 test_peng_counts_as_one_discard），view_counter 是记牌器口径不是打牌账；c) 暗杠 0 张 → 需证据 = HandStabilizer net=-4（新开关 MAHJONG_MELD_HAND_GANG 默认 0）或"4 张明牌无消失弃牌"改标 gang_unknown_source（MAHJONG_MELD_GANG_SOURCE_MARK 默认 0），an_gang/bu_gang 均 discard_kept=False。
- **新开关 3 个全默认 0**：MAHJONG_MELD_LEDGER（账本层）/ MAHJONG_MELD_HAND_GANG（手牌暗杠）/ MAHJONG_MELD_GANG_SOURCE_MARK（杠来源诚实标注）。
- **回归用例 8 条** + 守卫预估（tm_melds 若被钉死按纪律重钉快照；flags +3 行）。
- 与 GEMMA 全链审计分工：GEMMA 做全链盘点/静默丢失总量，本稿副露侧契约字段即 `meld_ledger_rows()` 输出，直接对接。

## 阶段④ pytest 门禁
- 首跑：1 failed = `test_live_arch_guards::test_representative_api_outputs_bit_identical_to_presplit`（flaky 四件套同款，created_at 跨秒竞态，**单跑 passed**）。
- 二跑：3 failed = `test_known_supply_wide.py`（**RT 1510 K1 在途接线** tm_history/flags 工作区中途态）——单跑 7/7 passed。
- 干净重跑（RT 改动齐整后）：**1698 passed, 3 skipped, 0 failed**（155.0s；基线 1691 + RT K1 7 用例 = 1698，本轮 DD 零改文件）。门禁结论：**PASS**。

## 红线自查
- ✅ 禁 git 写（零 commit）；✅ 禁改 mahjong/ 与 tests/（git status 确认，RT 在途改动非本角色所为）；
- ✅ 禁读 cache_dyn_280_320.pkl（脚本 assert + 实际未读）；✅ 不跑真机；✅ 不写 corrections.db（纯内存 TableMemory 重放）；
- ✅ 数字不粉饰：稀疏回溯 33%、ming_gang 疑似错标、暗杠"看不见而非实现"、账本层缺失全部如实报。

## 下一步
1. 主线裁决账本层接线（MAHJONG_MELD_LEDGER 纯记录层风险最低，可先于暗杠识别单独上）；与 GEMMA 1600 接线任务书对接字段契约。
2. 暗杠/加杠识别需 hand -4 事件（HandStabilizer 家族）与"第四张来源"证据层，建议独立轮次（涉及 hand 锚链，等 DS 红队结论）。
3. RT K1 入库后 known 供给扩容会让副露带明牌跟踪更稳，副露 from_track 命中率（现 33%-100%）有自然上行空间，可复算本脚本复核。
4. 产物：report.md（本文件）、meld_ledger_anatomy_1510.py/.json、meld_ledger_design_1510.md。
