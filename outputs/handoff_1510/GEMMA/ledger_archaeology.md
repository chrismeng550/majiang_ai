# -*- coding: utf-8 -*-
"""GEMMA 1510 轮——归属守恒账本考古（只读，file:line 全清单）。

日期：2026-12-31　HEAD=bd94b40　纪律：零生产/测试改动、零 git 写、禁读 cache_dyn_280_320.pkl、不跑真机、不写 corrections.db。
对照目标：docs/目标_归属守恒原子状态_20261231.md（R1–R5）。

---

## 1. 打牌记账现状（R1 相关）

### 1.1 账目状态机：一张牌从出现到 decided

| 状态 | 位置 | 语义 |
|---|---|---|
| 轨迹状态三态 | `tm_models.py:14-16` | TENTATIVE（只见一帧）/ ACTIVE（稳定）/ OCCLUDED（被挡） |
| tentative 行标记 | `tm_state.py:155` | `"tentative": track.state == TENTATIVE`——**只影响牌名锁定，不影响归属账** |
| 归属判定 decided | `tm_models.py:52` + `table_memory.py:267/:299/:323/:343` | `tr.decided=True` 在四个路径置位：事件冻结(:299)、owner_unknown 定案(:323/:343, 即"显式未识别"也是一笔 decided 账)、副露吸收(:471-478)、正常归属 |
| **owner_unknown 显式标记** | `tm_state.py:106-108` | `not user_fixed ∧ (track.owner_unknown ∨ zone_uncertain ∨ zone∉ZONES)`——**已经是显式标记**，不是缺失！`summary()` :250 还有计数口径 |
| owner_confidence | `diagnostics.py:95-122` | 未知/不确定→0.0；user→1.0；hand→0.9；origin→origin_conf；其余 zone_conf——**行级归属置信度的统一口径** |
| owner_source | `tm_state.py:122` | 即 zone_source（turn/turn_recovered/hand/origin/meld/collision/det/meld_zone/user/mark…） |

**结论（R1 半达成）**：owner_unknown 是显式状态不是静默缺失；但"一张牌从未产生任何归属行"的路径存在——轨迹被创建后若没确认（ Tentative 一闪而过）、或被 upstream 过滤（FP 视图过滤/副露带排除），它在视图层消失且**无任何未识别标记**。离线重放实测（见 conservation_metrics.json）：确认轨迹内静默丢失=0（unknown 都是显式的），但 Tentative 一闪而过的"疑似打牌"既不算打牌也无标记——**分母口径的关键缺口**。

### 1.2 打牌事件层（Event/牌局文档）

| 位置 | 现状 |
|---|---|
| `events.py:36-75` | 事件体系完整：discard/chi/peng/ming_gang/an_gang/bu_gang…；CLAIM_ACTIONS=(chi,peng,ming_gang) 需夺牌；CONCEALED=(an_gang)——**规则层早就为 R3/R4 设计好了** |
| `game_io.py:121-131` | GameDocument.add_event 有去重/排序/校验 |
| **写入方** | `live_routes_post_events.py:113`（用户手记）+ `live_server.py:1577`（历史标记回放）。**实时自动链路零 add_event**——TableMemory 判定的归属不写牌局文档，实时账（TableMemory）与结算账（GameDocument）**两本账互不核对** |
| 事件冻结 | `table_memory.py:295-299` + `event_frozen` 字段 | 用户确认过的事件把轨迹冻结，归属不再自动改——**用户确认是唯一的实时→结算账通道** |

### 1.3 归属判定三分支（谁在记账）

| 场景 | 位置 | 记账结果 |
|---|---|---|
| 无轮转基准 | `table_memory.py:426-428` | origin_ok→zone=origin_zone, source="origin" |
| claim 在场 | :440-445 | origin 与 claim 一致→采信 |
| 轮转一致/冲突 | :473-496 | 强 origin 定案；弱 origin 只佐证；冲突弱 origin 保留轮转标待确认（origin_weak_mode）；强冲突留空 origin_conflict |
| 定案统一 | :551 | `tr.ev_hand, tr.ev_claim, tr.ev_origin = …` 证据位记账 |

## 2. 副露账现状（R3/R4 相关）

| 能力 | 位置 | 现状 |
|---|---|---|
| 副露识别 | `tm_melds.py:152-186` `_meld_from_labels` | 3 同牌=peng、4 同牌=gang、同花连续 3=chi——**只有牌名几何，无玩家意图** |
| 消失弃牌补全 | :337-380 | 两可见+一刚消失弃牌→候选；"刚消失"= `_missing`（misses≥claim_miss=2，tm_init.py:48）——**被拿走推断就是在这** |
| 明杠 vs 暗杠 | :411-413 | **只有 ming_gang**：4 同牌+有消失弃牌→ming_gang；**an_gang/bu_gang 在实时链路不识别**（dead_slots.py:38 的 action 枚举只在记账/标注层有，采集端缺） |
| 执行玩家归属 | :424-444 | 副露带区域票优先（≥2 票）、origin 票次之、`_next_of(prev.zone)` 兜底（claim 语义）、最后视觉区域猜（uncertain） |
| **被吸收弃牌的账** | :482-486 / :505-510 | `prev.claimed=True; prev.claimed_by=player`——**"谁打的"保存在 from_player=prev.zone（:507-511）**！且 `_add_fix` 写纠正记录。**R2 的账在 TableMemory 内部存在** |
| from_player 可靠性 | 离线实测 | 稠密：peng 白板 from_player=上家——**但打出者按轮转应是别家**（上家 zone 来自弃牌轨迹自身归属，若弃牌归属错→from_player 错）。副露归属正确率基线未建 |
| 副露行内归属 | :492-500 | 组内三张的 zone 全设为执行者（zone_source="meld"）——**副露三张的"归属"是执行者不是打出者，R5 的"每牌一账"语义要区分"打牌账"与"副露成员账"** |
| pending 双张 | :201-221 | 副露带两张同牌先挂 pending 不确认，第三张转正——防止把牌河 3 张同牌误判碰 |

## 3. 死牌/牌河账现状（R2/R5 相关）

| 组件 | 位置 | 账本还是过滤器 |
|---|---|---|
| **DeadLedger（dead_ledger_engine.py）** | admit :215-234 / claim :263-279 / river_rows :305-306 / pool_tiles :308-310 / snapshot :298-301 | **是真账本（只增不减）**：死牌入帐行 `zone:"未归属"` 写死（dead_ledger_engine.py:233）——**无归属字段、无打出者**；被副露吸收→status=CLAIMED_MELD+claimed=True（:274-277），**行还在 snapshot 里（保账）但 river_rows() 视图排除**。记牌池 pool_tiles 含 CLAIMED_MELD（副露牌仍亮桌面时计入已见牌）|
| claim_policy | dead_ledger_models.py:26 | "keep"（默认，行保留）/ "hide_river_keep_pool"（视图隐藏池保留）——两种策略都不删账 |
| **但**：DeadLedger 行与 TableMemory 轨迹**无 track_id 关联**（row 里 track_id=lid+10_000_000 假 id :215）——**两本账各记各的，无法对账** |
| DeadSlotLedger（dead_slots.py:104） | live_server.py:1170-1178 | **默认 0 关闭**（river_ledger.py 头注释：旧账本把误检永久复活、提前冻结错名，已被否决关闭）——不是现行账 |
| river_ledger.py | 全文件 | **纯视图稳定器**（顺序/牌名冻结/墓碑），明确声明"不改 TableMemory 内部状态"——不是账本 |
| `_exclude_meldzone_ledger_rows` | live_correct.py:84-…（接线 live_server.py:1169-1170，默认开） | **过滤器**：副露带多边形内非用户确认行不进牌河历史——被吃碰拿走的牌从牌河视图消失，**账在 TableMemory._gone/claimed_by 里但视图不可见**（R2 视图层缺口，账本层其实保了） |
| filter_dead_history_rows | dead_ledger.py（AST 守卫钉死） | 死牌历史过滤链一环，同样只动视图 |

## 4. 对局结算账（game_io.py）与实时账的对账能力

- 实时链路自动判定**不写** GameDocument（只有用户手记/历史标记回放写，§1.2）→ **实时账与结算账现在对不上是结构性的**：结算账是"用户认可的稀疏账"，实时账是"自动判定的稠密账"。
- `annotation.py:107-109` 标注规范要求副露记完整牌张、暗杠可只记事件——结算层的 R3/R4 口径有规范无执行。
- `live_sim.py:186-226` 合成对局有完整守恒（draw/discard/peng/an_gang 事件链）——**事件层的守恒范式在 demo/sim 里已存在，生产实时链路没接**。

## 5. R1–R5 逐条差距清单（阶段③）

| 条 | 现状 | 最小接线建议 |
|---|---|---|
| **R1 打牌唯一记账** | **部分满足**：确认轨迹内三档账齐全（重放 45 槽：41 已识别+4 显式未识别+0 静默=账平）；缺口① Tentative 一闪轨迹不计分母无标记；缺口② 实时账不写结算账 | ① 诊断层加"疑似打牌未确认"计数（diag 已有 events.skipped reason=tentative，纯观测零风险）；② 实时→结算账回写走 `event_frozen` 同款通道（开关 `MAHJONG_LEDGER_AUTO_EVENT` 默认 0），回归口径=结算账 discard 数与实时账 slots 数差值 |
| **R2 被吸收牌保账** | **账本层满足/视图层缺口**：`prev.claimed_by+from_player` 保账（tm_melds.py:505-511），但牌河视图排除（_exclude_meldzone_ledger_rows）且 DeadLedger 与 TableMemory 无 id 关联 | HUD 牌河给 claimed 行加"被 X 碰走"墓碑标记（数据已在 claimed_by，纯视图，开关默认 0）；对账键用 seq+first_t 近邻匹配 |
| **R3 副露只算 1 张/0 张** | **满足**：副露组内三张 zone_source="meld" 不进牌河链（_chain :97-110 排除 meld_id）；被吸收弃牌仍 1 笔账（claimed）。**无"3 张算 3 张打牌"的代码路径**——melds 计数在 summary() 里独立（meld_count），不混入打牌数 | 无需接线；把"打牌总数"的口径文档钉死：slots=打牌，melds=副露事件，两者不互加 |
| **R4 副露归属** | **部分满足**：执行玩家有（区域票/origin/claim 兜底，uncertain 有标记）；**an_gang/bu_gang 实时不识别**（只 ming_gang），from_tile 有了但 from_player 可靠性未验（实测 1 例可疑） | ① 真机影子先建副露归属正确率基线（≥90% 目标）；② an_gang 识别=副露带 4 同牌+无消失弃牌→an_gang（tm_melds `_meld_from_labels` 已返回 gang，:411 把无弃牌 gang 直接跳过——放行即得，开关默认 0） |
| **R5 不许多算** | **满足**（离线实测 R5 重复=0）：history_rows 排除 claimed/meld 行（tm_history.py:32），copies_rule 上限 4 | 维持；守恒审计脚本持续盯 r5_double_counted |

## 6. 用户三场景直答

- **a) 我打 1 条被人碰走**：账**在**——弃牌轨迹 confirmed 后被吸收时 `claimed=True + claimed_by=碰家`，且 `melds[].from_player/from_tile` 记"上家（打出者）打的白板被下家碰"这笔账（tm_melds.py:505-511）；但**牌河视图看不到了**（_exclude_meldzone_ledger_rows 排除），HUD 上"我的出牌列表"少一张——账本保了、展示丢了。
- **b) 碰 3 张算 3 张打牌？** **不会**。副露三张 zone_source="meld"、meld_id 非空，`_chain()`（table_memory.py:97-110）把它们排除出牌河链；`history_rows()`（tm_history.py:32）也排除 claimed/meld 行。打牌数=弃牌槽位数，碰只占被吸收那 1 张的账。**但**：若副露识别把牌河里 3 张散牌误判成碰（meld_visual 路径），那 3 张会被冻结进副露——**误判碰会让 3 张真打牌从打牌账里消失**（这是最大的错算风险点，位置 tm_melds.py:447-455 zone_hits==0 的 continue 保护只在有 meld_zone_lookup 时生效）。
- **c) 暗杠算打牌？** **不会算成打牌，但也根本不被识别**：实时链只认 ming_gang（:411-413 要求有消失弃牌），暗杠 4 张同牌无弃牌对应→不会走 gang 分支；4 张会因 copies_rule 最多显示 4 张、不会产生打牌账。风险在另一头：**暗杠现在完全无账**（R4 违例——既不是副露也不是打牌，静默），以及"对家手里 3 张+刚打的第 4 张"会被误判 ming_gang（语义上其实对，但打出者那笔账归到 ming_gang 的 from_player=弃牌轨迹归属）。

## 7. 静默丢失定量（阶段②结果，conservation_metrics.json）

| 数据 | 打牌总数 | 已识别 | 显式未识别 | 静默丢失 | 守恒差 | 副露吸收(保归属账) | R5 重复 |
|---|---|---|---|---|---|---|---|
| 稠密 cache_dyn_40_100_s3（离线重放 ownership=True） | 45 | 41 | 4 | **0** | 0.0% | 3(3) | 0 |
| 稀疏 cache_dyn_40_100（同上） | 34 | 33 | 1 | **0** | 0.0% | 11(11)* | 0 |
| 真机影子 pass_00（history_rows 渠道） | 43 | 43 | 0 | 0（渠道限制） | — | 不可审 | — |
| 真机影子 pass_01 | 44 | 44 | 0 | 0（渠道限制） | — | 不可审 | — |

\* 稀疏"副露吸收 11"里 10 个是 meld_id 轨迹（3 组副露：peng 白板/ming_gang 南风/peng 南风，其中 2 组 from_player 为空=**归属缺失**）、1 个 claimed 弃牌；归属识别率 97.1%/97.8% 远超 80% 目标线——**但这是 60-100s "好段"数据，且分母只数确认轨迹**；真机 diag 渠道（12-21 会话）16 轨全部 owner=unknown（归属识别率 0%，当时归属未开/未生效）。

**数字难看的地方如实报**：① from_player 为空的副露 2/3（稠密 1/1 可疑）；② owner_source 分布里 collision 8/35 槽（稀疏）+ det 4——**近 1/4 槽位的归属是碰撞兜底/首帧直判而非轮转或锚**；③ 真机渠道两本账（diag targets owner=unknown ×16）与影子渠道（attributed 100%）口径打架——影子是 ownership=True 强开跑的，生产默认 BASIC 档归属模块整个关闭，**"未识别"在生产默认档是静默的（整模块不在场）**。

## 8. 红线自查

- 零生产/测试/config/data 改动（新建仅 outputs/handoff_1510/GEMMA/ 下 5 文件）；
- 零 git 写；只读 cache_dyn_40_100*（assert 禁 280_320）；不跑真机；不写 corrections.db；
- 数字不粉饰：守恒差 0% 的口径边界（确认轨迹分母）、from_player 缺失、真机渠道打架均已如实列出。
