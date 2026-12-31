# meld_ledger_design_1510.md — 归属守恒"打牌↔副露"对应关系最小实现方案（给接线轮）

角色：DD　日期：2026-12-31　基线 HEAD=9d904e4（r27续2）。**本轮零改 mahjong/ 与 tests/**。
口径依据：`docs/目标_归属守恒原子状态_20261231.md` R1–R5。

## 0. 现状一句话（接线方案的出发点）

副露识别链已能把"被拿走的那张弃牌"（prev）标 `claimed/claimed_by`（tm_melds.py:505-507）、把明牌轨迹标 `meld_id`（:491-502）——**R2 的账在 melds 字典里有数据，但没有账本化**：① `history_rows()` 直接排除 claimed（tm_history.py:32）→ 牌河账上静默消失（R2 违约）；② `view_counter` 把副露 tiles 全部按张计入 `seen`（view_counter.py:65-67）→ 记牌器口径正确（副露确实占 3-4 张牌）但这不是"打牌记账"，若把它当打牌账就 3 张算 3 笔（R3 违约风险，记牌器没错、账本口径要分离）；③ 明杠/暗杠/加杠不可区分（tm_melds.py:409-412 只在"有消失弃牌补全"时把 gang 改名 ming_gang，暗杠/加杠根本不会进 `_detect_melds`——扣着的牌不进检测，`_meld_from_labels` 只从可见明牌凑）；④ `from_player` 仅在 prev 命中时有值（实测稀疏 3 副露中 2 个空）→ R4"谁做的"置信分层已到位（meld_zone/origin/claim/meld_visual 四级），但 from_player 空 = 打牌来源未知。

## 1. 新字段设计（全部加在 melds dict + TileTrack，均默认空，零行为变化）

| 字段 | 落点 | 语义 | 填充点 |
|---|---|---|---|
| `absorbed_track_id` | melds[i] | 被吸收弃牌的 track_id（= 现 from_track_id 改名保留兼容，新增同值字段） | `_detect_melds` :520 处已有 `from_track_id`，复制一份 |
| `absorbed_tile` | melds[i] | 被吸收弃牌牌名（= from_tile） | 同上复制 |
| `absorbed_from_player` | melds[i] | 被吸收弃牌**当时的归属**（prev.zone，可能是已锁定结论） | :515 `from_player` 用的是 prev.zone，已存在——保留 |
| `absorbed_evidence` | melds[i] | prev 被吸收前的归属证据强度（"hand"/"owner_locked"/"origin"/"unknown"） | 新增：`prev.ev_hand`→"hand"、`prev.owner_locked`→"locked"、`prev.zone in ZONES and not prev.zone_uncertain`→"zone"、否则 "unknown" |
| `discard_kept` | melds[i] | bool：账本是否保留这笔打牌记账（R2 核心字段） | 新增：`CLAIM_ACTIONS`（chi/peng/ming_gang）=True；an_gang/bu_gang 不产生 melds 条目（见 §3c） |
| `account_status` | TileTrack（被吸收 prev） | "absorbed_by_meld"（显式未丢失标记） | `_detect_melds` prev.claimed=True 处同步写 |

零行为变化保证：全部字段为纯记录，不参与任何判定分支；`history_rows()` 的排除逻辑本轮**不动**（见 §3a 的账本化方案在独立账本层做，不改牌河显示语义——牌河显示"被拿走"与账本"保留记账"是两层）。

## 2. 账本层：`MeldLedger`（新混入或 tm_melds 内加只读方法，不改判定）

```
meld_ledger_rows() -> list[dict]:
  每条 meld（discard_kept=True）一行：
    {meld_id, t, player, action, tile,
     discard_tile=absorbed_tile, discard_owner=absorbed_from_player,
     discard_evidence=absorbed_evidence,
     account="已识别归属" if absorbed_from_player in ZONES else "未识别归属(显式)"}
  + 未归入任何 meld 的入河弃牌一行（从 _history() 里 meld_id is None 且 not claimed 的轨迹）：
    {discard_tile=label, discard_owner=zone or None,
     account="已识别归属" if zone in ZONES and not zone_uncertain else "未识别归属(显式)"}
```
守恒公式（R1/R5 审计口径，供看门狗自动复算）：
```
打牌总数 = hand 锚常规检出 + 升级检出 + 入河牌数（meld_id is None 且 not claimed）
副露账 = Σ melds[discard_kept]  （每副露恰 1 笔，R3）
静默丢失 = 打牌总数 − 牌河可见账 − 副露吸收账   （目标 = 0）
双账违规 = melds[discard_kept] 中 absorbed_track_id 仍出现在 history_rows 的条数（目标 = 0）
```
`claimed` 轨迹从 history_rows 排除（tm_history.py:32）在账本口径下**不再是静默丢失**——账本显式记 `account="被 X 的 peng 吸收"`。**"未识别归属(显式)"的实现**：melds 里 from_player 为空/入河牌 zone 不在 ZONES 的，`account` 字段照样产出（这是"显式记账"与现状"静默缺失"的本质区别——账行存在，只是 owner 列为 null）。

## 3. 三个用户场景的落账路径

### a) 我打 1 条被碰走 → 账上怎么留下这笔
- 现状：1 条轨迹被 `_detect_melds` 找为 prev（:326-331 消失弃牌补全，或 :350-354 prev_label 匹配）→ `prev.claimed=True, claimed_by=碰家`（:505-506）→ **history_rows 从此不显示它**（tm_history.py:32），但 `melds[0].from_player/from_tile/from_track_id` 已有数据（实测稠密 t=79.0 碰：from_player="下家"、from_tile="白板"、from_track_id=84，traceback 1/1 命中）。
- 方案：melds 条目已含全部要素，接线轮只需 ① 补 `absorbed_evidence`（prev 被吸收前的证据强度——若它是 hand 锚确认的"我打的"，账本行 owner="我" evidence="hand"，用户场景"我打 1 条被碰走"即此形态）；② `meld_ledger_rows()` 输出该行为 `account="被 上家 的 peng 吸收"`。**不改任何判定，只加记录**。

### b) 碰 3 张怎么保证只算 1 张打牌
- 现状：**打牌账上天然只算 1 张**——3 张里只有 prev 一张是打牌（claimed），另外 2 张是碰家手里的明牌（meld_id 非空、zone_source="meld"，`_rot_advance` 对 meld_id 轨迹直接 return 不消耗轮转槽位，tm_turn.py:101-102）。**错算风险不在 TableMemory 链，在消费端口径**：`view_counter.py:65-67` 把 event.tiles 3 张全计入 seen——记牌器口径下这是对的（桌上确实有 3 张），但若审计脚本误把 view_counter 的 seen 当"打牌数"就会 3 张算 3 笔。R3 合规 = **审计口径必须用 meld_ledger_rows()（每 meld 1 行），不得用 view_counter seen**。接线轮在 `meld_ledger_rows()` 文档串里写死这条，并加回归用例 `test_peng_counts_as_one_discard`（1 个 peng → ledger 恰 1 行）。

### c) 暗杠/加杠怎么保证算 0 张（需要什么证据）
- 现状：`_meld_from_labels` 只从**可见明牌**凑（tm_melds.py:151-187），暗杠扣着的 4 张不进检测 → mem.melds 里**不可能出现** an_gang/bu_gang（两缓存实测 0 个，action 分布只有 peng/ming_gang）→ 打牌账上天然 0 张。**但这不是"实现了 0 张规则"，是"根本看不见"**——R4 要求暗杠也记"谁做的"，当前完全缺账。
- 判定暗杠需要的证据（按可得性排序）：
  1. **手牌证据（最强）**：本家暗杠 = hand 一次少 4 张且无新 discard（HandStabilizer `_accept` net=-4，one_less 家族扩展）。`_meld_from_labels` 不可见 → 需在 tm_melds 加独立路：`hand_delta ≤ -4 && 无桌面新槽 → 记 an_gang（player="我"）`，开关 `MAHJONG_MELD_HAND_GANG`（默认 0）。
  2. **第四张来源**：ming_gang 判定已有雏形（:409-412 有消失弃牌补全 → ming_gang）；无消失弃牌且 4 张明牌同带 → 目前也标 ming_gang（实测稀疏 93.1s 下家 ming_gang 无 from_track）——**这其实是"看见 4 张明牌但不知道第四张来源"的模糊态**，R4 口径应改标 `gang_unknown_source`（明杠/暗杠分不清），账本记"0 张打牌（来源未知）"，比硬标 ming_gang 诚实。
  3. **加杠**：同玩家同 tile 已有 peng、后再见 1 张 → bu_gang（state_claims.py:95 已有 `upgraded_from="peng"` 先例可参照）；需 melds 内查重。
- R3 落账：an_gang/bu_gang/gang_unknown_source 的 ledger 行 `discard_kept=False`（0 张打牌），`account="自己摸齐 0 张"`。

## 4. 新开关（全部默认 0，flags.py 登记）

| 开关 | 控制面 | 默认 |
|---|---|---|
| `MAHJONG_MELD_LEDGER` | meld_ledger_rows()/账本字段填充（纯记录层） | 0 |
| `MAHJONG_MELD_HAND_GANG` | 本家手牌暗杠识别路（tm_melds 新分支） | 0 |
| `MAHJONG_MELD_GANG_SOURCE_MARK` | 4 张明牌无弃牌证据时改标 gang_unknown_source | 0 |

三个开关均不改既有判定路径；默认全关时与现网逐字节等价（回归用例 #1 钉死）。

## 5. 回归用例清单（tests/test_meld_ledger.py，接线轮新建）

1. `test_ledger_default_off_byte_identical`：开关 0 时 meld_ledger_rows() 返回空 + 全局行为与现网逐字节等价；
2. `test_peng_absorbs_one_discard`：构造 2 明牌+1 消失弃牌 → peng 转正 → ledger 1 行、discard_owner/from_tile 正确、`discard_kept=True`；
3. `test_peng_counts_as_one_discard`：peng 3 张 → ledger 恰 1 行打牌记账（R3）；
4. `test_absorbed_discard_explicit_account`：被吸收牌 from_player 为空时 account="未识别归属(显式)" 而非缺行（R1 不许静默）；
5. `test_hand_gang_zero_discard`：MAHJONG_MELD_HAND_GANG=1、hand 一次 -4 无新槽 → an_gang 记账、0 张打牌（R3c）；
6. `test_gang_source_unknown_marked`：4 张明牌同带无消失弃牌 + 开关 1 → gang_unknown_source、0 张；
7. `test_no_double_booking`：被吸收 track_id 不得再出现在 ledger 未归属行（R5 一牌一账）；
8. `test_ledger_conservation`：合成局（打 N 张 + 1 碰）→ 静默丢失=0、双账违规=0（R1 守恒公式）。

## 6. 与 GEMMA 全链账本审计的分工边界

- GEMMA（1510/GEMMA）：全链盘点、静默丢失总量定量、跨模块账目核对；
- DD（本稿）：副露侧机理（claimed/meld_id/from_player 现状）+ R3/R4 规则正确性 + 账本层实现方案；
- 对接点：GEMMA 的账本若需副露行数据，直接消费 `meld_ledger_rows()` 输出（本稿 §2 字段即契约）。

## 7. 守卫预估

- `test_table_arch_guards`：tm_melds.py 若在 STAY 钉死清单 → 按"钉新基准"纪律重钉快照（改动面：_detect_melds 尾部 +3 行字段填充、新增 ledger 方法）；
- `test_server_arch_guards`：live_server 不动则不碰；
- flags 登记 3 行无守卫；strict_causal 若有 FLAG_DEFAULTS 全量断言需 +3 行（断言只增不减）。
