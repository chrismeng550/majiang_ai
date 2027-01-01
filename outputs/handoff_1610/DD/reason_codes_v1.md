# 原因码枚举表 v1.1（DD 账本线 × Qwen 影子映射，定版）

日期：2027-01-01　作者：DD（账本线）　对齐：Qwen 影子 v2（event_shadow.py 工作区在途，snapshot 存 outputs/handoff_1810/QWEN/）
版本：**v1.1 定版**（v1 回填闭环；v1 原文见 git 历史与本文件 §7）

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

## 4. 对账归一规则（v1.1 修订）

1. 吸收层：DD absorbed 行数 == 影子 meld 行数（每 claim 型副露恰 1 行）。
2. 入河层：**等值判据待大脑批准对账方案后施工**（二选一：影子 confirmed 过滤 / DD 观测口径只读视图）——方案见交付报告判据B。
3. 粒度残差：DD owner_unresolved（confirmed 口径）与影子 unknown 族（观测口径）**各自统计**，不做跨口径断言（v1 §4-3 的"≥"断言作废）。
4. 暗杠多记：GANG_SOURCE_LEDGER=1 时杠类 gang_skipped 行单独计数（dense_100_145 实测 1→0）；peng no_prev 行**不算多记**（v1 统计口径误并，v1.1 纠正）。

## 5. 对齐核验记录（DD 2027-01-01 15:22）

影子 v2 snapshot 核验 **10/10 PASS**：meld_no_prev_track ✓ / meld_prev_owner_unknown ✓ / owner_reason ✓ / owner_unresolved ✓ / multi_change_ambiguous 删除 ✓ / hint_unmatched ✓ / meld_absorbed ✓ / expired_unsettled ✓ / no_tile_evidence ✓ / hand_inferred_no_track ✓。tests/test_event_shadow.py v2 同步后 23 passed。

## 6. Qwen 回填记录（验收结论）

Qwen 影子 v2 按本表 §4-1/§4-2 请求完成拆档与字段补充（event_shadow.py 在途 +458 行，snapshot 输出 handoff_1810/QWEN/），multi_change_ambiguous 随形态消失删除、meld_from_player_unknown 更名——**验收通过，v1.1 定版**。遗留：影子侧杠类分账（gang_source 对应）未建，待影子接入新2 gang_candidate 时补（不影响本轮闭环）。

## 7. 版本记录

- v1（2027-01-01）：DD 初稿，三码语义+映射表+对齐请求。
- v1.1（2027-01-01 15:22）：Qwen 影子 v2 回填闭环（拆档两码+owner_reason 字段+multi_change_ambiguous 删除核验 10/10）；新增 gang_source:<name> 五值码（DD 1730）；peng no_prev 从"多记"统计口径中纠正剔除；定版。
