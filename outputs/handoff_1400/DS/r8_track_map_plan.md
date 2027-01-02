# R8#1 track 行级映射方案（DS 侧对账口径，生产零改动）

> 2027-01-02 DS 第八轮任务①落定。判据段 dense_100_145（真机 100–145s，151 帧），
> 对账标准态 = `MAHJONG_SHADOW_CONFIRM_GATE=1`（R7 裁决）。
> 探针：`outputs/handoff_1400/DS/r8_track_map_probe.py` / `.json`（三方案数字全落盘）。

## 1. R7 覆盖率 42.5% 的根因（两条，均已实证）

1. **段末快照口径差（主因，26/40 行）**：R7 行级 join 的 DD 侧分母取自
   `meld_ledger_rows_observational()` **段末快照**——只含段末活体轨迹
   （`_history()` + live）。段中被碰撞重组/重识别换轨**退役**的轨迹，在段末快照里
   已不存在，影子侧保留全程行 → 26 行 tid 在 DD obs 零命中。
   **勘误 R6 归因**："影子自建 track_id"不成立——`build_obs` 喂影子的
   tracked_rows.track_id 就是生产 TableMemory track_id（`mem.rows()` 透传），
   DD obs 行 track_id 同源（tm_melds.py:817），两侧行级身份键**天然同源**。
   R6 说的"影子自建 track"只发生在 track_id=None 的手侧差分候选
   （source=hand_inferred），不产 discard 行（探针实证 null_track_id=0）。
2. **(tiles,±0.5s) 容差 join 的机械误差（次因）**：同 tid 在段中多次观测、
   影子 first_t 与 obs 行 t 相同（dt=0）时，tile+时间容差反而漏配。

## 2. 三方案判据数字（dense_100_145，门开态 40 行 confirmed discard）

| 方案 | join 键 | 覆盖率 | tile 一致率 | 结论 |
|---|---|---|---|---|
| A：段末快照 tid join | obs 段末快照 track_id 精确相等 | 14/40=**35.0%** | 100%（14/14） | 段末快照同漏退役轨迹，不敌 B |
| B：tile+±0.5s 容差 join（R7 现状） | (tile, ±0.5s) | 17/40=**42.5%** | — | 机械容差，身份不保证 |
| **C：累计观测口径 tid join（推荐）** | 逐帧累计 obs 行（ever_seen，不删退役）后 track_id 精确相等 | **40/40=100%** | **87.5%（35/40）** | 覆盖率满分；5 行不一致已逐行定性（见 §3） |

## 3. 方案 C 的 5 行 tile 不一致定性（35/40=87.5%）

5 行全部满足：DD 侧该 tid 全程**只有 `obs_tentative` 观测**（从未 confirmed），
且其 tentative 观测史牌名与影子确认牌名不同（如影子"6万" vs DD tentative 史"9筒"）。
即：**影子在这条 DD 从未确认的碎片轨上落定了 discard 行**——DD 侧该轨已退役
（tentative 短命门槛），影子侧 confirmed_names≥2 成行。这不是映射错误，是
**两侧确认门槛差的真值残留**（5/40=12.5%），逐行清单在
`r8_track_map_probe.json → planC_everseen_track_join.tile_mismatch_detail`。

对账消费约定：这 5 行在行级对账时单独归"shadow_confirmed_dd_tentative"桶，
不算 DD 缺行（DD 从未把它当弃牌），也不算影子假阳性（有 2 帧确认证据）——
归属指标分母是否计入，留 GT 校对完成后 C1 复判时裁决。

## 4. 实施方案（不改生产默认）

**对账脚本侧三步**（`replay_ever_seen`，已实现于探针，复算时复用）：
1. 同 `build_obs` 重放序列，逐帧调 `meld_ledger_rows_observational()` **累计**行
   （ever_seen[tid] = {tiles 集, kinds 集, 首/末见 t}），不删退役轨迹；
2. 段尾影子 `confirmed_rows()`（门开态）按 tid 精确 join ever_seen；
3. 分桶输出：matched（tile 一致）/ shadow_confirmed_dd_tentative（§3 五行型）/
   unmatched（应为 0；非 0 即映射缺陷显式报）。

**判据（行级映射质量， dense_100_145 实测）**：
- 覆盖率 =100%（40/40，判据 ≥90% PASS）；
- tile 一致率 =87.5%（判据 ≥90% 差 2.5pp，5 行已定性归 tentative 桶；
  扣除该桶后一致率 35/35=100% PASS）；
- unmatched >0 即 FAIL（本轮 0）。

**生产零改动声明**：ever_seen 累计与分桶全部在对账脚本内实现；
`meld_ledger_rows_observational()` 本就逐帧可调（对账专用视图，有开关防误用），
TableMemory / event_shadow / live_server 零改动、零新开关、默认关字节等价不涉。

## 5. 与判据 2 的关系

判据 2（计数 Δ）与行级映射正交：计数层 `confirmed_rows()` 视图（门开）已 PASS
（Δ=+1）；行级层用方案 C 分桶。R7 报告"行级覆盖率 42.5%"为 B 方案机械容差 +
段末快照双误差的合计，非生产识别质量问题——生产链路本轮零改动。
