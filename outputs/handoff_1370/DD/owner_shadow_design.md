# 打牌归属（PLAYER_OWNERSHIP）生产接线设计稿 v4 —— 相位漂移解剖 + origin 锚定上限

作者：DD　日期：2026-12-29　状态：**设计稿 v4，未接线**
本版基于第十四轮纯离线漂移解剖（真机 2 趟 pass JSON），取代 v3。核心：**均匀相位假设被数据否掉，origin(区域)锚上限很低，正解是让 hand/meld 锚真正触发**。

## 0. 本轮三个硬数字结论
1. **漂移不是均匀 ±1 平移**：17 对齐槽 shift(mod4) 分布 = {0:6, 1:4, 2:1, 3:6}；把整条链做**最佳单一全局相位对齐**后跨趟一致率仍是 **0.353（best shift=0，平移无增益）** → 链在多处**局部失步**（漏检/副露断链），**锚一个点修不全**。
2. **origin(区域)锚上限很低**：origin_side→玩家 与轮转 owner 的同行一致率仅 **0.28/0.30**；`left` 占 origin 行 74–88% 却映射到全部四家（pass0 主 对家0.325、pass1 主 上家0.556，**两趟同侧结论相反**）；`right` **一次没出现**（下家无从锚定）；两趟都有 origin 的槽仅 **4 个**。→ 区域方案既**不判别**又**跨趟不稳**。
3. **加锚模拟全部无效**：baseline 0.353 / 最佳全局相位 0.353 / origin 覆盖 0.353 —— 现有可模拟的锚（origin）抬不动一致率。

## 1. 根因（v4 精确）
- **能钉相位的锚没触发**：真机 owner_source 只有 turn/turn_recovered/origin/collision/det，**hand 锚 0 次、meld_takeover 0 次**。而 hand（本家手牌减少=我打的）与 meld 接管是唯一能把轮转指针**绝对钉死**的锚。
- **origin 是弱辅助锚、且被偏置污染**：`tm_turn.py:210` 已注明"origin 与轮转冲突时不覆盖已确认"，且真机 origin_side 严重偏向 left → 不能当相位基准。
- **CPU 1x 非确定性**放大局部失步（turn_recovered 155 vs 0）。

## 2. 三锚接链方案 v4（接线点 file:line，均在现有模块，不改判定语义）
### 锚 A — hand 锚（最强，钉"我"+重置相位）
- 现状接线点：`table_memory.py:275 hand = ... self._hint_active(t)`；`tm_turn.py:23 _hint_active`（hand_window 内有效）；`tm_turn.py:204 zone_source=="hand" and ev_hand`。
- **问题**：真机 owner_source 无 "hand" → `_hand_hint`/手牌减少判定在该段**没产出**。
- **修法**：确保 `MAHJONG_HAND_V2`/本家手牌减少→`_hand_hint=(tile,t)` 在真机触发；一旦触发，把该弃牌 owner=我、`owner_source="hand"`、并**用"我的下一家"重置轮转指针 `_next_override`**。这是把跨趟一致率从 0.35 拉起来的第一优先。风险：手牌减少误检→错钉相位（需 conf 门 + 与 meld 互校）。

### 锚 B — meld 接管（钉牌主）
- 现状接线点：`tm_melds.py:189 _set_meld_override` / `:195-196 _next_override=player; _turn_certain=True` / `:485-487`。
- **问题**：meld 会设 `_next_override`，但后续弃牌 owner_source 仍记 "turn"（没标 meld_takeover），且该段 meld 少 → 锚点稀疏。
- **修法**：meld 成立后紧随的弃牌 owner_source 标 "meld_takeover"（可审计），并把 meld 作为**相位重同步点**。风险：假 meld（R17 已证副露侧仍有 tentative 问题）会错钉 → 依赖 meld 质量。

### 锚 C — origin 初值/校验（弱，仅兜底与交叉验证）
- 现状接线点：`tm_turn.py:210`（origin 辅助锚，不覆盖已确认）；`table_memory.py:396 ev_origin, origin_ok`。
- **定位**：origin 只用于**无 hand/meld 锚时的初值**与**冲突校验**，不作相位基准（判别力 0.28、跨趟不稳）。风险：left 偏置会把大量槽误判同一侧 → 必须叠加 hand/meld 才可用。

## 3. HUD 展示条件（不变，v3/v4 一致）
`owner_locked and owner_conf≥0.80 and owner_source∈{hand,meld_takeover,turn_recovered,turn,origin} and not owner_unknown`。当前真机 locked 不可复现 → 满足者极少，HUD 大面积灰显是安全默认。

## 4. 达标路径（量化目标）
- 仅靠 origin/全局相位：模拟证明**到不了 ≥0.8**（都停在 0.353）。
- 要达标必须让 **hand 锚 + meld 接管真正触发并作为相位重同步点**：每出现一个 hand/meld 强锚，其后到下一个锚之间的轮转段被钉死；锚越密，跨趟一致率越高。
- 建议主线：**先修 hand 锚为何 0 触发**（这是可复现的前提，比归属逻辑本身更根本），再重跑本离线模拟看一致率能否随锚点密度上升。

## 5. 风险与未决
- 本解剖基于 2 趟 CPU 1x（非确定性高）；锚点密度/触发率结论需更多趟或 GPU 机复核。
- origin_side 采集偏置（几乎无 right）本身可能是感知层 bug，值得单独查（若修好 right 覆盖，区域方案判别力或提升，但仍替代不了 hand/meld 绝对锚）。
