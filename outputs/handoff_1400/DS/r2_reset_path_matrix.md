# DS 1400 修复轮 R2：hand_lock 变更点 × 三 tracker 同步 reset 矩阵

- 基线：git HEAD `82bae32` + 工作区 DS 1400 修复轮一轮改动（未合并，本矩阵含一轮改动现状）
- 对象：三个手牌状态载体 —— `hand_stabilizer`（HandStabilizer 旧链）、`hand_tracker`（HandEvidenceTracker v2）、`hand_lock`（HandLock 锁定手牌）
- 纪律：`hand_lock` 是"锁定手牌"的权威；`hand_stab`/`hand_tracker` 是出牌证据链（产出 discard/added 事件喂 hand_lock）。三者的手牌视图不一致时，v2/旧链会把视图差当"出牌"产出假 discard → hand_lock 误删真牌（F3 机制）。
- "锚断档记 unknown"：reset 后证据链需重新凑 stable_obs，期间 discard 供给为空（断档）。断档期 TableMemory 侧无 hint 供给 → 无 hand 锚 → 轨迹归属按既有证据（轮转/待确认）处理，**绝不复用 reset 前的旧状态**（v2 `reset()` 已清 pending/current/low/init 全部状态，符合此纪律；本矩阵逐点核实）。

## 矩阵（✅=已同步 reset；❌=缺口；⚪=hand_lock 本身变更点，无 tracker 问题）

| # | 变更点 | 位置 | hand_lock 动作 | hand_stab 同步 | hand_tracker(v2) 同步 | 状态 |
|---|---|---|---|---|---|---|
| 1 | 会话建立 | live_server.py:654 | `reset(record.own_hand, locked=True)` | ⚪ 新建 HandStabilizer() | ⚪ 新建 HandEvidenceTracker()（:650，且一轮已挂 `record.hand_tracker = hand_tracker`） | ✅ 新建即干净 |
| 2 | resume_reset（回放切回实时） | live_server.py:709-729 | `reset(_mh)` | ✅ `hand_stab.reset(_mh)`（:714） | ✅ `hand_tracker.reset(_mh)`（:715） | ✅ 无缺口 |
| 3 | jumped（跳段/回拖） | live_server.py:732-748 | `reset(_mh)` | ✅ `hand_stab.reset(_mh)`（:735） | ✅ `hand_tracker.reset(_mh)`（:736） | ✅ 无缺口 |
| 4 | 手动改手牌 POST /hand | live_routes_post_hand.py:40-57 | `reset(tiles, locked=...)` | ✅ `hand_stabilizer.reset(tiles)`（:41-42） | 一轮修复前 ❌；**一轮已修**：默认关块 `MAHJONG_HAND_V2_MANUAL_RESET=1` 时 `hand_tracker.reset(tiles)`（:53-57） | ✅（默认关门控） |
| 5 | state_reset（证据层接受新基线：副露后 13→10） | live_server.py:978-979 | `reset(hs["tiles"], locked=True)` | ⚪ 无需（该分支 hand_stab 未参与，v2 是该路径唯一证据源） | ⚪ v2 自身产出的 state_reset，天然同步 | ✅ 无缺口 |
| 6 | relocked（锁定/重锁吸收变化） | live_server.py:996-1002 | — | ✅ `hand_stab.reset(hand_lock.tiles)`（:1001） | ✅ `hand_tracker.reset(hand_lock.tiles)`（:1002） | ✅ 无缺口 |
| 7 | 旧链 discard 确认（apply_discard 成功） | live_server.py:1018-1020 | `apply_discard` | ✅ `hand_stab.reset(hand_lock.tiles)`（:1019） | ✅ `hand_tracker.reset(hand_lock.tiles)`（:1020） | ✅ 无缺口 |
| 8 | draw_jitter 撤销误检 | live_server.py:1009-1011 | `apply_discard`（撤销 just-added） | ❌ 无 reset | ❌ 无 reset | ⚠️ 见缺口 A |
| 9 | added（摸牌/遮挡解除） | live_server.py:1014-1017 | `apply_draw` | ❌ 无 reset | ❌ 无 reset | ⚠️ 见缺口 B |
| 10 | 本家副露应用（memory.melds 同步） | live_server.py:1077-1087 | `apply_meld` | ✅ `hand_stab.reset(hand_lock.tiles)`（:1082） | ✅ `hand_tracker.reset(hand_lock.tiles)`（:1083） | ✅ 无缺口 |
| 11 | HUD 事件录入 POST /events（本家 discard/draw/meld） | live_routes_post_events.py:125-137 | `apply_discard/apply_draw/apply_meld` | ✅ `hand_stabilizer.reset(hl.tiles)`（:136-137，hl.locked 时） | ❌ **v2 无对应 reset** | ❌ 缺口 C |
| 12 | 本家摸牌 POST /hand_draw | live_routes_post_hand.py:286-300 | `apply_draw` | ✅ `hand_stabilizer.reset(hl.tiles)`（:296-298） | ❌ **v2 无对应 reset** | ❌ 缺口 D |
| 13 | 清空保存记录 POST /saved_clear | live_routes_post_session.py:62-68 | `reset(_mh_saved or None)` | ❌ 无 reset（record.hand_stabilizer 未动） | ❌ 无 reset | ❌ 缺口 E |
| 14 | undo/event_delete（撤销事件） | live_routes_post_events.py:152-196 | ⚪ 不改 hand_lock（撤销的是牌局事件，手牌视图不回滚——旧设计即如此，undo 后 hand_lock 与 doc 的差异由用户再手动改牌收敛） | — | — | ⚪ 维持现状（见风险注） |

## 缺口分析

- **缺口 A（draw_jitter）**：`apply_discard` 撤掉的是刚误加的一张（v2 检出 draw_jitter 时证据层已自己撤掉这张）。hand_lock 与 v2 视图在撤完后**一致**（都是"原始 13 张"），旧链 hand_stab 也没动过这张（added 是从 hs 来的，hand_stab 内部已由 v2 的撤回逻辑覆盖）。不 reset 不产生视图差，且 reset 反而会打断 hand_stab 的连续计数。**判：非缺口，维持现状**（表格仍列出让裁决可查）。
- **缺口 B（added）**：`apply_draw` 把新牌补进 hand_lock 后，hand_lock 视图比证据层多一张（v2 的 current 仍是 12+1 的 pending 态）。这是设计内状态（v2 靠 pending→confirm 流程收敛，v2 的 current 在确认后自然含新牌）。**判：非缺口**，但矩阵中列出。
- **缺口 C（HUD 事件录入）**：HUD 记"我 discard X"→ hand_lock 减一张，但 v2 tracker 的 current 仍是旧视图。下一帧 v2 看到手牌时把"少一张"当 pending 变化，凑满 confirm 后产出**假 discard=X**（与 HUD 记录重复，若 hand_lock 里已无 X 则 apply_discard 失败无害；若 HUD 记错牌名则可能误删）。**这是真缺口**——与 F3 同机制（外部改变 hand_lock 而证据层不知情）。**修复：默认关开关 `MAHJONG_HAND_V2_MANUAL_RESET` 同款门控，在此处同步 `hand_tracker.reset(hl.tiles)`。**
- **缺口 D（POST /hand_draw）**：与缺口 C 同机制（apply_draw 后 hand_lock 多一张，v2 不知情）。**同修复。**
- **缺口 E（saved_clear）**：清空保存记录会 reset hand_lock，但 hand_stab/hand_tracker 都不 reset——旧证据链的手牌视图残留，切回实时后续帧产假 discard。**同修复**（reset 到 `_mh_saved or []`）。

## 修复策略（全部默认关、复用 `MAHJONG_HAND_V2_MANUAL_RESET` 一个开关）

同一开关门控三处缺口（C/D/E）的 v2 同步 reset——语义统一为"**外部/路由层改动 hand_lock 后，v2 证据链同步对齐**"，与 F3（#4）共用开关减少开关数；旧链 hand_stab 同步按缺口性质决定（C/D 处已有 hand_stab reset，E 处补上）。
