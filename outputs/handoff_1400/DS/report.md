# DS 1400 红队审计报告：hand 锚常开接线边界漏洞排查

**结论：12 项核查全覆盖（含增量扩展），坐实真 bug 6 项（F1-F6）/ 排除 5 项（F9-F13）/ 需真机验证 2 项（F7-F8）/ 不适用 1 项（N3）/ 未决 1 项（N2 部分覆盖）。27 个探针全部落盘 `outputs/handoff_1400/DS/_probe1~27.py`，审计基于工作区 HEAD 7fcec5b，红线全程未破（未改 mahjong/ 与 tests/、未 git 写、未跑真机、未读 cache_dyn_280_320.pkl、未写 corrections.db）。**

---

## 1. 坐实的真 bug（6 项，每项一行：边界描述 → 探针证据 → 风险评级）

| # | 边界描述 | 探针证据 | 风险评级 |
|---|---------|---------|---------|
| **F1** | `_hint_active` 无下界：`tm_turn.py:22-23` 只查 `(t - hint_t) <= hand_window`，负时间差也返回 True，hint 可被 confirm_t 更早的轨迹反向消费 | `_probe2.py`：hint_t=44.0 时 `_hint_active(40.0)` 返回 True；`_probe17/_probe25` 复证旧轨迹被未来 hint 认领 | **高** |
| **F2** | 发牌帧同帧 hint 被偷：`table_memory.py:757-765` 设 hint 后同帧触发 `_mark_deal`，回溯补判的 predeal 旧轨迹经 `:275 _hint_active(t)` 抢先消费清空 hint，真 discard 轨迹拿不到锚 | `_probe1.py`：hint('8万') 被 predeal 旧轨迹消费，ev_hand 未落到正确轨迹 | **高** |
| **F3** | 手动改手牌后 v2 `HandEvidenceTracker` 不 reset：`live_server.py:1000/1018/1081` 三处 reset 只喂旧链 `hand_stab.reset`，v2 tracker（:974）无对应路径，凑满 CONFIRM_OBS=3 后产出假 discard，`hand_lock.apply_discard` 误删真手牌 | `_probe19.py`：手动替换 2 张牌后 tracker 产出被换掉的旧牌作 discard，真手牌被误删 | **高** |
| **F4** | 连续两帧 discard 第二帧无条件 overwrite：`table_memory.py:755-756`，第一帧 hint 未消费时其牌名提示永久丢失 | `_probe15.py`：第二帧覆盖后 `_hand_hint` 只剩第二张牌名 | **中** |
| **F5** | `turn_certain=True` 时 `hand_anchor_override`（`table_memory.py:514-518`）定锚后 return，不经过 `:552-559` 消费清空段，hint 残留到下一帧可被无关轨迹认领（与 F1 叠加危害放大） | `_probe10.py`：turn source 定锚后 hint 未清；`_probe15` 复证残留跨帧 | **中** |
| **F6** | meld override 与我方 hint 同帧（碰后立刻打牌）：override 优先级赢，走 override 路径 hint 不消费，残留机制同 F5 | `_probe4.py`：meld override 定锚后 `_hand_hint` 残留；`_probe14` 复证跨帧 | **中** |

**共性根因**：F5/F6 与 F1/F4 是同一个设计缺口的两面——"只锚一次即清"的语义只在 `_decide` 正常消费路径（`table_memory.py:552-559`）实现，**override 路径和 overwrite 路径都绕过了它**。修复方向统一：所有定锚分支（含 override）统一消费/清空 hint；`_hint_active` 补下界。

## 2. 需真机验证（2 项）

| # | 边界描述 | 探针证据 | 真机观察项 |
|---|---------|---------|-----------|
| **F7** | claim_grace break 等待（`tm_turn.py:134-137`）期间 hint 无消费挂起，离线证明可残留 57s 且过期不主动清除；真机帧率/grace 时长下实际危害需量化 | `_probe3/_probe11/_probe18`：hint 长期残留；`_probe25/_probe26`：grace 内旧轨迹可被认领（依赖 F1） | diagnostics 统计 `_hand_hint` 残留帧数分布、hint 被消费时 `(t - hint_t)` 分布（正负分开统计） |
| **F8** | 我方 discard 漏检（牌没检出落桌）→ hint 照常设置 → 下家牌被锚为我（ev_hand=True），origin_side 错一家 | `_probe22.py`：漏检后下家 5万 被锚为 我 | ev_hand 轨迹中 origin_side 与 hand_lock 变化一致率；漏检高发时段错锚率 |

## 3. 排除项（5 项）与不适用/未决（2 项）

- **F9 排除**：开关真值表（新0旧0/新1旧0/新0旧1/新1旧1）四组合符合预期，`tm_init.py:281-283` = 新 OR 旧，归属锚常开不受开关控制。探针 `_probe5/_probe16`。
- **F10 排除**：jumped/back_seek 重置链清 `_hand_hint`，无残留。探针 `_probe17`。
- **F11 排除**：turn_recovered 恢复路 + hand 锚重锚与正常路一致。探针 `_probe20/_probe23/_probe27`。
- **F12 排除**：轮转计数器不回拨，`_rot_advance`（`tm_turn.py:91-118`）单调前进，重复重锚幂等。探针 `_probe27`。
- **F13 排除**：deferred 轨迹 grace 结束正常决策，hint 消费一次即清无双重消费。探针 `_probe24`。
- **N1 排除（考古）**：item 4 hand_skipped 帧——`observe=False` 时 HandStabilizer discard 恒为 None，`table_memory.update` 有 None 守卫，不会喂陈旧值。
- **N2 未决（部分覆盖）**：item 5 apply_discard 后 `hand_stab.reset`——已证 reset 不动 TableMemory 侧 `_hand_hint`、无双重消费；未量化 reset 后 stable_min=2 凑满前的锚断档（`_probe21` 观察 2 帧断档），倾向无害（漏锚非错锚），真机看 hand_anchor 槽率。
- **N3 不适用**：item 8 和牌帧——项目 TableMemory 无和牌识别，claim 仅指吃碰杠拿走弃牌。

## 4. 链路考古 file:line 清单（阶段①）

- `mahjong/live_server.py`：:974 v2 hand_tracker.update；:990 旧链 hand_stab.update；:1000/1018/1081 三处 reset(hand_lock.tiles)；:703-706/724-727 resume_reset/jumped 稳定器重置；:643-644 hand_lock.reset(record.own_hand, locked=True)；**:1051-1063 `hand_discard=hs.get("discard")` 常开（DD R20 核心）**。
- `mahjong/table_memory.py`：:623 update 签名；:755-756 `_hand_hint=(牌名,t)`；:757-765 `_mark_deal` 触发链；:552-559 `_decide` 消费清空 + label 回填门控；:275 `hand = tr.ev_hand if (replay and was_decided) else self._hint_active(t)`；:514-518 hand_anchor_override。
- `mahjong/tm_turn.py`：:22-23 `_hint_active`（无下界，F1）；:134-137 claim_grace break；:91-118 `_rot_advance`。
- `mahjong/tm_init.py`：:281-283 `_hand_label_hint_enabled` 装配。
- `mahjong/tm_hand_lock.py`：HandStabilizer（stable_min=2 / min_hand=10）；`mahjong/live_hand_evidence.py`：HandEvidenceTracker v2（HAND_V2_CONFIRM_OBS=3 / SETTLED_OBS=2）。
- `mahjong/flags.py`：:124 旧开关、:129 新开关。

## 5. 真机轮风险确认单（阶段④，给主线）

**开测前配置确认（必须）**：
1. `MAHJONG_USER_TIER=intermediate` + `MAHJONG_OWNER_ENABLED=1`（GEMMA 已证 ownership 关时整条锚链不跑）。
2. 记录 `MAHJONG_HAND_LABEL_HINT` / `MAHJONG_HAND_DISCARD_LABEL_HINT` 当前取值——归属锚与回填是两条独立线，回填开关不影响锚行为。

**diagnostics 观察项（对应坐实项）**：
- 对 F1/F5/F6：hint 被消费时 `(t - hint_t)` 的符号分布；负值出现即 F1 在真机复现的实锤。
- 对 F5/F6：override 路径定锚帧中 `_hand_hint` 残留帧数。
- 对 F4：连续 discard 帧间隔 < hint 窗口的频率。
- 对 F3：`owner_source` 分布中手动喂牌路径占比；改牌事件后 hand_lock 牌数异常。
- 对 F8：`ev_hand` 轨迹的 `origin_side` 分布；错锚到我方的下家牌占比。

**对 `MAHJONG_HAND_LABEL_HINT=1`（回填开）的红队立场：条件支持。**
风险面三条：① 错名锁死——F2/F3 路径下牌名会错回填且 `user_fixed` 之外的纠错路径不存在；② 剧透观感——回填来源是 hand 锚，用户"还没打就知道我要打什么"的观感问题 DD 正在量化，DS 不重复背书；③ 与 user_fixed 冲突——门控 `tr.label is None and not tr.user_fixed` 已正确处理（`table_memory.py:553`），无冲突风险。条件：F1/F5/F6 的 override/负时间窗口先堵（或真机 diagnostics 证明 `(t-hint_t)` 负值不出现），再开回填；回填错名的用户伤害大于不回填的信息缺失。

**对手工冒烟的最小复现清单（按危害排序）**：改手牌后继续打（F3 必炸）→ 开局手牌不满 10 张就打第一张（F2）→ 碰后立刻打牌观察下一张归属（F6）。

## 6. 交付物清单

- `findings.json`：16 条结构化发现（F1-F13 + N1-N3），每条含结论/证据/严重度/建议/status。
- `adversarial_hand_anchor_tests.py`：F1-F6 各 ≥1 个 pytest 用例（生产同款 `_KW` 参数），可直接 `pytest outputs/handoff_1400/DS/adversarial_hand_anchor_tests.py` 运行；用例失败=坐实复现，通过=主线已修的守卫候选。
- `_probe1.py ~ _probe27.py`：全部探针脚本与编号对应上文证据列。
- 本报告落盘后 ≥10 分钟不改写（看门狗稳定窗）；补充走 `report_addendum.md`。
