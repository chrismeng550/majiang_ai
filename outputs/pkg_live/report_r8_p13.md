# R8-P13：接入 B5 手牌带历史过滤 + 修牌池副露虚增 + C5 三口径/阶段 C 结论

> 模型 B5 / C5 跑完后，主线评审接入结论：只接**离线验证零损伤**的两处生产改动；
> 不采纳 reid 收紧（离线掉点）、不采纳 C5 的 V1/V2/V3 口径（V2/V3 −24pp）、阶段 C 牌群位移**建议关闭（不再上线位移补偿）**。

## 1. 接入改动（2 处生产，均已 A/B 或单测验证）

### (1) 未归属/记牌历史的手牌带过滤（来源：B5 `hand_only`，B5 已证四口径 0 损伤）
- **根因（B5 溯源）**：截图里的 `5筒` 不是桌面上的牌，而是手牌带轨迹 `tid8`（中心 `cy/h=0.651`，首次 t=46.3，
  det=2筒 → cls Top3 `5筒:0.64` 锁错）泄露进 `history_rows()`。B5 的 58–76s 完整桌面候选槽位预填中 **5筒 0 个**。
- **改动（`mahjong/live_server.py`）**：新增纯函数 `_filter_hand_band_history()`（调用 B5 的
  `mahjong/early_lock_v5.apply_early_lock_v5(..., mode="hand_only")`），在 `_auto_worker` 给 `res["table_history"]` 赋值时过滤
  中心 `cy/h >= 0.64` 或与本家手牌框重合的行。只过滤展示/记牌层，不改 `TableMemory` 内部轨迹状态。
- **验证**：B5 在 40–100s 稠密/稀疏 × v3/v4 四口径 `all/recall/top1` 完全不变；主会话独立复跑：
  - 40–100s 稠密 `all=0.7664 / recall=0.8746 / top1=0.8762`（不变），末帧 history **25 → 24**（去掉 1 条手牌带行）；
  - 40–100s 稀疏 `0.6638`（不变），末帧 history **19 → 18**；
  - 280–320s 留出 `0.8557`（不变），末帧 history **26 → 26**（不误伤）。
  - 新增单测 `tests/test_step5a_hand.py::test_filter_hand_band_history_drops_hand_band_rows_only`。

### (2) 剩余牌池：副露扣除按真实轨迹计，假副露不虚增（来源：C5 `pool_over` 根因）
- **根因（C5 溯源）**：两个碰白板的副露里 `58.6s 下家` 的 `track_ids=[36,38]` 只有 **2 条**，但 `tiles` 恒为 `['白板']*3`；
  旧 `glasses.py` 直接按 `meld["tiles"]` 长度扣除 → 白板被算成 `melds 6 + history 4 = 10` 张（>4），导致 `pool_over={'白板':6}`、
  HUD 牌池 `白 0` 之类的异常。
- **改动（`mahjong/glasses.py`）**：`extra_visible` 的副露部分改为按 `track_ids` 逐轨迹取实际牌名计可见张数，
  再在有 `from_track_id`（关联到了被吃碰走的弃牌）时补 `meld["tile"]` 1 张；两者都没有才回退 `tiles`。
  不再依赖 `uncertain`（归属关闭时该字段被展示层置 False）。
- **新增单测** `tests/test_glasses.py::test_pool_counter_meld_counts_actual_tracks_plus_claimed_discard`：
  2 轨迹无 `from_track_id` → 扣除 2；有 `from_track_id` → 扣除 3。

## 2. 不采纳 / 关闭的项（附实测依据）
1. **reid 收紧**（想修 B5 溯源的“第 3 个西风”：`tid33` 跳位后 `reid` 把 白板→西风，后又 西风→8条→2条）：
   离线实测两个变体都掉点——
   - R1（confirmed 后禁止 reid 改判）：稠密 0.7664→0.7635、稀疏 0.6638→0.6524；
   - R2（reid 需 hits≥3 且 share≥0.85）：稠密 0.7664→0.7550、稀疏 0.6638。
   **不采纳，reid 保持原逻辑**（第 3 个西风的真正根因在“跳位关联（位移 1.8 张后 reid 把落点真牌认成西风）”，属于感知/跳位问题）。
2. **B5 `early_only` / `full_strict`（早期弱证据暂缓锁定）**：B5 实测对 `prod` 链 0 额外增益（早期错牌 cls 置信度普遍 >0.9，弱证据门抓不到）→ 不接。
3. **C5 三口径 V1/V2/V3**：
   - V1（开局旧牌算 predeal）：稠密 +2（0.7721）/ 稀疏 −2（0.6581）/ 留出 0，74.2s history 不降反增 → 不接；
   - V2/V3（已进历史牌名冻结）：稠密 −24pp（0.5185 / 0.5584），把多帧 refresh 纠错通道全关 → **绝不采纳**。
4. **阶段 C（牌群局部推移补偿）建议关闭**：
   - C5 用 `pool_shift_c.estimate_pool_shift` 在 40–100s 稠密 **198 个相邻帧对**上实测：局部牌群事件 **0 次**，全部是摄像头全局微动（全局平移命中率 0.9179）；
   - 另一会话 `report_r8_p12_owner_fix_and_c_assessment.md` §4 也独立评估“身份类错误只有 2/351，C 预期 ≤0.6pp”。
   → **结论：阶段 C 不再实施生产位移补偿逻辑**（`pool_shift_c.py` 作为纯函数与 10 个单测留库备查）。

## 3. 测试与版本
- 全量 pytest（排除 `test_diagnostics.py` / `test_hand_analysis.py` 两个存量失败文件）：**770 passed**（含 B5 的 8 例 `test_early_lock_v5`、C5 的 10 例 `test_pool_shift_c` 与本轮 2 例新单测）。
- 并入 B5/C5 交付（`mahjong/early_lock_v5.py` 本轮接入生产调用；`mahjong/pool_shift_c.py` 未接生产）。
