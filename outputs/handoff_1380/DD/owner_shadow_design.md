# 打牌归属（PLAYER_OWNERSHIP）生产接线设计稿 v5 —— hand 锚解耦预验证

作者：DD　日期：2026-12-29　状态：**设计稿 v5，未接线**
本版基于第十五轮纯离线 hand 锚 A/B 模拟（稠密/稀疏缓存回放 + 生产同款 HandStabilizer），取代 v4。
核心结论：**mainline 的「归属证据解耦」方向正确、有正收益、无副作用，值得接线；但仅接线到不了 0.8，需同时提高 hand 锚检出密度。**

## 0. 一句话结论（数字）
- A/B（同驱动只差 hand_discard 注入）：稠密 **0.571→0.689**、稀疏 **0.500→0.756**。A 臂精确复现 R16 基线 0.5714（驱动忠实、可比）。
- 锚密度单调：注入 3/6/15 个 discard → 跨相位一致率 0.514/0.589/0.689。
- **过 0.8 需≈22 个 hand 锚（稠密，≈7.5/相位）**，而当前 HandStabilizer 全检出仅 15 个（5/相位，hand 锚槽率 **4.9%**）→ **接线只到 ~0.69，要到 0.8 还得把本家出牌检出召回率提上去**。

## 1. hand 锚接线确认（路径真实、当前被短路）
- 短路点：`live_server.py:1051` `hand_discard=(hs.get("discard") if _env_flag("MAHJONG_HAND_DISCARD_LABEL_HINT","0") else None)` —— 默认关，连带归属证据一起断。
- 归属强锚路径（已就绪，喂 discard 即激活）：`table_memory.py:752-753 if hand_discard: self._hand_hint=(discard,t)` → `tm_turn.py:23 _hint_active` → `table_memory.py:275 hand=_hint_active(t)` → `tm_turn.py:203-215`：`zone_source=="hand" and ev_hand` 的牌 = **强锚**：`_anchored=True; _turn_certain=True; _last_player=zone; _next_turn=_next_of(zone)`（**重锚轮转计数器**）。
- 牌名用途（须继续门控，防剧透）：`table_memory.py:552-556` 用 `_hand_hint[0]` 写 `tr.label`（牌名），且已 `not replay` 门控。

### 解耦方案（给主线，二选一）
- **方案①（最小改动，推荐）**：live_server 始终传 `hand_discard` 给 `update`，另加一个独立开关 `MAHJONG_HAND_LABEL_HINT`（默认 0）只门控 `table_memory.py:552` 的 label 写入。归属用途（`_hint_active`/强锚）不受该开关影响。
- 方案②：`update` 增参 `hand_discard_for_owner` 与 `hand_discard_for_label`，live_server 归属常开、牌名受旧开关。
- 风险：`_hand_hint` 设了又没被 label 消费时（replay 或开关关）会不会残留误锚？—— 现逻辑 `_hint_active` 有 `hand_window` 时限（`tm_turn.py:23`），且强锚只在 `ev_hand` 真发生时生效，窗口外自动失效；仍需主线加一条「discard 只锚一次即清」的回归用例。

## 2. 期望值（A/B 实测）
| 缓存 | A 基线 | B 全 hand 锚 | Δ | hand 锚槽率 | settle 源分布(B) |
|---|---:|---:|---:|---:|---|
| 稠密 40_100_s3 | 0.571 | 0.689 | +0.118 | 4.9% | turn32/recov2/**hand2** |
| 稀疏 40_100 | 0.500 | 0.756 | +0.256 | 8.3% | turn12/recov3/**hand2** |
- 密度扫描（稠密）：注入 3→0.514、6→0.589、15→0.689；线性外推 **≈22 锚过 0.8**。
- 稀疏 ROI 更高（6 锚即 0.756），因稀疏缓存每锚覆盖的轮转段更长。

## 3. origin 采集 bug（阶段③，供主线另案修）
- **right 两趟 0 行**（非稀少，完全缺席）；left 占 74–88% 且 conf(0.647)≈top(0.641)≈bottom(0.684) → **left 不是低置信兜底，是被灌满**。
- **origin_ambiguous 恒为 0**（conf 仅 0.64 却从不标歧义）→ 歧义守卫没接上，弱来向被当可靠喂进轮转（解释了 R14 origin 看似可用实则不判别）。
- 机制（`table_regions.py:508-511`）：`dx=cx-tile_cx`，**"right" 需手牌 blob 质心在牌右侧(dx>0)**。候选根因：
  1. **遮挡不对称（主因，遥测支持）**：`telemetry.jsonl` occluded_mig 非零 **65/141（46%）**、shift_px 几乎每帧非零 → 右侧手（下家）在出牌时被本家手臂遮挡，右 skin blob 质心取不到 → `dx>0` 几乎不触发 → left 吸收、right 归零。
  2. **质心/符号偏置**：origin 匹配锁到左侧邻家或本家左偏手位 → dx<0 主导。
  3. 中心附近 `_side_from_origin_vector` 返 ""（`live_origin.py:71`）→ 低位移来向直接空值，进一步偏向少数能定侧的 left。
- 建议：单独查下家/右侧手牌带遮挡与 origin blob 质心取点；修好 right 覆盖后，区域方案判别力或提升，但**仍替代不了 hand/meld 绝对锚**（见 R14）。

## 4. 验收口径（真机重测方案，接线后执行）
接线后重跑 R17 真机 2 趟归属影子（60–100s，持锁、CPU 槽按主线调度），判定：
1. **hand 锚槽率 ≥ 15%**（当前 4.9%）——证明解耦后 hand 锚真触发。
2. **跨趟一致率 ≥ 0.80**（当前 0.353/离线 0.689）——达标才可进 HUD 影子列。
3. **owner_locked 两趟可复现**（当前 37% vs 0%）——CPU 非确定性需多跑取多数或上 GPU 复核。
4. 牌名**无剧透回归**：`MAHJONG_HAND_LABEL_HINT=0` 下，弃牌落桌翻亮前 `tr.label` 不得因 hand_discard 被提前写入（加断言/用例）。
5. 若 hand 锚槽率上去了但一致率仍 <0.8 → 说明检出召回够、锚点位置不对（漏在失步段），需把 hand 锚与 meld 接管联合加密。

## 5. 未决
- 本模拟 hand_tiles 用缓存原始 hand（与 R16 同），未叠加 live 的 `stable_tiles` 替换逻辑；真机 hand 质量可能更低（遮挡），实际锚密度或低于离线 → 更需提召回。
- 密度外推基于 3 个相位点线性近似，拐点未测。
