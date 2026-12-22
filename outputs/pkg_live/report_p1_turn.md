# 动态视频识别 P1-Live：轮转链自洽恢复（TableMemory opt-in）+ 手牌锚点排查（2026-12-22）

> 承接 P0（`d6281f6`，`report_p0.md`）与稳定错名刷新（`b1daa14`）。本轮只动 `mahjong/table_memory.py`、`mahjong/live_server.py`、新增 `tests/test_live_turn_recovery.py` 与 `outputs/pkg_live/bench_p1_turn.*`；未改 `glasses.py` / `glasses_page.py`、未碰 `outputs/pkg_live_audit/`、未改 `data/learning|uploads|games`。
> 基准：`outputs/pkg_live/bench_dynamic.py --tag p1_turn --segments 40:100,280:320 --speed 1.0` → `bench_p1_turn.json` / `bench_p1_turn.log`；对照 `bench_p0b.json`。

## 1. 改动文件与核心设计

| 文件 | 改动 |
|---|---|
| `mahjong/table_memory.py` | `TableMemory.__init__` 新增 opt-in 参数 `live_turn_recovery: bool = False`、`turn_recover_streak: int = 3`、`turn_recover_max_gap: float = 12.0`；新增恢复状态 `_recover_run` / `_recover_last_t` / `_recover_block_frame` 与 `_break_turn_recovery()` / `_maybe_recover_turn()`；`_decide` / `_reattribute` / `_new_track` / `_mark_collision` / `_retract_vanished` / 碰撞邻居标记接入；`HandStabilizer.update(t, tiles, *, observe=True)` 新增 `observe` 参数（默认 True 保持旧行为） |
| `mahjong/live_server.py` | 新增 `_live_turn_recovery_enabled()`（环境变量 `MAHJONG_LIVE_TURN_RECOVERY`，默认 `"1"` 开，`"0"/false/off/no/空` 关）；`_ensure_table_memory()` 传入 `live_turn_recovery=...` 并记到 `record.live_turn_recovery`；`_run` 中 `hand_stab.update(..., observe=not hand_skipped)`；`HandLock` 锁定/重锁时对齐 `HandStabilizer`；锁定状态下把稳定器接受的“变长（摸牌/遮挡解除）”与“1 换 1”的补牌同步进 `HandLock`（`apply_draw`），再 `apply_discard` |
| `tests/test_live_turn_recovery.py` | 新建 12 个用例（默认兼容 / 冷启动恢复 / 间隔约束 / origin_ambiguous、collision、pending_association、同人连打冲突打断且不洗白 / 用户确认重排 / 手牌强锚点覆盖不确定链 / 手牌稳定器 `observe` 正反例 / 环境变量开关） |

### 开关与默认行为
- `TableMemory(..., live_turn_recovery=False)` 为默认：所有既有语义、单测 100% 不变（`live_turn_recovery` 的任何分支都不执行）。
- `live_server` 默认开启（环境变量 `MAHJONG_LIVE_TURN_RECOVERY=1`）；设 `0` 一键回退 P0 语义（`TableMemory.live_turn_recovery=False`）。

### 恢复与证据分层（`live_turn_recovery=True`）
- **强锚点不变**：`user`（zone_conf 1.0）/ `mark` / `event_frozen` / `hand`（本家手牌减少，≥0.9）优先级最高，任何时候立即确立 `_turn_certain=True`；`hand` 锚点在 live 模式下即使与“不确定链的期望”不同也直接采信并置 `_need_reattribute=True` 重排下游（仅当 `_turn_certain=False` 时；确定链上仍按旧规则忽略抖动信号）。
- **轮转链自洽恢复**：`_turn_certain=False` 时，连续 `turn_recover_streak` 张干净轮转弃牌（`source=="turn"`、zone 合法、非 pending_association / origin_ambiguous / collision / conflict / claim / meld / 断链 / 撤回后首张、相邻确认时间间隔 ≤ `turn_recover_max_gap`、按 `turn_order` 逆时针顺延不重复同一人）→ 这一段恢复为确定：
  - `zone_source="turn_recovered"`、`zone_conf=0.75`（低于 hand 0.9 / user 1.0 / 确定轮转 0.85），`zone_uncertain=False`、`owner_unknown=False`；
  - 冷启动的 `det` 猜测牌不参与、不洗白；恢复后后续牌按正常轮转推进（`source="turn"`、`zone_conf=0.85`）。
- **绝不洗白真实歧义/冲突**：`origin_ambiguous` / `pending_association` / `origin_conflict` / `hand_conflict` / `collision` / 同人连打 `conflict` 保持 `zone_uncertain=True, owner_unknown=True`，并在 `_decide` 对应分支、`_new_track`、`_mark_collision`、撤回等入口调用 `_break_turn_recovery()` 清零计数；撤回误检后的第一张新确认牌用 `_recover_block_frame` 固化“不参与恢复”（跨 `_reattribute` replay 同样成立）。
- **replay 确定性**：`_reattribute()` 重推时从零重建恢复计数，`_maybe_recover_turn` 在 `replay=True` 下走同一规则，重复重推结果一致。
- **展示/事件层核对（只读）**：`live_server._sync_track_events` 的 `witnessed`（`ev_hand/ev_origin/user/user_fixed`）与 `trusted_owner`（`hand/origin/user/mark`）均不含 `turn_recovered` → 恢复行**不会自动写入牌局事件**（不把推测伪装成强锚点、不改事件层）。`glasses.build_rivers` 仍因 `action_unverified` 把恢复行列进 pending（`glasses.py` 本轮不在允许修改范围；`glasses_page.py` 不读取 `zone_source`，前端展示不报错）。HUD 的 `table_by_zone` 会正常按 zone 归类。

## 2. 子任务 2 排查结论

### 2.1 手牌减少证据（`hand_discard`）为什么难触发

**实测定位（280–292s 实测，monkeypatch 记录 `HandStabilizer.update` / `HandLock.update` 调用）**：
1. 手牌锁定后 `need_hand` 只在完整帧且距上次完整识别 ≥ `HAND_RECHECK_GAP=2.0s` 时为真；其余帧 `skip_hand=True`，`res["hand_tiles"]` 被回填为 `hand_lock.tiles`（锁定手牌）。
2. `_run` 仍把回填值喂给 `hand_stab.update(t, res["hand_tiles"])`：回填值 == `hand_stab.current` → 命中 `if tiles == self.current: self._pending = None; self._stable += 1`，**把上一次复核观测到的“少了一张/换了牌”的 `_pending` 立刻清掉**。于是两次相距 2s 的复核永远凑不齐 `HandStabilizer` 的“连续两帧一致”，`hs["discard"]` 永远为 None（`hand_lock.apply_discard` 从未被调用）；锁定手牌只能靠 `HandLock` 连续 3 帧矛盾后重锁被动变化。
3. 另有两个状态错位：`HandLock` 初始锁定/重锁（`just_locked/relocked`）后没有对齐 `HandStabilizer` 的 `current/_stable`；`HandStabilizer` 接受的“变长（摸牌/遮挡解除/1 换 1 补牌）”从未同步进 `HandLock.tiles`（`apply_draw` 从未被调用），导致后续 `apply_discard` 找不到牌并报 warning。
4. 两段视频里的手牌列表变化（p0b：40–100s 的 0→8→10→13、280–320s 的 13→14→13 与 13→10）多数是遮挡/远端识别波动；真正 14→13 的打牌瞬间又常落在两次 2s 复核之间。

**已修复（不改推理耗时，纯状态机）**：
- `HandStabilizer.update(..., observe=False)`：skip_hand 回填帧不再被当成新观测——只推进“稳定”计数，**不清 `_pending`**；下一次复核仍是同一手牌即可正常 `_accept` 并产出 `discard`。
- `live_server._run`：`hand_stab.update(..., observe=not hand_skipped)`；`hand_lock` 锁定/重锁帧对齐 `hand_stab`（并跳过该帧重复 `apply_draw/apply_discard`）；非重锁帧把 `hs["added"]`（纯摸牌/遮挡解除，或 1 换 1 的前半）用 `hand_lock.apply_draw` 补进锁定手牌，再 `apply_discard`。无新增模型调用。

**修复后的实测证据**：`bench_p1_turn` 40–100s 在 t=69.98s 稳定器已正确产出一次 `discard=发财`（1 换 1：`发财→7筒`，锁定手牌 13 张同步为 `…7筒` 且长度仍 13）；但同一窗口新出现/确认的桌面牌全部被标 `pending_association`（`63→75s` 实测 72.42/73.33/74.23/75.16 连续出现 pending，75.16 同帧 `hand_discard=发财` 落不到任何 chain 轨迹上），`_hand_hint` 5s 过期后失效 → `ev_hand` 仍为 0（两段 `uncertain_flags` 均无 `ev_hand`）。280–320s 的 p1 采样里手牌一直是 13 张直到 317.33s 变 10（遮挡波动），本就没有真实出牌可锚。→ **机制已修好并被单测+实测证明；锚点能否绑定取决于 2.2 的 pending 过触发。**

### 2.2 稀疏帧 `collision` / `pending_association` 过度触发

**量化归因（60–100s 实测 40s；及 68–88s 20s 专项）**：
- 60–100s：新建轨迹 95 条 = 干净 37 + `pending_association`（同时 `collision=True`）**58**；`_mark_collision` 标记调用 6 次（涉及非主体轨迹 12 个：`disappeared` 10、`moved+shift` 2）。68–88s 专项：新建 pending 38 条，其中 `_pair_transfers` 贡献 6、主关联歧义（`ambiguous_dets` / `by_track`）贡献 **32**。
- 主流路径是主关联歧义：新检测框落进拥挤牌堆，距两条旧轨迹都在 `gate=0.45` 张牌内且 `score=IoU−distance` 分差 ≤ `assoc_margin=0.40` → 直接标 `pending_association+collision`、建临时轨迹。实测这些候选 `score` 多在 −0.2~0.3（重叠/位移都很弱，例如 红中: 候选 北风 #2 dist .41 IoU .20 score −0.21、#5 dist .35 IoU .28 score −0.07；部分候选对彼此仅 0.2~0.4 张牌，接近重复轨迹）。
- 次路径是 `_pair_transfers` 的 `near_old` 回退（旧轨迹一帧漏检 + 新框在其 `transfer_dist=4.0` 张牌内即判待确认）和转移候选歧义；`_mark_collision` 的 `disappeared` 条件把“只漏检一帧（≈1s）”也计入 `transfer_window=2.0s`，镜头微动/单帧漏检即可让 1~2 张牌进入永久 `collision`。
- **关键放大机制**：`pending_association` / `collision` 标记目前**没有任何自动清除路径**（只有用户确认/忽略或事件冻结）；被标一次的轨迹永远留在 `collision` 或永久被 `_chain()` 排除。于是 40–100s 实测 60s 内只有约 14 次真实 chain 决策（1 det、7 turn 候选、5 collision、1 hand），恢复计数在 run 长度 1–2 时被打断 10 次（pending 新建 / collision 标记 / 碰撞轨迹决策），3 张连续干净弃牌很难凑齐。

**结论（为什么暂缓）**：要真正降低 pending/collision，需要改主关联/身份转移的几何判据（如歧义要求候选“强匹配”且有明确几何混淆，弱匹配时以“新轨迹”而非“抢旧轨迹”或“待确认”处理；单帧漏检与真消失区分；碰撞标记在稳定后自动解除等）。这些直接改变已有 `pending_association` / `collision` 契约与牌名/轨迹精度，需要重新跑识别准确率与大量既有单测（`test_transfer_collision.py` 等明确断言了当前行为），且可能让“被推走的牌”被误当成新出牌；本轮按任务约定**不改语义、如实留待下一轮**（若要动，建议先在 `live_turn_recovery=True` 下做 A/B 并加密标注评测）。

## 3. 动态回放基准（1x 时钟，p1_turn vs p0b）

> **机器负载提示（必读）**：本次 p1_turn 运行期间机器负载明显偏高——`frame_ms_mean` 是 `analyze_frame` 自身耗时（本次改动不含任何推理调用），从 p0b 的 627/740ms 升到 **875/836ms**（fast 帧 206→544、full 708→999；`results` 49/28 vs 57/30、`n_full` 40/25 vs 57/28）。因此本次的 `result_fps` / `lag_*` 差异不能直接归因于本轮改动（前一轮 refresh 复测也出现过 841/819ms 的同类波动，见 `report_refresh.md`）。

| 指标 | 40–100s p0b | 40–100s p1 | 280–320s p0b | 280–320s p1 |
|---|---:|---:|---:|---:|
| result_fps | 0.95 | 0.817 | 0.75 | 0.7 |
| lag_p50 (s) | 1.42 | 2.02 | 1.73 | 1.92 |
| lag_p90 (s) | 2.31 | 2.97 | 2.67 | 3.27 |
| lag_over_3 | 0.031 | 0.098 | 0.063 | 0.119 |
| frame_ms_mean | 627 | 875 | 740 | 836 |
| uncertain_ratio | 0.899 | 0.941 | 1.0 | **0.939** |
| owner_unknown_ratio | 0.899 | 0.941 | 1.0 | **0.939** |
| rows_mean | 5.33 | 4.83 | 11.97 | 11.2 |
| zone_certain_ratio | 0.103 | 0.071 | 0.0 | 0.0 |
| gt_top1 | 0.586 | 0.609 | 0.543 | 0.695 |

**uncertain_sources 变化**
- 40–100s：p0b `{det:1258, collision:758, turn:469, meld:168, origin_ambiguous:126}` → p1 `{collision:872, det:817, turn:612, origin_ambiguous:201, meld:81, claim:11}`（`turn_recovered` 属确定行，不进 uncertain_sources）
- 280–320s：p0b `{det:1672, collision:1570, turn:1308}` → p1 `{det:1935, collision:986, turn:960}`

**uncertain_flags 变化**
- 40–100s：p0b `{collision:2045, pending_association:1241, origin_ambiguous:216, ev_origin:126, conflict:28}` → p1 `{collision:1594, pending_association:607, conflict:281, origin_ambiguous:210, ev_origin:201}`
- 280–320s：p0b `{collision:3222, pending_association:1635}` → p1 `{collision:2889, pending_association:1903}`

**结果解读**
- 280–320s：`uncertain_ratio` 1.0 → **0.939**，且官方 p1 的 `results_dump` 显示 t=285.47s 确有 **8 行中 7 行确定**（冷启动 3 张干净轮转恢复生效）；但 t=286.38s 起又回到全部待确认（随后重推/碰撞把链打回不确定，恢复段需要重新连续 3 张干净牌，而该段被 collision/pending 打断）。
- 40–100s：`uncertain_ratio` 0.899 → 0.941，主要因为本次运行采样帧数更少（`results` 49 vs 57、`n_full` 40 vs 57）、样本构成不同 + 该段几乎全是 pending/collision 打断（60s 内只出现 1 次短恢复）。**没有证据表明恢复逻辑本身让待确认变多**：同样输入帧、只切换开关的确定性 A/B（每 0.9s 一帧、全量重演两段，OFF vs ON）中，40–100s 两线完全相同，280–320s ON 相对 OFF 只把 24 行从 uncertain 变确定（`turn_recovered`）、无新增 uncertain。
- 机制验证（独立短程诊断，非基准口径）：280–292s 恢复开启时冷启动 t=280.30 恢复生效（8 行中 7 行确定，`uncertain_ratio≈0.28`）；66–76s 实测 t=66.33 一批 5 张决策中 3 张 `turn_recovered` + 1 张 `turn` 确定；但 72–75s 新牌连续 `pending_association` 打断后续恢复。

**是否引入同人连打冲突或滞后回退**
- 冲突：p1 40–100s `uncertain_flags.conflict` 281 vs p0b 28。排查：`_decide` 的 conflict 只在“确定链”上保持旧逻辑（仅豁免 live 模式下不确定链的 hand 强锚点，而两段 p1 实测没有 `ev_hand`）；40–60s 与 40–100s 复测的 non-replay 决策里 conflict 均为 0 次（replay 路径未逐条统计）；281 主要来自 4 张同牌规则（`_apply_copies_rule` 会把矛盾牌标 `conflict`）与不同采样帧下的牌名重复分布。结论：未发现恢复逻辑产生同人连打；该指标对采样帧敏感、噪声大，本次单跑无法下定论。
- 滞后/帧率：见上“机器负载提示”；本次改动只在 TableMemory/live_server 增加 O(chain) 的纯 Python 字典操作，不增加任何模型调用或图像处理；`analyze_frame` 耗时升高与代码无关。

## 4. 测试

- 专项：`pytest tests/test_live_turn_recovery.py tests/test_table_memory.py tests/test_transfer_collision.py tests/test_pending_regression.py tests/test_memory_v2.py tests/test_live.py tests/test_live_ux_fixes.py tests/test_saved_mode.py tests/test_glasses.py tests/test_vision_filters.py -q` → **159 passed**。
- 全量：`pytest -q` → **539 passed, 2 failed**（两个既有环境失败：`tests/test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、`tests/test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models`；改动前既有通过数 527，本轮新增 12 个用例，无新增失败）。测试后 `data/uploads/_pytest_realtime_tmp.mp4` 无残留。

## 5. 结论与下一步

1. P1 恢复机制已按 opt-in 契约落地并全量单测覆盖：默认关闭零回归；开启后冷启动/干净轮转链可自洽恢复，`turn_recovered` 0.75 证据分层、强锚点与用户纠正优先、真实歧义/冲突不洗白、不自动写牌局事件。
2. 手牌 `hand_discard` 的**机制性根因已修复**（skip_hand 回填清 pending + 锁定器不同步/不补摸牌），且实测已能产出 discard；但两段基准里新牌大量 `pending_association`，锚点落不到 chain 轨迹，`ev_hand` 仍为 0。
3. 下一步优先级：**先解决 2.2 的 pending/collision 过触发**（主关联歧义几何判据、单帧漏检 vs 真消失、collision 稳定后解除），再复测 P1 —— 否则恢复与手牌锚点都会被频繁打断；本轮按要求如实留待下一轮并给出量化归因。
4. 若后续允许改 `glasses.py`：可把 `turn_recovered` 纳入 `build_rivers` 的“轮转恢复”来源（单独标灰/说明，与强锚点区分），让恢复行进入牌河而不是 pending 列表；`_sync_track_events` 继续不自动写事件。
