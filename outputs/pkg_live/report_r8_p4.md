# R8-P4：手牌重锁 + 副露同步 + 未归属重复诊断（用户反馈 3 条问题的处理）

> 目标：`docs/当前唯一目标_动态牌名识别95_20261223.md`。本轮处理用户实拍反馈（t≈109.7s）：
> ① 打牌顺序错误；② 一张牌被重复识别（未归属 22 张含大量重复）；③ 本家手牌完全对不上。
> 并把下一轮可并行的工作拆成两个任务包给另外两个模型（见第 5 节）。

## 1. 本家手牌“完全对不上”：根因与修复（已修，有确定性验证）

### 1.1 根因（实锤）
- 实拍 100–120s：玩家在 ~100s **碰 2万**（副露 3 张 2万摆在手牌正上方）+ 打 4万，手牌从 13 张变 10 张；
  ~113–115s 又打 7筒 摸 7条。GT：95–98.5s 手牌 13 张 `1筒 2筒 5筒 5筒 2万 2万 4万 7万 8万 8万 5条 7筒 3条`；
  120s 手牌 10 张 `1筒 2筒 5筒 5筒 7万 8万 8万 3条 5条 7条` + 副露 `2万×3`。
- `HandLock` 在 62.7s 锁定 13 张后**再也没更新**：
  1. `HandEvidenceTracker` 的残缺帧候选 `_low` 会**锁死在第一组残缺集合**上（实拍 100.23s 的 12 张）：
     之后 10/9/8 张残缺帧都是它的子集 → 候选永不重置；而 12 不是静息张数（13/10/7/4/1）→
     永远不接受真正稳定的 10 张基线 → `state_reset` 不触发；
  2. `live_server` 只把 `hs.full` 的帧喂给 `HandLock`，`full` 要求 `n >= full_n(13)` → 10 张帧全被丢弃，
     重锁条件（连续 3 帧矛盾）永远收不到证据；
  3. 牌桌记忆识别出的本家副露（`memory.melds` 里 `player=我` 的碰/吃/杠）没有同步到 `HandLock.apply_meld`。

### 1.2 修复
- `mahjong/live_server.py`：
  - `HandEvidenceTracker` 残缺帧候选改为**滑动窗口**（`HAND_V2_LOW_WINDOW=4.0s` 保存观测、`HAND_V2_LOW_RECENT=2.0s`
    取最近窗口内最完整一组为候选）：旧的大集合（12 张）随时间滑出，稳定 10 张（完整看到 ≥3 次，或稀采样 ≥2 次且持续 ≥2s）
    触发 `state_reset`；同时保留原有 `test_transient_low_state_not_accepted_as_baseline` 等全部约束；
  - 新增 `hand_evidence["obs"]`（本帧过滤后喂给证据层的牌）便于诊断；
  - `_run` 在 `memory.update` 后把 `memory.melds` 里**本家**（`player=我`、非 uncertain、每 id 只应用一次）的副露
    同步到 `hand_lock.apply_meld` 并 `hand_tracker.reset(hand_lock.tiles)`（碰/吃 2 张、明杠 3 张…）。
- `mahjong/table_memory.py`：`HandLock` 本身未改（逻辑正确，是上游喂不到证据）。

### 1.3 确定性验证（`outputs/pkg_live/eval_hand_lock.py 60:120 0.9`，固定 0.9s 网格离线重放手牌分支）
锁定变化时间线（`outputs/pkg_live/eval_hand_lock.log`）：

| t | 事件 | 锁定手牌 |
|---:|---|---|
| 61.8 | 首次锁定 13 张 | 1筒 2筒 5筒 5筒 2万 2万 4万 7万 8万 8万 5条 白板 发财 |
| 69.0 | 出 发财 → 13 张 | … 5条 白板 7筒 |
| 84.3 | 出 白板 → 13 张 | … 5条 7筒 3条 |
| 108.6 | 重锁 10 张（碰 2万 + 打 4万） | 7万 8万 8万 1筒 2筒 5筒 5筒 7筒 3条 5条 |
| 115.8 | 出 7筒 → 10 张（摸 7条） | 7万 8万 8万 1筒 2筒 5筒 5筒 3条 5条 7条 |

- 与 `labels_v3` `我手牌` 完整 13 张关键帧对照：**14/18 一致**（match 或“GT 去掉 3 张同牌副露 = 锁定 10 张”的 subset_meld）；
  4 个不一致全是 1 换 1（68.0 / 76.0 / 82.4 / 83.5s）：其中 76.0→84.3 的 `白板→3条` 确认滞后约 8s（稀采样+遮挡），
  属下一步“出牌确认时延”问题，不是锁错牌。
- 对比修复前（`bench_r8p4_60_120.json`）：`hand_lock.locked_t=62.718`，到 118.4s 仍是旧 13 张
  （含已打出的 4万、碰走的 2万×2），与用户截图 HUD 完全一致。
- 实时链路 bench：`bench_r8p4c_60_120.json`：109.25s `state_reset` 重锁 10 张、116.53s `discard 7筒` → 10 张（7条）；
  `bench_r8p4b_100_120.json`（从 100s 开会话）：111.0s 以 10 张初始化、111.9s 锁定 10 张、116.5–117.4s `confirming` 7筒→7条。

## 2. 未归属历史重复 / 打牌顺序：已修的与待修的

### 2.1 已修
- `mahjong/table_memory.py` 新增 `_revive_gone`：已确认后离开画面（`misses >= remove_locked_after=45` 进 `_gone`）
  的牌在原位置（≤`revive_gone_dist=0.75` 张牌、牌名一致或检测无牌名且 ≤0.40、45s 内）再次被检测到时，
  **复活原轨迹**（保留原 `track_id/seq/first_t/牌名`）而不是新建轨迹 → 不再在“未归属”历史里多出一条、也不排到队尾。
  保守约束：`claimed`/副露/`predeal`/`retracted` 不复活；歧义（多候选/多检测争一条）不复活。
- 单测：`tests/test_table_memory.py::test_gone_track_is_revived_instead_of_duplicate_history`、
  `test_gone_track_not_revived_by_different_tile_at_same_spot`。

### 2.2 诊断：重复的 4 个来源（60–120s 三次运行 + 截图对照）
1. **开会话时桌面旧牌混入**：中途接入时（如从 60s 开始）桌面已有的牌（60.0s 的 3 张西风+白板）在 `predeal_sticky=6s`
   窗口内，手牌 62.7s 才认出 → 不算 predeal → 进入“未归属”。（已有测试 `test_tiles_seen_right_before_the_hand_is_recognized_are_not_marked_predeal`
   固定了“发牌前几秒的牌要算牌”的行为，本轮未改，需产品口径确认。）
2. **副露牌漏成弃牌**：本家/别家碰的 3 张牌在副露识别失败或被判给别家时（如一次运行里 `我碰2万` 被判成 `下家碰2万`），
   3 张 2万会作为弃牌进入历史（实拍未归属里 2万×3~4 的主因）。
3. **同一张牌重建轨迹**：旧轨迹还没进 `_gone`（misses 2~44 帧）或牌名改写导致 `_prune_duplicates` 合不上时仍会新建；
   本轮 `_revive_gone` 只覆盖 misses≥45 的 `_gone` 轨迹。
4. **relabel 随时间改写**：同一条轨迹牌名会变（如 tid37 88.34s `1条` → 118.4s `西风`；tid44 89.25s `3筒` → 118.4s `红中`），
   历史里看起来像“重复的牌名”。
- 量化：60–120s 三次运行末 `history` 条数 28 / 30 / 33；同牌近距离（<1.2 张牌）对：`北风×3~4`、`白板×3`、`发财×3~4`、`3筒×3`；
  GT 桌面（中间出牌区）在 98.5s 为 12 张 + 两副露各 3 张，同期历史 18 条（含上述来源）。
- 离线去重模块（纯函数 `history_dedupe.py` + 逐帧回放评估 + 顺序指标）已拆给**模型 C**任务包（见第 5 节）。

### 2.3 打牌顺序
- `未归属`栏按 `history` 的 `(first_t, seq)` 排序（`glasses.py::build_rivers`）。错序来自：迟到补建（漏检/遮挡后才建轨）、
  重复建轨排到队尾、predeal 旧牌排在最前、relabel。
- 本轮 `_revive_gone` 消除了“旧牌重建 → 排到队尾”的一类；其余需要“迟到补偿/确认时间排序”规则，
  已拆给模型 C 做离线错序 Top10 + 规则建议（不改生产代码）。

## 3. 单测与回归
- 新增测试：
  - `tests/test_step5a_hand.py::test_occlusion_candidate_window_accepts_stable_10_after_12_tile_frames`
  - `tests/test_table_memory.py::test_gone_track_is_revived_instead_of_duplicate_history`
  - `tests/test_table_memory.py::test_gone_track_not_revived_by_different_tile_at_same_spot`
- 相关套件（`test_step5a_hand / test_table_memory / test_track_rebind / test_transfer_collision / test_owner_mode / test_tile_cls_enhance`）→ 120 passed。
- 全量（排除两个存量失败文件 `test_diagnostics.py` / `test_hand_analysis.py`）：**645 passed in 100.28s**。

## 4. 实时链路基准（说明波动）
- `bench_dynamic.py` 1x 时钟回放，帧时间与处理顺序每次有 ~0.1–0.5s 抖动，60–120s 同段三次运行全量正确率
  0.656 / 0.770 / 0.784（公共 GT 关键帧口径），**不能拿单次运行当 A/B 结论**；本轮验收以确定性指标
  （`eval_hand_lock.py`、单测）为准。`bench_dynamic.py` dump 已补 `hand_locked/hand_lock/hand_evidence(obs)/melds/history` 供后续诊断。
- 100–120s 会话（`bench_r8p4b_100_120.json`）：`result_fps 0.65`、`rows_mean 19.39`；手牌 111.9s 锁定 10 张（旧版锁死 13 张旧牌）。

## 5. 下一轮并行任务包（减少本会话 token 消耗）
- 模型 B（检测与手牌感知层）：`docs/MODEL_B_任务_检测与手牌感知层_20261223.md`
  — 合并框拆分（副露带横放白板 4 条 + 中间出牌区西风/北风/3筒 11 条）、手牌槽位恢复、HY4 `tile_cls_enhance.py` 接入评估（40–100s + 280–320s 留出）。
- 模型 C（未归属历史去重 + 打牌顺序）：`docs/MODEL_C_任务_历史去重与打牌顺序_20261223.md`
  — 纯函数 `mahjong/history_dedupe.py`（`revive_gone_match` / `dedupe_history_rows`）+ 逐帧回放评估 + 错序 Top10 + 留出复验脚本 `eval_holdout.py`。
- 两个包都只新增文件、不改现有生产文件、不 commit；主会话负责评审与接入。

## 6. 未解决 / 下一步
1. 手牌：出牌/换牌确认滞后（76.0→84.3 白板→3条 约 8s）——稀采样/遮挡时 `confirm_obs=3` 或 2 次+1.0s 才确认，下一步在 `HandEvidenceTracker` 里对“遮挡解除后的 1 换 1”用更短确认（需防误报）。
2. 未归属重复：predeal 旧牌口径（需产品确认）、副露漏成弃牌（副露识别/归属）、relabel 后历史旧条目是否同步改名；等模型 C 的去重模块与离线评估。
3. 打牌顺序：等模型 C 的错序 Top10 与规则建议。
4. 单帧感知层：等模型 B（合并框拆分/手牌感知/HY4 增强接入）。
5. 需重启 streamlit 才能加载本轮 `live_server.py` 改动。
