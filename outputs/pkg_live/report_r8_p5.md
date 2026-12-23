# R8-P5：手牌换牌确认提速（核心增减候选）+ 副露簇连通扩张（2万漏成弃牌根因）+ relabel 同步

> 目标：`docs/当前唯一目标_动态牌名识别95_20261223.md`。本轮处理 R8-P4 留下的三条主线：
> ① 手牌换牌确认滞后（白板→3条 约 8s）；② 副露漏成弃牌/判给别家（未归属 2万×3~4 的根因）；
> ③ relabel 后历史旧条目同步。验收以确定性指标（`eval_hand_lock.py`、单测、离线缓存 A/B）为准。

## 1. 手牌换牌确认滞后（已修，确定性回放 14/18 → 16/18）

### 1.1 根因（逐帧重放定位，`eval_hand_lock.py` 60:120 0.9s 网格）
`HandEvidenceTracker` 的“待确认变化候选”要求**每一帧看到的整手 13 张集合完全一致**才累计确认计数；
实拍 76.2–84.3s 白板→3条 期间的过滤后手牌帧：

| t | 帧内容（相对当前 13 张） | 旧逻辑 |
|---:|---|---|
| 76.2 / 77.1 | 12 张（遮挡） | occlusion，不清计数 |
| 78.0 / 78.9 | 13 张：白板→3条（候选 X1） | obs=1 → 2（persist 0.9s < 1.0s，未确认） |
| 79.8 | 13 张：白板、5条 → 3条、7筒（候选 X2） | **与 X1 不等 → obs 清零重来** |
| 80.7 | 14 张：白板→3条 + 多一张 9筒（候选 X3） | 再次清零 |
| 81.6 / 82.5 | X2 / X1 | 来回清零 |
| 83.4 | 12 张（遮挡） | — |
| 84.3 | X1 | 第 2 次连续 → 才确认（84.3s = 滞后 8.3s） |

即：遮挡帧/多出一两张误检牌的帧会把整手集合改写，确认计数每次被清零。

### 1.2 修复（`mahjong/live_server.py::HandEvidenceTracker`）
- 待确认候选改为按**核心增减**累计：`_pending_rem`（相对当前手牌少了哪几张）/ `_pending_add`（多了哪几张），
  `_pending` 仍保留为“按核心变化拼出的目标手牌”（兼容 `change_pending()` 与既有测试）。
  - 新一帧的增减**包含**当前核心（多出来的是噪声牌/摸到的牌）→ 继续累计；
  - 新一帧是更小的核心（噪声牌不再出现）→ 收窄核心，**保留起始时间与已累计次数**；
  - 互不相容才重新开始；
  - 确认后按核心变化得新手牌，噪声牌不带进新状态（如多出来的那张 7筒）。
- 新增“摸牌只看到 1 帧就消失”的**立即撤回**：核心变化正好是“刚摸到的那张没了”（`draw_obs<=1`、回到静息张数）
  → 直接 `draw_jitter` 撤回，不等 3 帧确认。
- `live_server._auto_worker` 与 `eval_hand_lock.py` 同步：`draw_jitter` 时把撤销的那张从 `HandLock` 拿掉
  （`hand_lock.apply_discard`，不产出出牌事件）——旧实现里“摸牌 1 帧 → 抖动撤回”后 `HandLock` 会一直多挂
  这张牌（实拍 9筒）直到下次重锁，HUD 手牌比证据层 `current` 多一张。

### 1.3 确定性验证（`eval_hand_lock.py 60:120 0.9`，日志 `outputs/pkg_live/eval_hand_lock.log`）

| | 修复前（R8-P4） | 修复后（R8-P5） |
|---|---|---|
| 时间线 | 61.8 锁13 → 69.0 出 发财 → **84.3 出 白板** → 108.6 重锁10 → 115.8 出 7筒 | 61.8 锁13 → 69.0 出 发财 → **79.8 出 白板** → 80.7 摸 9筒(14张) → **82.5 撤回 9筒(13张)** → 108.6 重锁10 → 115.8 出 7筒 |
| 白板→3条 确认滞后 | 8.3s | **3.8s**（79.8−76.0） |
| 完整 13 张 GT 帧一致 | 14/18（4 个 1 换 1：68.0/76.0/82.4/83.5） | **16/18**（2 个 1 换 1：68.0/76.0；82.4/83.5 已对上） |

## 2. 副露漏成弃牌（已修：副露簇连通分量扩张）

### 2.1 根因（`bench_r8p4b_60_120.json` 实测几何）
本家碰 2万 的三张副露牌框：中心 `1186 / 974 / 1090 px`（宽 136/154/126，高 78/65/75），都在本家副露带内；
两两 `tile_distance`：1186↔974 = **1.38**（>1.35 邻接阈值），1186↔1090 = 0.71，1090↔974 = 0.76。
`_detect_melds` 旧聚类是**单趟**：按 seq 顺序，第 1 张（1186）只把 1090 吸收进簇，974 被判不邻接后再也不回头看；
等 1090 进簇、974 本可通过它连上时已经出局 → 簇永远只有 2 张 → `_meld_from_labels` 凑不成碰 →
3 张 2万 留在 `history_rows()`（未归属）里（该次运行还出现把本家碰 2万 判成 `下家 碰 2万`）。

### 2.2 修复（`mahjong/table_memory.py::_detect_melds`）
副露簇改为**迭代到不再增长**的连通分量扩张（同副露带 + 相邻 ≤1.35 张牌，任意成员相邻即可加入）。
单测：`tests/test_meld_detection.py::test_meld_cluster_bridges_wide_span_tiles_in_same_band`
（修复前 `melds == []`，修复后 `我 碰 2万`、3 张 track_id 齐全、且 2万 不进 `history_rows()`）。

## 3. relabel 后历史旧条目同步

### 3.1 现状核实
`history_rows()` 返回的是轨迹当前牌名（`_row(tr)` → `tr.label`），**旧条目已经随 relabel 原地更新**
（`bench_r8p4c` 实测 tid39：87.3s 进历史为 `3筒` → 93.7 `红中` → 95.6 `9万` → 101.9 `3筒`，历史同步变化；
`track_id/seq/first_t` 不变、不新增条目）。本轮补回归测试
`tests/test_table_memory.py::test_relabel_after_confirmation_syncs_history_entry_in_place`。

### 3.2 修掉一处不同步：副本改判会改到副露/被认领牌
`_apply_copies_rule`（“同牌最多 4 张，超出时改判证据最弱的那张”）的可改判集合没有排除
`meld_id` 的副露牌和 `claimed` 的弃牌：它们在 `_live()` 里、票数份额往往偏低，被挑中改判后
`memory.melds[].tiles`（副露组）与 `tr.label` 不再一致。现在 offenders 只保留普通弃牌。
单测：`tests/test_table_memory.py::test_copies_rule_does_not_rename_meld_or_claimed_tiles`。

### 3.3 实验：限制“已长期确认轨迹”的单帧 strong_refresh（**未采纳**）
`bench_r8p4c` 里 15+ 次 `strong_refresh` 单帧改判在长寿命轨迹上来回翻（tid39/tid50/tid1/tid3/tid42 等
最终又翻回原牌名），是“历史旧条目跟着变”的直接来源。试做“确认后超过 N 秒不再接受单帧强改判
（多帧 refresh 仍可）”，离线缓存 A/B（生产同参 `recheck=budget:4 / current / refresh_moved / strong_refresh / tentative_min=0.30`）：

| max_age(s) | 40–100s 稠密(0.3s, 351行) | 40–100s 稀疏(0.9s, 351行) | 280–320s 稀疏(97行) |
|---:|---:|---:|---:|
| 0（现状） | 0.7379 (259) | 0.6667 (234) | 0.3814 (37) |
| 4 | 0.7436 (261) | — | — |
| 6 | 0.7578 (266) | — | — |
| 8 | 0.7578 (266) | — | — |
| 12 | 0.7607 (267) | — | — |
| 15 | 0.7607 (267) | 0.6695 (235) | **0.3196 (31)** |
| 20 | 0.7692 (270) | 0.6581 (231) | **0.3299 (32)** |
| 30 | 0.7692 (270) | 0.6610 (232) | 0.3814 (37) |
| 60 | 0.7379 (259) | — | — |

结论：40–100s 稠密有 +2~3pp，但 280–320s 稀疏 −5~6pp、40–100s 稀疏持平略降 → **方向不一致，不调参凑数，不采纳**，
该参数已从代码中撤掉。记录在此供后续用更大样本（或按“轨迹是否仍在移动/换位置”区分）再评估。

## 4. 离线确定性 A/B（table_memory 改动中性）
`eval_dynamic_ab.emulate`（生产同参变体）在三个既有缓存上，改动前后**完全一致**：

| 缓存 | seg | 改动前 | 改动后 |
|---|---|---:|---:|
| `cache_dyn_40_100_s3.pkl`（0.3s 稠密） | 40–100 | 0.7379 (259/351) | 0.7379 (259/351) |
| `cache_dyn_40_100.pkl`（0.9s） | 40–100 | 0.6667 (234/351) | 0.6667 (234/351) |
| `cache_dyn_280_320.pkl`（0.9s） | 280–320 | 0.3814 (37/97) | 0.3814 (37/97) |

（改 table_memory 的两处：副露簇扩张、副本改判排除副露/认领牌——不影响牌名识别指标。）

## 5. 测试
- 新增：
  - `tests/test_step5a_hand.py`：`test_one_swap_confirms_through_noisy_superset_frames`、
    `test_occlusion_and_extra_drawn_tile_do_not_reset_pending_swap`、
    `test_noisy_first_candidate_shrinks_to_core_and_keeps_start_time`、`test_incompatible_candidate_restarts_pending`
  - `tests/test_meld_detection.py`：`test_meld_cluster_bridges_wide_span_tiles_in_same_band`
  - `tests/test_table_memory.py`：`test_relabel_after_confirmation_syncs_history_entry_in_place`、
    `test_copies_rule_does_not_rename_meld_or_claimed_tiles`
- 全量（排除两个存量失败文件 `test_diagnostics.py` / `test_hand_analysis.py`）：**681 passed**（含并行任务包新增的 3 个测试文件）。

## 6. 并行任务包结果（已回，待评审；本轮未接入生产）
- 模型 B `report_model_b.md`：
  - 合并框拆分 **不建议上线**（桌面平放单张牌本身就是 2:1 宽扁，`w/h>=1.5 或 w>=130` 覆盖 80.6% 行、不是合并框判据；
    拆分 A/B 40–100s 294→294、280–320s 34→34，0 破坏 0 恢复）。
  - 手牌槽位恢复 `hand_slots.py`：完整手牌帧张数全对 14/18→13/18、牌名准确率 0.9615→0.9658（多补 1 张），
    建议**默认不启用**或只作软证据。
  - HY4 分类增强 `enhance_table_rows`：40–100s 294→299（0.8376→0.8519，去噪 0.8978→0.9133），31 行变更 0 破坏；
    280–320s 留出 7 行变更 0 破坏 0 增益 → 可上线（待与 `det_box_split` 一起去留时决定是否接入生产链路）。
- 模型 C `report_model_c.md`：`history_dedupe.py` 纯函数（`revive_gone_match` / `dedupe_history_rows`）+
  逐帧重放顺序指标；末帧 history 28 条、同牌近距离对 3 对均为“同牌近距离新建轨迹”（`revive_gone_match`
  与主会话 R8-P4 `_revive_gone` 语义重复，接入时二选一）；另记录 tid1/tid2/tid3/tid15 的 relabel 污染。

## 7. 未解决 / 下一步
1. 手牌剩余 2 个 1 换 1（68.0s 发财→7筒、76.0s 白板→3条 现已 3.8s 确认）：均为 0.9s 网格下的固有采样滞后，实时链路靠 `change_pending()` 提前复核（0.6s）可再快。
2. relabel 翻名（strong_refresh 在长寿命轨迹上反复改判）没有安全的一刀切门限；需要按“轨迹是否移动/是否在牌河里被推走”区分后再评估。
3. 副露 `下家 碰 2万` 的假副露（下家区域 4 个 2万 误检）未处理，属检测/分类层。
4. 并行任务包 B/C 的模块接入需评审（B 的拆分不建议上；C 的 dedupe 与主会话 `_revive_gone` 语义重复，择一）。
5. 需重启 streamlit 才会加载本轮 `live_server.py` / `table_memory.py` 改动。
