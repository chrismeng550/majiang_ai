# R8-P11B 阶段 B：`_revive_gone` 旧牌复活放宽（被推走后重现 + 复合证据 + 一对一 + 歧义待确认）

> 阶段 A（牌名锁定）保持开启；本阶段只改 `_revive_gone`（B），不提前实施 C。
> 对照实验：A vs A+B（不关闭 A）。

## 1. 改动（`mahjong/table_memory.py`）
- 新增参数：`revive_gone_move_dist: float = 1.8`（被推走后重现：位移上限，张牌）、
  `revive_gone_conf: float = 0.70`（异牌名复活时检测置信度上限）；新增 `self.revivals: list[dict]`（最近 200 条复活记录）。
- `_revive_gone` 两条路径（都必须过“一对一 + 无歧义”）：
  1. **原位重现**（原规则）：位移 ≤ `revive_gone_dist`（0.75 张牌）、尺寸相近；异名且 `conf ≥ 0.50` 视为新牌；
     无牌名时只认 ≤0.40 张牌的重合。
  2. **被推动后重现**（新增）：位移 (0.75, 1.8] 张牌，且同时满足
     - 尺寸相近（`_adjacent(..., revive_gone_move_dist, size_ratio)`）；
     - **本帧局部运动证据**：该检测相对旧轨迹的位移向量，与这一帧其它已匹配上的已确认轨迹的位移向量同向
       （cos ≥ 0.8 且幅度差 ≤ 0.6 张牌）——即“本帧确实有一排牌被推走”；没有局部运动证据的位移不复活；
     - 异名：`conf ≥ 0.70` 一票否决（当新牌）；`conf < 0.70` 的异名**不能单独**作为复活依据，本路径本身
       以「位移 + 局部运动 + 尺寸 + 时间窗（`revive_gone_window` 45s）」为复合证据；原位 + 异名仍要求 `conf < 0.50`。
- 一对一 / 歧义：按得分（`-dist + 0.5·同名`）排序；一个检测对多条旧轨迹分差 < `assoc_margin`、或多条检测争同一条旧轨迹
  → **不强制选一个**：该检测标 `pending_association=True` + `collision=True` + `assoc_candidates`（随后 `_new_track`
  建临时待确认轨迹，不进牌河、不推进轮转、不出事件）。
- 复活保留：原 `track_id / seq / first_t / label / zone / user_fixed / mark_key / event_frozen`（复用同一 `TileTrack` 对象）；
  同时清 `reid_active / reid_votes / reid_hits / moving / settled_box`，避免复活后被旧 reid 状态改判。

## 2. 专项测试（新增 5 例，`tests/test_table_memory.py`，全过）
| 用例 | 断言 |
|---|---|
| `test_old_tile_pushed_while_new_tile_appears_old_revived_new_created` | 旧西风被推走 1.2 张牌（同帧 9万 同向移动提供局部运动）+ 真正出现新四筒 → 西风 `track_id/seq/first_t` 原样；四筒新 `track_id`、`seq` 更大；历史各 1 条 |
| `test_mismatch_high_conf_is_not_revived` | 异名 conf=0.85 ≥0.70 → 一票否决，新牌新建；原西风历史保留 |
| `test_displaced_revival_needs_local_motion_evidence` | 异名 conf=0.60 移位 1.2 张牌、无局部运动证据 → 不复用旧轨迹 |
| `test_revival_ambiguity_goes_pending_association_not_forced` | 一个检测落在两条 `_gone` 旧轨迹正中间（同分） → 不复用任何旧 `track_id`，新轨迹 `pending_association=True` 且 `assoc_candidates` 非空 |
| `test_revival_keeps_user_marks_and_zone` | 复活保留 `user_fixed / mark_key / zone / label / seq / first_t` |
- 相关套件：`test_table_memory.py` **75 passed**；全量（排除 2 个存量失败文件）：**740 passed**。

## 3. 离线评测（`outputs/pkg_live/eval_phase_b.py`，日志 `eval_phase_b.log`）
生产同参：`recheck=budget:4 / current / refresh_moved / strong_refresh / tentative_min=0.30 / ownership=False / meld_zone_lookup / 阶段A 开启`。
A-对照 = `revive_gone_move_dist=0.75, revive_gone_conf=0.50`（只关 B 的两条放宽）；A+B = 默认。

| 缓存 | 口径 | all | recall | top1 | correct | revivals | false_revival | new_discard_recall | new_via_revived | first_correct 中位 / 均值 (s) | ≤1s 比例 | final_label_accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40–100s 稠密 0.3s | A | 0.7664 | 0.8746 | 0.8762 | 269 | 1 | 0 | 0.8955 | 0 | 0.166 / 0.289 | 0.9202 | 0.6383 |
| 40–100s 稠密 0.3s | A+B | 0.7664 | 0.8746 | 0.8762 | 269 | 1 | 0 | 0.8955 | 0 | 0.166 / 0.289 | 0.9202 | 0.6383 |
| 40–100s 稀疏 0.9s | A | 0.6638 | 0.7778 | 0.8535 | 233 | 0 | 0 | 0.7836 | 0 | 0.7 / 0.929 | 0.7892 | 0.4642 |
| 40–100s 稀疏 0.9s | A+B | 0.6638 | 0.7778 | 0.8535 | 233 | 0 | 0 | 0.7836 | 0 | 0.7 / 0.929 | 0.7892 | 0.4642 |
| 280–320s 留出 0.9s | A | 0.8557 | 0.9175 | 0.9326 | 83 | 0 | 0 | 0.8000 | 0 | 0.5 / 0.898 | 0.8660 | 0.6988 |
| 280–320s 留出 0.9s | A+B | 0.8557 | 0.9175 | 0.9326 | 83 | 0 | 0 | 0.8000 | 0 | 0.5 / 0.898 | 0.8660 | 0.6988 |

- **A 与 A+B 在三个缓存上完全一致**：B 的“被推动后重现”分支在离线缓存里没有触发新的复活
  （稠密只有 1 次原位复活，且其位置 45px 内无 GT → unknown_revival=1，false_revival=0；稀疏/留出 0 次）。
  原因：绝大多数“旧牌被推走/遮挡后重现”在轨迹还在 `_tracks` 时就被 `_pair_transfers` / `_rebind_occluded` /
  handover 处理掉了；`_revive_gone` 只在轨迹长时间漏检（`remove_locked_after=45` 帧）进了 `_gone` 后才生效。
- **指标观察**：`new_discard_recall` 0.8955 / 0.7836 / 0.8000（真正新出现的出牌被覆盖的比例），`new_via_revived=0`
  （没有真新出牌被复活吞掉）；`false_revival=0`；`first_correct` 中位延迟 0.17s / 0.70s / 0.50s（阶段 A 下）。
  `final_label_accuracy` 0.6383 / 0.4642 / 0.6988 偏低主要因为轨迹曾发生身份漂移（同一轨迹先后匹配到不同 GT 位置），不代表阶段 A 引入。
- 留出段（280–320s）只作验收，不参与调参。

## 4. 错误案例 / 说明
- 唯一一次复活（稠密 40–100s，原位）：其 45px 内没有 GT 行（unknown_revival=1）→ 无法判定对错；`false_revival=0`。
- 离线没有出现“旧牌被推走 1.2 张牌后重现”的 `_gone` 复活事件（大多被 `_pair_transfers` 提前接走）→ B 的正确性
  目前由 5 个专项单测覆盖；离线三段缓存的 all/recall/top1 相对 A **没有变化**（不宣称提升）。

## 5. 结论
- 阶段 B 按要求只改 `_revive_gone`，阶段 A 保持开启；测试全过；A vs A+B 三缓存数字一致（B 在离线缓存未触发新增复活）。
- 未实施 C；等确认后再做 C（牌池局部推移补偿）。
