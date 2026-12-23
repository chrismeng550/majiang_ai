# R8-P11 阶段A：已确认牌名锁定（label_conflict 只记不改 + 低质量帧不覆盖）

> 目标（用户约束）：已确认牌名禁止被普通低质量帧覆盖；user_fixed 最高优先；strong_refresh 与已确认牌名冲突时
> 记录 `label_conflict`，不允许仅凭单帧 conf≥0.97 改写历史牌名。按 A → B → C 分阶段，本阶段只做 A。

## 1. 改动（`mahjong/table_memory.py`）
- `TileTrack.label_conflict: Optional[dict]`；`TableMemory(..., label_lock: bool = True, label_lock_hits: int = 3)`，
  `self.label_conflicts: list[dict]`（最近 100 条）。
- `_maybe_refresh_label`：
  - `locked = label_lock and tr.confirmed and tr.hits >= label_lock_hits`（已确认且看够 3 帧）；
  - `strong_refresh` 候选命中时：若 `locked`，**只有「检测标签与分类同向（det_tile == tile）且该帧为高质量帧
    （quality_factor ≥ 1.0）」才允许改写**；否则只 `_note_label_conflict(...)`（记 label/conflict/conf/source/zone/t），
    不改写，也不 return（让后续多帧 refresh 继续累积）；
  - `user_fixed` / `event_frozen` / `mark_key` 仍是所有路径的最高优先，永远不动。
  - 新增 `_note_label_conflict()`：写 `tr.label_conflict` 与 `mem.label_conflicts`（不改牌名、不进 fixes）。
- 阶段 A 不改变 `_maybe_reid`、`refresh`（多帧一致）与 `_revive_gone`（留给 B/C 阶段）。

## 2. 专项测试（新增 5 例，`tests/test_table_memory.py`）
| 用例 | 断言 |
|---|---|
| `test_confirmed_label_not_overwritten_by_single_strong_frame_logs_conflict` | 已确认 南风；单帧「det 南风 / cls 西风 0.99」→ 牌名仍 南风，`label_conflict.conflict==西风`，历史仍 1 条 南风 |
| `test_locked_label_not_overwritten_by_low_quality_frame` | 已确认；det/cls 同向 西风 0.95 但 `sharpness=60`（q=0.5<1）→ 不改写，记冲突 |
| `test_locked_high_quality_det_agree_still_accepts_strong_refresh` | 已确认；高质量（sharpness=200）+ det 同向 → 仍允许单帧强刷新（`source=strong_refresh`，无冲突） |
| `test_young_track_before_lock_still_accepts_strong_refresh` | hits=2（未到锁定门槛）→ 仍接受单帧强刷新 |
| `test_user_fixed_confirmed_label_is_highest_priority` | `user_fixed=True` → 强证据 0.99 也不能改 |

- 相关套件：`test_table_memory + test_meld_detection + test_step5a_hand` **106 passed**；
- 全量（排除 2 个存量失败文件）：**728 passed**。

## 3. 离线评测（生产同参：`recheck=budget:4 / current / refresh_moved / strong_refresh / tentative_min=0.30 / ownership=False / meld_zone_lookup`）
| 缓存 | 阶段A 关闭（基线） | 阶段A 开启（默认） | 说明 |
|---|---:|---:|---|
| 40–100s 0.3s 稠密（351） | 0.7835（275） | **0.7664（269）** | Top1 0.8958→0.8762；记 8 次 label_conflict |
| 40–100s 0.9s 稀疏（351） | 0.6667（234） | 0.6638（233） | 2 次 conflict |
| 280–320s 0.9s 留出（97） | 0.8557（83） | 0.8557（83） | 未参与调参，只作验收 |

- 40–100s 稠密 8 次冲突明细（`diag_conflicts`）：track 33/2/1/39/109；其中 5 条在后续帧经 refresh（多帧一致）改回正确牌名，
  即锁定只是把「单帧就改」变成「多帧一致后才改」，在本评测里表现为该 GT 时刻晚 1 帧 → 少 6 条正确。
- 权衡点：这是用户约束（不允许仅凭单帧改写已确认牌名）的直接代价：**+安全性 / −1.7pp 40–100s 稠密**；
  280–320 不变。是否接受由用户决定（或可把锁定条件再收紧为「仅用户确认/高置信首锁」——需下一轮讨论）。

## 4. 结论
- 阶段A 代码已就位、测试通过；40–100s 稠密从 0.7835 降到 0.7664（8 次冲突被改为只记录），稀疏 0.6667→0.6638，280–320 不变。
- 未进入 B/C 阶段（等用户确认是否接受该权衡）。
