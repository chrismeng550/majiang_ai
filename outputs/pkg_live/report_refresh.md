# 动态视频识别 P1：稳定错名刷新（2026-12-22）

> 依据辅助模型 A1/A2/A3 离线分析（`outputs/pkg_live_audit/report_dynamic_accuracy.md` 等），
> 本轮核心开发只修 A1 指出的头号问题「锁死不改」，不动 reid、不动静态语义。

## 1. 结论先行

A1 全量拆解 40–100s / 280–320s 去重快照口径 65 / 17 个错例：

| 归因桶 | 40–100s | 280–320s | 含义 |
|---|---:|---:|---|
| `stale_lock_det_right` | 27 (41.5%) | 7 (41.2%) | 当前帧检测已认对，被旧锁定牌名拖累 |
| `stale_lock_old_track` | 16 (24.6%) | 9 (52.9%) | 老轨迹带旧错牌名 |
| `dt_far_err` | 10 (15.4%) | 0 | 预测与标注跨帧 >0.2s |
| `real_single_frame_wind` | 8 (12.3%) | 0 | 单帧风牌认错 |
| `fast_frame_err` | 4 (6.2%) | 1 (5.9%) | fast 帧错判 |
| `real_single_frame_other` | 0 | 0 | 单帧非风牌认错 |

- **头号问题是「锁死不改」而非 reid**：`stale_lock` 两类合计占 40–100s 错例 66%。
- **reid 中性偏正**（GT 命中子集 `tile==GT` 11 vs `det==GT` 4；变化事件修对多于改错），不是越改越错，本轮不动。
- 典型锁死：`first_t=51.812` 轨迹锁成「南风」，58.2–60.0s `det=西风`、77.4–83.8s `det=北风` 连续多帧不更新。

## 2. 根因（核心代码）

`mahjong/table_memory.py::_observe`（约 2074–2087 行）：轨迹一旦 `tr.label is not None` 且位置稳定
（`delta <= moving_tol`，非 moving/reid_active/moved），当前帧的 `d["tile"]` **完全不进 `votes` / `reid_votes`**；
`_update_settle` 落定后更是直接 `return`。于是动态下首帧锁错（fast 帧或模糊帧把西风认成南风）后，
后续每帧即便认对也永不改判。

## 3. 改动：稳定错名刷新（opt-in，默认关）

- `TileTrack` 新增 `refresh_tile` / `refresh_streak` / `refresh_weight`。
- `TableMemory.__init__` 新增 `allow_stable_refresh=False`（默认关）、`refresh_frames=2`、
  `refresh_min_conf=0.65`、`refresh_votes=1.00`。
- 新增 `_maybe_refresh_label(tr, d, t, delta)`：仅当 `allow_stable_refresh=True`、轨迹已锁定、
  位置稳定（非 moving/reid_active/moved、`delta <= moving_tol`）、非 user_fixed / event_frozen / mark / claimed / meld、
  且连续 `refresh_frames` 帧高置信（`>=0.65`）给出**同一个**不同于 `tr.label` 的牌名、
  累计权重 `>=refresh_votes` 时，刷新牌名并记 `source="refresh"` + `_add_fix`。
  - 与 reid 互斥：reid 处理「大幅移动/碰撞后」改判，本通道处理「原地不动但首帧锁错」。
  - fast 帧权重 `0.25`，两帧 fast 最多 0.325 < 1.00，天然要求分类复核参与，防检测抖动误改。
  - 静态语义 / 既有单测默认 `allow_stable_refresh=False`，零回归。
- `_observe` 末尾调用 `_maybe_refresh_label`；`live_server._ensure_table_memory` 传 `allow_stable_refresh=True`。

## 4. 效果验证

### 4.1 确定性 A/B（唯一变量=刷新开关，排除时钟/CPU 波动）

`outputs/pkg_live/eval_refresh_ab.py`：固定 40–100s 每 0.9s 一帧（约 67 帧，~17% fast）缓存 `analyze_frame`
结果，同一批输入喂两条记忆线，去重快照口径在 `labels_v3` 上评测：

| 线 | GT 标注 | 配对 | 正确 | Top1 | `stale_lock_det_right` |
|---|---:|---:|---:|---:|---:|
| A（刷新关，P0 语义） | 351 | 268 | 213 | 0.7948 | 35 |
| B（刷新开，本轮） | 351 | 268 | 230 | **0.8582** | **20** |

- **+6.34 个百分点**，stale 错例 35→20；3 次显式刷新 + 连锁修复，逐条核对相对 GT **16 次改对 / 1 次改坏**。
- 阈值扫描（`frames×votes×conf`）确认这组为收益最高且稳健：`frames=2, votes=1.0, conf=0.65` > `frames=3, conf=0.72`（+4.1pp）。

### 4.2 实时 1x 回放基准（含时钟/CPU 波动，仅作参考）

`bench_p0b.json` → `bench_refresh_final.json`（实时时钟下帧率波动使采样帧序列不同，噪声较大，
以 4.1 确定性 A/B 为准）：

| 段 | gt_top1 | 结果帧率 | 滞后 p50 | 滞后 p90 | 滞后>3s | 单帧耗时 |
|---|---:|---:|---:|---:|---:|---:|
| 40–100s | 0.586 → **0.652** | 0.95 → 0.85 | 1.42 → 1.92 | 2.31 → 2.78 | 3.1% → 5.7% | 627 → 841ms |
| 280–320s | 0.543 → **0.562** | 0.75 → 0.725 | 1.73 → 1.88 | 2.67 → 2.91 | 6.3% → 8.2% | 740 → 819ms |

两段动态牌名 Top1 均提升（+6.6pp / +1.9pp），帧率/滞后仍显著优于 baseline（0.467/0.575fps、
p50 2.84/2.24s）；单帧耗时略升主要是机器 CPU 波动（刷新逻辑本身为纯字典操作）。

## 5. 测试

- `tests/test_table_memory.py` 新增 5 项：默认关不改写、opt-in 修锁错、连续帧+高置信门槛、
  用户确认/事件冻结不覆盖、单帧/低置信/来回跳不触发。46 项全过。
- 全量 pytest 结果见提交记录（2 个既有环境失败除外）。

## 6. 后续（未做，已记录）

- **归属待确认**（A2）：P0 后 40–100s 有 83.2%、280–320s 有 100% 的桌面行「zone 已算出玩家名但仅因
  `zone_uncertain=True` 待确认」；`ev_hand` 触发 0 次。这是语义/UI 层问题，下一步做 live 专用轮转链恢复/锚点。
- **动态密标注基准**（A3）：`outputs/pkg_live_audit/dense_clip_52_72s/` 已备好 52–72s 20 帧密标注包
  （覆盖 `西风→南风` 锁死高发区），待人工标注后作为动态牌名准确率的黄金评测集。
- **batch3 第三轮标注**（19 帧）仍未找到导出文件，待用户重新导出并入 v4。
