# D1：死牌视图一对一身份合并离线 A/B 报告（2026-12-25）

## 1. 结论（TL;DR）

**不建议默认上线。** 在 `apply_fp_filter` 之后叠加 `merge_duplicate_dead_rows`，稠密/稀疏 P 分别 +2.66pp / +0.57pp、R 不降反升、误合并真牌比例为 0；但 **280–320 留出 P 不升（0.9231→0.9231，零合并）**，按任务及格线「留出 P 不升 → 如实给不建议上线」判定为不建议接入。根本原因是当前生产默认视图（DEAD_LEDGER_VIEW + FP_FILTER_VIEW）已把绝大多数重复/幽灵条目清掉，残留的近距同名对里「真·重复」与「两张相邻同名真牌」在通用几何/轨迹特征下高度重叠，能安全合并的样本极少（稠密仅 7 条、稀疏 2 条、留出 0 条）。

## 2. 基线与核对

回放链路与 `a_fp_filter_eval.py` / `main_verify_fp_filter_chain.json` 完全一致（`TableMemory` 同参 → `history_rows` → `_drop_stale_occluded_history(max_misses=8)` → `filter_dead_history_rows(hide_occluded=True)` → `_filter_hand_band_history` → `apply_fp_filter(FINAL_PARAMS)` → `L.eval_frames`）。三缓存基线核对误差均 `<0.002`：

| 缓存 | P | R | Top1 | churn removed/renamed/order_inv |
|---|---:|---:|---:|---:|
| 40–100 稠密 | 0.8645 | 0.8196 | 0.9640 | 70/33/34 |
| 40–100 稀疏 | 0.7717 | 0.6514 | 0.8950 | 39/22/12 |
| 280–320 留出 | 0.9231 | 0.8372 | 1.0000 | 33/11/2 |

## 3. 归因：朴素几何合并为什么必然掉 R

逐帧标注残余 FP（`FP_extra_pos` / `FP_wrong_name` / `TP`）后定位到三个陷阱，均经实测证伪：

1. **双健康态同名对是两张真牌**：`stable+stable` 或 `stable+confirmed` 的同名近距行（ratio ≈0.7–0.9 牌宽）几乎各自有同名牌 GT 支撑；照 `first_t` 先后合并会误删 TP，使 R 掉 2–10pp。→ 修正为「双健康态（stable/confirmed）永不合并」。
2. **`collision` 态可能是相邻真牌**：`collision` 态同名行中有相当比例是仍被 GT 支撑的真牌（如 t=65.26 的「北风」），把它并按 ratio 合并会误伤。→ 修正为事件态只取 `reappeared`/`moved`。
3. **有效区分特征是「被合并方更 stale」**：真·重复是「旧外推轨迹（连续漏检更多）+ 新落定轨迹」，要求 `被合并方 misses - 保留方 misses >= min_miss_gap`（≥2）后，误合并率从 0.4–1.0 降到 **0.000**。
4. **异名近距合并一律大幅掉 R**：近似重合的异名对大多是两张相邻不同牌（检测框重叠），任何 `diff_tile_ratio>0` 都使 R 掉 2–5pp，故推荐关闭（`diff_tile_ratio=0.0`）。

## 4. 调参与最终结果

调参只用稠密+稀疏（48 组网格，见 `d_dead_dup_results.json` 的 `grid`）；280–320 留出仅在参数选定后跑 1 次 `final`。选中参数（即 `merge_duplicate_dead_rows` 默认推荐配置）：

```python
same_tile_ratio=1.10, same_tile_max_px=110.0, same_tile_require_event=True,
min_first_gap_s=0.5, allow_stable_stable=False,
same_event_states=("reappeared", "moved"), min_miss_gap=2,
diff_tile_ratio=0.0,  # 异名合并关闭
```

| 缓存 | P（基线→选中） | R（基线→选中） | Top1 | churn removed/renamed/order_inv | 合并对数 | 误合并真牌比例 |
|---|---:|---:|---:|---:|---:|---:|
| 40–100 稠密 | 0.8645 → **0.8911 (+2.66pp)** | 0.8196 → **0.8257 (+0.61pp)** | 0.9640 → 0.9747 | 70/33/34 → 69/33/35 | 7 | **0.000** |
| 40–100 稀疏 | 0.7717 → **0.7774 (+0.57pp)** | 0.6514 → 0.6514 (+0.00pp) | 0.8950 → 0.8987 | 39/22/12 → 39/22/11 | 2 | **0.000** |
| 280–320 留出 | 0.9231 → 0.9231 (+0.00pp) | 0.8372 → 0.8372 (+0.00pp) | 1.0000 → 1.0000 | 33/11/2 → 33/11/2 | 0 | 0.000 |

「误合并真牌比例」= 被合并掉的条目中，合并前能一对一匹配到同牌名 GT（TP）的条数 / 总合并条数；稠密/稀疏均为 0，GT 覆盖损失 `gt_coverage_lost=0`。

## 5. 建议

- 该纯函数零误合并、保序、用户行免疫、`enabled=False` 一键回退，可作为**默认关的可选视图工具**留档；但**不建议默认接入生产**，因留出集零合并、无收益，且稠密收益仅来自 7 条样本，泛化有限。
- 若要继续治「collision/reappeared 重复」，应回到 `TableMemory` 层解决「碰撞/重现后新建 track_id 而旧轨迹未回收」的根因（或引入轨迹命中/置信的时间一致性证据），而非在视图层靠几何合并硬切——这与任务书「全局按 misses/track_state 硬删会掉 R 7–14pp」的既有结论一致。

## 6. 验证记录与红线遵守

- 单测：`.venv/Scripts/python.exe -X utf8 -m pytest tests/test_dead_dup_merge.py -q` → **12 passed in 0.09s**（纯合成框，未加载 ONNX）。
- 评测：`d_dead_dup_eval.py baseline / grid / final` 全部实跑，原始数值保留在 `d_dead_dup_results.json`。
- 红线：仅新建任务规定的 5 个文件；未修改任何已存在文件；未执行 `git add/commit/checkout/stash/reset/clean`；未加载 ONNX、未跑 1x 实时推理 / `bench_dynamic.py` / 全量 pytest；未写死时间戳/帧号/坐标→牌名规则。

### `git status --short` 原文

```text
?? mahjong/dead_dup_merge.py
?? mahjong/dead_exit_hysteresis.py
?? outputs/pkg_live/abpd_OFF_0.json
?? outputs/pkg_live/abpd_OFF_1.json
?? outputs/pkg_live/abpd_OFF_2.json
?? outputs/pkg_live/abpd_OFF_3.json
?? outputs/pkg_live/abpd_OFF_4.json
?? outputs/pkg_live/abpd_ON_0.json
?? outputs/pkg_live/abpd_ON_1.json
?? outputs/pkg_live/abpd_ON_2.json
?? outputs/pkg_live/abpd_ON_3.json
?? outputs/pkg_live/abpd_ON_4.json
?? outputs/pkg_live/bench_white_off.json
?? outputs/pkg_live/bench_white_on.json
?? outputs/pkg_live/d_dead_dup_eval.py
?? outputs/pkg_live/d_dead_dup_results.json
?? outputs/pkg_live/e_exit_hyst_eval.py
?? outputs/pkg_live/e_exit_hyst_results.json
?? outputs/pkg_live/main_deadledger_baseline_clean.json
?? outputs/pkg_live/main_deadledger_track_ab.json
?? outputs/pkg_live/main_deadledger_track_ab.py
?? outputs/pkg_live/main_hysteresis_view_ab.json
?? outputs/pkg_live/main_hysteresis_view_ab.py
?? outputs/pkg_live/main_ledger_churn_baseline.json
?? outputs/pkg_live/main_ledger_fullsnap_baseline.json
?? outputs/pkg_live/main_ledger_gt_baseline.json
?? outputs/pkg_live/main_locked_gate_ab.json
?? outputs/pkg_live/main_locked_gate_ab.py
?? outputs/pkg_live/main_monotonic_ledger_ab.json
?? outputs/pkg_live/main_monotonic_ledger_ab.py
?? outputs/pkg_live/main_rt_deadledger_ab_raw/
?? outputs/pkg_live/main_sf_guard_ab.json
?? outputs/pkg_live/main_sf_guard_ab.py
?? outputs/pkg_live/main_sf_guard_grid2.json
?? outputs/pkg_live/main_sf_guard_grid2.py
?? outputs/pkg_live/main_sf_guard_holdout.json
?? outputs/pkg_live/main_view_cands.pkl
?? outputs/pkg_live/main_view_order_test.py
?? outputs/pkg_live/main_view_order_test2.py
?? outputs/pkg_live/pdense_NEW_r4.json
?? outputs/pkg_live/pdense_OLD_r5.json
?? outputs/pkg_live/prof_1x_phases.json
?? outputs/pkg_live/rt_sweep_A_r0.json
?? outputs/pkg_live/rt_sweep_A_r5.json
?? outputs/pkg_live/rt_sweep_B.json
?? outputs/pkg_live/rt_sweep_C.json
?? outputs/pkg_live/rt_sweep_D.json
?? outputs/pkg_live/rt_sweep_E.json
?? outputs/pkg_live/rt_sweep_E_r1.json
?? outputs/pkg_live/rt_sweep_E_r3.json
?? outputs/pkg_live/rt_sweep_F.json
?? outputs/pkg_live/rt_sweep_G.json
?? outputs/pkg_live/rt_sweep_G_r2.json
?? outputs/pkg_live/rt_sweep_G_r4.json
?? tests/test_dead_dup_merge.py
?? tests/test_dead_exit_hysteresis.py
```
