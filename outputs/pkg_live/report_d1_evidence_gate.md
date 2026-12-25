# D1-R2：行内证据维准入门离线 A/B 报告（2026-12-25）

## 1. 结论（TL;DR）

**不建议上线（可留作默认关的可选证据门）。** 在 `apply_fp_filter` 之后叠加综合证据分门 `score_min=0.95`，稠密/稀疏 P 分别 +0.56pp / +2.23pp、R 降幅 0.00pp / 0.31pp、churn 全面改善、留出 P/R 不变且 churn -4.3%；但**稠密 P=0.8701 < 0.89、稀疏 P=0.7940 < 0.80**，未达本轮及格线。尝试把 P 拉到及格线以上（如 0.8980/0.8150）时，稠密/稀疏 R 必然掉 1.23pp / 1.84pp，突破 R 降 ≤0.5pp 约束——证据维准入与上一轮几何合并一样，存在无法同时满足的 P–R 权衡边界。

## 2. 字段核实与基线核对

实跑 `E.make_memory` 同参确认 `history_rows()` 关键字段：`source`（**无 `label_source` 键**，取值 auto/''/strong_refresh/reid）、`association_score`、`candidates`、`class_top3`、`class_conf`、`det_conf`、`det_tile`、`share`、`conf`、`hits`、`collision`、`reappeared`、`conflict`、`pending_association`、`uncertain`、`locked`、`settled`、`moving`、`track_state` 等。代码用 `r.get` 容错，不假定字段存在。

基线管线只读复用上一轮 `d_dead_dup_eval.py` 同参复刻（`a_fp_filter_eval.filtered_frames` + `FINAL_PARAMS`），三缓存核对误差均 `<0.002`（Δ=0.0000）：

| 缓存 | P | R | Top1 | churn removed/renamed/order_inv |
|---|---:|---:|---:|---:|
| 40–100 稠密 | 0.8645 | 0.8196 | 0.9640 | 70/33/34 |
| 40–100 稀疏 | 0.7717 | 0.6514 | 0.8950 | 39/22/12 |
| 280–320 留出 | 0.9231 | 0.8372 | 1.0000 | 33/11/2 |

## 3. 可解释归因（调参集 586 行：TP 481 / 错名 FP 35 / 多余位置 FP 70）

按单特征与交叉特征分桶统计 TP / 错名 FP / 多余位置 FP（完整数字见 `d1_evidence_gate_results.json` 的 `attribution` / 脚本日志）：

| 特征桶 | n | TP | FP | FP 率 |
|---|---:|---:|---:|---:|
| `class_conf<0.4` | 3 | 0 | 3 | 1.000 |
| `class_conf<0.6` | 12 | 3 | 9 | 0.750 |
| `det_conf<0.2` | 23 | 6 | 17 | 0.739 |
| `det_conf<0.4 & class_conf<0.8` | 9 | 2 | 7 | 0.778 |
| `share<0.9 & class_conf<0.8` | 6 | 1 | 5 | 0.833 |
| `reappeared & class_conf<0.8` | 13 | 3 | 10 | 0.769 |
| `uncertain & hits<6` | 12 | 5 | 7 | 0.583 |
| `len(candidates)>=3` | 6 | 1 | 5 | 0.833 |
| `association_score<0.3` | 35 | 18 | 17 | 0.486 |
| `collision==True`（对照：不能硬切） | 227 | 178 | 49 | 0.216 |
| `reappeared==True`（对照：不能硬切） | 171 | 136 | 35 | 0.205 |

关键结论：
- 低 `class_conf` / 低 `det_conf` / 票分散 / `uncertain`+少 `hits` 等证据特征确实把 FP 率拉到 0.58–1.00（基线整体 FP 率 105/586=0.179），但**高 FP 率桶样本量都很小**（3–23 行），且每个桶仍混有 20–50% 的 TP；
- 综合证据分 `evidence_score = share + 0.35·class_conf + 0.20·det_conf + 0.15·(assoc/1.5) + 0.05·(hits/12) + 状态惩罚/奖励` 一维门最干净：`score<0.9` 时 n=10、TP=1、FP=9（FP 率 0.900），`score<1.0` 时 n=11、TP=1、FP=10（0.909）；
- `collision` / `reappeared` 单独看 FP 率仅 0.21 / 0.20，印证「硬砍 track_state 会掉 R 7–14pp」，故全程只作为交叉项或证据分惩罚，不硬切。

## 4. 调参与最终结果（48 组网格，稠密+稀疏调参，留出仅 final 验证 1 次）

选中参数（即 `apply_evidence_gate` 默认推荐配置）：**`score_min=0.95`，其余交叉门全部关闭**（`class_conf_min=0, low_det_class_pair=None, low_share_class_pair=None, reappeared_class_max=0, uncertain_hits_max=0, min_candidates_hide=0, assoc_score_min=0, compete_px=0`）。纯综合证据分门即可达到「R 不降 + churn 改善」下的最大 P 增益，额外交叉门与 45px 证据竞争均不带来净收益。

| 缓存 | P（基线→选中） | R（基线→选中） | Top1 | churn removed/renamed/order_inv（基线→选中） |
|---|---:|---:|---:|---:|
| 40–100 稠密 | 0.8645 → **0.8701 (+0.56pp)** | 0.8196 → 0.8196 (+0.00pp) | 0.9640 → 0.9710 | 70/33/34 → 68/31/34（-2.9%） |
| 40–100 稀疏 | 0.7717 → **0.7940 (+2.23pp)** | 0.6514 → 0.6483 (-0.31pp，1 张) | 0.8950 → 0.9060 | 39/22/12 → 39/17/10（-9.6%） |
| 280–320 留出 | 0.9231 → 0.9231 (+0.00pp) | 0.8372 → 0.8372 (+0.00pp) | 1.0000 → 1.0000 | 33/11/2 → 32/10/2（-4.3%） |

**P–R 权衡边界（为何不建议上线）**：网格中能达到 P 及格线的最高配置（如 `score_min=0.90 + low_det_class_pair=(0.35,0.85)`）稠密 P=0.8783~0.8980、稀疏 P=0.8115~0.8150，但稠密/稀疏 R 同步掉 0.31~1.23pp / 0.61~1.84pp；其中唯一同时过双 P 线（0.8980/0.8150）的配置 R 掉 1.23/1.84pp，远超 0.5pp 上限。反之所有 R 降 ≤0.5pp 的配置，稠密 P 最高仅 0.8701、稀疏 P 最高 0.7940。即：**在当前 `apply_fp_filter` 之后，残余 FP 与真牌的证据分布高度重叠，证据维准入无法在守住 R 的同时把稠密/稀疏 P 推到 0.89/0.80。**

## 5. 实现与红线遵守

- `mahjong/fp_evidence_gate.py`：纯函数 `apply_evidence_gate` + `evidence_score`；`dict(r)` 拷贝、保序、用户人工行永不隐藏、`enabled=False` 直通；不写死时间戳/帧号/坐标→牌名规则。
- `tests/test_fp_evidence_gate.py`：**11 passed in 0.22s**（纯合成 dict，未加载 ONNX）。
- `d1_evidence_gate_eval.py baseline / grid / final` 全部实跑，原始数值保留在 `d1_evidence_gate_results.json`；留出仅在 baseline 核对与 final 各读 1 次（合计 2 次）。
- 仅新建本轮规定的 5 个文件；未修改任何已存在文件（含上轮 5 个文件）；未执行 git 写命令；未加载 ONNX、未跑 1x 实时推理 / `bench_dynamic.py` / 全量 pytest。

### `git status --short` 原文

```text
?? mahjong/dead_dup_merge.py
?? mahjong/dead_exit_hysteresis.py
?? mahjong/fp_evidence_gate.py
?? mahjong/recall_rescue_cand.py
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
?? outputs/pkg_live/d1_evidence_gate_eval.py
?? outputs/pkg_live/d1_evidence_gate_results.json
?? outputs/pkg_live/d2_recall_rescue_eval.py
?? outputs/pkg_live/d2_recall_rescue_results.json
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
?? outputs/pkg_live/main_rt_funnel_audit.py
?? outputs/pkg_live/main_rt_funnel_f1.json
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
?? outputs/pkg_live/report_d_dead_dup.md
?? outputs/pkg_live/report_e_exit_hyst.md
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
?? tests/test_fp_evidence_gate.py
?? tests/test_recall_rescue_cand.py
```
