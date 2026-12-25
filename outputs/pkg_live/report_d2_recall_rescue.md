# D2-R2 报告：漏召回漏斗归因 + 视图层补入准入门（2026-12-25）

## 0. 结论（三句话）

1. **不建议接入**：24 组网格里达到及格线的组合数 = **0**；留出段单次终验 R **+0.0pp**、P **−1.17pp**、`order_inversions 2→37`（顺序更抖）。
2. **任务的前提假设被数据否证**：`b) 未确认/TENTATIVE`、`c) pending_association`、`d) 副露候补`、`e) predeal`、`g) 4 张副本上限` 这五个门槛**挡住的「真牌 TP」数量全为 0**（三缓存皆然）。能靠补入救回的真牌只有 dense 15 / sparse 9 / holdout 5 张，即理论上限 R 只 +4.6/+2.8/+5.8pp，且实测连一半都拿不到（补进来的同时带进大量幽灵）。
3. **真正的黑洞是「牌名认错」与「位置漂移」**：稀疏段 87 个漏口中 `z) 位置对但牌名错 = 44`、`n) 牌名已在账本但位置漂 >45px = 32`，两者合计占 **87.4%**；而这两类补入准入门在原理上都救不了（补进去还是错牌名 / 同位置会重复）。

## 1. 口径对齐（先把数字解释清楚，避免误读）

| 缓存 | L 口径 P / R / Top1 | L correct / pred_rows / gt_rows | 本次 GT 侧口径：命中真牌数 / GT 总数 / R |
|---|---|---|---|
| 40-100 稠密 | 0.8645 / 0.8196 / 0.964 | 268 / 310 / 327 | 291 / 327 / 0.8899 |
| 40-100 稀疏 | 0.7717 / 0.6514 / 0.895 | 213 / 276 / 327 | 240 / 327 / 0.7339 |

两口径差额来源已查清：L 是**按预测行贪心配对**（`276` 行去抢 `327` 个 GT 槽），错名行会占掉真值槽位；本次归因是**按 GT 逐张反查视图**（同位置 45px 内是否有同牌名行）。
稠密段：视图只有 310 行而真值 327 张 → **行数本身就少 17 行**；稀疏段：276 行 vs 327 张 → **少 51 行**。「打得快就出不来」的直接表现就是这个行数缺口。

## 2. 第一步：漏口归因表（GT 快照时刻，逐张真牌判定卡在哪一环）

| 漏口 | 稠密 | 稀疏 | 留出 | 说明 |
|---|---|---|---|---|
| z_wrong_name | 13 | 44 | 4 | 位置有轨迹但牌名与真值不符（**错名**，不是漏召回） |
| n_named_elsewhere | 8 | 32 | 4 | 该牌名已在账本里，但这条轨迹位置漂了（>45px） |
| r_rescuable | 15 | 9 | 5 | 存在「牌名正确、位置 ≤60px、却被挡在视图外」的轨迹 → **补入理论上限** |
| f_dedup | 0 | 0 | 0 | 被 `_dedup_history_positions` 合并掉 |
| i_view | 0 | 0 | 0 | 已在 history_rows 但被视图层过滤 |
| a_row_only | 0 | 1 | 0 | 有检测行但未建成/未匹配成轨迹 |
| a_none | 0 | 1 | 2 | 完全没有轨迹（检测漏了） |
| b_unconfirmed | 0 | 0 | 0 | 未确认/TENTATIVE |
| c_pending | 0 | 0 | 0 | pending_association 挂起 |
| d_meld | 0 | 0 | 0 | 副露/副露带候补未归队 |
| e_predeal | 0 | 0 | 0 | 判为开局就在桌上 |
| g_copies | 0 | 0 | 0 | 4 张副本上限丢弃 |
| h_flag | 0 | 0 | 0 | claimed/hidden/retracted |
| **漏口合计** | **36** | **87** | **15** | GT − 命中 |

被挡在视图外的轨迹（全部 `in_view=False` 的内部轨迹）用 GT 反查，TP/FP 分布：

| 缓存 | 确为真牌 TP（按内层漏口） | 该位置 GT 无牌（幽灵） | 该位置 GT 是别的牌（错名） |
|---|---|---|---|
| 稠密 | {"f_dedup": 28, "g_copies": 1, "i_view": 4} | 299 | 83 |
| 稀疏 | {"i_view": 4, "f_dedup": 16} | 271 | 54 |
| 留出 | {"i_view": 3, "f_dedup": 1} | 54 | 3 |

**最冤枉的漏口 = `f_dedup`（位置去重合并）**：它是唯一「挡住真牌 TP 明显多于其他门槛」的环节（稠密 28 条、稀疏 16 条），而且其可补部分（`r_rescuable` 内层）稠密 11 / 稀疏 5 条。样例（稠密）：

```
t=64.15 真值=北风 被挡 track=43 hits=4 share=1.0 内层漏口=f_dedup
t=66.91 真值=北风 被挡 track=43 hits=14 share=1.0 内层漏口=f_dedup
t=68.0 真值=北风 被挡 track=39 hits=22 share=1.0 内层漏口=f_dedup
t=68.58 真值=西风 被挡 track=33 hits=35 share=1.0 内层漏口=f_dedup
```

样例含义：`hits=14/22/35、share=1.0` 的长期在场轨迹被 `_dedup_history_positions` 当成「同一物理牌拆成两条」合并掉，但真值证明那是**两张不同的同名牌**（例如牌河里第二张西风）。**建议主模型修这条规则**：只在「旧轨迹已 occluded/连续漏检大、新轨迹 first_t 更晚」这种时间接续关系上合并；两条都长期在场、都 active 时不该合并。这比在外面加补入门更直接（能一次解决 28/16 条被挡真牌，且不引入幽灵）。

反证：`b_unconfirmed / c_pending / d_meld / e_predeal / g_copies` 在漏口计数里是 0，且被挡轨迹 TP 里也没有它们 → **「挂起/确认门槛把真牌挡在门外」这个假设不成立**，当前生产参数下这些门槛实际没有拦住真牌。

## 3. 第二步：补入准入门网格（24 组 ≤40，只用稠密+稀疏）

及格线：`稀疏 R ≥ 0.72 且 P ≥ 0.74`、`稠密 R 不降且 P 降幅 < 1pp`。**达标组合数 = 0。**

代表结果：

| 配置 | 稠密 P (Δ) | 稠密 R (Δ) | 稀疏 P (Δ) | 稀疏 R (Δ) |
|---|---|---|---|---|
| gates=f hits≥2 share≥0.6 conf≥0.5 miss≤8 | 0.8452 (-0.0193) | 0.8349 (+0.0153) | 0.7297 (-0.042) | 0.6606 (+0.0092) |
| gates=f+i hits≥2 share≥0.6 conf≥0.5 miss≤8 | 0.8278 (-0.0367) | 0.8379 (+0.0183) | 0.7068 (-0.0649) | 0.6636 (+0.0122) |
| gates=all hits≥2 share≥0.6 conf≥0.5 miss≤8 | 0.8278 (-0.0367) | 0.8379 (+0.0183) | 0.7068 (-0.0649) | 0.6636 (+0.0122) |
| gates=f+i hits≥2 share≥0.4 conf≥0.7 miss≤8 | 0.8654 (+0.0009) | 0.8257 (+0.0061) | 0.7439 (-0.0278) | 0.6575 (+0.0061) |
| gates=f+i hits≥2 share≥0.6 conf≥0.5 miss≤99 | 0.6919 (-0.1726) | 0.8379 (+0.0183) | 0.6677 (-0.104) | 0.6636 (+0.0122) |
| gates=all hits≥2 share≥0.6 conf≥0.5 miss≤8 | 0.8278 (-0.0367) | 0.8379 (+0.0183) | 0.7209 (-0.0508) | 0.6636 (+0.0122) |

要点：

- 最优点（综合分数）= `{"gates": "f+i", "allow_gates": ["f_dedup", "i_view"], "min_hits": 2, "min_share": 0.4, "min_conf": 0.7, "max_misses": 8}`：稠密 P 0.8654(+0.0009) / R 0.8257(+0.0061)，稀疏 P 0.7439(-0.0278) / R 0.6575(+0.0061)。**稀疏 R 距 0.72 还差 6.2pp，且 P 掉了 2.78pp。**
- `min_hits` 1/2/3 三档结果完全相同 → 被 `f_dedup` 挡住的轨迹都是高 hits 的长期轨迹，观察次数门槛根本不构成区分；同理 share 0.4/0.6/0.8 差别只在 conf 联动。
- 唯一能同时让稠密 P/R 都略升的是 **conf ≥ 0.7 严格档**（稠密 P +0.09pp、R +0.61pp）；但同一档稀疏 P −2.78pp，且留出段 R 完全不涨。
- 放宽 `max_misses` 到 99（把已离场的 `_gone` 轨迹也拉回来）→ 稠密 P 直接崩到 0.8478（−17.3pp）：因为被挡轨迹里有 299 条在 GT 上根本不存在（幽灵）。这就是「为什么补进来的 FP 多」的直接答案。

## 4. 留出段单次终验（参数选定后才跑，1 次）

- 基线核对 OK：P=0.9231 R=0.8372 Top1=1.0 churn=33/11/2
- 加 rescue（最优档）：P=0.9114（-0.0117） R=0.8372（+0.0） Top1=1.0 churn=31/12/37
- 结论：召回 **零增益**（correct 72 → 72），精确率 −1.17pp，顺序逆序 2 → 37（尾部追加与 churn 指标相互作用导致顺序更抖）。

## 5. 给主模型的建议（按性价比）

1. **改 `_dedup_history_positions` 的合并条件（最高性价比）**：这是唯一「挡住真牌 28/16 条」的环节，且不需要新增视图层。建议要求「时间接续 + 一方已 occluded/高 misses」才合并，禁止合并两条都长期 active 的同名轨迹。改完用本报告同一脚本复测：期望稠密 R 0.8196 → ~0.85（+11 条 r_rescuable/f_dedup 类），且不引入幽灵。
2. **主攻 `z_wrong_name`（稠密 13 / 稀疏 44 / 留出 4）**：这是稀疏段第一大漏口，本质是轨迹跳位/reid 改错名。注意我前两轮已把「跳位不改名」「调 jump_guard_dist」「类(b) 一刀切/条件化」四条路线用留出集否证（见 `report_r8_p15.md`、`psplit_cond_ab.json`、`report_e_exit_hyst.md`），别再走「视图层捂名字」，要打就打在**关联层不让旧轨迹跳到异名新框上**（并配套把跳位后的 `seq/first_t` 让给新轨迹），或提升分类复核覆盖率。
3. **次攻 `n_named_elsewhere`（稀疏 32）**：牌名已对但位置漂 >45px，属 EMA 锚点/轨迹跟位问题；可用 `settled_box` 稳定化或在视图里对这类行做「牌名计数保留、位置取中位」处理。
4. 若产品坚持要视图层补入，唯一可讨论的是本报告第 3 节 `conf≥0.7` 严格档：稠密段 P/R 双微升，但需接受稀疏 P −2.78pp、留出 P −1.17pp、顺序 churn 变差——**我不推荐**，因为 R 收益只有 +0.6pp（2 张牌量级），远不如直接修上面 1–3 条。

## 6. 合规与验证记录

```
$ .venv/Scripts/python.exe -X utf8 -m pytest tests/test_recall_rescue_cand.py -q --no-header
14 passed in 0.17s

$ .venv/Scripts/python.exe -X utf8 outputs/pkg_live/d2_recall_rescue_eval.py --stage attr
  ===== dense ===== GT帧=39 GT牌=327 视图命中=291 R_view=0.8899 漏口={"r_rescuable": 15, "z_wrong_name": 13, "n_named_elsewhere": 8}
  ===== sparse ===== GT帧=39 GT牌=327 视图命中=240 R_view=0.7339 漏口={"r_rescuable": 9, "a_none": 1, "z_wrong_name": 44, "a_row_only": 1, "n_named_elsewhere": 32}
  ===== holdout ===== GT帧=7 GT牌=86 视图命中=71 R_view=0.8256 漏口={"z_wrong_name": 4, "r_rescuable": 5, "a_none": 2, "n_named_elsewhere": 4}

$ .venv/Scripts/python.exe -X utf8 outputs/pkg_live/d2_recall_rescue_eval.py --stage grid
[基线核对 dense] P=0.8645 R=0.8196 Top1=0.964 churn=70/33/34 OK
[基线核对 sparse] P=0.7717 R=0.6514 Top1=0.895 churn=39/22/12 OK
  网格 24 组；达到及格线的组合数 = 0

$ .venv/Scripts/python.exe -X utf8 outputs/pkg_live/d2_recall_rescue_eval.py --stage final
  留出基线 P=0.9231 R=0.8372 → 加 rescue P=0.9114 R=0.8372 order_inv 2→37
```

纪律声明：本轮**未加载 ONNX、未跑 1x 实时、未跑 bench_dynamic、未跑全量 pytest**（只跑自己的单测文件）；**未执行任何 git add/commit/checkout/stash/reset/clean，未修改或删除任何既有文件**（含上一轮 `dead_exit_hysteresis.py`、`e_exit_hyst_eval.py`）。只读 `outputs/pkg_live/dead_ledger_eval_lib.py` 与既有 pickle 缓存。

新增文件（仅 5 个）：`mahjong/recall_rescue_cand.py`、`tests/test_recall_rescue_cand.py`、`outputs/pkg_live/d2_recall_rescue_eval.py`、`outputs/pkg_live/d2_recall_rescue_results.json`、本报告。

## 7. `git status --short` 原文

```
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
?? outputs/pkg_live/main_rt_handskip_ab.py
?? outputs/pkg_live/main_rt_handskip_raw/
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
?? outputs/pkg_live/report_d1_evidence_gate.md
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
