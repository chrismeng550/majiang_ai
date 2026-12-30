# RT 第十六轮交付：refine 行计数口径钉死 + C1 高置信免复核接线

- **HEAD 基线**：b992da4（本轮含 RT 改动后全量测试 1674 passed，见门禁③）。
- **纪律**：禁 git 写 ✔（本轮零 git 操作）；不改既有开关默认值 ✔；不动过滤链顺序 ✔；不写用户学习库 ✔（ABBA 与帧耗时复测全部临时 learning_dir）；280–320s 留出段未读 ✔（脚本内 assert "280_320" not in cache_name）；C2 未动 ✔（fast 路径零触碰）。
- **改动文件**（仅任务书白名单内）：
  - `mahjong/refine_gates.py`（新增，C1 门控纯函数模块）
  - `mahjong/vision_analyze.py`（`_stage_table_refine` 非 debug 分支加 3 行接线 + 尾部 import）
  - `mahjong/flags.py`（FLAG_DEFAULTS 加 3 行：`MAHJONG_REFINE_SKIP_HIGHCONF="0"`、`MAHJONG_REFINE_SKIP_CONF="0.85"`、`MAHJONG_REFINE_SKIP_WIND_EXEMPT="1"`）
  - `tests/test_refine_highconf_gate.py`（新增 9 项）
  - `tests/test_perc_arch_analyze.py`（守卫白名单：剔除 C1 默认关块后逐字比对，机制参照 test_server_arch_guards `_DEFAULT_OFF_HOOKS`）
  - `outputs/handoff_1390/RT/`（全部产物与复算脚本）

---

## 0. 任务①：refine 行计数口径（count_probe）

诊断脚本 `count_probe.py`（只读，复用上轮落盘 frame_budget.json 100 帧逐帧复算），四个计数的真实语义：

| 计数 | 采样点 | 真实语义 |
|---|---|---|
| `refine_all_rows` | `_stage_table_refine` 入口（wrapper 2c） | 进 refine 包装层的桌面行总数 |
| `refine_known_hit` | 同上 | known_boxes 命中行（非 debug 分支被标 `cls_skipped` 并**过滤出 todo**） |
| `refine_rows_in` | `_refine_table_rows` 每次调用入口（wrapper 2b） | **含 cluster 递归重入**：`cluster_duplicates=True` 且存在同牌重复簇时，`_refine_table_rows` 自我递归一次（vision_classify.py:225，只传代表框 reps），同一行计入两次 |
| `refine_rows_skipped` | wrapper 2b 内数 `cls_skipped` 行 | **结构上恒 0**：标记行在 `_stage_table_refine` 里被过滤出 todo，进 `_refine_table_rows` 的行必然无该标记。不是统计错误，是语义重叠 |

**每帧等式**（99 个有 refine 行的帧）：
- 无 cluster 递归帧（88 帧）：`all == hit + rows_in`（rows_in == todo）。
- 有 cluster 递归帧（11 帧）：`rows_in == todo + reps`，即 `all == hit + rows_in - recur_extra`。

**总账**：1261 = 883(hit) + 378(todo) + 0；`rows_in`=443 = 378 + 65（65 = 11 个递归帧的 reps 重复计数）。11/95 帧"不闭合"全部由此解释，**遥测字段本身无统计错误——是语义重叠（递归重入 + skipped 结构恒 0），不属于需要白名单修的 bug**。

真实引擎复现：3 行输入（2 张重叠同牌 5万 + 1 张 3筒）+ `cluster_duplicates=True` → wrapped 计数 `[3, 2]`（主调用 3 + 递归 reps 2），与 11 帧逐帧差值全部吻合（3/4/9/3/6/4/9/7/6/11/8 ≤ todo）。

**"送复核行数"唯一正确口径 = `all - hit` = 378（3.78 行/帧）**。上轮报告的 443（4.4/帧）混入了 65 行递归重入；单行成本应按 378 折算：47.3ms×95帧 ÷ 378 行 ≈ **11.9 ms/行**（上轮 10.7 按带内 443 折算，钉死后唯一值为 11.9）。

落盘：`count_probe_result.json`（逐帧证据 + 汇总）。

---

## 1. 任务②：C1 接线（高置信免复核）

### 实现
- 新模块 `mahjong/refine_gates.py`：`refine_skip_highconf_enabled()`（总开关，默认关）、`refine_skip_conf()`（阈值，默认 0.85，下限 0.50 上限 0.99）、`refine_skip_wind_exempt()`（字牌豁免，默认开）、`should_skip_refine(row)`、`filter_highconf_rows(rows)`（关闭时原样返回 `(rows, [])`，逐字节等价）。
- `vision_analyze._stage_table_refine`：非 debug 主链在 known 剔除后 `todo, _hc = _refine_highconf_filter(todo)`——高置信非字牌行不送 `_refine_table_rows`（省四方向 cls ONNX），牌名即检测标签；debug 诊断模式永不跳。
- flags.py 登记 3 行（见改动文件）。

### 阈值扫描（离线，正确"还原检测标签"语义，E._strip_cls）
| 阈值 | 稠密 40_100_s3 | 100_145 | 稀疏 40_100 | 结论 |
|---|---|---|---|---|
| 0.90 | P/R/T1 零退化，skip 少 | 零退化 | 零退化 | 安全但可跳行仅 3 行 |
| **0.85** | 零退化，skip=26 | 零退化，skip=71 | 零退化，skip=12 | **最优点（默认）** |
| 0.80 | P/R/T1 零退化 | churn removed+3 renamed+2 | churn removed+1 renamed+1 | **FAIL（顺序/闪烁劣化）** |

依据：40_100_s3 缓存中 det≥0.85 的非字牌 50 行 **cls 改判 0 次**（det==终值 100%）；字牌豁免兜住 cls 改判集中的风/中发白（9 行 南风→西风 cls_vote 实证）。

### 守卫白名单变更（等主线复核）
`tests/test_perc_arch_analyze.py::test_stage_bodies_ast_verbatim_against_backup` 原要求 `_stage_table_refine` 方法体与拆前备份逐语句 AST 相等。本轮新增 C1 块（`if not debug: todo, _hc = _refine_highconf_filter(todo)`）位于 `if not fast or debug:` 体内。白名单处理：在该层剔除包含 `MAHJONG_REFINE_SKIP_HIGHCONF`/`_refine_highconf_filter` 的 If 语句后逐字比对（机制与 test_server_arch_guards 的 `_DEFAULT_OFF_HOOKS` 完全同款）；剔除后与拆前备份逐语句 AST 相等 ✔。**请主线复核此白名单条目**。

---

## 2. 门禁结果（如实报）

### ① 离线双口径（eval_offline_rt_1390.py）：**PASS**
- 三缓存：稠密 40_100_s3 + 100_145（proposal_eval_1227）+ 稀疏 40_100；`assert "280_320" not in cache_name` 内建。
- base vs cand（thr=0.85 默认）：配对口径（COORD_paired_eval dedup_gt.m45 + raw_gt.m45）**dP/dR/dTop1 全部 0.00pp**；churn 三项（removed/renamed/order_inversions）全部不升；P/R/Top1/顺序不劣化 ✔。
- 补充扫描：thr=0.90 同样 PASS；thr=0.80 FAIL（见上表）——证明门禁有分辨力。

### ② CPU 1x 配对 ABBA（abba_cpu_1x.py）：**严格口径 FAIL / 均值口径 PASS，交主线裁决**
- base,c1,base,c1 四趟（MAIN.lock 独占、独立子进程、临时 learning_dir、cpu_river_fast_rel 预设），2×2=4 配对（≥3 ✔）。
- **严格逐对判据（每对 dP≥0）：FAIL**——4 对中 2 对 dP 为负（-2.66/-1.79pp）。
- **均值判据（配对均值±sd）：PASS**——dedup dP = **-0.895±1.399pp**（|t|<1，跨零不显著）；dR = **+1.445±1.078pp**；dTop1 = +0.245±1.618pp。
- 噪声底实测：同臂趟间配对 base-vs-base dP=**±2.66pp**、c1-vs-c1 dP=+0.87pp——跨臂全部差异低于同臂噪声底，无可靠劣化证据；cls 行均值 base 4.29/3.43 vs c1 3.71/3.32（c1 略降）。

### ③ 全量 pytest：**PASS**
- `1674 passed in 117.00s`（改动前基线 1662 passed + 新增 9 项 refine_gates 单测 + 守卫白名单改造后原套件全绿；3 skipped 基线项在两次全量中均 0 skip 因全量含视频测试）。**≥1662 达标**。

### ④ 帧耗时复测（frame_budget_cmp_1390.py，同 frame_budget_1x 口径）：**FAIL（如实报）**
| 段（均值 ms） | off（C1 关） | on（C1 开） | Δ |
|---|---|---|---|
| frame_total | 189.16 | 195.21 | **+6.05** |
| detect | 54.74 | 51.91 | -2.83 |
| cls | 65.83 | 70.76 | +4.93 |
| cls(table_refine) | 61.70 | 63.43 | +1.73 |
| motion / decode | 16.31 / 28.90 | 16.78 / 29.37 | +0.47 / +0.47 |
| 送复核行总数 | 388 | 428 | **+40** |

- detect/cls 占比无异常转移（28.9%→26.6% / 34.8%→36.2%）。
- 两个环境注记：本轮 detect 段显著低于上轮报告（54.7 vs 163.9）——本轮两臂 `MAHJONG_CPU_SPEEDUP=1`（cpu_river_fast_rel 预设内 OpenVINO）全程生效且 hand_skipped 93/105 帧跳整帧检测；两臂同 env，on/off 对比仍成立，但**不能与上轮 302.8ms 直比**。
- FAIL 机理（重要发现）：**补偿性抵消**。60–100s 段真机 todo 中可跳行本就极少（阈值 0.85 下缓存非字牌高置信行仅 50/1681≈3%，其中大部分又被 known_boxes 命中先行跳过）；C1 跳掉的行没有 cls 证据 → 轨迹锁名变慢 → 下帧 known_boxes 减少 → **送复核行反而 +40**（388→428），省掉的 cls 又以 known 命中率下降的形式加回来。离线配对口径零退化说明净牌名效果为零，但净耗时也为零。
- 结论：**C1 安全（三缓存零退化 + 真机无统计劣化）但收益≈0**；"预期 302.8→255–270ms"在本段素材上**被证伪**。开关维持默认关，交主线裁决去留。

---

## 3. 五问

1. **改了什么**：任务①产出 count_probe 口径诊断（不改生产）；任务②新增 `mahjong/refine_gates.py`、`vision_analyze.py` 3 行接线、flags.py 3 行登记、9 项单测、守卫白名单 1 条。
2. **为什么**：口径不闭合（443>378）必须先钉死才能给 C1 选阈值；C1 是上轮提速候选首选（省 cls），离线证据显示高置信非字牌 cls 改判率为 0。
3. **测试数量**：全量 **1674 passed**（基线 1662 + 新增；两次全量 117s/125s 均绿）；新单测 9 项独立通过。
4. **行为变化（帧耗时前后表）**：见门禁④表——真机 60–100s 段 frame_total 189.16→195.21ms（+3.2%），未下降；送复核行 388→428（补偿抵消）。默认关时逐字节不变（单测 + 守卫双证）。
5. **门禁结果与下一步**：①离线双口径 PASS；②CPU ABBA 严格口径 FAIL/均值口径 PASS（噪声底 ±2.66pp 内）；③pytest PASS；④帧耗时 FAIL（收益≈0 被证伪）。**下一步建议主线裁决**：(a) C1 去留——建议保留模块与开关（默认关，零行为变化），或直接删除接线；(b) 若要真省 cls，方向应转向"known 命中率提升"（C1 与 known_boxes 互蚀）或 C2 fast 离线基准（本轮未动）；(c) 守卫白名单条目待复核。

## 4. 产物清单（outputs/handoff_1390/RT/）
- `count_probe.py` / `count_probe_result.json`（任务①口径钉死 + 复算）
- `eval_offline_rt_1390.py` / `offline_ab.json`（门禁①，含 0.85 终版数据）
- `abba_cpu_1x.py` / `abba_summary.json` / `abba_pass_0{1,3}_*.json` 4 趟落盘 / `abba_run.log`（门禁②）
- `frame_budget_1x.py`（复用自上轮，目录已指向 1390）/ `frame_budget_cmp_1390.py` / `frame_budget_off.json` / `frame_budget_on.json` / `frame_budget_cmp.json` / `budget_cmp_run.log`（门禁④）
- 本报告 `report.md`
