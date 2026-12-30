# RT 第十二轮：OCCLUDED 双冻结定向保留（MAHJONG_OCCLUDED_KEEP）——结论：离线门禁双挂，不接线进预设

- 日期：2026-12-30（五阶段全落盘；阶段④ 因门禁未过按任务条件不执行，留档说明）
- 结论一句话：**离线三轴门禁不过——PROD P 配对下降（dense −4.44pp / sparse −1.29pp）且 order_inversions 上升（+12 / +8），止血弹打不响；`MAHJONG_OCCLUDED_KEEP` 保持默认关，真机不跑，候选代码留档不删。**
- 前提复述：`filter_dead_history_rows(hide_occluded=True)` 隐藏 occluded 行是 blink 主因；被隐藏的 496 行中 46.8% 是 locked+settled 双冻结、100% 有牌名；blink gap 中位 0.8s ≈ max_misses=8 帧窗口。切片/墓碑/稳定器/R14 全保持默认关未碰；TableMemory 内部状态零改动。

## 1. 阶段① 候选接线（全部落盘，默认关）

原 `filter_dead_history_rows` 被 DEAD_arch AST 守卫逐字钉死（含 docstring），走任务书"**或新函数包装**"路径：

| 文件 | 改动 |
|---|---|
| `mahjong/dead_ledger_engine.py` | 新增 `filter_dead_history_rows_keep`（独立新函数：occluded 且 `locked and settled` 且有名 → 不隐藏，行加 `occluded_kept=True`；其余逐字同原函数）+ `_install_occluded_keep(enabled)`（worker 线程 TLS 分流 + live_server 模块绑定替换/还原，多会话不串扰）。原函数零改动（AST 守卫全绿） |
| `mahjong/dead_ledger.py` | 门面 re-export `filter_dead_history_rows_keep` / `_install_occluded_keep` |
| `mahjong/live_server.py` | `_auto_worker` 直属体内新增默认关钩子块（`MAHJONG_OCCLUDED_KEEP`，经 record flag `ov_flag` 读取，AST 守卫白名单机制同款）；嵌套 `_run` 内的 1129 行调用点零改动（生产运行时经模块绑定分流生效） |
| `mahjong/flags.py` | 登记 `"MAHJONG_OCCLUDED_KEEP": "0"`（默认关） |
| `tests/test_server_arch_guards.py` | `_DEFAULT_OFF_HOOKS` 追加 `MAHJONG_OCCLUDED_KEEP` |

接线方式说明：`filter_dead_history_rows` 函数体被 `test_dead_arch_guards` 的 AST 逐字守卫钉死（本轮踩坑：连 docstring 都不能动），`_run` 函数体被 `test_server_arch_guards` 钉死——故用"新函数 + 钩子块 TLS + 模块绑定分流"三段式：`_install_occluded_keep(True)` 替换 `live_server.filter_dead_history_rows` 绑定为本线程分流包装，`enabled=False` 还原原绑定；未开开关时所有路径逐字原行为（单测+双守卫坐实）。

## 2. 阶段② 单测（`tests/test_rt_occluded_keep.py`，13 passed + 双守卫全绿）

覆盖：原函数逐字原行为（occluded 全隐藏、无标记、签名无 keep 参数）；keep 新函数：双冻结行保留且带 `occluded_kept=True`、非冻结 occluded（未 locked/未 settled）仍隐藏、无名（`''`/`'?'`）双冻结仍隐藏；TLS 分流（本 worker 线程走 keep、其他线程逐字原行为、关闭后还原绑定）；传入行不被修改；畸形行安全透传。`test_dead_arch_guards` + `test_server_arch_guards` 全绿（两处 AST 守卫未破坏，身份断言不变）。

## 3. 阶段③ 离线三轴门禁（`eval_offline_rt_1350.py` → `occluded_keep_ab.json`）

口径：严格锁 `apply_strict_lock_policy` + 白门（`MAHJONG_WHITE_FIX=1` + 每帧 `_white_fixture_reject`）+ PROD 全链视图（drop_stale → filter → hand_band → fp_filter → exclude_meldzone）；cpu_river_fast_rel 预设口径（位移解绑 60/3 + R12）；dense=`cache_dyn_40_100_s3.pkl`、sparse=`cache_dyn_40_100.pkl`（禁读留出段）；SEG 40–100s，配对 `COORD_paired_eval`。

| 缓存 | 臂 | PROD P | PROD R | Top1 | churn [removed, renamed, order_inv] | kept 行数 |
|---|---|---|---|---|---|---|
| dense | base | 0.7133 | 0.6239 | 0.8031 | [70, 17, 47] | — |
| dense | +KEEP | **0.6689** | 0.6177 | 0.7860 | [64, 20, **59**] | 78 |
| sparse | base | 0.5602 | 0.4557 | 0.6422 | [31, 7, 15] | — |
| sparse | +KEEP | **0.5471** | 0.4618 | 0.6292 | [29, 10, **23**] | 25 |

门禁判定（配对 PROD 均值，P 不许降、order_inv/removed 不许升）：

```
dense:  dedup dP = -4.44pp (FAIL)  dR = -0.64pp  dTop1 = -1.71pp  d_removed = -6  d_order_inv = +12 (FAIL) → pass=false
sparse: dedup dP = -1.29pp (FAIL)  dR = +0.64pp  dTop1 = -1.31pp  d_removed = -2  d_order_inv = +8  (FAIL) → pass=false
overall_pass = false
```

钩子有效性证据：kept=78（dense）/25（sparse）行双冻结 occluded 被保留回来；still_hidden=58（dense）/36（sparse）行非冻结 occluded 仍隐藏——只保留双冻结子集，机制在精确生效，但结果反向。

## 4. 为什么"止血弹"打不响（归因复盘）

- 双冻结 occluded 行确实是 blink 主犯（496 行中 46.8%），但**它同时是 P 的贡献者**：被隐藏的行里 46.8% 双冻结中只有一部分位置/牌名是对的；保留全部双冻结行把当年 hide_occluded 赚的 P（+2.86/+5.60pp）反吞回去还有找（dense −4.44pp）。
- order_inversions +12/+8：保留行让"外推位置"参与输出排序，运动补偿下位置漂移制造新的顺序抖动——旧位置行与新观测行交错。
- removed 下降（−6/−2）说明 blink 计数本身确实会改善（消失→重现减少），但代价是 P 与顺序稳定性双崩，净收益为负。这与第九轮 MISS_DECAY 真机教训同向：视图层的"保留"类补丁在本链路上系统性不敌错行污染。

## 5. 阶段④ 留档：真机不跑

门禁未过（P 降 + order_inv 升双破线），按任务条件不执行真机 2 臂 4 趟。真机 blink 基线留档：rel_r12 臂 ~95–115 blinks/40s 趟（`outputs/handoff_1340/MAIN/blink_attribution.json`）。

## 6. 阶段④ 全量 pytest

```
pytest tests/ -q --basetemp=/tmp/rt1350_full
第 1 次：1 failed (live_arch bit-identical) + 137 errors —— 全部单跑即过、与测试顺序相关；
        根因是与主线 r18 提交（10:09）并行动作同一工作区所致的环境性污染（tmp 目录冲突）。
第 2 次（干净重跑 --basetemp=/tmp/rt1350_full3）：1651 passed, 3 skipped, 0 failed（178.9s）
结论：候选接线全绿，两次 AST 守卫（dead_arch/live_arch/server_arch）全过。
```

## 7. 产物清单

| 文件 | 说明 |
|---|---|
| `mahjong/dead_ledger_engine.py` | `keep_frozen_occluded` 参数 + `_install_occluded_keep`（默认关，留档） |
| `mahjong/live_server.py` / `mahjong/flags.py` | 默认关钩子块 + flag 登记 |
| `tests/test_rt_occluded_keep.py` | 13 单测全绿 |
| `tests/test_server_arch_guards.py` | 守卫白名单追加（AST 守卫全绿） |
| `outputs/handoff_1350/RT/eval_offline_rt_1350.py` | 三轴门禁脚本（可复跑） |
| `outputs/handoff_1350/RT/occluded_keep_ab.json` | 门禁结果 |

纪律执行：禁 git 写（未写）；禁读留出段（未读，脚本内 `HOLDOUT_FORBIDDEN` 断言）；subprocess.run+timeout（本轮无子进程需求）；结论以配对均值+sd 为准；TableMemory 内部状态零改动；既有关闭候选零触碰。

## 8. 裁决建议

`MAHJONG_OCCLUDED_KEEP` 保持默认 0，代码留档不删（单测守护）；如后续需要治 blink，方向应转向检测层（第十一轮 1340 结论：GT 帧检出已 95.7%，真机 blink 集中在运动模糊帧）或上游丢帧/模糊帧跳过策略，而非视图层保留。
