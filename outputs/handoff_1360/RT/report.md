# RT 第十三轮：盲区帧状态卫生（MAHJONG_BLIND_FRAME_GUARD）——结论：离线门禁未过，不接线

- 日期：2026-12-30（五阶段全落盘；阶段④ 因门禁未过按任务条件不执行，留档说明）
- 结论一句话：**门禁两轴破线（dense dP −0.25pp + order_inv +2；sparse d_removed +2），盲区帧机制生效（离线 15 帧命中、84 轨次还原）但净收益为负——`MAHJONG_BLIND_FRAME_GUARD` 保持默认关，真机不跑。**
- 前提复述：视图保留家族（KEEP/MISS_DECAY/墓碑/DisplayHold/稳定器）全线默认关一个没碰；blink=OCCLUDED 态保持 ≥0.8s，集中在运动模糊帧；检测层静态检出 95.7%，检测调用零改动；TableMemory 类定义零改动（实例级包装）。

## 1. 阶段① 候选接线（全部落盘，默认关）

| 文件 | 改动 |
|---|---|
| `mahjong/rt_blind_frame_cand.py`（新） | ① `is_blind_frame` 纯函数：桌面行数 ≤ 近 5 帧中位数×30%（中位数≥2 防空桌误判）→ "count_drop"；运动矩阵平移分量 >25px → "motion_spike"；② `motion_shift_px`：3×3 单应/2×3 仿射取平移分量；③ `install_blind_frame_guard`：实例级包装 `memory.update`——update 前快照全部存活轨迹 `(misses, state)`，盲区帧 update 后只还原这两字段；被摘除/退役轨迹不在还原名单（不复活）；`row_hist` 只留最近 5 帧 |
| `mahjong/live_server.py` | `_auto_worker` 直属体内默认关钩子块（`MAHJONG_BLIND_FRAME_GUARD`，`ov_flag` 读 record flag；`MAHJONG_BLIND_SHIFT_PX` 可调阈值默认 25）；AST 守卫白名单机制 |
| `mahjong/flags.py` | 登记 `"MAHJONG_BLIND_FRAME_GUARD": "0"` |
| `tests/test_server_arch_guards.py` | `_DEFAULT_OFF_HOOKS` 追加 |

与任务书的实现差异说明：任务书写"TableMemory.update 前后的状态快照还原 misses/state 两字段"——包装器从调用参数自取桌面行数（`len(rows)`，与生产 `_run` 的 `res['table']` 同口径）与 motion（`_small_gray` → `estimate_motion` 产物），无需侵入 `_run` 逐字守卫区；卫生语义逐字符合任务书。

## 2. 阶段② 单测（`tests/test_rt_blind_frame_guard.py`，16 passed）

- 开关 0：未包装、misses 照常累加、2 帧漏检照常转 OCCLUDED（逐字原行为）；
- 判定纯函数：骤降/尖峰/正常三例 + 空桌基线（中位数<2 不判）+ 窗口只看最近 5 帧；
- 卫生语义：盲区帧 misses 冻结不累加、state 不迁移 OCCLUDED、removed/label/box/seq/settled 零碰、摘除轨迹不复活、新轨迹不受快照影响；
- `motion_shift_px`：3×3/2×3/None/畸形矩阵四例；`test_server_arch_guards` 全绿。

## 3. 阶段③ 离线三轴门禁（`eval_offline_rt_1360.py` → `blind_frame_ab.json`）

口径：严格锁 + 白门 + PROD 全链视图；fast_rel 预设口径（位移解绑 60/3 + R12）；dense/sparse（禁读留出段）；SEG 40–100s；配对 `COORD_paired_eval`。

| 缓存 | 臂 | PROD P | PROD R | Top1 | churn [removed, renamed, order_inv] | guard 触发 |
|---|---|---|---|---|---|---|
| dense | base | 0.7133 | 0.6239 | 0.8031 | [70, 17, 47] | — |
| dense | +GUARD | **0.7108** | 0.6239 | 0.8031 | [67, 18, **49**] | blind 8 帧（尖峰6+骤降2）、还原 45 轨次 |
| sparse | base | 0.5602 | 0.4557 | 0.6422 | [31, 7, 15] | — |
| sparse | +GUARD | 0.5602 | 0.4557 | 0.6478 | [**33**, 6, 8] | blind 7 帧（尖峰6+骤降1）、还原 39 轨次 |

门禁判定（配对 PROD 均值：P/R 不降、order_inv/removed 不升）：

```
dense:  dP=-0.25pp (FAIL)  dR=0.00  dTop1=0.00  d_removed=-3  d_order_inv=+2 (FAIL) → pass=false
sparse: dP=+0.00pp  dR=+0.00pp  dTop1=+0.56pp  d_removed=+2 (FAIL)  d_order_inv=-7 → pass=false
overall_pass = false
```

机制生效证据：15 帧命中盲区判定（13 位移尖峰 + 2 检测骤降）、84 轨次 misses/state 还原——但结果两轴各破一条线，且方向不一致（dense churn 改善/sparse removed 反升）。

## 4. 为什么盲区卫生不达标（归因复盘）

- 离线缓存是 0.3s/帧的**既有检测结果回放**，位移尖峰帧（13/15）在此口径下多为镜头平移+手挥动的正常帧——判据(2)在回放数据上过触发，把"手伸进来放牌"的合法帧当盲区，冻结了本应更新的 misses，反而推迟 removed（sparse +2）并打乱既有顺序（dense order_inv +2）。
- 判据(1)骤降帧只 2 次：生产 blink 主因（86.1s 型运动模糊）在回放缓存里已被检测层"消化"成正常行数——离线口径触不到真机痛点，真机信号（原始检测数骤降）在缓存里不可复现。
- 视图保留家族三连败后的共同教训再次应验：OCCLUDED 窗口期（0.8s）是 P 与 blink 的**跷跷板**，任何把窗口拉长/冻结的机制都在帮 blink 的同时放走错行。
- 若要真机重试，判据(2)应加"仅 fast=False 且白门通过数骤降"的复合条件，并排除手牌带活动（origin 采样帧）；本轮按任务口径不改判据，留档判据设计教训。

## 5. 阶段④ 留档：真机不跑

门禁未过（dense dP<0 + order_inv>0；sparse d_removed>0），按任务条件不执行真机 2 臂 4 趟。真机 blink 基线留档：rel_r12 臂 ~95–115 blinks/40s 趟。

## 6. 阶段⑤ 全量 pytest

```
pytest tests/ -q --basetemp=/tmp/rt1360_full
第 1 次：1 failed (live_arch bit-identical) —— 单跑/最小组合复现均过，与上轮同模式的
        测试顺序性环境污染（live.py bak 内存加载在长套件里的缓存状态残留），非候选改动致因。
第 2 次干净重跑（--basetemp=/tmp/rt1360_full2）：1662 passed, 3 skipped, 0 failed（259s）
结论：候选接线全绿，dead_arch/live_arch/server_arch 三处 AST 守卫全过。
```

## 7. 产物清单

| 文件 | 说明 |
|---|---|
| `mahjong/rt_blind_frame_cand.py` | 盲区帧判定纯函数 + update 包装卫生（默认关，留档） |
| `mahjong/live_server.py` / `mahjong/flags.py` | 默认关钩子块 + flag 登记 |
| `tests/test_rt_blind_frame_guard.py` | 16 单测全绿 |
| `tests/test_server_arch_guards.py` | 守卫白名单追加 |
| `outputs/handoff_1360/RT/eval_offline_rt_1360.py` | 三轴门禁脚本（可复跑） |
| `outputs/handoff_1360/RT/blind_frame_ab.json` | 门禁结果 |

纪律执行：禁 git 写（未写）；禁读留出段（未读，`HOLDOUT_FORBIDDEN` 断言在脚本内）；检测调用零改动；TableMemory 类定义零改动；视图保留家族零触碰；结论以配对均值为准。

## 8. 裁决建议

`MAHJONG_BLIND_FRAME_GUARD` 保持默认 0，代码与单测留档（守卫白名单已挂）；离线回放口径无法复现真机盲区信号，若主线决定继续此方向，需真机录一次含 86.1s 型运动模糊段的检测数/位移遥测后再调判据（复合条件 + 手牌带排除），本轮不自行改判据重跑。
