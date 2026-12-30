# RT 第十四轮：真机逐帧遥测采集（blink 情报战）——判据校准结论：13 轮盲区判据在真机无判别力，真凶是"OCCLUDED 迁移摘行 + CPU 1x 低帧率常态漏检"

- 日期：2026-12-30（五阶段全落盘；零 `mahjong/` 生产代码改动，全部遥测走运行时旁路包装，跑完已释放 RT.lock）
- 数据集：`outputs/handoff_1370/RT/telemetry.jsonl`（141 处理帧 × 3 类旁路记录）、`telemetry_pass.json`（139 视图帧）、`blink_forensics.json`（57 blink 逐个归因）、`blink_forensics_v2.json`（判据网格）

## 1. 阶段① 遥测采集（`telemetry_1x.py`）

生产臂（cpu_river_fast_rel）真机 60–160s 一趟：**139 视图帧 / 141 处理帧，lag_mean 1.35s，P 0.7252 / R 0.5882 / Top1 0.8120，churn removed 117**（与生产基线一致，旁路无扰动）。旁路三层：`TableMemory.update` 包装（检测行数/位移 px/OCCLUDED 迁移/misses 直方图/新 tid）、`vision_analyze._white_fixture_reject` 包装（white 门前后行数，全趟仅拒 23/3631）、`_apply_river_tail_view` 包装（视图出入行数）。

关键背景数字：**处理帧间隔 dt 中位 0.781s / p90 1.19s（最大 2.75s）**——CPU 1x 的处理帧率只有 ~1.3fps，这是本轮最重要的遥测事实。

## 2. 阶段② blink 逐帧取证（57 个 blink，36 个 tid，13 个 tid 反复 blink——tid 29 一次趟 blink 6 次）

- blink gap 分布：p25=1.56s / **p50=2.77s** / p75=7.11s / p90=18.56s（比 1340 轮 40s 短趟的 0.8s 中位长得多——160s 长趟里长遮挡更多）；
- blink 起点帧特征（telemetry.jsonl 最近处理帧）：
  - **delta_miss>0 的占 57/57（100%）**，delta_miss 中位 19（该帧有 19 条轨迹同时漏检）；
  - occluded_mig>0（本帧发生 active→occluded 迁移）的占 **34/57（60%）**；
  - 检测行数骤降（≤前 5 帧中位 60%）仅 1/57；位移尖峰（>25px）**0/57**（>12px 仅 1 个，p90=2.17px）；
  - white 门拒绝>0 占 9/57；fast 帧 1/57。
- 无迁移的 23 个 blink：消失发生在处理帧间隙（0.78–2.75s 空洞），update 输出本就缺行。

## 3. 阶段③ 画像统计与判据校准结论

**13 轮的"检测数骤降/位移尖峰"判据在真机上无判别力**：

| 判据 | 命中 blink 起点 | 误报率（非邻域帧） |
|---|---|---|
| 骤降≤30% 或 尖峰>25px（13 轮原判据） | 0–5/57（≤8.8%） | — |
| 骤降≤60% 或 尖峰>12px | 2/57（3.5%） | — |
| delta_miss≥10 | 48/57（84%） | 62%（基线 40%） |
| tracks(misses≥6)≥2 | 55/57（96%） | 77% |
| **occluded_mig≥1** | **40/57（70%）** | **43%** |
| occluded_mig≥1 或 delta_miss≥25 | 45/57（79%） | 45% |

**为什么 13 轮判据失效**：blink 起点帧的检测行数中位 32，**高于**正常帧的 20——CPU 1x 下视图行是上一次成功检测的"遗照"，起点帧本身检测正常（运动模糊帧的漏检影响的是**下一帧**处理）；而位移尖峰被运动补偿平均稀释（轨迹平均平移 p90 仅 2.17px，全局单应把镜头运动补偿掉了）。

**为什么新判据也到不了 80/20**：CPU 1x 常态就是低帧率+高漏检——普通帧 delta_miss 中位 14（常态每帧 14 条轨迹漏检）、misses≥6 的轨迹常态存在（0.78s×8 帧≈6s 的 max_misses 窗口在低帧率下轻轻松到）。**blink 邻域本身覆盖 141 帧中的 57 帧（40%）**，任何 hit≥80% 的判据必然 pred≥46 帧，而普通帧与起点帧的信号分布重叠度太高（19 vs 14 中位），单帧特征无法分离。

## 4. 阶段④ 判据回放自验结论

任务书验收线（命中 ≥80% blink 起点帧、误报 ≤20% 正常帧）在本轮遥测粒度上**不可同时达成**：

- 最优单判据 occluded_mig≥1：命中 70% / 误报 43%（相对基线 40% 仅 +3pp 判别力）；
- 最优复合 occluded_mig≥1 ∪ delta_miss≥25：命中 79% / 误报 45%；
- 要把误报压到 ≤20%，必须加严阈值，但命中会同步掉到 ≤37%（misses 信号在普通帧的分布与起点帧几乎同分布）。

**诚实的校准建议**（给后续轮次）：
1. 若坚持状态卫生方向：判据应为「本帧 occluded_mig≥1 且该 tid 的 miss 前值 ≥2」（定向保护刚迁移的轨迹，而非全帧冻结）——但需先在 TableMemory 内拿到 per-tid 前值，超出本轮旁路能力，需 15 轮立项；
2. 更高性价比方向：**提高处理帧率才是唯一正杠杆**——dt 0.78s→0.4s 直接把单帧漏检的视图暴露时长砍半（blink gap p50 2.77s 的主要成分就是处理空洞），blind-frame 状态冻结只是把伤害摊平；
3. 判据(2)位移尖峰在真机完全无信号（被单应补偿），建议从任何未来判据中删除；判据(1)骤降应改为「n_rows 较**上一处理帧输出**下降」（而非相对前 5 帧中位数）。

## 5. 阶段⑤ 产物与纪律

| 文件 | 说明 |
|---|---|
| `outputs/handoff_1370/RT/telemetry_1x.py` | 采集脚本（父+子进程，持锁/释放锁，可复跑） |
| `outputs/handoff_1370/RT/telemetry.jsonl` | 141 帧逐帧遥测（3 类旁路记录） |
| `outputs/handoff_1370/RT/telemetry_pass.json` | 139 视图帧序列 + summary |
| `outputs/handoff_1370/RT/blink_forensics.py` / `.json` | 阶段②③ 取证与画像 |
| `outputs/handoff_1370/RT/blink_forensics_v2.py` / `.json` | 判据网格与逐 blink 特征行 |
| `outputs/handoff_1370/RT/report.md` | 本报告 |

纪律执行：零 `mahjong/` 生产代码改动（全部旁路包装在子进程内运行时替换，退出即还原）；禁 git 写（未写）；禁读留出段（未读）；子进程 `subprocess.run+timeout=600`；跑完 RT.lock 已释放（`_cpu_slot/` 为空）。
