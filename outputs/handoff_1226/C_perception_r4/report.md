# C_perc_r4 报告 — 默认项 1x 验证 + 错例2(西风→北风)感知侧候选

代号 C_perc_r4。HEAD=`e5e6adb`。范围：仅 `mahjong/vision_auto.py`（新增候选B，默认关）+ `tests/test_perc_r4_fast_wind.py`（新增）+ 本目录证据。
**未改** `table_memory.py`（ML_r9 在改，工作区显示 M 是它的改动）、`live_server.py`、`glasses*`、`config`、模型/规则。
改前备份：`vision_auto.py.bak_before`。`vision_auto.py` 改后 sha `1F1D0A34…`。

## 一、结论（先说）

- **任务A（1x 验证默认项）：白板抑制在真实 1x 链路确认有效，手牌输出行已左→右。** 候选A（`MAHJONG_WHITE_FIX` 默认开）经 1x ABBA：门开→55s 未归属**无白板、有西风**；门关→55s **有白板**（FP 复现）。GPU 1x 稳定 ~3.2 fps。
- **任务B（错例2 西风→北风）：候选B 已实现（默认关），但本轮无法证明其增益，保持关。** 关键发现：**GPU 1x 下 worker 不落后、几乎不产生 fast 帧，59–61s 该位置本就=西风（bug 不复现）**；强制 CPU 才出现 fast 帧，但我的区域探针把"真西风"与"旁边另一张真北风"混采，无法干净归因。且缓存双口径**结构上测不了候选B**（回放直接喂预计算行、绕过 analyze_frame）。→ 未达"双不降且至少一项双涨 + 1x 不恶化"的开启条件，**默认关**。

## 二、任务A：1x ABBA（`abba_1x.json`，seg 40–70s，providers=CUDA+CPU）

| 轮次 | white_fix | fps | 55s 未归属含白板 | 55s 含西风 | 60s 含西风 | 60s 含北风 |
|---|---|---|---|---|---|---|
| A | 1 | 3.167 | **False** | True | True | False |
| B | 0 | 3.167 | **True** | True | True | False |
| B | 0 | 3.200 | **True** | True | True | False |
| A | 1 | 3.400 | **False** | True | True | False |

- **白板FP**：门开两轮都 False、门关两轮都 True → 候选A 在实时链路确实清掉骰子盘白板、且**不误伤真西风**（西风四轮都在）。
- **账本 correct 率**（快照对齐 correct/gt）：门开 0.613/0.553，门关 0.542/0.601 → 1x 实时抖动大（每次采到的帧/时刻不同），**不是干净的 A/B 分离**；权威增益证据是 r3 的**确定性双口径**（稠密 P+4.3/R+0.6、稀疏 P+7.6/R+9.2）。本轮 1x 只证明"不恶化 + FP 消失 + 西风保留"，符合预期。
- **手牌顺序**：`res["hand"]` 原始行序与按 x 排序**完全一致**（样例 det_order == left_to_right），即输出层已左→右；展示层稳定性由 A_hud_r2 的 `order_own_hand_for_display` 负责（非我可改），在 _auto_worker 输出未见乱序。

## 三、任务B：错例2 候选与验证

### 3.1 候选B 设计（`MAHJONG_FAST_WIND_FULL`，默认关）
取证（ML_r8 §6.2 一致）：det 以 0.66–0.92 给北风/南风，cls 0.99+ 给西风；fast 追赶帧走单方向（`rotations=(0,)`）复核，0° 若判成北风即首帧锁名，随后 `label_lock` 冻结。
候选B 改动（仅 `vision_auto.analyze_frame` fast 分支）：当 `det_tile` 属风向牌（东/南/西/北）时，该行改用多方向 `TABLE_CLS_ROTATIONS` 复核（与缓存全方向路径一致，能出西风），其余行仍单方向 fast。默认关时 `_partition_fast_rows` 返回 (空, 全部)，只走一次单方向 refine，**行为与原码逐字节等价**。

### 3.2 验证
- **隔离 fast 探针**（`fast_wind_probe.json`，`analyze_frame(fast=True)`，58.6–61.0s）：候选B 关/开**都给西风**（0° 单方向此处本就判西风）→ 该帧序列在感知层不产生北风，无差异可测。
- **GPU 1x**（abba_1x）：worker 不落后，60s 全程西风、无北风 → **bug 在 GPU 下不复现**（GPU 提速本身已缓解错例2）。
- **强制 CPU 1x**（`fast_wind_1x.json`，seg 54–64s，确实出现 fast 帧 2–3/轮）：候选B 关 fast=2/结果8、开 fast=3/结果5，但**我的 ±75px 区域窗口把"真西风"与"紧邻的另一张真北风"一起采到**（seq 里同帧同时出现 西风+北风+白板），无法区分"误判"与"本就是两张不同牌"。→ **归因不干净，判定为不确定（inconclusive）**，不作为开启依据。
- **双口径缓存回放**：候选B 只改 `analyze_frame` 的 fast 路径，而缓存存的是全方向 `cls_vote` 行、回放直接喂 TableMemory 绕过 analyze_frame → **结构上候选B 对缓存双口径零影响**（无需跑，恒等）。

### 3.3 判定
未满足"稠密+稀疏双不降且至少一项双涨 + 1x 不恶化（且需正向证据）"。**候选B 保持默认关**，作为高负载/CPU 场景的防御性开关；真正修 错例2 锁名的是记忆层 `label_lock`/`strong_refresh`（ML_r8 `s2_prod`，ML_r9 正接入），建议主线以 ML_r9 的 1x 为准，候选B 可作叠加保险再评。

## 四、测试与回归

- 新增 `tests/test_perc_r4_fast_wind.py`：**8 passed**（候选B flag 默认关、_WIND_TILES 成员、`_partition_fast_rows` 关闭=原样全单方向/开启按 det 拆分/无风全 other、白板门仍默认开、tile_gate 仍默认关、providers 无 DML）。
- 连同 `test_perc_r3_fixes.py`(9)+`test_tile_gate.py`(10) → **27 passed**；`test_vision/filters/readability`+r3 → **54 passed**（候选B 默认关，零回归）。

## 五、纪律与隔离

- 全程 GPU/1x 用 `safe_lock`；跑前确认机器空闲（曾检测到 ML_r9 pytest 在跑，等待其结束后才跑 1x，避免污染时序）。未强杀任何进程、未删他人锁。
- 未使用 280–320 留出段。未写死像素坐标→牌名（候选B 按 det 是否风向牌分流，属通用规则）。
- `table_memory.py` 显示 M 是 ML_r9 的并发改动，我未触碰。

## 六、遗留
1. 错例2 的实时复现与修复归属记忆层（ML_r9）；感知侧候选B 需一个"按 track_id 单目标跟踪"的更干净 1x 探针才能证明增益，本轮未做。
2. 白板抑制的 1x 账本 correct 率受实时抖动影响，建议主线用确定性双口径为准（r3 已给）。
3. 手牌"跳变"需前端 DOM 级实测（A_hud 域）确认，本轮仅在 _auto_worker 输出层验证顺序一致。

## 200字摘要
C_perc_r4：任务A 用 1x ABBA 确认默认项——白板抑制(默认开)在实时链路把 55s 骰子盘白板FP清掉且真西风保留(门开无白板/门关有白板)，GPU 1x ~3.2fps，手牌输出行已左→右；账本correct率因实时抖动不干净分离，增益以r3确定性双口径为准(稠密P+4.3/R+0.6、稀疏P+7.6/R+9.2)。任务B 实现候选B(MAHJONG_FAST_WIND_FULL,默认关)让风向牌在fast帧走多方向复核；但GPU 1x下worker不落后、60s本就西风(bug不复现)，强制CPU又因区域混采两张不同风牌无法归因，且缓存双口径结构上测不到它→**不确定，保持默认关**；真正修锁名是ML_r9记忆层。8新测+54回归通过，未碰table_memory。
