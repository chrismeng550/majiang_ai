# 动态识别提速与感知精修（主模型修订版任务书）实跑报告

- 日期：2026-12-24
- 任务书：`docs/主模型_任务_动态识别提速与感知精修_修订版_20261224.md`
- 执行环境：Windows / Git Bash，`.venv/Scripts/python.exe -X utf8`，Intel Xeon E3-1230 v3（4 物理核 8 逻辑线程，Haswell 老架构，无 AVX-512），16 GB 内存。
- 硬件硬约束：无 GPU、无 `torch`；`onnxruntime` providers 仅 `CPUExecutionProvider` / `Azure`；OpenVINO 仅 CPU 插件。

---

## 0. 红线执行与交付边界

| 项目 | 实际执行 |
|---|---|
| 改动的既有文件 | **仅 `mahjong/vision_auto.py`**（`git diff` 见 `outputs/pkg_live/main_vision.patch`，580 行 diff，+352/-87 量级） |
| 新增模块 | `mahjong/perspective_crop.py`（透视四点校正纯函数，默认不接生产） |
| 新增单测 | `tests/test_perspective_crop.py`（9 例）、`tests/test_vision_readability.py`（10 例，含 `withhold_plain_white`） |
| 未触碰文件 | `mahjong/table_memory.py`、`mahjong/live_server.py`、所有既有 `tests/*.py`（含 `tests/test_table_memory.py`）均未改动；`table_memory.py` 与 `tests/test_table_memory.py` 在工作区的未提交改动属于并行会话模型 C（C6） |
| Git 纪律 | 全程未 `git checkout` / 切分支 / `reset` / `stash` / `clean` / `git add` / `git commit`；`live_server.py` 补丁仅以独立 `.patch` 文件交付，未应用 |
| 数据保护 | 未运行任何覆写入库标注/缓存 JSON 的脚本；`labels_v3/v4`、缓存 pkl 均未改动 |
| 并发与计时环境 | 工作区为多会话共用。`table_memory.py` sha256 从会话初的 `951d4c…` 变为后期的 `1bb8b9…`；`live_server.py` 哈希保持 `7622a6…` 未变。涉及 `TableMemory` 的 A/B 均在**同一进程内共享同一 `table_memory` 模块实例**做对比，避免跨时刻代码漂移污染。所有离线测速均为串行单跑；但共享 4 核 CPU 上偶发其它会话后台负载，**跨批次绝对耗时存在浮动，请优先在「同一批次表格内」做横向对比**。 |

---

## 1. 结论速览（先看这一页）

1. **`vision_auto.py` 默认行为 100% 兼容**：默认参数下 `tile`/`box`/`hand_tiles` 与改动前逐字段一致（28 帧 × `fast=False/True` 共 56 组对照，`n_diff=0`，结果存 `main_default_equiv.json`）。新增 `cls_top3`、`vis_state`、`readable`、`face_score`、`angle_deg` 等字段默认输出；所有新功能开关默认关。给模型 C 的 `cls_top3` 经因果注入测试证实对 `TableMemory` 现有指标影响为 0.0000。
2. **最大的速度-精度双赢杠杆不在 `vision_auto` 内部，而在 `live_server._auto_worker` 的 `roi_now` 门控**（红线禁止我直接改，已做成经验证的补丁 `suggested_live_server_fast_roi.patch`）：
   - 现状 `roi_now = (not fast) and (...)` 导致**所有 `fast=True` 追赶帧强制不做中央牌堆放大 ROI 检测**，新出小牌只能用整帧缩到 640 后的 ~35×20px 小框去判。
   - 离线精确 GT 时刻实测：生产 fast 默认（`fast=True, roi=False`）在 280–320 全量正确率仅 **0.7010**、配对 Top1 **0.7727**（错判 20 条）；改成 **`fast=True, roi=True`**（保留 fast 的新牌单方向分类，只补放大 ROI）后全量正确率 **0.8557（+15.47pp）**、Top1 **0.8925（+11.98pp）**，单帧耗时 mean 617–724ms / 880ms，仍低于或不高于同批完整帧（`full_roi_b0` 648 / 881ms）。
   - 按媒体时间间隔 1.2s 对 fast 帧开门控（`fast_roi_gap1.2`，模拟补丁默认参数）：280–320 全量 **0.7835（+8.25pp）**、Top1 **0.8261（+5.34pp）**、recall 0.907→**0.949**，40–100 全量 0.826→**0.849**。
3. **`wide_once`（单次宽 ROI 桌面检测）在 40–100 类场景速度-精度双赢，但 280–320 远景掉点，默认不全局开**：
   - `skip_hand=True` 完整帧 40–100：单帧 mean **365–414ms**（对比 B0 840–1274ms，省约一半以上）、原始全量 **0.8957**（B0 0.8841）、去噪全量 **0.9443**（B0 0.9319）、配对 Top1 **0.9778**（B0 0.9683）；代价是 280–320 全量降至 **0.7938**（宽 ROI 横向拉宽稀释远景小牌放大倍率，recall 从 0.9588 降到 0.9072）。
4. **三个实测「看似合理但反噬」的方向，均用数据否决并保持默认关**：
   - **分类级联早停 `cls_cascade=True`**：精度输出与基线完全一致，但耗时反而从 mean 858.9ms 涨到 **884.9ms**（两批分类调用与动态 batch shape 切换开销吃掉省下的张量）→ 不接入默认。
   - **透视四点校正 `use_perspective_crop=True`**：预注册斜摆子集（14 个 GT 位置）配对 Top1 从 **0.9167 掉到 0.7692**（-14.75pp），全量 40–100 原始正确率 0.8841→0.8696 → 触发任务书停止红线，保持默认关，归因见第 6 节。
   - **`strict_readability=True`（把 `readable=False` 行移出主 `table`）**：单帧能提 Precision（280–320 Precision 0.641→0.679，ok 数不变），但**删行同时删掉了轨迹保活的位置观测**，接入 `TableMemory` 后 280–320 端到端 A+B all 从 0.8557（同重跑 full 0.8247）掉到 **0.7732**、recall 从 0.9175（重跑 0.8866）掉到 **0.8454** → 保持默认 False，位置框照给、把 `readable` 留给模型 C 做软判断。
5. **牌背与白色侧面误认根因实锤（83 个逐张看图核对目标）**：
   - 牌背：16 个牌背 GT 中 **13 个已被既有前置过滤拦截**，漏进 `table` 的 3 个**全部（3/3）输出了具体牌名**（总体牌背误认率 **18.75%**，`strict` 12.5%）。
   - 白色侧面：18 个侧面 GT 中 **9 个进入 `table`，且 9/9 全部输出具体牌名**（总体侧面误认率 **50.0%**，其中 **6 个误认「白板」**）。
   - 新开关 **`withhold_plain_white=True`**（判白板但拉普拉斯清晰度 `sharpness<150` 时把该行 `tile` 改为 `'?'`，**位置框保留给跟踪保活**，原判名存 `candidate_tile`）可将基准侧面误认率从 **50.0% 降到 27.8%**，且 20 个可辨正面牌误拒率仍为 **0%**；离线时序端到端在 40–100 稠密段 A+B all +0.57pp、Top1 +0.94pp、稀疏段 -0.28pp、280–320 留出持平 → 默认关，作为可选开关交付。
6. **实时 1x 基线（3 次实测中位数）**：当前生产链路有效结果率 40–100 段 **1.05 次/秒**（区间 1.033–1.05）、280–320 段 **1.00 次/秒**，但媒体滞后 `lag_p50` 已达 **1.22s / 1.47s**、`lag_max` **3.94s / 4.25s**。给主线的 `live_server` 补丁未合并，因此**合并后的实时数值未在实时环境直接测得，本报告不编造实时增益**（离线证据见第 4、9 节）。

---

## 2. 第 0–1 步：模型输入几何审计与分项耗时 Profile

### 2.1 D-FINE 与分类模型实测形态（已核代码与 session 属性）

| 项目 | 实测事实 |
|---|---|
| 检测模型 | `models/mahjong-detect-ed-s-640.onnx`（D-FINE-s 640），`DETECT_CONF=0.10`，34 类，输出 `boxes[1,300,4]`（cxcywh 0..1）与 `scores[1,300,34]` |
| ONNX 输入 shape | **固定 `[1,3,640,640]`**，非动态 H/W |
| 预处理方式 | easydetect `Detector` 默认 predictor 实为 `easydetect.predictor.OVPredictor`（**OpenVINO 后端**），预处理 `preprocess_image` 为**直接 `cv2.resize(640,640)` 拉伸**，不是 letterbox、无灰边。因此「letterbox 灰边浪费像素预算」的假设在本项目不成立（已核实排除） |
| 检测推理后端对比 | 单次 OpenVINO 稳态约 **236–304ms**；onnxruntime CPU 约 **344ms**。保持 OpenVINO 不换 |
| D-FINE 线程调参 | OpenVINO `INFERENCE_NUM_THREADS=6` / `LATENCY` 提示最多省约 ~10%，收益有限且不能靠改进程级环境变量造伪对比，未采纳 |
| 分类模型 | `models/mahjong-cls-ed-s-224.onnx`（`CLS_BATCH_SIZE=4`），默认走 OpenVINO 编译副本 `eng._ov_cls`，动态 batch `shape=[?,3,224,224]`；实测分类 CNN 每张稳态约 **4.3–6.3ms** |
| 分类批大小曲线 | 动态 batch 切换不同 shape 会触发动态 shape 重配开销；多帧凑 243 张张量测 batch 曲线未观察到稳定吞吐优势，保持默认 `CLS_BATCH_SIZE=4` 未改 |
| 桌面分类裁剪 | 现有 `_table_crop_tensors` 已是 `trim_x=0.06` + `stretch`（收紧左右 6% 后拉伸成 224²）。代码注释与历史实测均表明 letterbox 补灰边会让分类器几乎全错，故透视模块也采用直接 warp 到 224²（见第 6 节分析其局限） |

### 2.2 分项耗时 Profile（52 个 GT 抽样时刻，纯计时无插桩，`profile_vision.py`）

数据源：`main_speed_profile_summary.json`（52 帧：40–100 段 45 帧、280–320 段 7 帧）。

| 模式 | 帧段 | 样本 n | 单帧墙钟 mean (ms) | P50 (ms) | P90 (ms) | `detect_full` mean | `detect_roi` mean（含次数） | 分类推理 mean | 分类张量数 mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_roi`（完整） | 全部 | 52 | **1177.7** | 1093.9 | 1716.2 | 341.7 ms | 561.9 ms（1.5 次） | 477.5 ms | 47.7 |
| `full_roi` | 40–100 | 45 | 1049.6 | 1035.5 | 1302.6 | 340.1 ms | 546.5 ms（1.49 次） | 438.2 ms | 43.6 |
| `full_roi` | 280–320 | 7 | 2001.1 | 1890.8 | 2849.4 | 352.1 ms | 660.8 ms（1.57 次） | 730.1 ms | 74.6 |
| `full_noroi`（不放大 ROI） | 全部 | 52 | 762.4 | 748.8 | 1086.3 | 322.4 ms | 0 | 409.4 ms | 43.3 |
| `fast`（fast 且无 ROI） | 全部 | 52 | **628.8** | 568.6 | 876.9 | 340.1 ms | 0 | — | — |

（注：`detect_roi` 均值含中央 ROI 每 4 帧追加的副露带 ROI 摊销，`_meld_roi_count % 4 == 0`；`profile_vision.py` 插桩轮中 `debug=True` 会使 fast 也走多方向复核，故本表只采用纯计时轮。）

**瓶颈结论**：完整帧中 D-FINE 检测（整帧 + ROI 放大检测，合计约 900ms）占总耗时 **~75–80%**，分类次之；桌面裁剪预处理本身只占 ~32ms、牌面占比计算 ~9ms。因此「在裁剪小操作上抠毫秒」无法解决 1x 跟不上的问题，**必须靠减少每帧 D-FINE 检测次数或让每次检测都打在有效放大区域上**（见 `wide_once` 与 fast ROI 门控）。

---

## 3. 单帧评测口径说明（避免混口径刷分）

- **精确 GT 时刻采样**：40–100 段 70 个 GT 时间戳、280–320 段 7 个 GT 时间戳直接 `reader.read_at(t)` 读帧跑 `analyze_frame`。
- **GT 分母两口径同时报告**：
  - `raw`（原始口径）：仅剔除标注 `zone == "区域外"` 的条目，分母 **40–100 为 345**、**280–320 为 97**（40–100 全量标注含区域外共 351 条，其中 6 条区域外）。
  - `denoised`（去噪口径）：在 `raw` 基础上再剔除「同牌名 45px 内重复标注」，分母 **40–100 为 323**、**280–320 为 97**。
- **匹配规则**：模型行框中心与 GT 中心 **45px 内一对一贪心匹配**（与 `eval_main_speed_ab._match_stats` 一致）：
  - `all_rate` = 牌名判对数 / GT 分母（全量正确率，含漏检惩罚）；
  - `recall45` = 位置配对成功数 / GT 分母（即**位置召回/覆盖率**）；
  - `pair_top1` = 牌名判对数 / 位置配对数（**配对后 Top1**）；
  - `precision` = 位置配对数 / 模型输出行数（1:1 配对口径下的框精确率）。
- **注意**：不同批次因 `_meld_roi_count % 4` 相位、共享 CPU 负载与 OpenVINO 推理微小差异，单帧绝对数字在 1 个百分点内有正常波动；下表均在各自独立脚本同一批次内对比。各表 `kwargs` 已写入对应 JSON（`main_speed_ab34.py` 复现 ab3/ab4 时已补录 `kwargs`）。

---

## 4. 第 2 步：速度-精度联合优化 A/B（逐项独立，不打包糊账）

### 4.1 完整帧与宽 ROI 变体（`main_speed_ab.json` / `main_speed_ab2.json` / `main_speed_ab3.json`）

| 变体（开关组合） | 40–100 全量 raw / 去噪 | 40–100 Top1 / recall | 280–320 全量 raw | 280–320 Top1 / recall | 40–100 耗时 mean / P50 / P90 (ms) | 280–320 耗时 mean (ms) | 结论 |
|---|---|---|---|---|---|---|---|
| `B0_default`（ab1 批次，`fast=False, cluster_duplicates=True`） | 0.8812 / 0.9319 | 0.9682 / 0.9101 | 0.8969 | 0.9355 / 0.9588 | 840.5 / 788.9 / 1128.8 | 1043.0 | 基线参照 |
| `V_cascade`（`cls_cascade=True`） | 0.8812 / 0.9319 | 0.9682 / 0.9101 | 0.8969 | 0.9355 / 0.9588 | **875.1** / 841.7 / 1236.4 | 983.0 | **放弃**：精度完全相同但更慢（40–100 +34.6ms） |
| `V_wide`（`wide_once`，ab1 初版含手带截断） | 0.8783 / 0.9226 | 0.9589 / 0.9159 | 0.7526 | 0.9241 / 0.8144 | 675.4 / 647.4 / 813.9 | 841.7 | 初版下沿截短伤副露召回，已修正 `_wide_table_roi_box` 不截短 |
| `wide_noCut_full`（ab3 批次，修正后不截短 `wide_once`，`fast=False`） | **0.8957 / 0.9443** | **0.9778 / 0.9159** | 0.7938 | 0.8750 / 0.9072 | **646.6** / 618.0（同批 B0 mean 1274.0） | 982.7（同批 B0 1188.8） | 精度超 B0、速度快于 B0（40–100） |
| `wide_noCut_skiphand`（ab3，`wide_once + skip_hand=True`） | **0.8957 / 0.9443** | **0.9778 / 0.9159** | 0.7938 | 0.8750 / 0.9072 | **365.1** / 343.7 | **621.2** | 40–100 速度-精度双赢，但 280–320 掉点（-10.3pp） |
| `V_roi_only_skiphand`（ab2，`roi_only + skip_hand=True`） | 0.7652 / 0.8050 | 0.9296 / 0.8232 | 0.7938 | 0.8462 / 0.9381 | 512.9 / 436.9 | 728.0 | **放弃**：丢掉整帧桌面候选后召回崩 |

（ab3 同批 `B0_recheck` mean 1274.0ms 明显受当时并行会话负载抬高；即便按 ab1 独占基线 B0 840.5ms 比，`wide_noCut_skiphand` 的 365ms 也快了约 **56%**，且全量/去噪/Top1 全面更高。）

### 4.2 `skip_hand=True` 控制变量下 fast 帧桌面来源（`main_speed_ab4.json`）

| 变体 | 参数要点 | 40–100 全量 raw / Top1 | 280–320 全量 raw / Top1 / recall | 耗时 mean / P50（40–100 / 280–320，ms） |
|---|---|---|---|---|
| `A_fast_full_default` | `fast=True, roi=False, skip_hand=True`（现生产 fast 桌面路径） | 0.8261 / 0.9437 | 0.7010 / 0.7727 / 0.9072 | **249.5 / 217.2**；**405.3 / 370.1** |
| `B_fast_wide_once` | `fast=True, table_detect_mode="wide_once", skip_hand=True` | 0.8783 / 0.9589 | 0.7732 / 0.8523 / 0.9072 | 314.0 / 295.7；637.2 / 555.2 |
| `C_full_wide_once` | `fast=False, wide_once, skip_hand=True` | **0.8957 / 0.9778** | 0.7938 / 0.8750 / 0.9072 | 414.0 / 387.7；844.1 / 854.0 |
| `D_fast_wide_strict` | `B_fast_wide_once` + `strict_readability=True` | 0.8783 / 0.9589（pred 722→682，Precision 0.4377→0.4633） | 0.7732 / 0.8523（Precision 0.4972→0.5087） | 268.7；371.1 |

- `D` 说明 `strict` 在单帧只删不可靠行：配对正确数（`ok`）完全不变，误配/多余行被剔除，所以单帧 Precision 上升、全量正确率不变。问题在于删行对 `TableMemory` 轨迹保活有害（见 4.4）。

### 4.3 给主线的核心补丁依据：fast 帧定期开启中央 ROI（`main_fast_roi_ab.json`）

为直接评估 `live_server` 的 `roi_now` 最小补丁，在同一脚本同一批次跑 5 个变体（`cluster_duplicates=True`，非 skip_hand 除标注 `_sh` 外）：

| 变体 | ROI 开启占比 | 40–100 全量 raw（去噪） / Top1 / recall | 280–320 全量 raw / Top1 / recall | 40–100 mean / P50 / P90 (ms) | 280–320 mean / P50 / P90 (ms) |
|---|---:|---|---|---|---|
| `fast_roi_never`（`fast=True, roi=False`，现状 fast） | 0% | 0.8261（0.8793）/ 0.9437 / 0.8754 | 0.7010 / 0.7727 / 0.9072 | **321.0 / 288.4 / 474.2** | **403.1 / 315.8 / 555.1** |
| `fast_roi_always`（`fast=True, roi=True`） | 100% | **0.8725**（0.9195）/ **0.9556** / **0.9130** | **0.8557** / **0.8925** / **0.9588** | 617.2 / 571.6 / 945.5 | 879.7 / 885.2 / 1164.4 |
| `fast_roi_gap1.2`（fast 帧每 ≥1.2s 媒体时间开一次 ROI，模拟补丁默认） | 39.0% | **0.8493**（0.9009）/ 0.9544 / 0.8899 | **0.7835** / **0.8261** / **0.9485** | **476.5** / 412.7 / 781.5 | **672.8** / 578.8 / 1306.0 |
| `fast_roi_gap1.2_sh`（同上 + `skip_hand=True`） | 39.0% | 0.8522（0.9009）/ 0.9423 / 0.9043 | 0.7629 / 0.8222 / 0.9278 | **304.1** / 236.6 / 633.2 | **402.0** / 397.6 / 679.2 |
| `full_roi_b0`（非 fast 完整参照） | 100% | 0.8841（0.9350）/ 0.9683 / 0.9130 | 0.8969 / 0.9355 / 0.9588 | 648.2 / 587.4 / 940.0 | 880.8 / 926.6 / 1262.0 |

**解读**：
- 现状 fast 帧准确率崩在 280–320（0.701 / Top1 0.773），**主因不是「fast 只跑单方向分类」，而是 fast 完全关掉了放大 ROI 检测**。补上放大 ROI 后，即使是单方向分类也能拿到 0.856–0.856 的全量正确率。
- 按 `FAST_ROI_GAP=1.2s` 门控（补丁默认方案）只需 **39% 的 fast 帧**多跑一次中央 ROI，就能把 280–320 全量从 0.701 拉到 **0.784（+8.3pp）**、Top1 从 0.773 拉到 **0.826（+5.3pp）**；如果追求最高准确率且允许单帧耗时接近完整帧，可将 `MAHJONG_FAST_ROI_GAP=0`（每帧开 ROI），直接拿 **+15.5pp / Top1 +12.0pp** 且耗时仍不高于完整帧。

### 4.4 端到端离线时序 A/B（接入 `TableMemory` + `eval_phase_b`，同一进程内存模块）

脚本：`eval_main_e2e_ab.py`，结果 `main_e2e_ab.json`。对比 `Orig_cache`（旧缓存 rows）、`Prod_full`（重跑 `fast=False, cluster_duplicates=True`）、`Prod_strict`（同 rows 过滤 `readable=False` 行）：

| 段 | 变体 | A+B all（全量正确率） | recall | top1 | final_label_accuracy |
|---|---|---|---|---|---|
| 40–100 稠密（0.3s 网格） | `Orig_cache` | 0.7664 | 0.8746 | 0.8762 | 0.6383 |
| 40–100 稠密 | `Prod_full`（`cluster_duplicates=True` 重跑） | **0.7806** | 0.8689 | 0.8984 | 0.5992 |
| 40–100 稠密 | `Prod_strict`（删不可读行） | 0.7778 | 0.8661 | 0.8980 | 0.5731 |
| 40–100 稀疏 | `Orig_cache` | **0.6638** | **0.7778** | 0.8535 | **0.4642** |
| 40–100 稀疏 | `Prod_full` | 0.6524 | 0.7635 | 0.8545 | 0.4788 |
| 40–100 稀疏 | `Prod_strict` | 0.6524 | 0.7949 | 0.8208 | 0.3962 |
| 280–320 留出 | `Orig_cache` | **0.8557** | **0.9175** | **0.9326** | 0.6988 |
| 280–320 留出 | `Prod_full` | 0.8247 | 0.8866 | 0.9302 | **0.7250** |
| 280–320 留出 | `Prod_strict` | **0.7732** | **0.8454** | **0.9146** | 0.7794 |

**结论**：
1. `cluster_duplicates=True` 在稠密段涨、在稀疏/留出段跌（稀疏 -1.14pp、留出 -3.10pp）→ **不改 `analyze_frame` 默认 `cluster_duplicates=False`**（它仍只是 `live_server` 传入的参数，我不改 `live_server`）。
2. `strict_readability=True` 删行导致留出段 A+B all **-5.15pp**（相对同重跑 `Prod_full` 0.8247）和 -4.52pp（相对缓存基线 0.8557），recall 同步大跌 → **默认保持 `False`**，把位置框照常交给模型 C 保活，`readable` 作软字段参考。
3. 注：`Orig_cache` 与当批重跑基线存在差异（40–100 稠密 final 0.6383 vs 重跑 0.5683–0.5992），原因是缓存构建后 `TableMemory` 已被 C 会话演进修改，且旧缓存不含 `_meld_roi_count` 相位/后续模型运行态差异；所以判断每个开关的效果**一律以同进程同相位对照（`Prod_full` vs `Prod_strict`、下节的 `Base_now` vs `WW_now`）为准**。

---

## 5. 第 3 步：稳定视觉输入契约与可见性分级（给模型 C）

### 5.1 `table` 行新增/确认字段契约（`mahjong/vision_auto.py` 默认输出）

| 字段 | 类型与格式 | 语义与注意事项 |
|---|---|---|
| `box` | `[x1, y1, x2, y2]` 像素 float | **原图 1920×1080 像素坐标**（不随显示缩放或 contain 黑边变化） |
| `tile` / `conf` | str / float | 原语义完全不变；`strict_readability=False`（默认）时不做删改 |
| `det_tile` / `det_conf` | str / float | 检测模型原始牌名与置信度（未复核框也有） |
| `cls_top3` | `[{"tile": str, "p": float}, ...]` | 与 `class_top3` 同源同值。在 3 方向桌面复核行上非空；`cls_skipped` / 未送分类行可能为空列表 `[]`（此时 `tile` 为检测标签或已知牌名）。**时间戳注意：单行本身不带帧时间戳**，调用方传入 `TableMemory` 的时间一律取**输入帧媒体时间 `t` / `input_t`**，不是推理完成墙钟时间 |
| `quality` | float [0,1] | 复用原 `_crop_quality` 综合画面质量分（拉普拉斯清晰度与亮度组合），规则纯像素统计，不看分类结果像不像常见牌 |
| `face_score` | float [0,1] | `tile_face_fraction(frame, box)`：框内米白牌面像素占比（默认过滤阈值 `TABLE_FACE_MIN=0.20`） |
| `angle_deg` / `angle_kind` | float / str | **默认路径下 `angle_kind="box_axis_aligned"`、`angle_deg=0.0` 是轴对齐占位值，代表「未测倾角」，绝不能当成牌是水平的证据！** 只有开启 `use_perspective_crop=True` 且四边形拟合成功时才填四边形长边角（`angle_kind="perspective_quad_long_edge"`）。给模型 C 时务必先判断 `angle_kind` |
| `vis_state` | 七态字符串 | `front / back / side / tilted / occluded_partial / merged_suspect / unreadable`（判定启发式见代码 `classify_visibility`，纯几何/像素/分类置信度，不读 GT） |
| `readable` | bool | `back / unreadable / side / merged_suspect` 恒 False；`occluded_partial` 需 `cls_conf>=0.85`；`front / tilted` 为 True |

### 5.2 `vis_state` 混淆矩阵（83 个核对目标，`main_readability_eval.json`）

以人工核对 `gt_vis_state` 为行、模型基础模式 `table` 内行（或严格匹配到该行但无重叠模型输出时记 `no_match_in_table`，含被前置过滤拦截的情况）为列：

| GT \ 模型 `vis_state` | `front` | `side` | `occluded_partial` | `no_match_in_table`（未进 `table`） |
|---|---:|---:|---:|---:|
| `front`（28） | 27 | 1 | 0 | 0 |
| `back`（16） | 2 | 0 | 1 | 13 |
| `side`（18） | 6 | 2 | 1 | 9 |
| `occluded_partial`（11） | 5 | 2 | 1 | 3 |
| `unreadable`（10） | 1 | 0 | 0 | 9 |

（本次基准无 `tilted` 与 `merged_suspect` 的人工核对正例，两态召回未测。）

**必须向模型 C 坦白的局限**：
1. 漏进 `table` 的 3 个牌背中，`vis_state` 判成 `back` 的是 **0 个**（2 个 `front`、1 个 `occluded_partial`）——因为 `_looks_like_tile_back` 只认「绿色占优」，蓝色牌背或偏色背块漏过后 `vis_state` 也认不出背。我们试过加 `blue_dom` 蓝色规则，但在正面 GT 抽样上误伤 10 个（蓝背景/牌面蓝字带入框），已放弃纯颜色蓝背规则。
2. 9 个漏进 `table` 的白色侧面里，6 个被判为 `front`（宽高比和米白面积接近平放正面，低纹理特征体现在 `sharpness` 而非 `face_score`）。`vis_state` 与 `readable` **不能当硬过滤闸门**，只适合作为软特征与 `cls_conf`、框宽高比、`sharpness` 联合投票。这也是为什么 `strict_readability=True` 默认关闭。

---

## 6. 第 5 步：斜摆牌透视四点校正小步 A/B（独立模块，默认关）

### 6.1 实现与单测

- `mahjong/perspective_crop.py` 纯函数：
  - `find_quad(frame, box)`：米白 HSV 掩膜（V≥125, S≤80）闭运算 → 最大外轮廓凸包 `approxPolyDP` 优先抓真实 4 顶点（找不到回退 `minAreaRect`）→ 长宽比 1.25–3.2、面积占比、中心偏移、凸性门控 → 输出 [TL,TR,BR,BL]。
  - `warp_to_square(frame, quad, size=224)`：`getPerspectiveTransform` + `warpPerspective` 直接到 224²（不补灰边 letterbox）。
  - `crop_tensor_perspective(...)`：任何一步失败或异常**回退到原 `trim_x=0.06` stretch 裁剪**，绝不丢行。
- 单测 `tests/test_perspective_crop.py` 9 例全过（合成已知透视矩阵 H 的牌面，修正后四角平均误差 <8px，背景桌布叠加，平放/失败回退/旋转方向集合正确等）。

### 6.2 A/B 结果（`main_speed_ab.json`、`main_speed_ab2.json`）

- **四边形拟合成功率**：默认桌面候选上 `quad_success_rate = 0.6611`（`V_persp`），宽 ROI 候选上 `0.6631`（`V_wide_persp`）；其余 1/3 自动回退普通 stretch。
- **斜摆子集预注册规则**（跑 A/B 前写死在 `eval_main_speed_ab2.py`）：B0 输出行几何拟合四边形长边与水平夹角 `|angle| ∈ [15°, 75°]`，且行中心距 GT ≤32px 圈定。命中 **14 个 GT 位置（全部位于 40–100 段）**；280–320 段按此规则命中 **0** 个位置（注：`main_speed_ab2.json` 中 `slanted_280_320` 字段因脚本复用了 40–100 子集列表而数值与 40–100 相同，本报告不引用该字段，280–320 斜摆子集按「样本 0 未测」处理，用 280–320 全量做护栏）。

| 指标 | B0 基线（普通 trim6% stretch） | `use_perspective_crop=True`（`V_persp`） | 差值 | 任务书准入门槛 |
|---|---|---|---|---|
| **斜摆子集配对 Top1**（14 位置，12–13 配对） | **0.9167**（ok 11） | **0.7692**（ok 10） | **-14.75pp** | 提升 ≥ +1.5pp ❌ |
| 斜摆子集全量正确率（分母 14） | 0.7857 | 0.7143 | -7.14pp | — |
| 40–100 全量 raw / 去噪（ab1 批次） | 0.8812 / 0.9319 | 0.8696 / 0.9257 | -1.16pp / -0.62pp | 不掉点（±0.3pp 内）❌ |
| 40–100 全量 raw（ab2 批次 B0 0.8841） | 0.8841 | 0.8696 | -1.45pp | ❌ |
| 280–320 全量 raw | 0.8969 | 0.8866 | -1.03pp | ❌ |
| 40–100 / 280–320 耗时 mean（ab2 批次） | 918.1 / 1188.6 ms | 988.8 / 1233.5 ms | 更慢 | — |

**归因（按任务书要求区分是四边形拟合问题还是分类器分布问题）**：
我们渲染了透视裁剪与普通裁剪的对比图逐张查看（对比图保留在 `outputs/pkg_live/main_perspective_compare.jpg`，可直接打开查看；校正后四边形本身框得很正、牌面方向也正确，四角检测误差小），排除「四边形拟合歪了」为主因。真正原因是**分类器的输入分布校准在「外接框 trim 6% 后直接 stretch 成正方形」的字号/边距比例上**：透视 warp 把倾斜的四边形牌面强行撑满整个 224² 正方形，牌面字被放大、四周留白消失，输入分布偏移导致原本能认对的斜牌反而认错。**这不是继续调 `find_quad` 阈值能解决的，必须采集透视 warp 样本重训/微调分类器后才能使用。** 已按任务书「连续无改善即停止盲调」红线停手，保持 `use_perspective_crop=False` 默认关。

---

## 7. 第 4 步：牌背 / 侧面 / 立起 / 可辨正面小基准与 `withhold_plain_white`

### 7.1 基准构建与标签来源（不瞒报标签来源）

- 现有 `labels_v3`/`labels_v4` 中牌背/立起标签为 0。本轮低成本自动预筛 + 模型逐张裁图核对，得到 **83 个目标**（脚本 `build_readability_bench.py`、标签 `main_readability_labels.jsonl`、裁图 `main_readability_crops/`、候选框元数据 `main_readability_candidates.json`）。
- 标签分布：`side` 18、`back` 16、`unreadable` 10、`occluded_partial` 11、`front` 28（其中 `gt_readable=True` 且给了人工核对牌名的共 **20 个**，即全部正面可读测试分母为 20；另外 8 个 `front` 组 `gt_readable=False`）。`upright_front`（立起正面牌）**预筛得到 0 个样本**。
- 标签字段 `label_source = "ai_visual_review"`（由 AI 模型逐张 ViewImage 看图核对写入，非用户人工标注，也未去改任何现有 GT 文件）。
- 关联口径（防止把邻牌输出算到被拒牌背头上）：对照组按 `gt_label` 中心 45px 内最近模型行；牌背/侧面等目标要求模型行与目标原始候选框满足 IoU≥0.08 或中心距 ≤20px 且面积比 ≥0.45 才算关联到本目标，否则记 `out=None`。

### 7.2 指标总表（`eval_readability.py` → `main_readability_eval.json`）

三种运行模式（同帧分别独立调用 `analyze_frame(fast=False, roi=True)`）：
- `base`：当前默认（`strict_readability=False, withhold_plain_white=False`）；
- `strict`：`strict_readability=True`；
- `ww`：`withhold_plain_white=True`（本轮新增，默认 False）。

| 指标 | 分母 | `base` | `strict` | `ww` |
|---|---:|---|---|---|
| **牌背误认率**（输出具体 34 类牌名比例） | 16 牌背 | 3/16 = **18.75%** | 2/16 = 12.5% | 2/16 = 12.5% |
| 其中：被既有前置过滤（`tile_back`/`not_tile_face`）直接拦截 | 16 牌背 | **13/16 = 81.25%** | 13/16 | 13/16 |
| 其中：漏进 `table` 的牌背中被输出具体牌名的比例 | 3 漏进 `table` 的牌背 | **3/3 = 100%** | — | — |
| **白色侧面误认率** | 18 侧面 | 9/18 = **50.0%**（含白板 6 个） | 6/18 = 33.3% | 5/18 = **27.78%** |
| 其中：侧面漏进 `table` 后被赋予具体牌名的比例 | 9 进 `table` 的侧面 | **9/9 = 100%** | — | — |
| **可辨正面误拒率**（`readable` 正例未输出具体牌名比例） | 20 `gt_readable=True` | **0%**（0/20） | **0%**（0/20） | **0%**（0/20） |
| **可辨正面识别覆盖率** / **输出后 Top1** / **全目标正确率** | 20 已知牌名正例 | **1.0 / 1.0 / 1.0** | **1.0 / 1.0 / 1.0** | **1.0 / 1.0 / 1.0** |
| **立起正面牌识别率** | **0 样本** | **样本不足，未测**（不编数字） | — | — |

（正面 20/20 是小基准上的结果，不外推为全片 100% 准确率。）

### 7.3 `withhold_plain_white` 特征依据与离线端到端验证

- **依据**：18 个侧面里误认「白板」的样本框内拉普拉斯清晰度 `sharpness` 集中在 **34–122**（纯白色侧壁没有边框线和刻字笔画），而全片核对的 **38 个真白板 GT 中 37 个 `sharpness` 在 392–1462**（真白板有清晰外框线）；仅 1 个真白板例外（`t=82.4s`，`sharpness≈52`，运动模糊帧）。阈值取 150（150–250 在样本上效果一致）。
- **机制**：命中时把 `row["tile"]` 从 `"白板"` 改为 `"?"`、记 `candidate_tile="白板"`、`withhold_reason="low_texture_white"`、`readable=False`、`vis_state="side"`。**不删行、位置框不变**：`TableMemory` 源码对 `tile=="?"` 行保留位置跟踪与轨迹保活，只是不拿它当牌名投票；`eval_phase_b` 输出的 `vis` 列表也会过滤 `tile=="?"`。
- **单帧 GT 时刻验证**（`eval_white_withhold.py` → `main_white_withhold_ab.json`）：
  - 40–100（70 帧）：共触发 24 次 withhold，其中压在真白板 GT 上的次数 **`withheld_on_white_gt = 0`**；`ok/wrong/all_rate`（0.8841）完全不变（因 45px 配对统计里 `'?'` 行仍按位置配对）。
  - 280–320（7 帧）：触发 2 次，`withheld_on_white_gt = 0`；`all_rate`（0.9175）不变。
- **离线时序端到端 `eval_phase_b`（同进程同内存 `TableMemory` 模块，`fast=False`）**：

| 缓存段 | 变体 | A+B all | recall | top1 | final_label_accuracy | 白板块行数 base→ww（拦截数） |
|---|---|---|---|---|---|---|
| 40–100 稠密（201 项） | `Base_now` | 0.7635 | 0.8718 | 0.8758 | 0.5683 | 303 → — |
| 40–100 稠密 | `WW_now` | **0.7692**（+0.57pp） | 0.8689（-0.29pp） | **0.8852**（+0.94pp） | **0.5977**（+2.94pp） | 303 → 252（拦 51 次白板判名） |
| 40–100 稀疏（67 项） | `Base_now` | 0.6638 | 0.7778 | 0.8535 | 0.4642 | 99 → — |
| 40–100 稀疏 | `WW_now` | 0.6610（-0.28pp） | 0.7835（+0.57pp） | 0.8436（-0.99pp） | 0.4409 | 99 → 81（拦 18 次） |
| 280–320 留出（45 项） | `Base_now` | 0.8557 | 0.9175 | 0.9326 | 0.6988 | 15 → — |
| 280–320 留出 | `WW_now` | 0.8557（0） | 0.9175 | 0.9326 | 0.6988 | 15 → 6（拦 9 次） |

- **决策**：`withhold_plain_white` 在专用侧面基准上把侧面误认砍掉近一半（50%→27.8%）且不伤可辨正面，但端到端三缓存收益方向不一致（稠密小涨、稀疏微跌、留出持平）。因此保持**默认 `False`**，作为独立可选开关交付给主线/模型 C 评审。如果想在实时启用而不用改代码，目前 `analyze_frame` 需显式传 `withhold_plain_white=True`（`live_server` 尚未接线，红线未动）。

---

## 8. 第 6 步：模型替换/训练评估触发原则与七要素评估

**本轮是否触发换模型/训练**：不触发本机训练。理由：
1. 在精确 GT 时刻、非 fast + 放大 ROI 下，配对 Top1 已达 **0.9355–0.9683**（`B0` 0.9683、全量 raw 正确率 0.884–0.897）；差距主要来自 **fast 帧丢放大 ROI**（280–320 Top1 掉到 0.773）与**实时调度滞后丢帧**，属于可在现有模型上通过调度/ROI 门控收回的收益，而不是模型分类上限已到。
2. 透视校正掉点证明**分类器训练数据分布不含透视 warp 样本**，若未来要攻克斜摆/透视牌，应走「外部 GPU 微调分类器」而非换检测框架。
3. 本机无 GPU/torch，检测 D-FINE OpenVINO CPU 单次 ~236–340ms 已接近 4 核 Haswell 老 CPU 的计算下限（ONNX 输入固定 640² 不可动态缩小 H/W）。

若主线后续批准外部 GPU 微调，七要素预估如下（未经 A/B 验证的部分均标「未验证」）：

1. **模型结构**：① 分类头继续沿用现有 34 类分类模型（`mahjong-cls-ed-s-224.onnx` 对应骨干）做微调，或训练一个轻量辅助「牌面可读/牌背/侧面/白板」二/四分类头叠加在现有特征上（不动 D-FINE 检测框接口）；② 检测侧仅在证实放大 ROI 后仍系统性漏小牌时考虑更大分辨率 D-FINE 变体（如 800/960 输入重导出，未验证）。
2. **所需训练数据**：现有 `outputs/pkg_finetune/`、`labels_v3/v4`（1403 行）与 `labels_v4` 外新增样本。主要缺口：**风牌（东南西北）旋转/侧光/半遮挡样本**、**牌背（含蓝绿色不同材质反光）负样本**、**白色侧面/立牌侧壁负样本**、**透视四点校正后的 warp 样本**（若采用透视裁剪，训练时必须包含等量透视 warp 正样本，否则分布不匹配会重蹈本轮透视掉点覆辙）。本轮新增的 83 个核对目标可作种子验证集，但量太小，需扩标至少数百个牌背/侧面样本。
3. **GPU 训练需求**：本机无 GPU/torch，**必须在外部 GPU 环境训练**。估算（仅为估算，未实测）：34 类 224² 分类骨干微调，在单张 RTX 3090/4090（24GB）上，3–8 万张增强裁剪样本微调 10–20 epoch 约 **0.5–2 小时**量级；若微调检测器（D-FINE-s）则需更长（数十小时量级，未验证）。
4. **CPU ONNX 推理性能预期**：同结构同输入尺寸微调**不增加 CPU 推理耗时**（分类仍 ~4.3–6.3ms/张 OpenVINO，D-FINE 检测仍 ~236–340ms/次 OpenVINO）。若把 D-FINE 输入从 640² 升到 960²，计算量约按像素数平方关系增至 **2.25 倍**（CPU 单次可能接近 500–700ms，未实测，对本机实时性是负面因素）。
5. **预期精度变化**：无训练后 A/B 数据，写**未验证**。区分口径：单帧配对 Top1（当前 0.94–0.97）提升空间小，主要收益预期在单帧全量正确率与端到端锁定率；离线单帧提升不能直接等同于 `eval_phase_b` 端到端提升（本轮已多次出现单帧涨、端到端跌）。
6. **延迟变化**：仅换权重不改结构/输入尺寸时，单帧延迟基本不变（分类 ms/张不变，D-FINE 单次推理不变）。若采用多方向透视校正输入还会增加张量数与推理批次。
7. **依赖与部署成本**：沿用现有 OpenVINO / onnxruntime（opset 需与当前导出一致，导出后用 OpenVINO CPU 编译一遍做兼容验证）；替换 `models/*.onnx` 即可，无需改 Python 依赖或打包体积（模型文件体积不变）。

---

## 9. 第 7 步：实时 1x 复验（`bench_dynamic.py`）、默认等价与回归测试

### 9.1 实时基线 3 次中位数（`bench_main_base_r1/r2/r3.json`，汇总 `main_bench_baseline_summary.json`）

命令：`.venv/Scripts/python.exe -X utf8 outputs/pkg_live/bench_dynamic.py --tag main_base_r{1,2,3} --segments 40:100,280:320 --speed 1.0`（串行逐个跑，未与其它推理并发）。
跑基线时源码哈希：`live_server.py` = `7622a6b73ae4…`、`table_memory.py` = `1bb8b9598f51…`、`vision_auto.py`（本轮版本）= `bb8d15c6…`。三次运行内部 fast/full 帧占比由 1x 调度自动触发（fast 帧占比很低：40–100 段约 6–8 次 / 58–64 次完整帧，280–320 段约 4–6 次 / 39–41 次完整帧），说明多数帧未触发 `fast` 但也因此完整帧单帧 mean 在 500–640ms 量级、结果产出后媒体时间已前进 1.2–1.5s。

| 段 | 指标 | r1 | r2 | r3 | **中位数（min–max）** |
|---|---|---:|---:|---:|---|
| 40–100 | 有效结果率 `result_fps`（次/秒） | 1.050 | 1.050 | 1.033 | **1.050**（1.033–1.050） |
| 40–100 | 媒体滞后 `lag_p50` / `lag_p90` / `lag_max` (s) | 1.22 / 1.87 / 3.33 | 1.20 / 1.83 / 4.14 | 1.25 / 1.97 / 3.94 | **1.22**（1.20–1.25）/ **1.87**（1.83–1.97）/ **3.94**（3.33–4.14） |
| 40–100 | `frame_ms_mean` / `frame_ms_fast` / `frame_ms_full` (ms) | 501 / 266 / 534 | 488 / 258 / 510 | 509 / 292 / 534 | **501**（488–509）/ **266**（258–292）/ **534**（510–534） |
| 40–100 | GT Top1 / GT recall / pred_precision | 0.880 / 0.807 / 0.471 | 0.934 / 0.782 / 0.404 | 0.941 / 0.762 / 0.429 | **0.934**（0.880–0.941）/ **0.782**（0.762–0.807）/ **0.429** |
| 280–320 | 有效结果率 `result_fps` | 1.000 | 1.025 | 1.000 | **1.000**（1.000–1.025） |
| 280–320 | 媒体滞后 `lag_p50` / `lag_p90` / `lag_max` (s) | 1.51 / 2.30 / 4.25 | 1.47 / 2.09 / 3.73 | 1.28 / 1.81 / 4.55 | **1.47**（1.28–1.51）/ **2.09**（1.81–2.30）/ **4.25**（3.73–4.55） |
| 280–320 | `frame_ms_mean` / `frame_ms_fast` / `frame_ms_full` (ms) | 593 / 294 / 638 | 585 / 375 / 611 | 601 / 305 / 631 | **593**（585–601）/ **305**（294–375）/ **631**（611–638） |
| 280–320 | GT Top1 / GT recall / pred_precision | 0.838 / 0.913 / 0.607 | 0.834 / 0.885 / 0.569 | 0.894 / 0.860 / 0.601 | **0.838**（0.834–0.894）/ **0.885**（0.860–0.913）/ **0.601** |

- GT 指标说明：`bench_dynamic` 只在结果 `input_t` 与 GT 时间差 ≤0.45s 时配对（采样命中集合随抖动变化，因此分母 `gt_total` 三次波动 1663–1972 / 524–650，Top1 波动区间较大，必须连同区间和 recall 一起看，不能只挑最高一次）。
- **优选组合实时合并后指标：未测（原因：红线禁止修改 `mahjong/live_server.py`，补丁未应用到生产调度）**。单帧离线收益已在 4.3 节给出；主线合并补丁后建议直接复跑同一 `bench_dynamic.py` 命令对比 `result_fps`、`lag_p50/p90` 与 GT Top1/recall。

### 9.2 默认行为等价性与回归测试

- **默认输出等价**：`verify_default_equiv.py` 用改动前原始备份（或 git HEAD）与当前 `vision_auto.py` 各实例化独立引擎，在 28 个时间戳（20 个 41–98s、8 个 281–319.5s）× `fast=False/True` 共 **56 组调用**对比 `tile`、精确到 2 位小数的 `box` 和 `hand_tiles`：`n_diff = 0, all_identical = true`（`main_default_equiv.json`）。
- **本次新增单测**：`tests/test_perspective_crop.py`（9 例）+ `tests/test_vision_readability.py`（10 例）+ `tests/test_realign_matrix.py`（10 例）合计 **29 passed**。
- **视觉相关既有测试**：`test_vision.py`、`test_vision_filters.py`、`test_quality_keyframe.py`、`test_tile_cls_enhance.py`、`test_roi_fp_gate_v4.py`、`test_cls_rule_v2.py`、`test_cls_rule_v3.py`、`test_tile_vote.py`、`test_det_box_split.py`、`test_probe_model.py` 合计 **91 passed**。
- **全量回归**：`pytest tests --ignore=tests/test_diagnostics.py --ignore=tests/test_hand_analysis.py -q` → **828 passed, 0 failed**（150.77s；当时工作区包含 C 会话更新后的 `table_memory.py` 与 `test_table_memory.py`，一并全部通过）。
- **被单独核对的另外 2 个测试文件**：`tests/test_diagnostics.py` 与 `tests/test_hand_analysis.py` 合计 **2 failed, 31 passed**。用未改动的 `vision_auto.orig.py` 做同样输入直接对照，`orig` 与 `cur` 结果完全相同，证明是**既有测试断言早于当前 `vision_auto` 的 trusted 行送分类/重映射设计**，非本轮引入：
  1. `test_diagnostics.py:251` 断言非 debug 下 trusted 行（`det_conf=0.9`）不含 `class_top3`；实测 `orig` 与 `cur` 的 `_refine_table_rows` 对 trusted 行同样送入 3 方向分类（3 个张量）且都写入 `class_top3`。
  2. `test_hand_analysis.py:291` 断言 `calls["n"] == 2`（假设 trusted 行 0.8 不送桌面分类）；实测 `orig` 与 `cur` 行为完全一致（测试内直接复刻跑通，`orig` 与 `cur` 输出完全相同）。

---

## 10. 请主线合并的补丁清单与给模型 C 的使用建议

### 10.1 补丁 1（首选，已验证可干净应用）：fast 帧按间隔开启中央放大 ROI

- 文件：`outputs/pkg_live/suggested_live_server_fast_roi.patch`（通过 `git apply --check` 且补丁后整文件 `compile()` 语法检查通过；**我未应用到工作区**）。
- 改动位置（基于当前工作区 `mahjong/live_server.py` 行号）：
  1. `live_server.py:3053` `_auto_worker` 的 `roi_now`：去掉对 fast 帧的一刀切 `(not fast)`，改为 `((not fast) or _fast_roi_gap <= 0 or (t - last_roi_t) >= _fast_roi_gap) and (...原有门控条件...)`。间隔 `_fast_roi_gap` 读环境变量 `MAHJONG_FAST_ROI_GAP`（默认 **1.2** 秒；设为 `0` 表示每个 fast 帧都开 ROI；设为很大的值如 `1e9` 即完全恢复旧行为）。
  2. `live_server.py:2612` `_run` 内部：把 `if roi and not fast: last_roi_t = float(t)` 改为 `if roi:`。**这一行必须一起改**，否则 fast 帧开了 ROI 却不更新时间戳，会导致后续 fast 帧满足 `t - last_roi_t >= _fast_roi_gap` 而每一帧都连开 ROI。
- 应用 / 回退命令（由主线决定时机执行）：
  ```bash
  git apply outputs/pkg_live/suggested_live_server_fast_roi.patch     # 应用
  git apply -R outputs/pkg_live/suggested_live_server_fast_roi.patch  # 回退
  ```
- 离线 A/B 证据（详见 4.3 节表格）：默认 `1.2s` 间隔在 280–320 fast 帧上全量 0.701→0.784、Top1 0.773→0.826、recall 0.907→0.949；`MAHJONG_FAST_ROI_GAP=0` 则全量 0.856、Top1 0.893（单帧耗时仍不高于非 fast 完整帧）。实时合并后收益需主线合并后跑 `bench_dynamic.py` 实测（本报告未编实时合并数字）。

### 10.2 可选场景化使用（`vision_auto.py` 内已就绪，默认关）

- **手牌已锁定且偏近景/中景的桌面帧**：可传 `analyze_frame(..., fast=False, skip_hand=True, table_detect_mode="wide_once")`。
  - 收益：40–100 单帧 mean ~365–414ms，全量 0.8957 / 去噪 0.9443 / Top1 0.978（优于非宽 ROI 基线）。
  - 禁忌：280–320 远景小牌场景不要单独用 `wide_once` 替代中央紧凑 ROI（远景全量降到 0.794）。因此建议作为**交替帧/场景化选项**由主线结合 `ROI_GAP` 调度，而不是全局替换。
- **防白侧面误认白板**：`analyze_frame(..., withhold_plain_white=True)`。侧面基准误认 50%→27.8%，正面误拒 0%，E2E 三缓存涨跌不一（见 7.3），由主线/模型 C 权衡是否开启。
- **默认保持关闭的开关**：`cls_cascade`（更慢无收益）、`use_perspective_crop`（斜摆 Top1 大跌，需重训分类器配合）、`strict_readability`（删行伤轨迹保活）、`cluster_duplicates=True` 全局默认化（跨段不稳定）。

### 10.3 给模型 C（`TableMemory`）的接口使用契约

1. **坐标与时间**：`box` 一律原图 1920×1080 xyxy；`TableMemory.update(t, ...)` 的 `t` 一律用**输入帧媒体时间 `input_t`**（不要用推理完成的墙钟时间）。本轮补丁离线模拟严格按媒体时间门控，与 `input_t` 对齐。
2. **位置与牌名解耦**：`TableMemory` 继续拿所有行做位置轨迹与保活；牌名投票采信可参考 `readable` 和 `vis_state` 作**软特征/降权信号**（例如对 `vis_state=='side'` 或 `readable=False` 且 `cls_conf` 不高的行降低牌名投票权重），**不建议直接删行**（已实测删行伤保活掉 recall）。
3. **关于 `'?'`**：`TableMemory` 对 `tile=='?'` 行已有位置保活支持（`table_memory.py` 中明确过滤 `'?'` 做标签投票）。若开启 `withhold_plain_white`，可直接利用这一语义。
4. **注意 `angle_deg` 与 `vis_state` 边界**：默认 `angle_deg=0.0` 是未测倾角的占位；`vis_state` 对蓝色牌背与部分白侧面会误判成 `front`，不要单独依赖 `vis_state` 做硬拒识。

---

## 11. 交付物清单与复现命令

### 11.1 代码与 Patch

| 文件 | 说明 |
|---|---|
| `mahjong/vision_auto.py` | 唯一修改的既有生产模块（新开关默认全关/默认行为兼容） |
| `outputs/pkg_live/main_vision.patch` | `git diff -- mahjong/vision_auto.py` 完整补丁 |
| `mahjong/perspective_crop.py` | 透视四点校正纯函数模块（新增） |
| `tests/test_perspective_crop.py` | 透视模块单测 9 例（新增，通过） |
| `tests/test_vision_readability.py` | 可见性/`wide_once`/`strict_readability`/`cls_cascade`/`withhold_plain_white` 单测 10 例（新增，通过） |
| `outputs/pkg_live/suggested_live_server_fast_roi.patch` | 给主线的 `live_server.py` fast ROI 最小补丁（**未应用**，已通过 `git apply --check` 和语法编译验证） |

### 11.2 评测脚本与原始结果 JSON（均在 `outputs/pkg_live/`）

| 脚本 | 结果文件 | 内容 |
|---|---|---|
| `profile_vision.py` | `main_speed_profile.csv`、`main_speed_profile_summary.json` | 52 个 GT 时刻分项耗时 Profile（纯计时） |
| `eval_main_speed_ab.py` | `main_speed_ab.json` | B0 / cascade / wide / persp 单帧 A/B 与 `quad_success_rate`、`strict` 过滤统计 |
| `eval_main_speed_ab2.py` | `main_speed_ab2.json` | 预注册斜摆子集 A/B 与 `roi_only` 变体 |
| `eval_speed_ab34.py` | `main_speed_ab3.json`、`main_speed_ab4.json` | 不截短宽 ROI 组合与 `skip_hand=True` 控制变量对比的可复现脚本 |
| `eval_main_e2e_ab.py` | `main_e2e_ab.json` | 同进程 `TableMemory` 端到端 `Orig_cache`/`Prod_full`/`Prod_strict` A/B |
| `eval_fast_roi_ab.py` | `main_fast_roi_ab.json` | `fast_roi_never/always/gap1.2` 离线 A/B（直接支撑补丁 1） |
| `eval_white_withhold.py` | `main_white_withhold_ab.json` | `withhold_plain_white` 单帧 + 三缓存端到端 A/B |
| `build_readability_bench.py`、`eval_readability.py` | `main_readability_candidates.json`、`main_readability_labels.jsonl`、`main_readability_crops/`、`main_readability_eval.json` | 83 目标牌背/侧面/正面小基准、混淆矩阵与三模式评测 |
| `verify_default_equiv.py` | `main_default_equiv.json` | 改动前后默认参数 56 组调用 `tile/box/hand` 完全一致验证（临时备份已清理后，脚本自动回退用 `git show HEAD:mahjong/vision_auto.py` 作基线） |
| 可视化对照图 | `main_perspective_compare.jpg`（另含 `main_readability_crops/` 83 张核对裁图） | 透视校正裁剪与普通裁剪的视觉对比，供直接查看为何分类器分布偏移 |
| `bench_dynamic.py` | `bench_main_base_r1/r2/r3.json`、`main_bench_baseline_summary.json` | 1x 实时基线 3 次原始结果与中位数/区间汇总 |
| （探针存档） | `main_speed_microbench.json` | 单次预处理/后处理与后端微探针原始数据 |

### 11.3 一键复现命令示例

```bash
# 单测与视觉回归
.venv/Scripts/python.exe -X utf8 -m pytest tests/test_vision_readability.py tests/test_perspective_crop.py -q

# 离线确定性 A/B（串行单跑，勿并发）
.venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_fast_roi_ab.py
.venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_white_withhold.py
.venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_readability.py

# 实时 1x 基线（主线合并补丁后对比用，约每轮 100s 播放墙钟）
.venv/Scripts/python.exe -X utf8 outputs/pkg_live/bench_dynamic.py --tag after_fast_roi_r1 --segments 40:100,280:320 --speed 1.0
```
