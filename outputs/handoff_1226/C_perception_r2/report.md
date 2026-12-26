# C_perc_r2 报告 — 开放集"非麻将拒绝门"（tile_gate）

代号 C_perc_r2。范围：新增 `mahjong/tile_gate.py` + `mahjong/tile_gate_model.json`、`tests/test_tile_gate.py`，
`mahjong/vision_auto.py` 仅新增开关调用与接入点（完整保留 `_ort_providers()` 与上一轮 C2 候选）。
未改 live_server.py / table_memory.py / glasses*.py / config / 模型权重。

## 一、结论（先说）

1. **门已实现并接入，但默认关闭（`MAHJONG_TILE_GATE=0`），未达双口径验收门槛。**
2. 根因是**清洁非牌标签太少**：用户确证的非牌样本只有 9 张（学习库 `table_hide`），其余负样本是"缓存里没和 GT 对上的框"，其中掺了大量**未标注的真牌**（labels_v4 稀疏，只 104 个时刻）。这让门在"真牌 vs 非牌"上分不开：行级 AUC 仅 **0.68**。
3. **有意思的正向机制**：在**稀疏**口径上门大涨（thr=0.3：P +17.9pp、R +19.3pp、Top1 +11.3pp）——删掉 FP 行反而让真牌被账本认出来（FP 污染身份）。但在**稠密**口径，门自身的真牌误拒把收益抵消并反噬召回（thr=0.3：R −3.4pp；thr=0.4：R −6.7pp），**违反"R 不跌>0.3pp"**。
4. 所以按纪律判**未达门槛、默认关**，如实报告，不硬开。

## 二、数据集（Task 1）

- 特征：`[face_fraction, aspect, sharpness, brightness, contrast]`（5 维，全部是 `analyze_frame` 行里已有字段，运行时零额外推理）。
- 正样本：稠密缓存 `cache_dyn_40_100_s3_v5.pkl` 里与 labels_v4 桌面/副露 GT **45px 匹配**的检测框（真实牌框）。
- 负样本：① 同缓存里在 GT 覆盖时刻**不与任何 GT 匹配**的框（伪负，含噪声）；② 学习库 `table_hide` 的 9 张确证非牌裁剪。
- 规模：正 977、伪负 509、确证负 9，共 1495；按时间 2 折（t<72 / t≥72）防泄漏。
- **重要修正（防数据泄漏）**：第一版用 GT 中心±规范尺寸**合成正样本框**，导致所有正样本 aspect 恒为 2.17、face_fraction 被合成分布绑架——这是合成框造成的假信号，运行时真实检测框对不上。已改为**正负样本都用真实缓存检测框**，消除该泄漏。
- 试过分类器 34 维 softmax 嵌入：`embed-only` AUC 仅 **0.56**，且把整体稀释到 0.58；**弃用 softmax，仅用手工特征**（诚实记录：骨干概率向量对"是不是牌"几乎无判别力，因为闭集 softmax 对非牌也会输出高置信）。

## 三、门模型与交叉验证（Task 2）

`gate_cv.json`（numpy 手写 L2 逻辑回归，2 折 OOF）：
- **OOF AUC = 0.666**（fold0 0.834 / fold1 0.625；fold1 样本多且噪声重）。
- 召回≥98% 最佳阈值 thr=0.12：非牌拦截率仅 **8.5%**。
- 各阈值（OOF）：

| 阈值 | 真牌召回 | 真牌误拒数 | 非牌拦截率 |
|---|---|---|---|
| 0.3 | 0.929 | 69 | 0.149 |
| 0.4 | 0.897 | 101 | 0.249 |
| 0.5 | 0.860 | 137 | 0.396 |

## 四、感知层行级 A/B（Task 4A）

`perc_ab.json`（稠密缓存检测行，977 真牌行 / 509 非牌行，行级 AUC 0.683）：

| 阈值 | 真牌保留率 | broken(真牌误拒) | 拦截非牌数 | 非牌拦截率 |
|---|---|---|---|---|
| 0.12 | 0.999 | 1 | 6 | 0.012 |
| 0.3 | 0.988 | 12 | 96 | 0.189 |
| 0.4 | 0.952 | 47 | 132 | 0.259 |
| 0.5 | 0.910 | 88 | 162 | 0.318 |

注：此处"非牌"含未标注真牌，故拦截数偏乐观；对 9 张确证非牌分离度很高（`face_fraction` 单特征 AUC 0.918）。

## 五、账本双口径 A/B（Task 4B，验收关键）

`ledger_ab.json`（生产同参 TableMemory 回放 + `L.eval_frames`，seg 40–100；门在喂给记忆前丢整行）。基线复现已知 v5 稠密 P0.7339/R0.8012/Top1 0.9291、稀疏 P0.5544/R0.4985/Top1 0.7951，说明未受 B_stab 改动影响。

**稠密**（基线 P0.7339 R0.8012 Top1 0.9291）：

| thr | P | R | Top1 | FP删除 | broken |
|---|---|---|---|---|---|
| 0.12 | −2.0pp | −2.1pp | −2.2pp | −7 | 7 |
| 0.3 | +4.6pp | **−3.4pp** | −1.0pp | 24 | 11 |
| 0.4 | +9.1pp | **−6.7pp** | +0.5pp | 44 | 22 |

**稀疏**（基线 P0.5544 R0.4985 Top1 0.7951）：

| thr | P | R | Top1 | FP删除 | broken |
|---|---|---|---|---|---|
| 0.12 | +1.4pp | 0.0 | +1.2pp | 7 | 0 |
| 0.3 | +17.9pp | **+19.3pp** | +11.3pp | 49 | −63 |
| 0.4 | +13.3pp | +12.5pp | +8.0pp | 38 | −41 |

判定：要求"稠密与稀疏 P 都涨(或不降) 且 R 不跌>0.3pp"。稠密在任何能涨 P 的阈值下 R 都跌 ≥3.4pp → **不通过**。

## 六、接入与验证（Task 3 / 4D）

- 接入点：`vision_auto.analyze_frame` 在白块/幽灵白板防误之后、严格可读性分流之前，`if _tile_gate_enabled(): table_rows, rej = _apply_tile_gate(table_rows)`；丢弃数记入 `rejected["tile_gate"]`，保留行写 `tile_gate_p`。只丢整行，不改任何保留行的 tile/conf/box。
- 开关：`MAHJONG_TILE_GATE`（默认 0）；阈值 `MAHJONG_TILE_GATE_THR` 覆盖模型内置（当前 0.12）。
- 降级：`tile_gate.load()` 找不到/坏 json → 返回 None → 门自动禁用、不报错。
- GPU 冒烟（`gpu_smoke.py`，safe_lock）：分类器 providers `['CUDAExecutionProvider','CPUExecutionProvider']`；门开(thr0.4) 3 帧 table 行 23→22、保留行全带 `tile_gate_p`。**GPU 红线守住**（无 DirectML，`_ort_providers()` 原样保留）。
- 单测 `tests/test_tile_gate.py`：**10 passed**（默认关、缺模型降级、分数单调+阈值边界、丢低分+写分数、env 阈值覆盖、`_apply_tile_gate` 有/无模型、providers 无 DML + cpu 覆盖、随包模型加载）。
- 回归：`test_vision / filters / readability / probe_model / tile_gate` 合计 **61 passed**（门默认关，行为不变）。

## 七、耗时增量

门只读行内已有字段做 5 维点积+sigmoid，**无额外模型推理、无解码**，每行 <微秒级，可忽略。

## 八、局限与后续

- **瓶颈是标签质量不是思路**：确证非牌样本仅 9 张；伪负掺未标注真牌把 AUC 压到 0.666。要 ship 需**扩充干净非牌集**（用户多忽略几类：白色牌墙侧面、立牌侧边、手、骰子盘、筹码堆），或用 `data/learning` 长期积累。
- 稀疏大涨、稠密掉召回，说明该门适合"FP 主导"的低帧率场景；稠密高帧率下真牌被误拒的代价盖过收益。
- 未做 1x 真实 `__auto_worker` A/B（Task 4C，时间+锁考虑）；离线双口径已足够判定门槛不达标。
- 与 B_stab 隔离：本会话期间 `live_server.py` sha 由 `F60B145B…` 变为 `D593CEDB…`（B_stab 在改 `_auto_worker`）。但我的账本基线复现了已知 v5 数字，`_drop_stale_occluded_history`/`_filter_hand_band_history` 未变，评测不受影响。`vision_auto.py` 改后 sha `5B6ADC45…`。

## 九、交付物（本目录）

`dataset.npz`、`dataset_audit.json`、`model_gate.json`（同步发布到 `mahjong/tile_gate_model.json`）、`gate_cv.json`、`perc_ab.json`、`ledger_ab.json`、脚本 `build_dataset.py / train_gate.py / ledger_ab.py / perc_ab.py / gpu_smoke.py / diag_feats.py`、`vision_auto.py.bak_before`。

## 200 字摘要

C_perc_r2 做了开放集"非牌拒绝门"：5 个行内特征(face_fraction/aspect/sharpness/brightness/contrast)的 L2 逻辑回归，接在 analyze_frame 非牌面过滤后，`MAHJONG_TILE_GATE` 默认关，缺模型自动禁用，零额外推理。诚实结论：**未达门槛、默认关**。根因是确证非牌样本只有 9 张、伪负掺未标注真牌→行级 AUC 仅 0.68。账本双口径：稀疏 thr0.3 P+17.9/R+19.3(删FP去污染反而涨召回)，但稠密同阈值 R−3.4pp、thr0.4 R−6.7pp，违反"R 不跌>0.3pp"。已修合成框泄漏、弃用无判别力的34维softmax。10 单测+61 回归通过，GPU 红线(CUDA、无DML)守住。后续需扩干净非牌集再评估。
