# RT 第 1340 轮：小目标高分辨率检测实验（切片检测）——结论：门禁未过，不接入

- 日期：2026-12-30（本轮阶段①②④⑤ 完成落盘；阶段③ 因门禁未过按任务条件不执行，留档说明）
- 结论一句话：**离线四臂门禁未过（切片臂 Recall 增益 +0.92pp < 5pp 门槛，耗时 3.57×A > 2×A 门槛），MAHJONG_SLICE_DETECT 候选不建，不接线，不进真机。**
- 视图层补丁状态不变：墓碑/稳定器/R14/MISS_DECAY 全部保持默认关；本轮未改任何 `mahjong/` 源码（无 diff），TableMemory 零改动。

## 1. 前提与动机（主线已核对，此处仅复述口径）

- 检测 ONNX 输入固定 640×640；生产 wide_once 宽 ROI 实测 `(269, 205, 1670, 686)`（1401×481），35×20px 的牌 letterbox 进 640 画布约 ~12×7px。
- blink 归因（`outputs/handoff_1340/MAIN/blink_attribution.json`）：真机 3 趟 693 次 blink 中 84.3% 是纯检测漏检（pure_miss）。
- 本轮假设：宽 ROI 切片放大（提高有效 DPI）能降低漏检 → 降低 blink。

## 2. 阶段① 离线四臂检测基准（`det_slice_ab.py` → `det_slice_ab.json`）

口径：`麻将素材1.mp4` 60–100s 内 `labels_v4.jsonl` 全量桌面快照（`gt_snapshots()` 同款判定：有"我手牌"行 + "中间出牌区"≥4 行）39 帧、327 行 GT；45px 一对一贪心匹配（生产同款 `MATCH_PX=45`）；`DETECT_CONF=0.1`（生产同款）；后端 OpenVINO CPU（生产预设 `maybe_install_cpu_speedup` 同款）；解码一次缓存帧，四臂共用同一批帧。**不经过追踪层，纯检测层。**

切片几何：B = 宽 ROI 2×2 切片（每片 ~833×286px，重叠 18%）；C = 3×2（每片 ~527×286px）；合并去重 = 同牌名中心距 ≤40px 保高置信。

| 臂 | 几何 | Recall45 | Precision45 | PairTop1 | CPU ms/帧 | 均值耗时倍数 vs A |
|---|---|---|---|---|---|---|
| A wide640（现行） | 1401×481 → 640 一次 | **0.9572** | 0.2827 | 0.6965 | 234.7 | 1.00× |
| B slice2x2 | 2×2 重叠切片 | 0.9664（+0.92pp） | 0.2399 | 0.6203 | 837.7 | **3.57×** |
| C slice3x2 | 3×2 重叠切片 | 0.9511（−0.61pp） | 0.2338 | 0.6399 | 1226.6 | **5.23×** |
| D central（现行中央 ROI） | 1018×410 → 640 一次 | 0.9572 | 0.3710 | 0.6709 | 214.8 | 0.92× |

## 3. 门禁判定（任务口径：B/C 的 Recall 提升 >5pp 且 ms/帧 ≤2×A）

```
B_slice2x2: d_recall_pp=+0.92 （< 5pp，FAIL）  ms_ratio=3.569（> 2.0，FAIL）→ 门禁不过
C_slice3x2: d_recall_pp=-0.61（< 5pp，FAIL）  ms_ratio=5.226（> 2.0，FAIL）→ 门禁不过
chosen: None
```

**两项指标全挂**：切片没有换来召回，代价却是 3.6–5.2 倍 CPU。

## 4. 为什么切片无效——漏检画像（`armA_missed_rows.json`）

对 A 臂逐行画像（修正过 ROI 偏移 bug 后的口径）：

- A 臂 327 行 GT：**纯漏检（45px 内无任何框）只有 14 行（4.3%）**；错标（匹配到框但牌名错）95 行（29.1%）。
- 14 行漏检集中在运动模糊帧：86.1s 一帧占 9 行（相机快速平移），67.4s 占 3 行。非系统性的小目标分辨率问题。
- 切片提高的是有效分辨率 → 治的是"框不出来"；但 GT 帧上现行 wide640 的框检出率已 95.7%，瓶颈错标（牌名错，29%）是分类问题，切片不解决，反而因切片边界切断牌体引入新风险。

推论：真机上 84% pure_miss blink 与 GT 静态帧 95.7% 检出并不矛盾——真机 blink 发生在 fast/非 GT 时刻的运动模糊帧（86.1s 型），切片对运动模糊同样无效（B 臂 86.1s 帧漏检未减少）。

## 5. 阶段②③ 留档：候选不建、真机不跑

- 阶段②：按任务条件（门禁过才建），**不写 MAHJONG_SLICE_DETECT**——`mahjong/` 无任何改动（`git status` 干净），flags.py 未登记，守卫白名单未动。
- 阶段③：无 SLICE 臂可跑，真机 2 臂 4 趟不执行。真机 blink 门禁基线（生产 rel_r12 臂，`blink_attribution.json`）：blinks/min ≈ 115/0.7min、95、101 量级，供后续轮次参考。

## 6. 阶段④ 全量 pytest

```
pytest tests/ -q --basetemp=/tmp/rt1340_full
1629 passed, 3 skipped in 175.70s (0:02:55)   # 0 failed
```

## 7. 与离线口径差异说明

- 离线基准用 GT 快照精确时刻（静态帧、无追踪层、无 motion 补偿）；真机 blink 口径是 tid 消失≥0.45s 又出现（含追踪层与视图层）。两者不可直接比，但本轮结论（切片无召回收益）在检测层已成立，无需到追踪层验证。
- P45 偏低（0.23–0.37）是 GT 快照只标"中间出牌区"而检测臂输出覆盖整宽 ROI（含副露带）所致，四臂同口径不影响横向对比。

## 8. 产物清单

| 文件 | 说明 |
|---|---|
| `outputs/handoff_1340/RT/det_slice_ab.py` | 四臂基准脚本（可复跑） |
| `outputs/handoff_1340/RT/det_slice_ab.json` | 四臂结果 + 门禁判定 |
| `outputs/handoff_1340/RT/armA_missed_rows.json` | A 臂漏检/错标逐行画像 |
| `outputs/handoff_1340/MAIN/blink_attribution.json` | 主线已有：真机 blink 归因（84.3% pure_miss） |

纪律执行：禁 git 写（未写）；未读 cache_dyn_280_320.pkl；未用 os._exit；无源码改动。
