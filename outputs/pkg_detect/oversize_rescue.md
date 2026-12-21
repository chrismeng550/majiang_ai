# 检测召回第 1 步：手牌带上方 oversize 合并框回收（推理侧）

> 承接 `threshold_experiment.md`：阈值放宽到 0.10 后配对 285/294（漏 9）。
> 其中 f0061 5条、f0064 5条+白板 这 3 条是“手牌拿得高”：手牌中心 y 高过 `HAND_ZONE_Y`（0.67h）
> 进不了手牌候选，框面积又超过 `TABLE_MAX_AREA_FRAC`（1.2% 画面）被桌面牌规则当 oversize 拒掉——两边都不认。

## 1. 改动（`mahjong/vision_auto.py`）

- 新增常量：
  - `HAND_OVERSIZE_SLACK = 0.08`：手牌带上方多少画面高度内，oversize 框按手牌回收；
  - `HAND_OVERSIZE_MAX_W = 2.4`：回收框宽度上限（× 手牌中位宽），再宽按牌墙/三张以上不救。
- 新增 `GlassesVision._rescue_hand_oversize(frame, dets, hand_rows, allowed) -> (rows, ids)`，
  在 `analyze_frame` 里 `_repair_hand_rows` 之后调用；回收的行按 x 并入手牌行，`repaired += n`；
  被回收的 `det_id` 在桌面牌循环里跳过（`det_diag` 记 `status=hand, reject_reason=oversize_hand_rescued`）。
- 回收条件（全部满足）：
  1. 面积 > `TABLE_MAX_AREA_FRAC`（本来会被桌面牌拒掉）；
  2. 框底 y2 >= `HAND_ZONE_Y*h`，或中心 y >= `HAND_ZONE_Y*h - HAND_OVERSIZE_SLACK*h`；
  3. `0.10h <= 高 <= 0.25h`（手牌高度范围）；
  4. 宽 <= 2.0 × 高（扁平宽框是横放的副露/桌面牌，不回收）；
  5. 宽 <= `HAND_OVERSIZE_MAX_W` × 手牌中位宽；
  6. 检测置信度 >= `HAND_MIN_CONF`（0.10）；
  7. 框中心不在已识别手牌框内、且与手牌框 IoU < 0.5（避免重复回收，见第 3 节）。
- 拆分：宽 > `HAND_SPLIT_RATIO`（1.55）× 手牌中位宽 → 等宽拆 2 张分别分类；
  任一子框置信度 < `HAND_SPLIT_MIN`（0.35）则整框不回收（宁缺毋滥）。
  回收行带 `repaired="oversize"`、`model_tile`（检测原标签）。

## 2. 实测结果

生产口径（`outputs/pkg_detect/eval_frames.py --frames all`，`debug=False`，即线上路径），59 帧 / 294 条：

| 指标 | 改前（dda399a） | 改后 | 变化 |
|---|---:|---:|---:|
| 配对 matched | 285 | **288** | +3 |
| 漏检 missed | 9 | **6** | -3 |
| 认对 correct | 285 | **288** | +3 |
| 单帧 Top1 | 96.9% | **98.0%** | +1.1pp |
| 错判（配上了但牌名错） | 0 | **0** | 0 |
| 耗时 | 1.19 s/帧 | 1.13 s/帧 | 不变 |

找回：f0061 5条、f0064 5条 + 白板（3 条），0 条丢失。

59 帧 × 5 偏移 dump + 跨帧投票复算（`dump_rescue_off-500_-250_0_250_500.jsonl`、`temporal_vote_rescue/report.md`）：

| 口径 | 改前（lowconf） | 改后（rescue） |
|---|---:|---:|
| V0 单帧（生产口径，offset=0） | 285/294 = 96.9% | **288/294 = 98.0%** |
| 接入后：桌面记忆票数 + 手牌 TileVoter | 278/294 = 94.6% | 281/294 = 95.6%（gain 0 / loss 7，与改前相同） |
| TileVoter 全量 5 帧 | 283/294 = 96.3% | 286/294 = 97.3% |

投票仍是净 -7（训练集内过拟合探针 + 混帧投票的已知现象，见 `threshold_experiment.md`），本次改动不改变投票结论。

**干净留出 fold0**（`MAHJONG_CLS_MODEL=models/mahjong-cls-ed-s-224-probe-trainfold.onnx`，探针只用 fold1-3 训练）：

| 指标 | 改前 | 改后 |
|---|---:|---:|
| 配对 | 42 | **43** |
| 漏检 | 1 | **0** |
| 认对 | 40/43 = 93.0% | **41/43 = 95.3%** |
| 错判 | 2 | 2（f0292 南风→西风、f0299 南风→4筒，均为南风混淆，与本次改动无关） |

f0061 本身在 fold0，所以留出集上也能看到 +1。

## 3. 踩坑：重复回收导致手牌行翻倍

第一版没排除“已经在手牌结果里”的框：f0039 的手牌单张就有 140×195 像素（> 1.2% 画面面积），
中心又刚好过 0.67h，已经被手牌候选收进去；回收逻辑再收一遍 → 手牌行 7 → 14 行。
重复行用的是另一套裁剪（`trim_x=0.06, pad_y=0.06`，无 TTA），牌名和原行不一致，
在 45px 最近邻配对里抢占标注 → 凭空多出 2 条 WRONG（f0302 2万→南风、f0303 7条→东风）。
修复：回收前用 `_box_in_known(中心落在已识别手牌框内)` 或 `IoU >= 0.5` 跳过，WRONG 清零、手牌行数恢复。

## 4. 剩余 6 条漏检（配对天花板 98.0%）

| frame | tile | zone | 情况 | 能否推理侧修 |
|---|---|---|---|---|
| f0039 | 8万、2万、1筒 | 我手牌 | 手牌右缘被手指遮挡，3 张挤成一个 205×193 框（分类 8万 0.98），1筒 完全无检测框 | 难（遮挡 + 检测器只给 1 框） |
| f0185 | 西风 | 中间出牌区 | 北风+西风被合成一个 169×63 框（分类 北风 0.996，框中心偏左 47px） | 难（检测器合并框） |
| f0302 | 4万 | 下家副露带 | 4万+3万 斜叠，合成 143×71 框（分类 3万 0.99） | 难（检测器合并框） |
| f0303 | 4条 | 我副露带 | 3条+4条 合成 218×82 框（分类 3条 0.996） | 难（检测器合并框） |

## 5. 副露带 ROI 试验（阴性，不接入）

针对第 4 节“检测器合并框”试了局部放大检测（把副露带裁出来再送 `_detect`，等效放大 1.9~2.9 倍）：

- f0302 下家副露带本来就在现有 `TABLE_ROI=(0.27,0.20,0.80,0.58)` 内，ROI 检测仍然输出合并框 143×71；
- f0303 我副露带（y≈0.59，在现有 ROI 下沿 0.58 之外）分别裁 1050×150、330×135 两档检测，
  输出 218×82 / 330×108 合并框，3条/4条 仍未分开；
- f0185 裁 230×100 检测，仍只有 150×64 的合并框。

结论：这几条是检测器本身把相邻/重叠的牌并成一个框，ROI 放大拿不到单张框；
要解决需 D-FINE 微调（`outputs/pkg_detect/det_yolo/` 59 帧已备好，需 GPU）或旋转框/后处理拆分，本轮不接入副露带 ROI。

## 6. 复现

```bash
# 生产口径 59 帧单帧评测
.venv/Scripts/python.exe -X utf8 outputs/pkg_detect/eval_frames.py --frames all
# 留出 fold0
MAHJONG_CLS_MODEL=models/mahjong-cls-ed-s-224-probe-trainfold.onnx \
  .venv/Scripts/python.exe -X utf8 outputs/pkg_detect/eval_frames.py --frames <fold0 的 15 帧>
# 单元测试（新增 4 例在 tests/test_vision_filters.py）
.venv/Scripts/python.exe -X utf8 -m pytest -q tests/test_vision_filters.py
```
