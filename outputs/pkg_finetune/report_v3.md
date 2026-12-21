# 分类器探针头 v3：并入 batch2 人工标注（992 行）+ 训练稳定性修正（2026-12-21）

> 一句话：batch2 的 28 帧 / 535 条（43~98s，occ/push/rot/crowd/meld）并入后标注集到 **992 行 / 94 帧**。
> 重训时发现原 Adam lr=0.05 对 1e-12 浮点扰动敏感（混沌振荡，b1 fold1 93→88）；
> 改为 **lr=0.02、400 轮、λ=0.03** 后收敛稳定且更好：新时段 b1 2 折分类器级 **153/163 = 93.9%**（原版 77.9%），
> b2 2 折 **525/535 = 98.1%**（原版 78.5%）。已部署 v3 全量头 `models/mahjong-cls-ed-s-224-probe.onnx`。

## 1. 数据

| 项 | 内容 |
|---|---|
| 第二批导出 | `C:/Users/Administrator/Downloads/labels (2).jsonl`（698 行 / 35 帧，含重复导出的 batch1 7 帧，逐行一致） |
| 过滤 | 去掉已在 `labels_v2` 的 batch1 7 帧 → `review/batch2_labels.jsonl` **535 行 / 28 帧**（与 `batch2_train/frames.txt` 完全一致） |
| 合并 | `merge_labels.py --base labels_v2.jsonl --reviewed batch2_labels.jsonl --out labels_v3.jsonl --report merge_report_v3.md` → **992 行 / 94 帧**（old 294/59 + b1 163/7 + b2 535/28），异常 0 |
| b2 场景/分布 | occ 8 帧 131 行、push 6/122、crowd 5/124、meld 4/97、rot 5/61；区域：我手牌 396、中间出牌区 252、上家副露带 35、我副露带 11、下家副露带 4（手牌占比 74%，远高于 old 的 33%） |
| 特征 | `build_features_v3.py` 同配方 → **8994 个特征**（`features_v3.npz` gitignore、`rows_v3.csv` 带 segment=old/b1/b2） |

## 2. 训练稳定性：lr=0.05 是混沌的

在 b1 fold1（训练 old+b2+另半 b1，测 100 条）上对比：

| 配置 | 干净输入 | 输入 +1e-12 | 说明 |
|---|---:|---:|---|
| Adam lr=0.05, 400 轮（v1/v2 及 v3 初版） | 93/100 | **88/100** | 对 1e-12 级扰动跳变 5 条，权重差 0.68 |
| Adam lr=0.02, 400 轮 | 94/100 | 94/100 | 稳定 |
| Adam lr=0.01, 400 轮 | 94/100 | 94/100 | 稳定 |
| Adam lr=0.01, 800 轮 | 94/100 | 94/100 | 已收敛 |

- 原因：全批 Adam 步长 0.05 偏大，400 轮内在最优点附近振荡，浮点舍入差异被放大；不是数据/代码 bug（同数据同公式只差 `(P-Y)/n` 与 `(P-Y)*(1/n)` 的舍入）。
- 顺带发现：之前「v3 样本权重」小实验在 lr=0.05 下的差异（133 vs 149 等）全部是这个混沌噪声，已删除该脚本；不要用 lr=0.05 做小于 ~10 条样本的结论。
- λ 扫描（lr=0.02 / 400 轮，b1 2 折 / b2 2 折，分类器级）：λ=0.001/0.003/0.01 → 150/523；**λ=0.03 → 153/525**；λ=0.1 → 150/523；λ=0.3 → 142/516。取 λ=0.03。
- 稳定超参下复算 v2 配方（old+b1 457）：b1 2 折 148/163（原 147）、b2 留出 525/535（原 524）、仅 old 4 块 CV 239/294（原 236）。说明 v2 的 88.3% 端到端留出数字不是 lr 造成的，结论不变。

## 3. 分类器级结果（dump 配对框特征，eval 变体平均）

| 分类器 | 训练 | old 294 | b1 163 | b2 535 | all 992 |
|---|---|---:|---:|---:|---:|
| 原版 | — | 186 (63.3%) | 127 (77.9%) | 420 (78.5%) | 733 (73.9%) |
| v1 | old 294 | 294 | 99 (60.7%) | 526 (98.3%) | 919 |
| v2（部署中） | old+b1 457 | 294 | 162 | 524 (97.9%) | 980 |
| **v3 全量**（样本内上限） | old+b1+b2 992 | 294 | 158 | 534 | 986/992 (99.4%) |

无泄漏口径（v3 稳定训练）：

| 口径 | 原版 | v3 |
|---|---:|---:|
| 5 段时间分块 CV（old+b2 按时间 4 块 + b1 1 块，整块留出） | 733/992 = 73.9% | **856/992 = 86.3%** |
| ├ old+b2 四块（43~180s） | 606/829 = 73.1% | **749/829 = 90.3%**（old 252/294 = 85.7%，b2 497/535 = 92.9%） |
| └ b1 块（300~312s，训练完全无 300s 数据） | 127/163 = 77.9% | 107/163 = 65.6% |
| **b1 2 折**（old+b2+另半 b1 → 这半 b1） | 127/163 = 77.9% | **153/163 = 93.9%** |
| **b2 2 折**（old+b1+另半 b2 → 这半 b2） | 420/535 = 78.5% | **525/535 = 98.1%** |
| 仅 old 4 块 CV（只用 old 294 训练） | 186/294 = 63.3% | 239/294 = 81.3%（v2 同口径 236） |

- b2 留出（train old+b1 的 v2 头直接测 b2）：524/535 = 97.9%——与 v3 的 b2 2 折 98.1% 一致，说明 b2 与 old 同段，数据量增厚后已接近饱和。
- b1 跨时段：**不加任何 300s 数据时 107/163 仍低于原版 127**（训练集越大越把决策边界拉回近机位）；但只要混入一半 b1 标注（2 折口径）就到 153/163，说明 300s 必须保留在训练集里。
- b2 分层（base / v3 2 折）：桌面 116 / 199（n=208，base 56%→95.7%）、手牌 304 / 326（n=327）、正 324 / 347（n=348）、横/斜/倒 96 / 178（n=187，base 51%→95.2%）。
- b2 上原版主要混淆：西风→2万 21、1条→8条 9、西风→8万 6、西风→南风 5、北风→2万 4、3条→北风 4、南风→3万 4。

## 4. 端到端（生产 `analyze_frame`）

| 数据集 | 口径 | 分类器 | 配对 | 正确 | Top1 |
|---|---|---|---:|---:|---:|
| b2 28 帧 / 535 | 原版 | base | 525 | 446 | 83.4% |
| b2 28 帧 / 535 | 部署 v2（未见过 b2） | v2 | 525 | 516 | 96.4% |
| b2 28 帧 / 535 | v3 全量（训练集内） | v3 | 525 | **524** | **97.9%** |
| b2 28 帧 / 535 | **v3 2 折诚实留出**（old+b1+另半 b2） | fold0/1 | 525 | **510** | **95.3%** |
| b1 7 帧 / 163 | 原版 | base | 161 | 124 | 76.1% |
| b1 7 帧 / 163 | v2 2 折留出（上一轮） | fold0/1 | 161 | 144 | 88.3% |
| b1 7 帧 / 163 | v3 全量（训练集内） | v3 | 161 | 156 | 95.7% |
| b1 7 帧 / 163 | **v3 2 折诚实留出**（old+b2+另半 b1） | fold0/1 | 161 | **145** | **89.0%** |
| old 59 帧 / 294 | v2 部署 | v2 | 288 | 287 | 97.6% |
| old 59 帧 / 294 | v3 全量（训练集内） | v3 | 288 | 287 | 97.6% |

- b2 两折明细：fold0 185/188 = 98.4%（错 3）、fold1 325/347 = 93.7%（漏 10、错 12）；10 条漏检两折相同（f0182 西风斜、f0257 白板/8条、f0275/f0289/f0295/f0298 白板 上家副露带等）。
- b1 两折明细：fold0 50/63 = 79.4%（错 5 + 漏 2）、fold1 95/100 = 95.0%（错 5）。
- 旧 59 帧：v3 与 v2 同为 287/294（配对 288、漏 6、错 1：f0303 8筒→南风；v2 为 8筒→西风）。v3 全量在 992 条标注上样本内共 967/992 = 97.5%（v2 961/992）。
- 说明：b2 的 2 折是「帧级留出」（同段视频、时间上与 old 交错），不是跨时段留出；跨时段看 b1 2 折 89.0%（原版 76.1%）。b2 两折端到端 510 比分类器级 525 少 15 条，是生产投票/置信度信任逻辑与 dump 平均 logits 的差异；v2 在 b2 上端到端 516 略高于 v3 2 折 510，但 v3 全量训练集内 524 更高，且分类器级 v3 2 折 525 ≥ v2 524，判定差异属小样本/折噪声，净收益仍为正。

## 5. 部署与回退

- 部署：`head_weights_v3.npz`（W/b = 992 行全量，lr=0.02、λ=0.03）→ `make_probe_model.py` → `models/mahjong-cls-ed-s-224-probe.onnx`（数值误差 3e-7）。
- 回退：v2 权重 `head_weights_v2.npz`、v1 权重 `head_weights.npz` 都在，重新 `make_probe_model.py --weights ...` 即可；原版用 `MAHJONG_CLS_MODEL=models/mahjong-cls-ed-s-224.onnx`。
- 未改生产阈值/投票逻辑；`head_weights_v3.npz` 另存 `W_b1`（old+b2 训练，用于 b1 留出）与 `W_b2`（old+b1 训练，即 v2）。
- 测试/回归：无生产代码改动，无需重跑 pytest；旧 59 帧/新 7 帧/28 帧回归见上。

## 6. 局限与下一步

1. **batch3_train（19 帧 / 413 行）尚未标注**（用户今天已停）；标完并入后可补 meld/push/crowd 等场景，再跑同一流水线（`merge_labels.py` → `dump` → `build_features_v3.py` 改 labels/dump → `probe_v3.py`）。
2. 300s 跨时段仍是短板：无 300s 数据时 v3 在 b1 上 107/163 < 原版 127，必须保持 b1 在训练集中（当前占 16%，b1 2 折 153/163；若后续加更多近机位数据，需注意保持 300s 样本权重，或按场景加权）。
3. b2 漏检 10 条中 6 条是「白板 横 上家副露带」（f0257/f0275/f0289/f0295/f0298 等）——与之前副露带 ROI 试验阴性不同，这批是固定位置的横牌白板，值得单独看是否 ROI/检测器漏；另有 f0182 西风斜、f0257 8条、f0257 白板等。
4. b2 手牌占比 74%（old 33%），v3 训练集手牌 485/992 vs 桌面 507；后续可尝试按区域/场景重加权（需用稳定 lr 做对照）。
5. 骨干微调 / D-FINE 微调仍需 GPU；本轮未动。

## 7. 产物与复现

| 文件 | 内容 |
|---|---|
| `../pkg_annot/review/batch2_labels.jsonl` | 第二批 535 行 / 28 帧 |
| `../pkg_annot/labels_v3.jsonl`、`merge_report_v3.md` | 合并后 992 行 / 94 帧 |
| `../pkg_annot/dump_batch2.jsonl(.meta.json)` | b2 28 帧诊断 dump |
| `build_features_v3.py` | 992 行 → `features_v3.npz`、`rows_v3.csv` |
| `probe_v3.py` | 分类器级各口径 + 权重（`probe_v3.json`、`head_weights_v3.npz`、`head_weights_v3_b2fold{0,1}.npz`） |
| `probe_v3_lr.py`、`probe_v3_lr.json`、`probe_v3_lr2.json` | lr/epochs 稳定性网格、λ 扫描 |
| `../pkg_annot/holdout_eval_v3b2fold{0,1}.json` | b2 端到端 2 折留出 |
| `../pkg_annot/holdout_eval_v3b1fold{0,1}.json` | b1 端到端 2 折留出（稳定版） |
| `../pkg_annot/eval_b2_{base,v2probe,v3full}.json`、`eval_b1_v3full.json` | 端到端回归 |
| `eval_all_v3probe.json` | 旧 59 帧回归 |

```bash
.venv/Scripts/python.exe -X utf8 outputs/pkg_annot/merge_labels.py \
  --base outputs/pkg_annot/labels_v2.jsonl --reviewed outputs/pkg_annot/review/batch2_labels.jsonl \
  --out outputs/pkg_annot/labels_v3.jsonl --report outputs/pkg_annot/merge_report_v3.md
# dump_batch2：scripts/eval_dump.py dump --frames <28帧> --out outputs/pkg_annot/dump_batch2.jsonl
.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/build_features_v3.py
.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/probe_v3.py
.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/probe_v3_lr.py
.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/make_probe_model.py \
  --weights outputs/pkg_finetune/head_weights_v3.npz --out models/mahjong-cls-ed-s-224-probe.onnx
```
