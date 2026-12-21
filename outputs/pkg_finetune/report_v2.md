# 分类器探针头 v2：合并 batch1 人工标注后的重训与诚实留出验证（2026-12-21）

> 后续：batch2 并入后 v3 已替换部署（`report_v3.md`；v3 b1 2 折 93.9%、b2 2 折 98.1%，并修正了 lr=0.05 混沌问题）。
> 一句话：batch1 人工标注的 7 帧（300~312s 远景新时段）163 条并入后，**旧探针头 v1 在跨时段留出上其实比原版还差**
> （端到端 65.0% vs 原版 76.1%）——它过拟合了旧 59 帧。用 457 行重训的 v2 头在**完全没见过的 7 帧**上
> 诚实留出端到端 **144/163 = 88.3%**（原版 76.1%、v1 65.0%），已替换部署模型 `models/mahjong-cls-ed-s-224-probe.onnx`。

## 1. 输入数据

| 项 | 内容 |
|---|---|
| 人工标注 | `outputs/pkg_annot/review/batch1_labels.jsonl`（用户导出 `labels (1).jsonl` 原样复制）：163 行 / 7 帧 |
| 帧 | f0304/f0306/f0308/f0310/f0315/f0319/f0320（300.0~311.95s，crowd 5、push 1、rot 1；远景牌 40~60px） |
| 未标部分 | 用户认不清的牌取消未标（漏标不计入分母）；batch1 里开局 8 帧（f0001~f0021）不在导出文件中 |
| 合并 | `merge_labels.py` → `outputs/pkg_annot/labels_v2.jsonl` **457 行 / 66 帧**（旧 294/59 + 新 163/7，异常 0）→ `merge_report.md` |
| 新帧分布 | 中间出牌区 86、我手牌 66、我副露带 11；牌名 Top：西风 46、北风 43、发财 35、9万 29 |

## 2. 关键发现：v1 探针跨时段退化

用 `eval_frames.py --labels labels_v2.jsonl` 在 7 帧新标注上跑生产口径（debug 开启，同帧 45px 最近邻配对）：

| 分类器 | matched | missed | correct | Top1 |
|---|---:|---:|---:|---:|
| 原版 `mahjong-cls-ed-s-224.onnx` | 161 | 2 | 124 | **76.1%** |
| 旧探针 v1（294 行训练） | 161 | 2 | 106 | **65.0%** |

- v1 错例集中在「旧时段没见过的新分布」：3万→2万 18、9条→9筒 13、5万→9万 8、2条→3条 7、6筒→7筒 5（`holdout_eval_probe_old.json`）。
- 分类器级（dump 框）同样：v1 在 new 上 99/163=60.7%，原版 127/163=77.9%（`probe_v2.json`）。
- 原因：v1 的残差式训练把 fc 从原头推离，294 行全部来自 43~180s 近机位；300s 远景（牌小、手遮挡、旋转多）属于分布外，原头的先验反而更稳。
- 结论：**必须把新时段数据并入训练，并且要用“新帧不参与训练”的诚实口径评估**。

## 3. 重训 v2（`build_features_v2.py` + `probe_v2.py`）

- 特征：与 v1 同配方（桌面 4 方向 × 角度抖动 -15/0/+15；手牌 0/180 × 抖动；生产同款裁剪），457 行 → **4536 个特征**（`features_v2.npz`，gitignore；`rows_v2.csv` 带 `segment=old/new`）。
- 头：残差 softmax 线性头，`W = W_orig + Δ`，L2 只罚 Δ，λ=0.003，Adam 400 轮 lr=0.05，特征按训练行标准化后映回原始空间（与 v1 完全同配方，便于归因）。

分类器级（多方向 logits 平均 argmax）：

| 口径 | 训练 | old 294 | new 163 | all 457 |
|---|---|---:|---:|---:|
| 原版 | — | 186 (63.3%) | 127 (77.9%) | 313 (68.5%) |
| v1 探针 | 旧 294 | 294 | 99 (60.7%) | 393 |
| **v2 探针** | 旧+新 457（样本内上限） | 294 | 162/163 | 456/457 |

无泄漏口径：

| 口径 | 原版 | v1 | v2 |
|---|---:|---:|---:|
| 5 段时间分块 CV（old 4 块 + new 1 块，每块整块留出） | 313/457 = 68.5% | 345/457 = 75.5% | 同 v2 配方（下两行拆开） |
| ├ 旧 4 块（训练含 new 块） | 186/294 | 236/294（仅旧 294 训练） | **246/294 = 83.7%**（比仅旧训练 +10） |
| └ new 块（训练完全无 300s 数据） | 127/163 | 99/163 | 99/163（不意外：训练没见过新时段） |
| **新时段 2 折**（old + 另半 new 训练 → 测这半 new） | 127/163 = 77.9% | — | **147/163 = 90.2%** |
| 只用 new 训练 → 测 old | — | — | 170/294 = 57.8%（新数据仅 7 帧，必须与旧混合） |

- new 2 折 = fold0（训练 old+后 4 帧，测前 3 帧）56/63 + fold1（训练 old+前 3 帧，测后 4 帧）91/100 = **147/163**。
- 把 v1 与 base 的 logits 加权融合在 new 留出上不如纯 base（w=0.25/0.5/0.75 → 124/108/103 < 127），无价值。
- 新帧分层（base vs v1）：桌面 66/68（n=101）、手牌 61/31（n=62）；正 110/81（n=126）、横/斜/倒 17/18（n=37）——v1 在手牌上崩得最厉害。

## 4. 诚实端到端留出（生产 `analyze_frame`，7 帧 163 条）

用 `probe_v2_holdout.py` 导出两折权重（`head_weights_v2_fold0/1.npz`）→ `make_probe_model.py` 生成临时 onnx →
`eval_frames.py --labels labels_v2.jsonl`：

| 折 | 训练 | 留出帧 | matched | missed | correct | Top1 |
|---|---|---|---:|---:|---:|---:|
| fold0 | old 294 + 后 4 帧（f0310/0315/0319/0320） | 前 3 帧（f0304/0306/0308，63 条） | 61 | 2 | 53 | 84.1% |
| fold1 | old 294 + 前 3 帧 | 后 4 帧（100 条） | 100 | 0 | 91 | 91.0% |
| **合计** | — | 7 帧 163 条 | 161 | 2 | **144** | **88.3%** |

对照（同一批 7 帧、同一生产管线）：原版 **124/163 = 76.1%**，v1 **106/163 = 65.0%**。
→ v2 比原版 +12.2pp、比 v1 +23.3pp；分类器级留出 147/163=90.2% 与端到端 144/163 的 3 条差 = 2 条漏检（f0304/f0306 9条，检测器无框）+ 1 条配对框分类翻转。

剩余 17 条错判（`holdout_eval_v2fold0/1.json`）：
- 5万→9万 4、2万→9万 3、3万→西风 1、1筒→9条 1、西风→东风 1、2万→8万 1、9万→9条 1、6筒→白板 1、9万→6万 1、9条→1筒 1、9万→7万 1、北风→3万 1。
- 仍以「万子↔万子」「9 万/9 条」这类远景小牌字形混淆为主；2 条漏检是检测器对 9条 无框。

## 5. 部署与回归

- 部署：`make_probe_model.py --weights outputs/pkg_finetune/head_weights_v2.npz --out models/mahjong-cls-ed-s-224-probe.onnx`
  （`head_weights_v2.npz` 的 `W/b` = 457 行全量训练；另存 `W_old/b_old` 仅供分析）。数值一致性 `max|probe-probe_ref|=3.0e-7`。
- 旧 59 帧 / 294 条（**训练集内**，只验证链路无回退）：v1 288/294=98.0%（配对 288、漏 6、错 0）→ v2 **287/294=97.6%**（配对 288、漏 6、错 1：f0303 8筒→西风）。
  - 分类器级 old 仍 294/294，f0303 这条是端到端投票/裁剪路径下的单条边缘翻转，属样本内 1 条代价；旧时段真实泛化看上面 5 段 CV 旧块 246 vs 236（+10）。
- 新 7 帧（**训练集内**）：158/163=96.9%（配对 161、漏 2、错 3），`outputs/pkg_annot/eval_7frames_v2deploy.json`。
- 回退：旧 v1 权重仍在 `head_weights.npz`（`make_probe_model.py` 重新生成即可）；原版用 `MAHJONG_CLS_MODEL=models/mahjong-cls-ed-s-224.onnx`。
- 未改任何生产阈值/投票逻辑，只换了探针头权重。

## 6. 局限与下一步

1. 新时段只有 7 帧 / 163 条（占 457 的 35.7%），且只覆盖 300~312s；88.3% 的置信区间仍宽，跨更晚时段/其他视频的泛化未验证。
2. batch1 里用户认不清取消的牌（远景小/模糊）没进分母；这些恰是难例，真实全量口径会略低于 88.3%。
3. batch2_train（28 帧/546 行，43~98s 近机位）与 batch3_train（19 帧/413 行）还没标；标完并入后可再涨，并补南风/3筒/3条↔8条等混淆类。
4. 开局 8 帧（f0001~f0021）不在本次导出里，需要的话可在标注工具里重新导出（localStorage 里若还有）。
5. 检测器 2 条漏检（9条）与旧集 6 条漏检仍是天花板，需 GPU 微调 D-FINE；骨干微调同理。

## 7. 产物与复现

| 文件 | 内容 |
|---|---|
| `build_features_v2.py` | 457 行 → `features_v2.npz`、`rows_v2.csv`（含 `segment/fold`） |
| `probe_v2.py` | 分类器级各口径对比 → `probe_v2.json`、`head_weights_v2.npz` |
| `probe_v2_holdout.py` | 两折权重 `head_weights_v2_fold{0,1}.npz` + 旧 4 块 CV 对照 → `probe_v2_holdout.json` |
| `../pkg_annot/holdout_eval_{base,probe_old,v2fold0,v2fold1}.json` | 7 帧端到端各模型结果 |
| `../pkg_annot/eval_7frames_v2deploy.json` | 部署版在 7 帧上的样本内结果 |
| `eval_all_v1probe.json` / `eval_all_v2probe.json` | 旧 59 帧回归对比 |

```bash
.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/build_features_v2.py
.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/probe_v2.py
.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/probe_v2_holdout.py
# 留出验证
.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/make_probe_model.py \
  --weights outputs/pkg_finetune/head_weights_v2_fold0.npz --out models/_fold0.onnx
MAHJONG_CLS_MODEL=models/_fold0.onnx .venv/Scripts/python.exe -X utf8 outputs/pkg_detect/eval_frames.py \
  --frames f0304_0300000ms_crowd.jpg,f0306_0300100ms_push.jpg,f0308_0300300ms_rot.jpg \
  --labels outputs/pkg_annot/labels_v2.jsonl
# 部署
.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/make_probe_model.py \
  --weights outputs/pkg_finetune/head_weights_v2.npz --out models/mahjong-cls-ed-s-224-probe.onnx
```
