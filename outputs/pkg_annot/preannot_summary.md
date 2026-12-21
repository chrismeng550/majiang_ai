# 扩标注集预标注（第 1 批）

- 输入 dump：`outputs/pkg_annot/dump_unlabeled.jsonl`（261 帧）；未标注帧清单 261 帧。
- 预标注输出：`preannot_batch1.jsonl` **4900 行**，覆盖 **261/261 帧**；0 行的帧 9 个（f0025_0006000ms_normal.jpg, f0026_0008000ms_normal.jpg, f0027_0010000ms_normal.jpg, f0028_0010747ms_occ.jpg, f0029_0015000ms_normal.jpg, f0030_0020000ms_normal.jpg, f0031_0030000ms_normal.jpg, f0033_0040079ms_occ.jpg, f0034_0040131ms_occ.jpg）。
- 置信分层：high(≥0.75) **4687**、mid(0.4~0.75) **179**、low(<0.4) **34**（high 占比 95.7%）。
- 平均每帧 18.8 行；来源：桌面 2150 / 手牌 2750。

## 按场景

| 场景 | 帧数 | 预标注行 | high 行 |
|---|---:|---:|---:|
| meld | 51 | 1063 | 1044 |
| rot | 51 | 889 | 846 |
| push | 48 | 968 | 935 |
| crowd | 48 | 1144 | 1088 |
| occ | 47 | 799 | 753 |
| normal | 16 | 37 | 21 |

## 牌名分布 Top12

- 2万: 457
- 北风: 452
- 8万: 445
- 5筒: 403
- 西风: 348
- 白板: 329
- 1筒: 236
- 7万: 222
- 2筒: 209
- 发财: 208
- 4万: 189
- 7筒: 188

## 区域分布

- 我手牌: 2750
- 对家: 1805
- 上家: 252
- 我: 81
- 下家: 12

## 复核建议（给标注人）

1. 打开 `outputs/eval_bench/label_tool/index.html`，选择 `outputs/eval_bench/frames/` 文件夹。
2. 点「导入预标注」选择 `outputs/pkg_annot/preannot_batch1.jsonl`；浅灰圆点即预标注：左键采纳、右键/× 否决、点右侧列表可改牌名后采纳。
3. 优先处理 **high** 行（左键快速采纳）；mid/low 行逐条看，错就否决或改牌名；漏检的牌手动点空白处补标。
4. 只处理你选定的帧即可（未处理帧不会写入导出）；导出 labels.jsonl 后用 `merge_labels.py` 合并。
5. 预标注来自单帧生产识别（当前含探针分类头），单帧 Top1 约 72%→更高；**预标注只作提示，真值以人工复核为准**。

## 复算

```bash
# 1) 重新生成 dump（约 2s/帧）
python scripts/eval_dump.py dump --frames "$(tr '\n' ',' < outputs/pkg_annot/unlabeled_frames.txt | sed 's/,$//')" --out outputs/pkg_annot/dump_unlabeled.jsonl
# 2) 生成预标注与统计
python outputs/pkg_annot/preannotate.py --dump outputs/pkg_annot/dump_unlabeled.jsonl
```
