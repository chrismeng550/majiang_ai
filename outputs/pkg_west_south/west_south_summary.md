# A1 西风/南风错例样本集

数据来源：`outputs/eval_bench/labels.jsonl`、`outputs/eval_bench/dump/labeled.jsonl`、`outputs/eval_bench/dump/labeled.meta.json`、`outputs/eval_bench/frames/`；配对用 `outputs/eval_bench/score.py::match_labels_preds`（45px 最近邻）。

- `west_south_cases.csv` 共 **52** 行（两类 case 去重后）；`crops/` 保存成功 **52** 张，失败 **0** 张。

## 真值西风（以 labels 为准）

- 真值西风标注总数：**40**（来源 west_south_cases.csv 中 label_tile=西风）。
- 被认成南风：**17**；被认成北风：**3**；漏检：**6**；其他牌名：**14**。

## 预测为南风的 case 里真值分布

- 共 19 条（预测=南风且真值≠南风）：西风 17、北风 1、东风 1。

## 四方向至少一个方向 argmax 命中真值（西风）

- 整体：**9/32** = 28.1%（仅 table 行有 rot_probs，来源 truth_votes 列）。
- 分层：正 6/27、横 1/2、斜 0/1、倒 2/2。

## 漏检与裁图

- 真值西风漏检：**6**；裁图失败：无。
