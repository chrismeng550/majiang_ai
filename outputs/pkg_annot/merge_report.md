# 标注合并报告

- base：`outputs/eval_bench/labels.jsonl` 294 行 / 59 帧
- reviewed：`outputs\pkg_annot\review\batch1_labels.jsonl` 163 行 / 7 帧（其中新帧 7、覆盖旧帧 0）
- 合并后：`outputs/pkg_annot/labels_v2.jsonl` **457 行 / 66 帧**
- 异常行 0 条

## 新增帧场景分布

| 场景 | 新增帧 | 行数 |
|---|---:|---:|
| crowd | 5 | 121 |
| push | 1 | 19 |
| rot | 1 | 23 |

## 合并后牌名分布 Top12

- 西风: 46
- 北风: 43
- 发财: 35
- 9万: 29
- 8万: 24
- 2万: 23
- 3万: 20
- 7万: 16
- 5筒: 15
- 东风: 15
- 1筒: 14
- 红中: 14

## 合并后朝向 / 区域

- orient：正 350、横 62、斜 29、倒 16
- zone：中间出牌区 256、我手牌 160、我副露带 17、下家副露带 12、区域外 6、上家副露带 6
- occluded：无 438、部分 19
