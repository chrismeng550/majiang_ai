# 标注合并报告

- base：`outputs/pkg_annot/labels_v2.jsonl` 457 行 / 66 帧
- reviewed：`outputs\pkg_annot\review\batch2_labels.jsonl` 535 行 / 28 帧（其中新帧 28、覆盖旧帧 0）
- 合并后：`outputs/pkg_annot/labels_v3.jsonl` **992 行 / 94 帧**
- 异常行 0 条

## 新增帧场景分布

| 场景 | 新增帧 | 行数 |
|---|---:|---:|
| occ | 8 | 131 |
| push | 6 | 122 |
| rot | 5 | 61 |
| crowd | 5 | 124 |
| meld | 4 | 97 |

## 合并后牌名分布 Top12

- 西风: 87
- 北风: 82
- 8万: 77
- 2万: 71
- 5筒: 70
- 白板: 63
- 发财: 54
- 7万: 44
- 1筒: 39
- 9万: 39
- 2筒: 36
- 5条: 35

## 合并后朝向 / 区域

- orient：正 698、横 155、斜 92、倒 47
- zone：我手牌 490、中间出牌区 422、上家副露带 41、我副露带 17、下家副露带 16、区域外 6
- occluded：无 937、部分 55
