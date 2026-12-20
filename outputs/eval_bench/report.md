# 麻将识别评测评分报告

## 总体与分层

### 当前预测

| labels | preds | matched | 漏检 | 误检 | 已知牌名 | Top1 正确 | Top1 | 漏检率 | 误检率 |
|---|---|---|---|---|---|---|---|---|---|
| 294 | 1079 | 242 | 52 | 837 | 294 | 167 | 56.8% | 17.7% | 77.6% |

#### orient 分层 Top1

| 分层 | labels | correct | Top1 |
|---|---|---|---|
| 倒 | 8 | 0 | 0.0% |
| 斜 | 25 | 8 | 32.0% |
| 横 | 37 | 22 | 59.5% |
| 正 | 224 | 137 | 61.2% |

#### occluded 分层 Top1

| 分层 | labels | correct | Top1 |
|---|---|---|---|
| 无 | 285 | 166 | 58.2% |
| 部分 | 9 | 1 | 11.1% |

#### zone 分层 Top1

| 分层 | labels | correct | Top1 |
|---|---|---|---|
| 上家副露带 | 6 | 3 | 50.0% |
| 下家副露带 | 12 | 2 | 16.7% |
| 中间出牌区 | 170 | 90 | 52.9% |
| 区域外 | 6 | 4 | 66.7% |
| 我副露带 | 6 | 0 | 0.0% |
| 我手牌 | 94 | 68 | 72.3% |

#### 场景类别 分层 Top1

| 分层 | labels | correct | Top1 |
|---|---|---|---|
| crowd | 45 | 28 | 62.2% |
| meld | 41 | 28 | 68.3% |
| normal | 97 | 45 | 46.4% |
| occ | 40 | 20 | 50.0% |
| push | 26 | 12 | 46.2% |
| rot | 45 | 34 | 75.6% |

#### 混淆对 Top10

| predicted → corrected | 次数 |
|---|---|
| 西风 → 南风 | 16 |
| 8万 → 7万 | 5 |
| 西风 → 北风 | 4 |
| 发财 → 3筒 | 4 |
| 3条 → 8条 | 3 |
| 南风 → 3万 | 3 |
| 发财 → 4条 | 2 |
| 1条 → 8筒 | 2 |
| 西风 → 3万 | 2 |
| 1条 → 8条 | 2 |

## 命令行用法

```bash
# 单版预测评分
python outputs/eval_bench/score.py --labels outputs/eval_bench/labels.jsonl --preds outputs/eval_bench/preds.jsonl

# baseline / candidate 对比
python outputs/eval_bench/score.py --labels outputs/eval_bench/labels.jsonl \
  --baseline outputs/eval_bench/a.jsonl --candidate outputs/eval_bench/b.jsonl

# 仅运行自测并重写报告
python outputs/eval_bench/score.py --selftest
```

口径：同帧中心最近邻配对，阈值 45px；未匹配 label 计漏检，未匹配 pred 计误检；`tile=未知` 不计入 Top1 分母；分层 Top1 按该层全部已知牌名 label 计，未匹配按错。
