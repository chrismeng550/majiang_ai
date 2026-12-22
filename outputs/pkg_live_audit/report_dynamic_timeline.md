# A2 归属待确认与滞后时间线诊断报告

> 只读 `bench_baseline.json` / `bench_p0.json` / `bench_p0b.json`，零推理。
> 口径限制：baseline 无 `results_dump`，其 10s 桶只能填段级汇总（CSV `data_source` 列标明）；
> `results_dump` 行不含 `locked` 与 collision/pending 标志，`locked` 用 `hits>=6` 作代理，
> 归属未定行数（`unc=True` 或 `zone` 空）作为 collision/pending 的代理。

## 1. 10 秒分桶对比

| 段 | 桶 | tag | 帧数 | rows_mean | uncertain_ratio | locked(段级/代理) | hand_len | 数据来源 |
|---|---|---|---:|---:|---:|---:|---:|---|
| 40-100s | 40-50s | baseline |  | 4.74 | 0.876 | 0.62 /  |  | segment_aggregate_no_results_dump |
| 40-100s | 40-50s | p0 | 8 | 0.125 | 1.0 | 0.643 / 0.0 | 9 | results_dump_bucket |
| 40-100s | 40-50s | p0b | 8 | 0.375 | 1.0 | 0.544 / 0.0 | 8 | results_dump_bucket |
| 40-100s | 50-60s | baseline |  | 4.74 | 0.876 | 0.62 /  |  | segment_aggregate_no_results_dump |
| 40-100s | 50-60s | p0 | 9 | 2.333 | 1.0 | 0.643 / 0.476 | 14 | results_dump_bucket |
| 40-100s | 50-60s | p0b | 11 | 2.727 | 1.0 | 0.544 / 0.5 | 10 | results_dump_bucket |
| 40-100s | 60-70s | baseline |  | 4.74 | 0.876 | 0.62 /  |  | segment_aggregate_no_results_dump |
| 40-100s | 60-70s | p0 | 11 | 4.364 | 1.0 | 0.643 / 0.708 | 13.09 | results_dump_bucket |
| 40-100s | 60-70s | p0b | 11 | 4.091 | 1.0 | 0.544 / 0.489 | 10 | results_dump_bucket |
| 40-100s | 70-80s | baseline |  | 4.74 | 0.876 | 0.62 /  |  | segment_aggregate_no_results_dump |
| 40-100s | 70-80s | p0 | 11 | 6.636 | 1.0 | 0.643 / 0.699 | 13 | results_dump_bucket |
| 40-100s | 70-80s | p0b | 11 | 7.545 | 1.0 | 0.544 / 0.554 | 12.18 | results_dump_bucket |
| 40-100s | 80-90s | baseline |  | 4.74 | 0.876 | 0.62 /  |  | segment_aggregate_no_results_dump |
| 40-100s | 80-90s | p0 | 11 | 10 | 0.782 | 0.643 / 0.7 | 13 | results_dump_bucket |
| 40-100s | 80-90s | p0b | 9 | 8.556 | 0.688 | 0.544 / 0.74 | 13 | results_dump_bucket |
| 40-100s | 90-100s | baseline |  | 4.74 | 0.876 | 0.62 /  |  | segment_aggregate_no_results_dump |
| 40-100s | 90-100s | p0 | 10 | 9.7 | 0.918 | 0.643 / 0.588 | 13 | results_dump_bucket |
| 40-100s | 90-100s | p0b | 7 | 10.143 | 0.915 | 0.544 / 0.521 | 13 | results_dump_bucket |
| 280-320s | 280-290s | baseline |  | 11.39 | 1.0 | 0.659 /  |  | segment_aggregate_no_results_dump |
| 280-320s | 280-290s | p0 | 9 | 8.556 | 1.0 | 0.54 / 0.519 | 13 | results_dump_bucket |
| 280-320s | 280-290s | p0b | 8 | 8.375 | 1.0 | 0.586 / 0.463 | 13.38 | results_dump_bucket |
| 280-320s | 290-300s | baseline |  | 11.39 | 1.0 | 0.659 /  |  | segment_aggregate_no_results_dump |
| 280-320s | 290-300s | p0 | 11 | 13.727 | 1.0 | 0.54 / 0.755 | 13 | results_dump_bucket |
| 280-320s | 290-300s | p0b | 8 | 11.75 | 1.0 | 0.586 / 0.713 | 13 | results_dump_bucket |
| 280-320s | 300-310s | baseline |  | 11.39 | 1.0 | 0.659 /  |  | segment_aggregate_no_results_dump |
| 280-320s | 300-310s | p0 | 10 | 11.8 | 1.0 | 0.54 / 0.686 | 11.8 | results_dump_bucket |
| 280-320s | 300-310s | p0b | 8 | 12.5 | 1.0 | 0.586 / 0.93 | 13 | results_dump_bucket |
| 280-320s | 310-320s | baseline |  | 11.39 | 1.0 | 0.659 /  |  | segment_aggregate_no_results_dump |
| 280-320s | 310-320s | p0 | 11 | 14.455 | 1.0 | 0.54 / 0.818 | 10 | results_dump_bucket |
| 280-320s | 310-320s | p0b | 6 | 16.5 | 1.0 | 0.586 / 0.818 | 11.5 | results_dump_bucket |

`uncertain_sources` 段级分布：

| 段 | tag | uncertain_sources | uncertain_flags |
|---|---|---|---|
| 40-100s | baseline | `{}` | `{}` |
| 40-100s | p0 | `{"det": 1111, "collision": 912, "turn": 649, "origin_ambiguous": 146, "meld": 28}` | `{"collision": 1951, "pending_association": 1004, "origin_ambiguous": 325, "ev_origin": 146, "conflict": 81}` |
| 40-100s | p0b | `{"det": 1258, "collision": 758, "turn": 469, "meld": 168, "origin_ambiguous": 126}` | `{"collision": 2045, "pending_association": 1241, "origin_ambiguous": 216, "ev_origin": 126, "conflict": 28}` |
| 280-320s | baseline | `{}` | `{}` |
| 280-320s | p0 | `{"det": 1960, "collision": 1578, "turn": 947}` | `{"collision": 3519, "pending_association": 1927}` |
| 280-320s | p0b | `{"det": 1672, "collision": 1570, "turn": 1308}` | `{"collision": 3222, "pending_association": 1635}` |

## 2. 手牌变化事件 vs ev_hand

两段共 **6** 条手牌张数/牌面变化事件；其中 `uncertain_flags.ev_hand` 计数：40-100s=0；280-320s=0。

| 段 | t_prev | t_curr | len_prev→len_curr | 移除 | 新增 | 窗口内新行 | ev_hand(段级) |
|---|---:|---:|---|---|---|---:|---:|
| 40-100s | 40.000 | 43.640 | 0→8 | (none) | 5筒/5筒/7万/西风/2筒/8万/5条/白板 | 3 | 0 |
| 40-100s | 45.453 | 46.359 | 8→10 | 5筒/5筒 | 8万/2万/2万/1筒 | 2 | 0 |
| 40-100s | 71.890 | 72.797 | 10→13 | 西风 | 5筒/5筒/4万/7筒 | 26 | 0 |
| 280-320s | 280.000 | 283.656 | 13→14 | (none) | 2条 | 56 | 0 |
| 280-320s | 285.469 | 286.391 | 14→13 | 2条 | (none) | 20 | 0 |
| 280-320s | 312.875 | 314.688 | 13→10 | 7万/8万/东风/发财/西风 | 1筒/7条 | 2 | 0 |

## 3. zone 已算出但仅因 zone_uncertain 待确认

| 段 | 桌面行 | zone∈{我,下家,对家,上家} | 其中 unc=True | 占比 | zone 分布 |
|---|---:|---:|---:|---:|---|
| 40-100s | 309 | 179 | 149 | 0.8324 | `{"上家": 86, "对家": 84, "我": 6, "下家": 3}` |
| 280-320s | 360 | 229 | 229 | 1.0 | `{"对家": 128, "我": 49, "上家": 40, "下家": 12}` |

## 4. 关键问题回答

- **40-100s**：归属未定行（collision/pending 代理）最密集的桶是 **70-80s**（83 行，比例 1.0）、**90-100s**（65 行，比例 0.915）。段级 `uncertain_flags` 中 collision / pending_association 分别为 2045 / 1241。
- **280-320s**：归属未定行（collision/pending 代理）最密集的桶是 **300-310s**（100 行，比例 1.0）、**310-320s**（99 行，比例 1.0）。段级 `uncertain_flags` 中 collision / pending_association 分别为 3222 / 1635。

**手牌变化为何没转成 hand 归属锚点**：`ev_hand` 在两段的 `uncertain_flags` 里计数均为 0；手牌变化事件每段仅 3 次且多为行内补牌/离桌的微小波动，动态播放约 1s/帧使密帧门控（连续 ≥3 帧、间隔 ≤0.45s）和 `HandStabilizer.stable_min=2` 难以同时满足；窗口内虽出现新行，但 `zone_uncertain` 仍被整条轮转链继承，故锚点从未触发。

**P0 后 zone 已算出但仅因 `zone_uncertain=True` 待确认的占比**：40–100s **0.8324**（149/179），280–320s **1.0**（229/229）。注意 `zone_certain_ratio` 段级只有 0.103 / 0.000，说明归属几乎全被标为待确认，而这些待确认里绝大多数其实已经算出了玩家名——这是 UI/语义层而非计算层的问题。

