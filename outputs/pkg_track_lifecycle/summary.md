# 轨迹生命周期分析摘要

- 工作目录：`D:/AI-Projects/mahjong_ai_v1`
- 输入目录：`data/learning/diagnostics/*.jsonl`、`data/diagnostics/*.jsonl`
- 输入文件数：28
- 总轨迹数：345（CSV 数据行数，不含表头）
- 输出：`outputs/pkg_track_lifecycle/tracks.csv`、`outputs/pkg_track_lifecycle/summary.md`

字段口径：

- 时间单位为秒，并额外提供整数毫秒列；毫秒由日志中的秒值换算，不推测缺失时间。
- 改判次数按 `transitions.type=tile_changed` 计数；Top10 按该次数降序。
- jump 事件按 `transitions.type=jump` 汇总。
- moving_count 按 `transitions.type=moving` 计数；collision_flag 在目标帧 `collision=true` 或出现 `transitions.type=collision` 时为 true。
- removed_event_status 取 `transitions.type=removed_track` 的 `event_status`；缺失写空。
- 缺字段写空，不推测真值。

## 改判次数最多的 10 条轨迹

| 排名 | 日志文件 | track_id | 改判次数 | tile_sequence | first_t | last_t |
|---:|---|---|---:|---|---:|---:|
| 1 | data/learning/diagnostics/麻将素材1_d96090781656_20261219_204444.jsonl | 27 | 3 | 3条>2条>3条>北风 | 63.256 | 70.655 |
| 2 | data/diagnostics/diag_20261219_194630.jsonl | 6 | 2 | 2万>西风>南风 | 70.0 | 84.0 |
| 3 | data/diagnostics/diag_20261219_194742.jsonl | 4 | 2 | 4筒>2万>4筒 | 70.0 | 84.95 |
| 4 | data/diagnostics/diag_20261219_194742.jsonl | 6 | 2 | 2万>西风>南风 | 70.0 | 84.95 |
| 5 | data/diagnostics/diag_20261219_194757.jsonl | 11 | 2 | 发财>4筒>发财 | 90.0 | 96.0 |
| 6 | data/diagnostics/diag_20261219_194809.jsonl | 7 | 2 | 9万>7筒>9万 | 300.0 | 311.95 |
| 7 | data/diagnostics/diag_20261219_194809.jsonl | 8 | 2 | 南风>东风>南风 | 300.0 | 311.95 |
| 8 | data/diagnostics/diag_20261219_194831.jsonl | 6 | 2 | 2万>西风>南风 | 70.0 | 78.0 |
| 9 | data/diagnostics/diag_20261219_194844.jsonl | 11 | 2 | 发财>4筒>发财 | 90.0 | 95.0 |
| 10 | data/diagnostics/diag_20261219_194859.jsonl | 7 | 2 | 9万>7筒>9万 | 300.0 | 311.0 |

## 所有 jump 事件

| 日志文件 | t(s) | t(ms) | track_id | prev_bbox | bbox | dist_tiles |
|---|---:|---:|---|---|---|---:|
| data/diagnostics/diag_20261219_194844.jsonl | 99.0 | 99000 | 9 | [1054.7,353.8,1142.1,408.0] | [966.0,351.8,1079.1,413.3] | 0.87 |
| data/learning/diagnostics/麻将素材1_04cc5d59d739_20261220_140244.jsonl | 74.96 | 74960 | 12 | [742.1,352.7,855.4,417.2] | [1036.4,378.4,1149.9,425.8] | 2.6 |
| data/learning/diagnostics/麻将素材1_cda17f5394b0_20261219_201047.jsonl | 74.235 | 74235 | 8 | [1195.1,403.7,1309.0,459.9] | [859.0,347.7,990.0,434.8] | 2.9 |
| data/learning/diagnostics/麻将素材1_dc80071b47cc_20261219_212335.jsonl | 74.71 | 74710 | 9 | [1004.4,368.8,1102.5,451.6] | [1195.8,402.6,1307.6,490.9] | 2.05 |

## 每份日志 t 单调性

| 日志文件 | 有效t点数 | t是否单调 | 非单调点 |
|---|---:|---|---|
| data/learning/diagnostics/麻将素材1_04cc5d59d739_20261220_140244.jsonl | 165 | 否 | line 88 frame=88 t=58.084s(58084ms) < prev line 87 frame=87 t=58.434s(58434ms)；line 110 frame=110 t=68.131s(68131ms) < prev line 109 frame=109 t=68.481s(68481ms)；line 116 frame=116 t=70.085s(70085ms) < prev line 115 frame=115 t=70.435s(70435ms) |
| data/learning/diagnostics/麻将素材1_04cc5d59d739_20261220_141253.jsonl | 0 | 无法判定（无有效 t 点） |  |
| data/learning/diagnostics/麻将素材1_167665ba3d48_20261219_214947.jsonl | 92 | 是 |  |
| data/learning/diagnostics/麻将素材1_37606cfd318e_20261220_152241.jsonl | 81 | 是 |  |
| data/learning/diagnostics/麻将素材1_37606cfd318e_20261220_152734.jsonl | 3 | 是 |  |
| data/learning/diagnostics/麻将素材1_cda17f5394b0_20261219_201047.jsonl | 125 | 否 | line 91 frame=91 t=62.19s(62190ms) < prev line 90 frame=90 t=62.54s(62540ms)；line 97 frame=97 t=64.133s(64133ms) < prev line 96 frame=96 t=64.483s(64483ms)；line 107 frame=107 t=68.035s(68035ms) < prev line 106 frame=106 t=68.385s(68385ms) |
| data/learning/diagnostics/麻将素材1_d96090781656_20261219_204403.jsonl | 0 | 无法判定（无有效 t 点） |  |
| data/learning/diagnostics/麻将素材1_d96090781656_20261219_204444.jsonl | 161 | 否 | line 87 frame=87 t=53.081s(53081ms) < prev line 86 frame=86 t=53.431s(53431ms)；line 113 frame=113 t=64.078s(64078ms) < prev line 112 frame=112 t=64.428s(64428ms)；line 117 frame=117 t=66.036s(66036ms) < prev line 116 frame=116 t=66.386s(66386ms)；line 123 frame=123 t=68.008s(68008ms) < prev line 122 frame=122 t=68.358s(68358ms)；line 125 frame=125 t=64.5s(64500ms) < prev line 124 frame=124 t=68.708s(68708ms)；line 127 frame=127 t=55.8s(55800ms) < prev line 126 frame=126 t=64.8s(64800ms)；line 128 frame=128 t=55.45s(55450ms) < prev line 127 frame=127 t=55.8s(55800ms)；line 134 frame=134 t=58.246s(58246ms) < prev line 133 frame=133 t=58.596s(58596ms)；line 147 frame=147 t=64.089s(64089ms) < prev line 146 frame=146 t=64.439s(64439ms) |
| data/learning/diagnostics/麻将素材1_dc80071b47cc_20261219_212335.jsonl | 88 | 否 | line 28 frame=28 t=49.4s(49400ms) < prev line 27 frame=27 t=49.75s(49750ms)；line 36 frame=36 t=68.377s(68377ms) < prev line 35 frame=35 t=68.727s(68727ms)；line 37 frame=37 t=54.3s(54300ms) < prev line 36 frame=36 t=68.377s(68377ms)；line 52 frame=52 t=70.107s(70107ms) < prev line 51 frame=51 t=70.457s(70457ms)；line 59 frame=59 t=80.101s(80101ms) < prev line 58 frame=58 t=80.451s(80451ms)；line 61 frame=61 t=70.8s(70800ms) < prev line 60 frame=60 t=80.801s(80801ms)；line 62 frame=62 t=70.45s(70450ms) < prev line 61 frame=61 t=70.8s(70800ms) |
| data/diagnostics/diag_20261219_194630.jsonl | 12 | 是 |  |
| data/diagnostics/diag_20261219_194742.jsonl | 14 | 是 |  |
| data/diagnostics/diag_20261219_194757.jsonl | 11 | 是 |  |
| data/diagnostics/diag_20261219_194809.jsonl | 9 | 是 |  |
| data/diagnostics/diag_20261219_194831.jsonl | 12 | 是 |  |
| data/diagnostics/diag_20261219_194844.jsonl | 12 | 是 |  |
| data/diagnostics/diag_20261219_194859.jsonl | 12 | 是 |  |
| data/diagnostics/diag_20261219_203042.jsonl | 13 | 是 |  |
| data/diagnostics/diag_20261219_203428.jsonl | 13 | 是 |  |
| data/diagnostics/diag_20261219_203650.jsonl | 13 | 是 |  |
| data/diagnostics/diag_20261219_214736.jsonl | 2 | 是 |  |
| data/diagnostics/diag_20261219_215554.jsonl | 2 | 是 |  |
| data/diagnostics/diag_20261219_215935.jsonl | 1 | 是（仅 1 个有效 t 点，无法出现非单调） |  |
| data/diagnostics/diag_20261219_225457.jsonl | 1 | 是（仅 1 个有效 t 点，无法出现非单调） |  |
| data/diagnostics/diag_20261219_225610.jsonl | 8 | 是 |  |
| data/diagnostics/diag_20261219_225650.jsonl | 5 | 是 |  |
| data/diagnostics/diag_20261219_225702.jsonl | 2 | 是 |  |
| data/diagnostics/diag_20261220_085809.jsonl | 10 | 是 |  |
| data/diagnostics/diag_20261220_090203.jsonl | 9 | 是 |  |
