# 诊断日志异常扫描汇总

- 扫描文件：29 份 jsonl（`data/learning/diagnostics/*.jsonl`、`data/diagnostics/*.jsonl`）
- 候选总数：175
- 已覆盖：15；未覆盖：160
- 覆盖口径：以日志 `session` 前 6 位作为“同日志”标识，在失败案例 `证据来源` 中出现且 `t` 差 ≤0.8s 视为命中；命中填写案例序号，多个用 `;` 分隔。
- 异常类型：① jump 转移；② tile_changed≥2；③ removed→new 重建；④ n_targets 骤降；⑤ turn.collision 0→>0。

## 五类条数

| 异常类型 | 条数 |
|---|---:|
| jump 转移 | 4 |
| tile_changed≥2 | 47 |
| removed→new 重建 | 106 |
| n_targets 骤降 | 3 |
| turn.collision 0→>0 | 15 |

## 按日志分布

| 日志文件 | jump 转移 | tile_changed≥2 | removed→new 重建 | n_targets 骤降 | turn.collision 0→>0 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| data/learning/diagnostics/麻将素材1_04cc5d59d739_20261220_140244.jsonl | 1 | 2 | 45 | 2 | 2 | 52 |
| data/learning/diagnostics/麻将素材1_04cc5d59d739_20261220_141253.jsonl | 0 | 0 | 0 | 0 | 0 | 0 |
| data/learning/diagnostics/麻将素材1_167665ba3d48_20261219_214947.jsonl | 0 | 2 | 0 | 0 | 0 | 2 |
| data/learning/diagnostics/麻将素材1_2996229bc08b_20261220_170157.jsonl | 0 | 0 | 32 | 1 | 2 | 35 |
| data/learning/diagnostics/麻将素材1_37606cfd318e_20261220_152241.jsonl | 0 | 2 | 8 | 0 | 1 | 11 |
| data/learning/diagnostics/麻将素材1_37606cfd318e_20261220_152734.jsonl | 0 | 0 | 0 | 0 | 0 | 0 |
| data/learning/diagnostics/麻将素材1_cda17f5394b0_20261219_201047.jsonl | 1 | 4 | 1 | 0 | 2 | 8 |
| data/learning/diagnostics/麻将素材1_d96090781656_20261219_204403.jsonl | 0 | 0 | 0 | 0 | 0 | 0 |
| data/learning/diagnostics/麻将素材1_d96090781656_20261219_204444.jsonl | 0 | 3 | 2 | 0 | 0 | 5 |
| data/learning/diagnostics/麻将素材1_dc80071b47cc_20261219_212335.jsonl | 1 | 0 | 5 | 0 | 1 | 7 |
| data/diagnostics/diag_20261219_194630.jsonl | 0 | 2 | 0 | 0 | 0 | 2 |
| data/diagnostics/diag_20261219_194742.jsonl | 0 | 4 | 1 | 0 | 0 | 5 |
| data/diagnostics/diag_20261219_194757.jsonl | 0 | 2 | 2 | 0 | 1 | 5 |
| data/diagnostics/diag_20261219_194809.jsonl | 0 | 4 | 3 | 0 | 1 | 8 |
| data/diagnostics/diag_20261219_194831.jsonl | 0 | 2 | 1 | 0 | 0 | 3 |
| data/diagnostics/diag_20261219_194844.jsonl | 1 | 2 | 2 | 0 | 1 | 6 |
| data/diagnostics/diag_20261219_194859.jsonl | 0 | 6 | 1 | 0 | 1 | 8 |
| data/diagnostics/diag_20261219_203042.jsonl | 0 | 2 | 1 | 0 | 0 | 3 |
| data/diagnostics/diag_20261219_203428.jsonl | 0 | 2 | 0 | 0 | 0 | 2 |
| data/diagnostics/diag_20261219_203650.jsonl | 0 | 4 | 0 | 0 | 0 | 4 |
| data/diagnostics/diag_20261219_214736.jsonl | 0 | 0 | 0 | 0 | 0 | 0 |
| data/diagnostics/diag_20261219_215554.jsonl | 0 | 0 | 0 | 0 | 0 | 0 |
| data/diagnostics/diag_20261219_215935.jsonl | 0 | 0 | 0 | 0 | 0 | 0 |
| data/diagnostics/diag_20261219_225457.jsonl | 0 | 0 | 0 | 0 | 0 | 0 |
| data/diagnostics/diag_20261219_225610.jsonl | 0 | 2 | 0 | 0 | 1 | 3 |
| data/diagnostics/diag_20261219_225650.jsonl | 0 | 0 | 0 | 0 | 1 | 1 |
| data/diagnostics/diag_20261219_225702.jsonl | 0 | 0 | 0 | 0 | 0 | 0 |
| data/diagnostics/diag_20261220_085809.jsonl | 0 | 2 | 2 | 0 | 1 | 5 |
| data/diagnostics/diag_20261220_090203.jsonl | 0 | 0 | 0 | 0 | 0 | 0 |

## 未被现有 29 条案例覆盖的候选 Top10

严重度顺序：jump > 换牌≥2 > 重建 > 骤降 > 碰撞。

| 排名 | 严重度 | 日志文件 | t | t_ms | frame | 异常类型 | track_id | 详情 |
|---:|---:|---|---:|---:|---:|---|---|---|---|
| 1 | 1 | data/diagnostics/diag_20261219_194844.jsonl | 99.0 | 99000 | 12 | jump 转移 | 9 | prev_bbox=[1054.7,353.8,1142.1,408.0]; bbox=[966.0,351.8,1079.1,413.3]; dist_tiles=0.87 |
| 2 | 2 | data/learning/diagnostics/麻将素材1_d96090781656_20261219_204444.jsonl | 63.556 | 63556 | 144 | tile_changed≥2 | 27 | tile 3条→2条; 该轨迹改判次数=3; class_conf=0.339; top3=[{"tile":"3条","p":0.339},{"tile":"2条","p":0.168},{"tile":"2万","p":0.081}] |
| 3 | 2 | data/learning/diagnostics/麻将素材1_d96090781656_20261219_204444.jsonl | 63.856 | 63856 | 145 | tile_changed≥2 | 27 | tile 2条→3条; 该轨迹改判次数=3; class_conf=0.381; top3=[{"tile":"3条","p":0.381},{"tile":"2条","p":0.144},{"tile":"2万","p":0.038}] |
| 4 | 2 | data/learning/diagnostics/麻将素材1_167665ba3d48_20261219_214947.jsonl | 65.003 | 65003 | 84 | tile_changed≥2 | 12 | tile 2条→3条; 该轨迹改判次数=2; class_conf=0.433; top3=[{"tile":"3条","p":0.433},{"tile":"2条","p":0.118},{"tile":"5条","p":0.038}] |
| 5 | 2 | data/learning/diagnostics/麻将素材1_d96090781656_20261219_204444.jsonl | 65.219 | 65219 | 149 | tile_changed≥2 | 27 | tile 3条→北风; 该轨迹改判次数=3; class_conf=0.131; top3=[{"tile":"3条","p":0.131},{"tile":"北风","p":0.107},{"tile":"白板","p":0.088}] |
| 6 | 2 | data/learning/diagnostics/麻将素材1_167665ba3d48_20261219_214947.jsonl | 66.182 | 66182 | 87 | tile_changed≥2 | 12 | tile 3条→北风; 该轨迹改判次数=2; class_conf=0.139; top3=[{"tile":"3条","p":0.139},{"tile":"北风","p":0.134},{"tile":"9万","p":0.074}] |
| 7 | 2 | data/diagnostics/diag_20261219_225610.jsonl | 68.3 | 68300 | 2 | tile_changed≥2 | 4 | tile 2筒→西风; 该轨迹改判次数=2; class_conf=0.16; top3=[{"tile":"8条","p":0.16},{"tile":"2万","p":0.134},{"tile":"3条","p":0.118}] |
| 8 | 2 | data/diagnostics/diag_20261220_085809.jsonl | 68.3 | 68300 | 2 | tile_changed≥2 | 4 | tile 2筒→西风; 该轨迹改判次数=2; class_conf=0.16; top3=[{"tile":"8条","p":0.16},{"tile":"2万","p":0.134},{"tile":"3条","p":0.118}] |
| 9 | 2 | data/diagnostics/diag_20261219_225610.jsonl | 68.6 | 68600 | 3 | tile_changed≥2 | 4 | tile 西风→2筒; 该轨迹改判次数=2; class_conf=0.18; top3=[{"tile":"8条","p":0.18},{"tile":"2万","p":0.167},{"tile":"3条","p":0.094}] |
| 10 | 2 | data/diagnostics/diag_20261220_085809.jsonl | 68.6 | 68600 | 3 | tile_changed≥2 | 4 | tile 西风→2筒; 该轨迹改判次数=2; class_conf=0.18; top3=[{"tile":"8条","p":0.18},{"tile":"2万","p":0.167},{"tile":"3条","p":0.094}] |
