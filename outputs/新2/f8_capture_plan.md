# F8 真机采集准备：hints 触发频次 / age / expired（新2 第三轮 2027-01-01）

## 1. 目标与口径

- **目标**：真机统一窗口（60–160s，与 DS A/B、RT 追拍、Qwen 事件层影子共用同一排期窗口）采集
  `hand_hint` 触发频次与 age/expired 分布，把 F8 超时降权的离线结论（上轮 n=7，不够）扩到
  **≥60 条 external hints**（或写明窗口内可得上限）。
- **口径**：只统计 **external** hints（= 真机 `hand_hint` 触发；EventShadow 自产的 internal hints 单独计数排除）。
  - age = `consumes_hint` link 的 t − hint 出生 t（不是 candidate.t_first）。
  - 降权系数 = `gang_candidate.hint_timeout_weight(age)`（≤0.8s→1.0；0.8–3.0s 线性→0；≥3.0s→0）。
  - `should_anchor` = 权重 ≥ 0.3（`hint_should_anchor`）。
  - 分桶：`le_0.8 / 0.8_1.5 / 1.5_3.0 / gt_3.0`。
- **红线**：不读留出段 280–320s（脚本 `_assert_not_holdout`）；只读影子日志，不写学习库。

## 2. 采集脚本（已就绪）

`outputs/新2/f8_hints_capture.py`：

```bash
# 真机采后（MAHJONG_EVENT_LAYER_SHADOW=1 时 Qwen 钩子把每帧证据写 evidence_*.jsonl 到该目录）：
.venv/Scripts/python.exe -X utf8 outputs/新2/f8_hints_capture.py \
    --dir <MAHJONG_EVENT_SHADOW_LOG_DIR> \
    --json-out outputs/新2/f8_capture_result.json

# 单文件 / 离线 shadow_tables 复核：
.venv/Scripts/python.exe -X utf8 outputs/新2/f8_hints_capture.py --evidence <evidence_xxx.jsonl>
.venv/Scripts/python.exe -X utf8 outputs/新2/f8_hints_capture.py \
    --shadow-tables outputs/handoff_1710/QWEN/shadow_tables_dense_40_100.json

# 合成自检（consumed / 降权 / 零权 / expired 四路径）：
.venv/Scripts/python.exe -X utf8 outputs/新2/f8_hints_capture.py --smoke
```

- `--evidence` 路径用 `mahjong.event_shadow.replay_log` 确定性重放 → 四表 → 统计（与 Qwen 离线重放同源同口径）。
- `--shadow-tables` 路径直接读 dump_tables JSON（无帧时间轴 → 不算速率，只算 age/expired/分桶）。
- `--dir` 自动发现 `evidence_*.jsonl` 与 `shadow_tables*.json` 并汇总。

## 3. 冒烟结果（本轮实跑）

### 3.1 合成自检 `--smoke`：**11/11 PASS**（`outputs/新2/_smoke/f8_smoke.json`）

| 项 | 值 |
|---|---|
| external hints_total | 4（另有 internal 1 条已排除 `n_internal_excluded=1`） |
| consumed / expired | 3 / 1 |
| consumed ages | `[0.0, 2.0, ≥3.0]`（第 3 条在 Qwen 1810 F8 语义下由 ledger 行在 t=50 消费 → age 10.0，仍落 gt_3.0 桶） |
| downweighted / zero_weight | 2 / 1 |
| should_anchor | 2（age 0 与 2.0；age ≥3.0 为 0 权不锚） |
| 分桶 | le_0.8=1, 0.8_1.5=0, 1.5_3.0=1, gt_3.0=1 |
| rate/min / 100s 窗口预期 / 达 60 所需窗口 | 4.0 / — / 9（合成流 60s 跨度） |

### 3.2 离线 shadow_tables 复核（三段 7 hints，与上轮一致）

`outputs/新2/f8_capture_offline_smoke.json`：hints_total=**7**、consumed=6、expired=1（14.3%）、
downweighted=1、zero_weight=1、ages `[0.0,0.0,0.0,0.0,0.0,3.0]`。
→ 脚本在离线真实产物上与上轮 `f8_diagnostics_stats.py` 数字完全一致（口径自洽）。

## 4. 样本量目标与窗口估算

- 上轮可得样本：dense_40_100 60s 窗口 5 条 + sparse_40_100 60s 窗口 2 条 = **7 条**（两套配置各 60s）。
  即平均 ≈ **3.5 条/60s**（0.058 条/s）。
- 统一 100s 窗口（60–160s）按此速率：**≈5.8 条/趟**。
- 达 **≥60 条 external hints**：需 **≈11 趟** 100s 统一窗口（累计采集 ≥约 1030s）；
  若每趟只跑 1 次 100s 窗口，则 60 条目标**单窗口不可达**（上限 ≈5–10 条/趟，按 dense 5→8 折算）。
  脚本会按真机实际 `rate_per_min` 自动算 `expected_per_window_100s` 与 `windows_needed_for_target`，
  采完一趟即可用实测速率更新排期。
- 若排期只能给 1 个统一窗口：如实报告「单窗口可得上限」并把多趟累计列入下轮窗口需求。

## 5. 判读线（采后）

1. `hints_total`（external）≥60 → F8 阈值（0.8s/3.0s、floor 0.3）可用真机 age 分布校准；
2. `expired_rate`（未消费即过期）与 `consumed_downweighted/zero_weight` 比例 → 判「超时降权」是否真能少错锚；
3. ages 落入 0.8–3.0s 的比例若高 → 证明超时降权有实际作用面；若几乎全 ≤0.3s → 降权边际收益低（如实报）。

## 6. 待验证

- 真机 `MAHJONG_EVENT_SHADOW_LOG_DIR` 目录实际产出 evidence_*.jsonl 的路径/命名需在统一窗口首趟确认（Qwen 钩子默认落临时目录）；
- 真机 external hint 触发率是否与离线 60s 窗口同量级（离线为稀疏-稠密两套配置，真机为默认 `cpu_river_fast_rel` 预设）。
