# RT_r6 报告 — live_server fast 帧"整秒桶误触发"候选

代号 RT_r6。HEAD=`f46327c`。范围：仅 `mahjong/live_server.py`（新增候选，默认关）+ `tests/test_rt_r6_fast_bucket.py`（新增）+ 本目录证据。
**未改** `vision_auto.py`（C_perc_r6 在改）、`table_memory.py`（ML_r11 在改）、`glasses*`、`config`、模型/规则。
改前备份 `live_server.py.bak_before`；改后 sha `3547CCCC…`。

## 一、结论（先说）

1. **误触发机制确认（确定性模拟复现）**：`fast` 判定里 `last_bucket=int(run_t)` 那一路是**结构性错误**——上一帧小数偏大时下一帧跨整秒会让 `run_t-last_bucket` 虚高近 1s，在 worker 并未落后（真实间隔 `run_t-last_t_seen` 很小）时误判 fast。
   - `_afl=1.1`（收口 §3 分析用的值）：模拟误触发率 **17–26%**，且**所有 fast 触发都是误触发**（fast_on=0）→ 与主线估的 14–21% 吻合。
   - `_afl=1.8`（**当前 HEAD 实际值**，主线似乎已上调作缓解）：worker 跟得上时模拟≈0%；但真实间隔落在 1.1–1.8s 的"中度滞后"帧仍会因跨 2 个整秒桶被误判。
2. **候选 `MAHJONG_FAST_BUCKET_FIX`（默认关）已实现**：去掉 `last_bucket` 那一路，只保留 `chase>0` 与真实间隔 `last_t_seen`。关闭态与原式**逐字节一致**（网格单测锁定）。
3. **1x ABBA 本轮未跑**：验证时用户 streamlit 工作台（端口 8501）在跑、且 C_perc_r6 持 `safe_lock` 跑 GPU 诊断，**不满足任务前置"0 个 python / 8501 未监听"**，按纪律不抢不扰。harness 已就绪（`e2e_abba_rt6.py`），待机器空闲即可跑。
4. 全量回归 **1166 passed, 2 deselected**（关闭态零回归）。

## 二、代码定位（`live_server.py`）
原式（约 3321 行）：
```python
fast = (chase > 0) or (last_t_seen is not None and (run_t - last_t_seen) >= _afl) \
       or (last_bucket is not None and (run_t - float(last_bucket)) >= _afl)
```
`last_bucket = run_bucket = int(run_t)`（整秒截断）是问题项；`last_t_seen = run_t`（真实上次处理时刻）是正确项。
**注意**：收口 §3 写 `_afl=AUTO_FAST_LAG=1.1`，但当前 HEAD `live_server.py:137` 实为 `AUTO_FAST_LAG=1.8`——请主线确认是否已有人上调作临时缓解（这会影响 1x 里 fast 帧实际占比）。

## 三、候选实现
- 新增纯函数 `_compute_fast(chase, last_t_seen, last_bucket, run_t, _afl, bucket_fix)`：`bucket_fix=False` 返回原三项 OR（逐字节一致）；`True` 去掉 `last_bucket` 项。
- 新增 `_fast_bucket_fix_enabled()`（`MAHJONG_FAST_BUCKET_FIX` 默认 `0`）。
- 主循环 `fast = _compute_fast(...)` 替换原内联式。关闭时行为完全不变。

## 四、验证

### 4.1 确定性模拟（`sim_fast_misfire.py` / `sim_fast_misfire.json`，CPU，无需 1x）
worker 跟得上（chase=0，步进~0.3s+抖动），42s 段：

| _afl | step | 平均 fast(off) | 平均误触发(off且非on) |
|---|---|---|---|
| 1.1 | 0.28–0.38 | 17.3–25.7% | **17.3–25.7%**（=全部 fast） |
| 1.8 | 0.28–0.38 | ~0% | ~0%（跟得上时） |

结论：机制坐实；`_afl=1.1` 下 fast 几乎全是误触发；`_afl=1.8` 下跟得上的稳态不再误触发，但中度滞后帧仍可能。候选对两种 _afl 都正确（去掉错误项）。

### 4.2 单测（`tests/test_rt_r6_fast_bucket.py`，**7 passed**）
- flag 默认关；关闭态与原始表达式在 (chase×last_t_seen×last_bucket×run_t×afl) 网格上逐点一致；
- 误触发场景（prev 42.9/bucket42 → 43.15，_afl=1.1）：off=True、on=False；
- 真实滞后（间隔2.0≥1.8）：off/on 都 True；chase>0 都 True；正常 0.3s 步进都不 fast；首帧无状态不 fast。

### 4.3 全量回归
`--basetemp=outputs/handoff_1226/_pt_rt6tmp` + deselect 两个存量环境用例：**1166 passed, 2 deselected**（108s）。live 相关子集（test_live / live_rt_fix / live_dynamic_fixes / live_time_grid）35 passed。

### 4.4 1x ABBA（**未跑，待空闲**）
harness `e2e_abba_rt6.py` 已按 ML_r10 `e2e_abba_r10.py` 适配：A(off)→B(on)→B(on)→A(off)，41s 起播 42s 墙钟，safe_lock；每帧记 `res["fast"]`+`input_t` → fast 占比 + 整秒桶误触发计数（fast 且真实间隔<AFL 且跨桶≥AFL），并 `L.eval_frames` 双口径 **(64,83)** 与 **(40,100)** 报 P/R/Top1/correct/churn/reentry/lag_p50/fps。跑前会再确认 0 python + 8501 down。

## 五、fast 帧上风向/新行多方向复核（仅建议，不改 vision_auto）
候选去掉 last_bucket 后，真正的滞后帧仍会 fast（合理，用于追赶）。fast 帧新行仅单方向 0° 分类，风向牌/倾斜牌易错名——建议 C_perc_r6 在 fast 帧对风向牌走多方向（`MAHJONG_FAST_WIND_FULL` 已有，默认关）或在 fast 帧对"新行"暂缓锁名，二者与 RT_r6 修复正交。

## 六、给主线的判读
- 若 1x 里 fast 占比确实高（尤其 _afl 仍按 1.1 或有中度滞后），本候选应能把误触发降到接近 0 并缩小 1x↔离线差距；**但需 1x ABBA 实测确认**，本轮未跑不夸大。
- 若当前 HEAD 已 1.8 且 GPU 稳态 worker 跟得上，1x fast 占比可能已很低，则本候选收益有限（主要防滞后抖动），仍建议保留默认关开关待主线在真实负载下评估。
- 下一步归因：1x↔离线 30–40pp 差距除 fast 外，还含 §26"64–70s 账本仅 4 行、慢启动"与旧行错位（ML_r11）。建议 1x 先固定时间栅格 + 记录每帧 fast/chase 以彻底定位。

## 200字摘要
RT_r6：确认 live_server fast 判定里 `last_bucket=int(run_t)` 整秒截断是结构性误触发源——确定性模拟复现：_afl=1.1 时 17–26% 帧误判 fast 且几乎全是误触发（与主线估的14–21%吻合），_afl=1.8（当前HEAD实际值，疑已上调缓解）稳态≈0 但中度滞后仍误判。做候选 `MAHJONG_FAST_BUCKET_FIX`（默认关）去掉 last_bucket 路、只留 chase+真实间隔 `last_t_seen`，关闭态与原式逐字节一致（网格单测锁定）。7新测+全量1166 passed 无回归。**1x ABBA 本轮未跑**：用户 streamlit(8501)在跑且 C_perc_r6 持锁跑GPU，不满足"0 python/8501 down"前置，按纪律不抢；harness 已就绪待空闲。未改 vision_auto/table_memory。

## 主线收口补记（2026-12-26 晚）
1. 确认当前 HEAD `AUTO_FAST_LAG=1.8`；r5 报告写 1.1 是沿用旧记忆，已在收口 r6 更正。
2. 主线在空闲机器上跑 1x 诊断（64–83s，73 帧）实测 fast 帧 **1/73（1.4%）**；随后 guard ABBA 四轮 fast 占比 1.3%/0/0/0。→ 稳态 GPU 1x 下 fast 误触发极少，本候选近乎 no-op，**保持默认关，不再投入 1x ABBA**；1x↔离线差距主因另查（见 `main_r7/report.md`）。
