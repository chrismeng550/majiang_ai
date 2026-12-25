# M1 增量死牌账本：实现、离线基准与参数推荐

- 交付文件（仅此 5 个新增，未改任何既有文件）：
  `mahjong/dead_ledger.py`、`tests/test_dead_ledger.py`、`outputs/pkg_live/m1_dead_ledger_eval.py`、
  `outputs/pkg_live/m1_dead_ledger_results.json`、`outputs/pkg_live/report_m1_dead_ledger.md`
- 单测：`.venv/Scripts/python.exe -X utf8 -m pytest tests/test_dead_ledger.py -q` → **12 passed**（纯逻辑，未加载 ONNX）。
- 回放口径：直接把 `cache_dyn_40_100_s3.pkl`（稠密 0.3s，201 帧）与 `cache_dyn_40_100.pkl`（稀疏 0.9s，67 帧）的 `it["rows"]` 喂给 `DeadLedger.update(t, rows, motion=it["motion"], hand_boxes=[])`，逐帧 `snapshot()` 交 `dead_ledger_eval_lib.eval_frames(frames, (40,100))`；`280-320` 留出仅在参数选定后跑 1 次（`--run-holdout`），未用于调参。

---

## 1. 最优参数与对比基线

### 1.1 最优配置（`config_best`）
```python
DeadLedgerConfig(
    match_px=45.0, cand_match_px=50.0, window_s=4.5, min_hits=4,
    min_vote_share=0.85, settle_dist_px=20.0, hand_band_y_ratio=0.64,
    cand_ttl_s=4.0, copies_limit=4, claim_policy="keep", enable_claim=True,
    min_sharpness_vote=100.0, min_top_score=1.0, min_det_agree=0.5,
)
```
调参网格 54 组（`min_hits∈{2,3,4} × window_s∈{2.4,3.0,4.5} × min_vote_share∈{0.7,0.85,0.95} × min_det_agree∈{0,0.5}`，其余固定），按 `0.5×(F1_dense+F1_sparse)` 选优，最高 0.3654（grid 51）。

### 1.2 调参段（40–100s）全口径对照

| 配置 | P | R | Top1 | 相邻切换 | 位置消失 | 同位置改名 | 顺序逆序对(切换帧) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **稠密** 生产基线 | 0.7402 | 0.8104 | 0.9397 | 200 | 71 | 42 | 86 (17) |
| 稠密 history_rows_only（去 stale/hand 前） | 0.5019 | 0.7951 | 0.8935 | 200 | 66 | 56 | 199 (24) |
| 稠密无记忆输入上限 | 0.7736 | 0.8777 | 0.9599 | 200 | 193 | 115 | 801 (127) |
| **稠密 DeadLedger 最优** | **0.3613** | **0.3945** | **0.5759** | 200 | **2** | **0** | **0 (0)** |
| 稠密 保守（hits4/win2.4/sh0.95/agree0.5） | 0.2753 | 0.2997 | 0.5185 | 200 | 2 | 0 | 0 (0) |
| 稠密 激进（hits2/win4.5/sh0.7/agree0） | 0.2536 | 0.4312 | 0.5203 | 200 | 4 | 0 | 0 (0) |
| **稀疏** 生产基线 | 0.6235 | 0.6483 | 0.8689 | 66 | 35 | 27 | 12 (6) |
| 稀疏 history_rows_only | 0.4895 | 0.6391 | 0.8196 | 66 | 30 | 27 | 19 (6) |
| 稀疏无记忆输入上限 | 0.7519 | 0.8899 | 0.9732 | 66 | 83 | 55 | 319 (43) |
| **稀疏 DeadLedger 最优** | **0.3803** | **0.3303** | **0.5745** | 66 | **1** | **0** | **0 (0)** |
| 稀疏 保守 | 0.2791 | 0.0367 | 0.3529 | 66 | 0 | 0 | 0 (0) |
| 稀疏 激进 | 0.1934 | 0.3058 | 0.3817 | 66 | 1 | 0 | 0 (0) |

### 1.3 留出集一次性验收（280–320s，参数确定后仅跑 1 次）

| 配置 | P | R | Top1 | 相邻切换 | 位置消失 | 同位置改名 | 顺序逆序对(切换帧) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 生产基线 | 0.8132 | 0.8605 | 0.9867 | 44 | 31 | 12 | 18 (4) |
| 无记忆输入上限 | 0.7957 | 0.8605 | 0.9367 | 44 | 68 | 72 | 354 (42) |
| **DeadLedger 最优（同参）** | **0.3333** | **0.3140** | **0.4576** | 44 | 2 | 1 | **0 (0)** |
| DeadLedger `enable_claim=False` | 与开 claim 完全一致 | | | | | | |

留出集结论：**准确率明显低于生产基线，但账本稳定性（零顺序逆序）保持**，如实报告，未回头调参刷留出。

---

## 2. 明确回答三个核心问题

**① 死牌「不改名/不消失/不换序」是否 100% 成立？**
- **账本内部 100% 成立**：`_dead` 只追加、无自动删除路径，`tile/seq/first_t/confirmed_t` 入帐后永不改写；12 个单测逐一验证。churn 中残留的稠密 `removed_events=2`、稀疏 `1`、留出 `2` 与留出 `renamed_at_pos_events=1` 不是账本删改，而是评测库 `filter_output_rows` 按当前框坐标过滤副露带造成的“展示层进出”；账本自身序列始终按 seq 升序，`order_inversions=0`。
- `user_fix` 是唯一人工改/删通道，产生 tombstone 与 `removed_ids`；`copies_limit=4` 后新同牌候选标 `overflow=True` 留候选池 TTL 淘汰（60s 稠密回放 `overflow_rejected=1`，未顶掉旧死牌）。

**② 相比生产基线 precision/recall 提升还是下降？**
- **显著下降**：稠密 P 0.7402→0.3613（−37.9pp）、R 0.8104→0.3945（−41.6pp）；稀疏 P 0.6235→0.3803（−24.3pp）、R 0.6483→0.3303（−31.8pp）；留出 P 0.8132→0.3333、R 0.8605→0.3140。
- **卡掉召回的具体参数**：`min_hits=4 + window_s=4.5 + min_vote_share=0.85 + min_det_agree=0.5 + min_top_score=1.0 + min_sharpness_vote=100` 这套高门槛只让 20 条候选晋升（稠密终态 20 条，稀疏 13 条），而 GT 39 个快照累计 327 次观测；放宽到 `min_hits=2/window_s=4.5/share=0.85/agree=0` 召回升到 0.4679 但 Top1 掉到 0.52；`min_top_score/min_sharpness_vote` 单独放松基本不变。更关键的不是门槛，而是**死牌锚点被旧名字锁死后占据后续真牌位置**（见下）。
- **诊断拆解**（`structural_diagnosis`，稠密最优）：39 个匹配快照中 GT 共 327 行、账本 357 行（每帧仅多 2.21 行！），其中 **271 行位置在 GT 45px 内**，但只有 **129 行牌名正确**（Top1=0.5759）。即精度损失主因**不是多出条目**，而是 **142 个「位置对上、牌名错」**（旧锚点锁错名后一直占着真牌落点）。相反，生产 `history_rows_only` → 基线经 stale/hand 过滤后稠密 P 0.5019→0.7402、R 0.7951→0.8104，稀疏 P 0.4895→0.6235、R 0.6391→0.6483，说明生产过滤剔除了大量占位的幽灵行，反而同时抬升 P/R。
- **入帐时刻 GT 支持率**：最优配置 20 条 DEAD 中，仅 6 条在确认时刻 ±0.45s/45px 有同名牌 GT、1 条附近 GT 是别的牌名、13 条该时刻无全量 GT 快照支撑（首个全量 GT 快照在 64.146s，之前入帐条目因四不变永久留存）。

**③ 稀疏缓存是否把基线 64.8% 召回救回到无记忆上限 88.99%？**
- **没有**：稀疏 R=0.3303，比基线 0.6483 更低，距输入上限 0.8899 差 56pp。根本原因是稀疏 0.9s 采样下 4.5s 窗口最多 5 帧，`min_hits=4` 且 `det/cls` 一致门把多数新牌挡在候选池直至 TTL 过期；若把 `min_hits` 降到 2、窗口 2.4s，稀疏 R 仅到 0.3578、P 0.2427，仍救不回。要救稀疏召回必须依靠主会话的跨帧复核/known_boxes 与更完整的候选晋升证据，单纯调本模块参数做不到。

---

## 3. 误锁 case 归因（best 配置，≤40 条，共 14 条）

`admission_errors` 完整明细见 `m1_dead_ledger_results.json`。分类统计：

| 归因类别（基于通用质量/一致性统计） | 条数 | 占比 |
| --- | ---: | ---: |
| `spurious_detection_or_drift`（无 GT 支撑、清晰度/质量正常，多为重复框/宽框或已移走牌的漂移锚点） | 12 | 85.7% |
| `classification_true_error`（附近 GT 有牌但牌名不同） | 1 | 7.1% |
| `low_texture_or_quality`（sharpness<150 或 quality<0.5） | 1 | 7.1% |

典型案例（误锁主要来自**邻近重复框/漂移与稀疏 GT 空档**，不是低纹理，也不是单纯分类真错）：
- `ledger_id=6` 发财 @75.4s，附近 45px GT 为 `西风@74.96(d=35.6)`，`top_det_tile=北风`，`share=1.0`、`sharpness=893.5` → 分类真错/跨牌混票。
- `ledger_id=9` 8万 @76.0s、`10` 北风 @76.6s：`top_det_tile=西风`、`sharpness=767.4`、`share≈0.86` → 同一高质量检测框在多帧里被不同候选共享导致错名。
- `ledger_id=3/4` 北风&西风 @61.9s：同帧同 `sharpness=1019.4` 的两个相邻候选（宽框重复检测），GT 此时刻无全量快照，永久留在账本。
- `ledger_id=1/2` 1筒 @40.9s、50.8s：GT 全量快照尚未开始（<64.146s），入帐证据 `share=1.0`、`det=1筒`、`sharpness>700`，属于“无 GT 覆盖时段的合法入帐”，但在全量快照口径下变成永久多余行。

---

## 4. 参数取值依据

所有参数均为通用物理/概率量，**不含时间戳/帧号/坐标→牌名硬编码**：
- `match_px=45`：与评测库 45px 一对一口径一致，约 0.5 张牌宽，允许小幅抖动而不吞并相邻牌（相邻牌中心约 110px）。
- `cand_match_px=50`：略大于死牌匹配，容纳候选未入帐前的轻微漂移，小于相邻牌间距。
- `window_s=4.5`：同时兼容 0.3s（15 帧）与 0.9s（5 帧）采样，网格中稀疏段在 4.5s 最稳。
- `min_hits=4`、`min_vote_share=0.85`、`min_det_agree=0.5`、`min_top_score=1.0`：抑制单帧误检与 detector/classifier 冲突（入帐证据要求检测名与分类名至少半数一致）。
- `min_sharpness_vote=100`：模糊/低纹理帧不给牌名票（真牌边框 sharpness 多在 200+，侧壁误认 <150）。
- `settle_dist_px=20`：要求最近观测相对锚点与最近两次观测位移稳定，避免牌还在手/被推时入帐。
- `cand_ttl_s=4.0`、`copies_limit=4`：候选超时淘汰不闪烁；4 张上限是麻将物理硬约束。
- `claim_min_age_s=3.0`、`claim_move_dist_px=180.0`、`claim_min_meld_rows=2`：副露认领保守判据，宁可漏标不误挪死牌；`claim_policy="keep"` 使 CLAIMED_MELD 仍留在 snapshot 且 `pool_tiles()` 保留（副露牌仍亮在桌面，记牌扣除不丢）。

---

## 5. 速度基准与分类节省估算

`DeadLedger.update()` 纯 Python 耗时（含 warp_box、匹配、候选晋升）：
- 稠密 201 帧：**mean 0.9197 ms / p95 2.4872 ms / max 3.0596 ms**；
- 稀疏 67 帧：**mean 0.6222 ms / p95 1.2417 ms / max 1.6077 ms**；
- 远低于 5 ms/帧目标，跟踪保活不再是瓶颈。

按缓存行数估算「不跳过死牌分类 vs 跳过死牌分类」：
- 稠密 1681 行输入中，**884 行（52.59%）** 命中已入帐死牌锚点，可直接传 `known_boxes` 跳过单张分类复核，仅需处理 797 行新增/候选行；
- 稀疏 557 行中 **240 行（43.09%）** 可跳过，仅需处理 317 行。
- 随死牌累积，越到后段跳过比例越高（按当前单帧分类 347ms 量级估算可省约一半分类张数，具体墙钟节省由主会话 1x 实测确认）。

---

## 6. 交给主会话的修改建议（基于实跑数据）

1. **不要把原始 `it["rows"]` 直接喂给 DeadLedger 就替换生产链路**：本模块在原始行上 Top1 仅 0.58（生产 0.94），四不变会把早期错名永久锁死。建议主会话在 `TableMemory` **已确认/已复核的轨迹行**（`confirmed=True` 且 `known_boxes` 复核后的 `tile`）出口接入 DeadLedger，或把死牌锚点反传给 `vision_auto.analyze_frame(known_boxes=...)` 跳过复核；这样入帐证据直接继承生产 Top1。
2. **HUD 显示与死牌账本分离**：四不变账本（`snapshot()`）用于记牌扣除（`pool_tiles()`）与稳定 ID/顺序；HUD 未归属栏建议用 `river_rows()` 或主会话现有可见性过滤作视图，而不是把累计账本原样铺到「当前可见桌面」快照上（当前 eval_frames 用 snapshot 对可见 GT，P 被历史条目结构性压低）。
3. **入帐延迟**：推荐 `window_s=4.5, min_hits=4` 时新牌稳定后约 1.2–1.5s 入帐（稠密）/ 2.7–3.6s（稀疏）；若主会话接入已确认行，可把 `min_hits` 降到 2–3、`window_s` 降到 1.5–2.0 以缩短延迟，仍需保留 `min_det_agree` 与 `copies_limit`。
4. **默认 `enable_claim=True` + `claim_policy="keep"`**：三缓存开/关 claim 的 P/R/churn 完全一致（claim 事件仅 1–3 次，判据保守），但语义正确（被碰走的牌仍计入 `pool_tiles()`），建议默认开。
5. **下一步改进方向**：死牌被推动后的锚点重定位（当前只做 ≤0.25 牌宽/帧的限幅 EMA，推走 1.2 张牌时锚点会停在旧位置并吞掉新牌，这是 142 个「位置对但名错」的主要来源之一）；可在主会话侧用 `_pair_transfers`/光流为死牌提供受控位移事件，再写入 DeadLedger 的位置更新接口，绝不改牌名/seq。

---

## 附：`git status --short` 原文

```text
M outputs/pkg_live/prof_1x_phases.py
 M outputs/pkg_live/rt_eval_0_90.py
 M outputs/pkg_live/sweep_rt_throughput.py
?? mahjong/dead_ledger.py
?? outputs/pkg_live/ab_playdense_stat.py
?? outputs/pkg_live/abpd_OFF_0.json
?? outputs/pkg_live/abpd_OFF_1.json
?? outputs/pkg_live/abpd_OFF_2.json
?? outputs/pkg_live/abpd_ON_0.json
?? outputs/pkg_live/abpd_ON_1.json
?? outputs/pkg_live/bench_white_off.json
?? outputs/pkg_live/bench_white_on.json
?? outputs/pkg_live/m1_dead_ledger_eval.py
?? outputs/pkg_live/m1_dead_ledger_results.json
?? outputs/pkg_live/main_deadledger_baseline_clean.json
?? outputs/pkg_live/main_ledger_churn_baseline.json
?? outputs/pkg_live/main_ledger_fullsnap_baseline.json
?? outputs/pkg_live/main_ledger_gt_baseline.json
?? outputs/pkg_live/pdense_NEW_r4.json
?? outputs/pkg_live/pdense_OLD_r5.json
?? outputs/pkg_live/pdense_holdout_check.json
?? outputs/pkg_live/pdense_holdout_check.py
?? outputs/pkg_live/prof_1x_phases.json
?? outputs/pkg_live/report_m1_dead_ledger.md
?? outputs/pkg_live/rt_sweep_A_r0.json
?? outputs/pkg_live/rt_sweep_A_r5.json
?? outputs/pkg_live/rt_sweep_B.json
?? outputs/pkg_live/rt_sweep_C.json
?? outputs/pkg_live/rt_sweep_D.json
?? outputs/pkg_live/rt_sweep_E.json
?? outputs/pkg_live/rt_sweep_E_r1.json
?? outputs/pkg_live/rt_sweep_E_r3.json
?? outputs/pkg_live/rt_sweep_F.json
?? outputs/pkg_live/rt_sweep_G.json
?? outputs/pkg_live/rt_sweep_G_r2.json
?? outputs/pkg_live/rt_sweep_G_r4.json
?? outputs/pkg_live/rt_sweep_throughput.json
?? outputs/pkg_live/rt_sweep_throughput_rep.json
?? tests/test_dead_ledger.py
```
