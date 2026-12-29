# RT 报告（2026-12-30）：方向判别几何回绑 + 检测调度诊断

执行模型 RT。基线 HEAD `27d0e27`。**未做任何 git 写操作；未读留出段 `cache_dyn_280_320.pkl`；未改 `ml_r12_*`/`ml_r13_*`/`live_server.py`。**

## 结论（先说）

- **任务一（方向判别）已实现**：`_rebind_occluded` / `_revive_gone` 的几何通道只在 (a) 检测无牌名、(b) 检测牌名 == 已锁 label、(c) 尺寸连续（宽高比差 ≤ `size_ratio`）且归一位移 ≤ 0.5 张牌 时放行；异名高置信在 in_place 也拒。9 个单测全过。
- **任务二离线：过门禁** —— 稠密 PROD paired dP +0.51 / dR +1.53 / dTop1 +0.41（raw_gt 与 dedup_gt 一致），稀疏逐位不变；RAW 稠密 dR +1.83 但 dP -2.00（PROD 视图门禁以 PROD 为准，过）。
- **任务三真机 1x：不建议接入** —— 干净回折轮配对（剔除首趟预热）`dr1 vs base2` dP +1.63 / dR -4.20 / dTop1 +1.72；但同臂两趟方差极大（`dr1 vs dr2` dP -11.72），`dr2` 比基线第二趟还差（dP -9.60）。方差主导、信号不可重复，**不建议接入**；预设未改、开关保持默认关。
- **任务四：诊断完成，候选 `mahjong/rt_detect_sched_cand.py`（默认关）已交付**，纯函数 `plan_detect_calls` 与生产口径逐字对齐；非 fast 帧每帧跑 2–4 次 D-FINE 家族调用，fast 帧只跑 1 次宽 ROI。未上真机。

## 1. 任务一：方向判别（改动）

| 文件 | 改动 |
|---|---|
| `mahjong/tm_transfer.py` `_rebind_occluded` | `geo_locked` 分支增加方向判别：无牌名 / 同名 /（宽高比差 ≤ `size_ratio` 且位移 ≤ 0.5 张牌）之一才放行，否则 `continue`；异名高置信在任何距离都拒 |
| `mahjong/tm_transfer.py` `_revive_gone` | `geo_locked`（只在 `in_place`）同样加方向判别；`protected` 轨迹（user_fixed/event_frozen/mark_key）仍走原保护语义；displaced 路径仍走原异名门 |
| `tests/test_dead_tile_rebind.py` | 9 个单测全部通过（原 6 个 geo_rebind + 3 个 release_to_gone；方向判别后 `test_geo_rebind_on_high_conf_mismatch_revives_original` 仍过——异名检测在原位且宽高比一致、位移 0 ≤ 0.5，走 (c) 放行） |

## 2. 任务二：离线 A/B（只准稠密+稀疏，`MAHJONG_WHITE_FIX=1` + `_white_fixture_reject`）

基线臂 = 生产现状（`cpu_river_fast_rel` 预设 + `MAHJONG_ML_R12_RELEASE=1`）；候选臂 = 基线 + `MAHJONG_DEAD_TILE_REBIND=1`。完整生产视图；RAW = `_drop_stale_occluded_history(8)` 后，PROD = 全链。

### 稠密（40–100s，`cache_dyn_40_100_s3.pkl`）

| 臂 | RAW P/R/T1 | RAW churn | PROD P/R/T1 | PROD churn | rel / r12 / rev |
|---|---|---|---|---|---|
| base_r12 | 0.8108 / 0.8257 / 0.9747 | [70, 36, 69] | 0.8807 / 0.7676 / 0.9843 | [70, 23, 17] | 10 / 6 / 1 |
| cand_dr_r12 | 0.7908 / 0.8440 / 0.9650 | [66, 36, 81] | **0.8858 / 0.7829 / 0.9884** | [71, 27, 24] | 10 / 9 / 1 |

PROD paired（共同快照，raw_gt 与 dedup_gt m45 一致）：**dP +0.51 / dR +1.53 / dTop1 +0.41**（dcorrect +5）。门禁：PROD dP ≥ 0 ✓、dTop1 ≥ 0 ✓、dR 不明显掉 ✓。RAW 视图 dP -2.00（由 PROD 视图的 R12 接手抵消）。

### 稀疏（40–100s，`cache_dyn_40_100.pkl`）

两臂**逐位相同**（RAW/PROD P/R/T1/churn 全等，rel=1、r12=4、rev=0）：稀疏段方向判别通道零触发。

## 3. 任务三：真机 1x 四趟 ABBA（60–100s，`麻将素材1.mp4`）

脚本 `outputs/handoff_1230/RT/ab_dr_1x.py`（复用 `COORD_cpu_1x_ab --child`，独占 `RT.lock`，`subprocess.run` + timeout 回收）。顺序 `rel_r12, rel_r12_dr, rel_r12_dr, rel_r12`，首趟为预热。

| 趟 | 臂 | P | R | Top1 | churn [removed, renamed, order_inv] | snaps |
|---|---|---|---|---|---|---|
| 0（预热） | rel_r12 | 0.6444 | 0.5701 | 0.7291 | [31, 2, 2] | 38 |
| 1 | rel_r12_dr | 0.7654 | 0.6419 | 0.8326 | [33, 12, 19] | 37 |
| 2 | rel_r12_dr | 0.6408 | 0.4968 | 0.7136 | [33, 6, 17] | 38 |
| 3 | rel_r12 | 0.7399 | 0.6697 | 0.8022 | [34, 11, 35] | 39 |

干净回折轮配对（剔除首趟，`COORD_paired_eval` 共同快照 m45）：

| 配对 | n_common | raw_gt dP/dR/dTop1 | dedup_gt dP/dR/dTop1 |
|---|---|---|---|
| dr1 vs base2（候选 vs 基线第二趟） | 37 | **+1.63 / -4.20 / +1.72** | +1.63 / -4.42 / +1.72 |
| dr2 vs base2 | 38 | -9.60 / -16.78 / -8.79 | -9.60 / -17.67 / -8.79 |
| dr1 vs dr2（同臂两趟） | 36 | -11.72 / -13.04 / -11.37 | -11.72 / -13.78 / -11.37 |

**判定：不建议接入。** 基线两趟之间 dP 差 9.35pp（预热趟 vs 第二趟），候选两趟之间 dP 差 11.72pp——同臂方差已大于候选增量（+1.63pp），且 `dr2` 明显劣于基线第二趟。GT 快照仅 37–39 个、lag ~0.8s，配对信号不可重复；离线门禁虽过，但真机未复现。预设 `cpu_river_fast_rel_preset_env` 未改，`MAHJONG_DEAD_TILE_REBIND` 保持默认关。

注：本轮 1x 脚本首次运行在汇总阶段因 `churn` 字典下标 bug 崩溃（四趟数据已落盘，锁已由 finally 清理），已修复为按键名取 churn 并直接从落盘 JSON 完成配对分析。

## 4. 任务四：检测调度去重诊断

调用点（逐字对齐生产）：`vision_auto.analyze_frame`（整帧 D-FINE `_detect`，`skip_full_detect` 时跳过）、`vision_hand._hand_candidates`（D-FINE 手牌候选 ≥ `HAND_YOLO_SKIP_MIN=10` 时跳过 YOLO）、`vision_analyze._stage_table_dets`（wide_once 一次宽 ROI / 中央 ROI / meld ROI 每 4 帧追加 2 次 / roi_redetect 默认关）、`live_worker._analyze_stage`（fast 帧叠加 wide_once + skip_hand）。

纯函数 `plan_detect_calls` 统计（`mahjong/rt_detect_sched_cand.py`，默认关 `MAHJONG_RT_DETECT_SCHED`）：

| 帧形态 | full D-FINE | wide ROI | central ROI | meld ROI | hand YOLO | D-FINE 家族调用数/帧 |
|---|---|---|---|---|---|---|
| fast（wide_once + skip_hand） | 跳过 | 1 | 0 | 0 | 跳过 | **1** |
| 非 fast（default，D-FINE 手牌候选 ≥10） | 1 | 0 | 1 | 0（每 4 帧 2） | 跳过 | **2**（meld 帧 4） |
| 非 fast（D-FINE 手牌候选 <10） | 1 | 0 | 1 | 0（每 4 帧 2） | 1 | **2**（meld 帧 4） |

离线缓存回放（稠密 201 帧 / 稀疏 67 帧）：非 fast 帧 `full_dfine` 100%、`central_roi` 100%、`meld_roi` 102/201 与 34/67（每 4 帧 2 次，与代码一致）、`hand_yolo` 估算 100%（缓存 rows 为经生产链路的桌面行，不含手牌行，D-FINE 手牌候选估算恒 0——YOLO 触发率只能在线测）。重复触发点：非 fast 帧中央 ROI 与整帧 D-FINE 覆盖同一牌堆（设计内，ROI 放大提高分辨率）；meld ROI 帧再叠 2 次 D-FINE。去重候选（待主线评审）：非 fast 帧当整帧 D-FINE 已有 ≥10 手牌候选时跳 YOLO 已有；剩余可压缩点是 meld ROI 每 4 帧的 2 次调用与中央 ROI 的重叠，本轮未上真机。

## 5. 测试

- `tests/test_dead_tile_rebind.py`：**9 passed**。
- 全量 pytest（`--basetemp=outputs/handoff_1230/RT/.pytest_tmp -p no:cacheprovider`）：**1601 passed, 3 skipped, 2 failed**。
  - `test_main_arch_tm_transfer.py::test_moved_methods_ast_verbatim_against_backup`：架构守卫要求 `_rebind_occluded`/`_revive_gone` AST 与拆分前备份逐字一致，本次有意修改触发，需主线更新守卫/备份基线后合入。
  - `test_saved_mode.py::test_auto_worker_hybrid_keeps_running_and_resumes_realtime`：单跑 1 passed（全量并行下 flaky，与本次改动无关）。

## 6. 交付与合规

- 未提交、未推送（主线统一提交）；未读 `cache_dyn_280_320.pkl`；未碰 `ml_r12_*`/`ml_r13_*`/`live_server.py`。
- 证据：`outputs/handoff_1230/RT/rt_1230_offline_ab.json`、`ab_dr_1x_summary.json`（脚本已修复，配对数字见 §3）、`ab_dr_1x/pass_*.json`、`eval_offline_rt_1230.py`、`ab_dr_1x.py`。
- 建议：方向判别版 `MAHJONG_DEAD_TILE_REBIND` 离线过门禁、真机方差主导不复现——**保持默认关**；如主线要再验，需先消除真机同臂方差（GT 快照数/预热策略）再谈接入。
