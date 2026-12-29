# RT 第八轮报告（2026-12-29）：检测调度去重上真机

执行模型 RT。基线 HEAD `03610fb`。**未做任何 git 写操作；未读留出段 `cache_dyn_280_320.pkl`；`MAHJONG_RT_DETECT_SCHED` 保持默认关，未改预设。**

## 结论（先说）

- **离线门禁：过**（严格锁 + 白门 + PROD 全链）：两臂 P/R/Top1/churn 逐位相同，每帧平均检测调用数 3.5075 → 3.0000（-14.5%，meld 帧 51/201 与 17/67 全部合并）。
- **真机 1x：不建议接入** —— 配对均值 `rel_r12_sched - rel_r12`：dedup dP **-7.12pp** / dR -5.49pp / dTop1 -7.37pp（sd 5.47/7.77/6.51，15 对配对）；吞吐指标未改善：lag_mean 0.8477 → 0.8372（-1.2%，sd 0.048/0.091），n_raw_frames 78.7 → 77.8（-0.9）。省下的 2 次 meld ROI 裁切没有换来帧数/延迟收益，宽覆盖一次调用的分辨率损失反而掉准确率。
- **单测：11 passed**（`tests/test_rt_detect_sched.py` 6 例 + `test_server_arch_guards.py` 5 例）；**全量 pytest：1609 passed, 3 skipped, 0 failed**。

## 1. 接线（阶段 1）

| 文件 | 改动 |
|---|---|
| `mahjong/rt_detect_sched_cand.py` | `plan_detect_calls(state, dedup=True)`：meld 帧把中央 ROI + 两条副露带 ROI 合并为一次宽覆盖 `wide_roi=1`（宽 ROI 本身已覆盖中央 + 四家副露带外接矩形）；新增 `plan_detect_calls_dedup`、`avg_calls_for_trace`；新增 `install_rt_detect_sched(engine, enabled=False)` 引擎实例级包装 `_stage_table_dets`（meld 帧判定与生产一致：`_meld_roi_count` 自增后 `% 4 == 0`；非 meld/fast/wide_once 帧逐字走原方法；`_meld_roi_count` 仍自增保持节奏） |
| `mahjong/live_server.py` | `_auto_worker` 默认关钩子区新增 `MAHJONG_RT_DETECT_SCHED` 块（带注释，`contextlib.suppress` 包裹，装在 R12 之前） |
| `mahjong/flags.py` | `FLAG_DEFAULTS` 登记 `MAHJONG_RT_DETECT_SCHED: "0"` |
| `tests/test_server_arch_guards.py` | `_DEFAULT_OFF_HOOKS` 集合加 `"MAHJONG_RT_DETECT_SCHED"`（其余语句逐字不动） |

开关关时：`install_rt_detect_sched` 返回 `enabled=False` 不包装；`plan_detect_calls(dedup=False)` 与生产逐字对齐。

## 2. 单测（阶段 2）

`tests/test_rt_detect_sched.py` 6 例全过：
- meld 帧去重前 5 次调用（full+central+meld×2+yolo）→ 去重后 3 次（full+wide+yolo），`dedup_merged=True`；
- 普通非 fast 帧去重前后完全一致（整帧 + 中央 ROI 互补覆盖不合并）；
- fast wide_once+skip_hand 帧 1 次不变；
- 8 帧序列平均调用 3.5 → 3.0/帧，merged 帧 2；
- 开关 0 严格空操作（不包装、stats enabled=False）；接线 meld 帧只跑 1 次宽覆盖 `_detect`、非 meld/fast 帧逐字走原方法。

## 3. 离线门禁（阶段 3，严格锁 + 白门 + PROD 全链）

基线 = `cpu_river_fast_rel` 预设（位移解绑 60/3 + R12）+ `apply_strict_lock_policy` + `MAHJONG_WHITE_FIX=1`；候选 = 基线 + SCHED。注意：离线缓存回放只走 `TableMemory.update`（缓存行已是生产检测结果），SCHED 只改变**检测调用数**，不改变喂入 `update` 的行——故两臂 P/R/Top1 逐位相同是预期结果，离线只验证"调用数下降且不改变账本行为"。

### 稠密（40–100s，`cache_dyn_40_100_s3.pkl`，201 帧）

| 臂 | RAW P/R/T1 | RAW churn | PROD P/R/T1 | PROD churn | avg_calls/帧 | total | meld/merged |
|---|---|---|---|---|---|---|---|
| base | 0.6287 / 0.6575 / 0.7818 | [70, 25, 98] | 0.7133 / 0.6239 / 0.8031 | [70, 17, 47] | 3.5075 | 705 | 51 / 0 |
| cand | 0.6287 / 0.6575 / 0.7818 | [70, 25, 98] | 0.7133 / 0.6239 / 0.8031 | [70, 17, 47] | **3.0000** | **603** | 51 / 51 |

### 稀疏（40–100s，`cache_dyn_40_100.pkl`，67 帧）

| 臂 | RAW P/R/T1 | RAW churn | PROD P/R/T1 | PROD churn | avg_calls/帧 | total | meld/merged |
|---|---|---|---|---|---|---|---|
| base | 0.4590 / 0.4618 / 0.6189 | [29, 8, 22] | 0.5602 / 0.4557 / 0.6422 | [31, 7, 15] | 3.5075 | 235 | 17 / 0 |
| cand | 0.4590 / 0.4618 / 0.6189 | [29, 8, 22] | 0.5602 / 0.4557 / 0.6422 | [31, 7, 15] | **3.0000** | **201** | 17 / 17 |

配对（raw_gt/dedup_gt m45，PROD）：dP/dR/dTop1 全部 0.0。**门禁判定：过**（P/R/Top1 不降；每帧平均检测调用数下降 14.5%，稠密 -102 次、稀疏 -34 次）。

## 4. 真机 1x ABBA（阶段 4，60–100s，`麻将素材1.mp4`）

脚本 `outputs/handoff_1231/RT/ab_sched_1x.py`：独占 `RT.lock`（JSON pid+时间戳，收工已删）；warmup + 每臂 4 趟交替共 9 趟；`subprocess.run` + timeout 回收；churn 按键名取；聚合先读已落盘 JSON 再算。

逐趟（首趟 warmup 单列）：

| 趟 | 臂 | P | R | Top1 | lag_mean | n_raw_frames | churn [rem, ren, inv] |
|---|---|---|---|---|---|---|---|
| 0（warmup） | rel_r12 | 0.7372 | 0.6352 | 0.8080 | 0.951 | 74 | [39, 10, 15] |
| 1 | rel_r12_sched | 0.7538 | 0.6555 | 0.8099 | 0.981 | 71 | [43, 6, 22] |
| 2 | rel_r12_sched | 0.6302 | 0.5107 | 0.7076 | 0.717 | 83 | [42, 10, 26] |
| 3 | rel_r12 | 0.7942 | 0.6088 | 0.8853 | 0.818 | 82 | [43, 16, 19] |
| 4 | rel_r12_sched | 0.7790 | 0.6575 | 0.8740 | 0.827 | 81 | [38, 8, 19] |
| 5 | rel_r12 | 0.7855 | 0.7278 | 0.8592 | 0.810 | 81 | [41, 11, 12] |
| 6 | rel_r12_sched | 0.6724 | 0.6024 | 0.7243 | 0.774 | 81 | [40, 7, 3] |
| 7 | rel_r12_sched | 0.7143 | 0.6116 | 0.7937 | 0.887 | 73 | [41, 3, 17] |
| 8 | rel_r12 | 0.7640 | 0.6415 | 0.8193 | 0.915 | 73 | [37, 6, 4] |

配对均值 + sd（剔除 warmup，15 对配对，共同快照均值 37.9）：

| 配对 | dedup dP / dR / dTop1 | raw dP / dR / dTop1 |
|---|---|---|
| rel_r12_sched - rel_r12 | **-7.12 ± 5.47 / -5.49 ± 7.77 / -7.37 ± 6.51** | -7.12 ± 5.47 / -5.21 ± 7.39 / -7.23 ± 6.45 |

同臂均值 ± sd（干净轮）：

| 臂 | P | R | Top1 | lag_mean | n_raw_frames | churn [rem, ren, inv] |
|---|---|---|---|---|---|---|
| rel_r12 | 0.7812 ± 0.0127 | 0.6594 ± 0.0502 | 0.8546 ± 0.0271 | 0.8477 ± 0.0477 | 78.7 ± 4.0 | [40.3±2.5, 11.0±4.1, 11.7±6.1] |
| rel_r12_sched | 0.7099 ± 0.0538 | 0.6075 ± 0.0533 | 0.7819 ± 0.0604 | 0.8372 ± 0.0913 | 77.8 ± 4.8 | [40.8±1.7, 6.8±2.3, 17.4±7.8] |

**判定：不建议接入。** 吞吐主指标没有兑现：lag_mean 仅 -1.2%（在 sd 内），n_raw_frames -0.9（在 sd 内）；而准确率配对均值显著为负（dP -7.12pp，sd 5.47pp）。机制解释：宽覆盖一次调用把中央牌堆 + 副露带全部缩进 640 输入，副露带牌的相对分辨率低于中央 ROI + 副露带 ROI 分别放大检测——省下的 2 次裁切换不来帧数，却损失了副露带召回。**离线与真机的口径差异**：离线缓存行已由生产链路产出，SCHED 只改检测调用数、账本输入不变，故离线 P/R 必然逐位相同；真机测的是检测链本身的召回/分辨率损失，离线测不到——这正是本轮必须上真机的原因。

## 5. 全量测试

`./.venv/Scripts/python.exe -X utf8 -m pytest tests/ -q -p no:cacheprovider --basetemp=/tmp/rt1231_full`：**1609 passed, 3 skipped, 0 failed**（176.25s）。

## 6. 交付与合规

- 未提交、未推送（主线统一提交）；未读留出段；未改 `ml_r12_*`/`ml_r13_*`（本轮未碰）；`live_server.py` 仅新增默认关钩子块（守卫白名单已加）。
- 证据：`outputs/handoff_1231/RT/rt_1231_offline_ab.json`、`eval_offline_rt_1231.py`、`ab_sched_1x.py`、`ab_sched_1x/pass_*.json`、`ab_sched_1x_summary.json`。
- 建议：SCHED 保持默认关；若主线要继续速度线，优先方向应是"副露带 ROI 降频而非合并"（保持分辨率、只减频次）或中央 ROI 隔帧（`MAHJONG_ROI_GAP` 已有），而非宽覆盖合并。
