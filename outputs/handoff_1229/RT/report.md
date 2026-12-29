# RT 死牌身份修复 P0 报告（2026-12-29）

执行模型 RT。对应 `docs/死牌重新识别_函数级定位与修复方案_20261228.md` 根因 ①②。
基线 HEAD `57d3b3d`。**未做任何 git 写操作；未读留出段 `cache_dyn_280_320.pkl`；未跑 1x/ONNX/视频；全部开关保持默认关。**

## 结论（先说）

- **单开 `MAHJONG_DEAD_TILE_REBIND=1`：建议接入（仅开关默认关，待主线决策）** —— 稠密+稀疏双口径双涨，PROD 稠密 P +1.47pp / R +2.14pp / Top1 +0.81pp，稀疏 P +0.43pp / R +3.06pp / Top1 +0.72pp；paired raw_gt/dedup_gt m45 双口径 dP/dR/dTop1 全正。
- **单开 `MAHJONG_RELEASE_TO_GONE=1`：不建议单独接入** —— 稠密涨（PROD P +1.63pp / R +3.37pp）但稀疏零变化（触发仅 1 次）；且与 dead_rebind 同开时崩盘（见下）。
- **两者同开：不建议接入（已实测证伪）** —— 稠密 PROD P 0.8595→0.7270（-13.25pp），paired dP -26.15pp；稀疏 PROD P 0.8031→0.7774。交互机制已定位（见 §4）。
- **与 ML R12 同开（both_r12）：不建议接入** —— 稠密 PROD P 0.8595→0.7687，paired dP -19.99pp；稀疏小涨但稠密崩。
- **未做真机 1x** —— 离线"双涨"口径不成立（both 崩盘、release_to_gone 稀疏零变化），按提示词第 4 步门槛不允许上 1x。未建 `_cpu_slot` 锁，未改预设 `cpu_river_fast_rel_preset_env`。

## 1. 改动清单

| 文件 | 改动 |
|---|---|
| `mahjong/tm_init.py` | 新增 `dead_tile_rebind`（默认 False，读 `MAHJONG_DEAD_TILE_REBIND`）、`dead_tile_rebind_dist=1.0` |
| `mahjong/tm_transfer.py` | `_rebind_occluded` / `_revive_gone`：已锁名已确认轨迹走无牌名判据几何通道，异名/无牌名不再一票否决；**几何放行只在原位 `in_place`（dist ≤ revive_gone_dist）时生效**，displaced 路径仍走原异名门（防 both 误复活）；回绑/复活不改 label/seq/first_t |
| `mahjong/locked_label_audit.py` | `install_displaced_track_release` 新增 `release_to_gone` 参数（读 `MAHJONG_RELEASE_TO_GONE`）；开启时解绑转 `_gone`（`removed=True`，不设 `retracted`），且**把退役轨迹复位到运动补偿后锚点**（`box`/`vel`/`settled`/`settled_box`），否则 `_revive_gone` 用漂移位 box 作参考、原位重现超窗接不住（事实 B） |
| `mahjong/live_server.py` | 安装点传 `release_to_gone=_rl_env_flag(record, "MAHJONG_RELEASE_TO_GONE", "0")` |
| `mahjong/flags.py` | `FLAG_DEFAULTS` 登记 `MAHJONG_DEAD_TILE_REBIND` / `MAHJONG_RELEASE_TO_GONE`（均为 "0"） |
| `tests/test_dead_tile_rebind.py` | 9 个单测（6 geo_rebind + 3 release_to_gone），全部通过 |
| `outputs/handoff_1229/RT/eval_offline_rt_p0.py` | 五臂离线评测（RAW+PROD 双口径） |

开关关时行为与 `57d3b3d` 逐位一致（单测 `test_geo_rebind_off_by_default` / `test_release_to_gone_off_by_default_keeps_old_behavior` 锁死）。

## 2. 离线五臂结果（稠密 `cache_dyn_40_100_s3.pkl` / 稀疏 `cache_dyn_40_100.pkl`，每臂 2 轮逐位一致）

口径：完整生产视图 `history_rows → _drop_stale_occluded_history(8) → filter_dead_history_rows → _filter_hand_band_history → apply_fp_filter → _exclude_meldzone_ledger_rows`；评测输入经 `pick_recheck_ids`/`locked_boxes`/`_strip_cls` 还原为生产 `_observe` 实际拿到的行。RAW = `h1`（drop_stale 后），PROD = 全链。paired = `COORD_paired_eval.compare_arms`（共同快照，raw_gt/dedup_gt，m45）。

### 稠密（40–100s）

| 臂 | RAW P/R/T1 | RAW churn | PROD P/R/T1 | PROD churn | paired raw_gt dP/dR/dT1 | fixed/broken |
|---|---|---|---|---|---|---|
| baseline | 0.7449 / 0.7859 / 0.9312 | [65, 45, 92] | 0.8595 / 0.7859 / 0.9625 | [64, 38, 91] | — | — |
| dead_rebind | 0.7901 / 0.8287 / 0.9610 | [67, 36, 63] | 0.8742 / 0.8073 / 0.9706 | [64, 28, 19] | +4.52 / +4.28 / +2.98 | 22 / 8 |
| release_to_gone | 0.8000 / 0.8196 / 0.9606 | [77, 41, 81] | 0.8758 / 0.8196 / 0.9745 | [71, 29, 33] | +5.51 / +3.37 / +2.94 | 24 / 13 |
| both | 0.4834 / 0.6697 / 0.7766 | [75, 30, 114] | 0.7270 / 0.7248 / 0.8778 | [75, 38, 131] | -26.15 / -11.62 / -15.46 | 19 / 57 |
| both_r12 | 0.5450 / 0.7217 / 0.8310 | [74, 42, 119] | 0.7687 / 0.7217 / 0.8973 | [77, 42, 67] | -19.99 / -6.42 / -10.02 | 24 / 45 |

dedup_gt m45 与 raw_gt 方向一致（both dP -26.15pp、both_r12 dP -20.22pp、dead_rebind +4.52pp、release_to_gone +5.51pp）。

### 稀疏（40–100s）

| 臂 | RAW P/R/T1 | RAW churn | PROD P/R/T1 | PROD churn | paired raw_gt dP/dR/dT1 | fixed/broken |
|---|---|---|---|---|---|---|
| baseline | 0.6435 / 0.6239 / 0.8536 | [25, 13, 19] | 0.8031 / 0.6361 / 0.9244 | [26, 13, 17] | — | — |
| dead_rebind | 0.6750 / 0.6606 / 0.8889 | [33, 20, 24] | 0.8074 / 0.6667 / 0.9316 | [32, 17, 10] | +3.15 / +3.67 / +3.53 | 13 / 1 |
| release_to_gone | 0.6518 / 0.6239 / 0.8536 | [26, 15, 21] | 0.8031 / 0.6361 / 0.9244 | [26, 13, 17] | +0.83 / 0.00 / 0.00 | 0 / 0 |
| both | 0.6205 / 0.6300 / 0.8340 | [40, 27, 52] | 0.7774 / 0.6514 / 0.8950 | [36, 20, 22] | -2.30 / +0.61 / -1.96 | 10 / 8 |
| both_r12 | 0.6444 / 0.6483 / 0.8653 | [36, 19, 43] | 0.7875 / 0.6575 / 0.9072 | [33, 18, 41] | +0.09 / +2.44 / +1.17 | 13 / 5 |

## 3. 直接指标（优先于 P/R）

| 臂 | dual 身份对 | reentry / permanent | 同 track_id 改名 | spawned | released | revivals |
|---|---|---|---|---|---|---|
| 稠密 baseline | 403 | 17 / 59 | 28 | 135 | 0 | 2 |
| 稠密 dead_rebind | 394 | 13 / 64 | 31 | 154 | 0 | 3 |
| 稠密 release_to_gone | 353 | 29 / 59 | 23 | 149 | 19 | 1 |
| 稠密 both | 770 | 32 / 61 | 30 | 140 | 19 | 6 |
| 稠密 both_r12 | 646 | 34 / 63 | 27 | 138 | 16 | 9 |
| 稀疏 baseline | 108 | 11 / 25 | 15 | 103 | 0 | 0 |
| 稀疏 dead_rebind | 108 | 18 / 27 | 24 | 96 | 0 | 0 |
| 稀疏 release_to_gone | 100 | 11 / 26 | 15 | 103 | 1 | 0 |
| 稀疏 both | 173 | 24 / 25 | 25 | 91 | 6 | 0 |
| 稀疏 both_r12 | 143 | 20 / 27 | 19 | 92 | 2 | 1 |

要点：`dead_rebind` 单开稠密双身份对 403→394、reentry 17→13、PROD churn 顺序逆数 91→19（大幅改善）；`release_to_gone` 稠密双身份对 403→353、改名 28→23，但 reentry 17→29（解绑后在漂移位新建轨迹的代价）；`both` 双身份对暴增到 770，复活 6 次——误复活是崩盘主因。

## 4. both 崩盘机制（已定位，未修）

`release_to_gone` 把轨迹转 `_gone` 后，`_revive_gone` 的 `olds` 要求 `tr.confirmed`；转 `_gone` 的轨迹 `confirmed` 仍为 True，锚点复位后 `in_place` 通道 + 几何放行使**异名检测在原位也能复活旧身份**（`geo_locked` 只看 `in_place`，不看检测牌名）。稠密牌堆里原位异名检测频繁出现，旧身份被错接、条目消失（broken 均为 `on=None` 或错名接管）。`in_place` 收紧（只在原位放行）已落地，但 `both` 仍崩（复活 6 次、dual 770）——说明误复活不在 displaced 路径，而在原位异名接管：转 `_gone` 的轨迹锚点复位后，原位检测若是**相邻新牌**（同位异名），几何通道仍会接管。修复需要更强的区分（如复活时要求检测框尺寸与锚点连续性 + 检测牌名与锁名一致或检测无牌名），本轮未做，留给主线决策（`release_to_gone` 单开稀疏零触发，收益主要在稠密；`dead_rebind` 单开已足够）。

## 5. 语义红线核查

- `release_to_gone`：`removed=True` 且不设 `retracted`（单测锁死），与 ML R12 的 `removed+retracted` 不可复活退役区分。
- `both_r12` 组合臂已跑：稠密崩盘（PROD P -9.08pp），稀疏小涨但不抵稠密损失；**两者同开不建议接入**，且 R12 保护名单不含"刚解绑进 `_gone`"行（本轮 `both_r12` 稠密 r12 触发 8 次，`release_to_gone` 触发 16 次，互吞未见额外放大，但整体崩盘已否决组合）。

## 6. 测试

- `tests/test_dead_tile_rebind.py`：**9 passed**（含事实 A fixture 重写：install 后先喂一帧原位建锚点，再连续喂 >45px 同名位移；事实 B 锚点复位断言：`box` 回到 400、`vel=(0,0)`、`settled=False`；端到端"解绑→原位重现复活原 track_id 且 seq/first_t 不变"）。
- 全量 pytest：**1585 passed, 1 skipped, 4 failed**。4 个失败中 2 个是本次改动必然触发的架构守卫（`test_moved_methods_ast_verbatim_against_backup`、`test_table_arch_guards::test_moved_methods_verbatim_and_mixin_ownership`——要求 `_rebind_occluded`/`_revive_gone` AST 与拆分前备份逐字一致，本次是有意修改，需主线更新守卫/备份基线后合入）；另外 2 个（`test_ml_r10_recheck_conflict` / `test_ml_r11_stale_row` 的 `snapshot_sha256`）在干净 HEAD 上同样失败（基线文件缺失），与本次改动无关。

## 7. 交付与合规

- 未提交、未推送（主线统一提交）。
- 未读 `cache_dyn_280_320.pkl`；未跑 1x/ONNX/视频；未建 `_cpu_slot` 锁；未改预设 `cpu_river_fast_rel_preset_env`（1x 门槛未过）。
- 证据：`outputs/handoff_1229/RT/rt_p0_offline_ab.json`、`rt_p0_offline_ab.log`、`rt_p0_offline_ab2.log`、`eval_offline_rt_p0.py`。
- 下一步建议：主线决策是否只开 `MAHJONG_DEAD_TILE_REBIND=1`（单开双涨）；`MAHJONG_RELEASE_TO_GONE` 暂缓，需先修 §4 的原位异名接管问题再复测。
