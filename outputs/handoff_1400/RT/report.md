# RT 第十七轮（1400）：fast_frac=0 离线归因 + known_boxes 命中率量化（分析轮，禁接线）

**结论一句话**：450 帧回放证实 fast_frac=0 的决定性因子是「chase 恒 0 + dt 全分布贴不齐 1.8s 阈值」（AFL=1.8 仅 2/446 帧该触发，0.4%）；known_boxes 命中率 70%（每帧 8.8/12.6 行），生产默认下 pick_recheck_ids 豁免不存在（LOCK_RECHECK=0 短路返回 []），1390 C1 的 388→428 抵消源头是 C1 自身损伤 known 供给（972→921）；提速现实候选只剩 known 供给扩容（K1，预计 -13ms/帧）。

- 纪律：git pull 完成（HEAD=5ad7289 ≥ b3eefaa）；零生产/测试改动；禁读 cache_dyn_280_320.pkl ✔；不跑真机 ✔；未写 corrections.db ✔。
- 交付：`fast_replay.py`（复算脚本）+ `fast_replay.json` + `known_hit.json` + `speedup_design.md` + 本报告。

---

## 1. 阶段①：fast 判定链只读考古（口径核对）

代码事实链（逐处核对）：

| 环节 | 位置 | 事实 |
|---|---|---|
| fast 判定 | `live_worker.py:74 _fast_decision` | 纯委托 `_LS._compute_fast`，monkeypatch 透明 |
| 判定公式 | `live_helpers.py:30` | `(chase>0) or (run_t−last_t_seen ≥ _afl)`；bucket_fix=True 时删 last_bucket 整秒桶路 |
| 阈值 | `live_server.py:238` | `AUTO_FAST_LAG = 1.8`；env 空则 1.8 |
| 预设 | `river_live_preset.py:587` | `MAHJONG_FAST_BUCKET_FIX=1`（删桶路）；:586 `MAHJONG_NORMAL_TABLE_MODE=wide_once` |
| fast 帧桌面模式 | `live_worker.py:154` | `MAHJONG_FAST_TABLE_MODE` 默认 `wide_once` → 传 `table_detect_mode=wide_once` |
| wide_once 实现 | `vision_analyze.py:148` | 桌面候选只做**一次**宽 ROI 检测（不叠整帧、不叠中央 ROI、不叠副露 ROI） |

**口径核对结论（必做项）**：生产预设下 fast 帧与非 fast 帧桌面检测**完全同构**（都是单次宽 ROI）——`fast` 与 `normal` 的 `table_detect_mode` 都是 wide_once。fast=True 相对非 fast 的**真实差异**只剩：

1. **cls 复核**：非 fast 走 `_stage_table_refine` 的 known_boxes 跳过+四方向复核分支（vision_analyze.py:356）；fast 且 `MAHJONG_FAST_NEW_CLS=0`（flags.py:97 默认 0）时**整个 refine 跳过**——牌名全用检测标签（vision_analyze.py:383 分支不激活）。
2. **手牌分支**：非 fast 未锁定帧立即跑手牌；fast 帧仅 `MAHJONG_HAND_FAST_RECHECK=1`（默认 0）才参与周期复核（`_should_run_hand`，live_hand_helpers.py:150）——fast 帧基本都 skip_hand（省整条 YOLO+聚类+分类）。
3. **known_boxes 供给**：fast 帧 `known = memory.locked_boxes(motion)`（无豁免）；非 fast 帧走 `pick_recheck_ids(t, budget)` 豁免——但预算默认 0（见阶段③），实际两路等价。
4. **ROI**：R8-P15 后 fast 帧也按 `MAHJONG_FAST_ROI_GAP=0.8s` 允许中央 ROI（live_server.py:1355-1365）——但 wide_once 模式下桌面只用宽 ROI，此差异被 wide_once 吸收。

**多什么**：fast=True 时 `res["fast"]` 标记进结果、暂停后 `_enter_pause` 补帧路径激活（last_fast 补完整识别）。

**一句话**：生产预设下 fast 帧省的只有「cls 复核（~52ms）+ 手牌分支（未锁定时 ~450ms / 已锁时 ~0）」两处；检测段与 normal 完全一样。

## 2. 阶段②：遥测回放归因 fast_frac=0

数据源与回放口径：1370 telemetry 141 帧（mem_update 含 fast 字段，dt 用相邻 t 差）+ 1380 budget 100 帧 + 1390 off/on 209 帧，共 **450 帧**。`_compute_fast` 独立重放（不 import 生产模块），回放 vs 落盘 **0 帧不一致**（公式复算与生产行为完全一致）。

| 数据源 | 帧数 | fast 落盘 | fast 回放 |
|---|---|---|---|
| 1370 telemetry | 141 | **2** | 2 |
| 1380 budget | 100 | 0 | 0 |
| 1390 off / on | 105/104 | 0/0 | 0/0 |

**fast_frac=0 的决定性因子（三路全灭，给数字）**：

1. **chase 恒 0**：450 帧无一非零。chase 只在 grid 跳格（TIME_GRID 默认关）或非 grid 的 chase 循环（需 target 领先 ≥ MAHJONG_CHASE_LAG=1.0s **且**能推到新整数秒桶）置位；正常播放节拍（前端 0.38s 推 target，处理 0.3-0.5s）永不满足。
2. **dt_target 贴不齐阈值**：全分布 p50=0.39s / p90=0.78s / **p99=1.56s / max=2.75s**。AFL=1.8 时仅 **2/446 帧**（0.4%）满足 ≥1.8——都在 1370 遥测的真机长尾（t=62.75s 与 127.22s，dt=1.83/2.75s）。1380/1390 采集（理想前端节拍）连长尾都没有。
3. **bucket_fix=1**（预设 :587）：last_bucket 整秒桶触发路被删——此路原本能在「落后 1-2 秒但 <1.8s」时兜底触发，删除后 fast 只剩两条永不满足的路。

**AFL 敏感性扫描（纯算术，450 帧 dt 分布）**：

| AFL | 应触发帧数 | 占比 |
|---|---|---|
| 1.8（现行） | 2 | 0.45% |
| 1.2 | 7 | 1.57% |
| 0.8 | 25 | 5.61% |

即：AFL 降到 0.8 也只有 5.6% 帧触发——**fast 机制的设计场景（播放大幅落后）在「前端正常轮询 + 处理 0.3s」的常态下基本不存在**；这不是 bug，是系统已经跑得跟得上目标。

## 3. 阶段③：known_boxes 命中率量化

三个 budget 数据集的 refine 层直测（`refine_all_rows` = 进 `_stage_table_refine` 的桌面行；`refine_known_hit` = known_boxes 命中被跳过的行）：

| 数据集 | 帧数 | rows_all | known_hit | 送复核 | 命中率（行均） | 命中率（总口径） |
|---|---|---|---|---|---|---|
| 1380 | 100 | 1261 | 883 | 443 | **68.2%**（p90 跳过率 86.8%） | 30.0% 跳过 |
| 1390 off | 105 | 1313 | 972 | 388 | **72.7%** | 26.0% 跳过 |
| 1390 on (C1) | 104 | 1307 | 921 | 428 | **68.6%** | 29.5% 跳过 |

（注：总口径跳过率 26-30% 与行均命中率 68-73% 的差 = 每帧行数不均；行均是真实体验口径。）

**known 供给链考古**：

- 来源：`live_server.py:784` 非 fast 帧 `known = memory.locked_boxes(motion, exclude_ids=pick_recheck_ids(t, budget))`。
- **豁免预算默认 0**：`MAHJONG_LOCK_RECHECK` 默认 "0"（live_server_flags.py:38，2026-12-27 用户指令：打过的牌锁名后不再重识别），`pick_recheck_ids(t, 0)` 在 tm_history.py:159 **budget<=0 直接返回 []**——生产默认下豁免不存在，每帧挖走量 = **0**。
- STRICT_LOCK_V2 默认 0（其 v2_pick_immature_recheck_ids 路也不激活）。
- locked_boxes 资格过滤（真正卡命中的地方）：`misses > max_miss(2)`、`moving`、`removed`、`label None`、非 live_tracking 时 `OCCLUDED` 全部排除。
- **1390 C1 抵消源头（口径钉死）**：两臂 refine_all_rows 基本同（1313/1307），但 C1 开后 known 命中绝对数 972→921（**-51**）、送复核行 388→428（**+40**）——C1 跳过的高置信行拿不到 cls 证据→轨迹锁名变慢→更晚进 known 供给→复核行被动回补。388→428 不是 recheck 豁免挖的（豁免不存在），是 C1 自己的连锁反应。

**命中率天花板与卡点**：遥测 mem_update 层 misses==0 行占 89%（21/23.6）——桌面稳定牌是绝对多数；但 known 命中只有 ~70%，**差额 ~3.8 行/帧卡在 locked_boxes 资格过滤（misses 1-2 的短遮挡牌 + moving 抖动牌被踢出供给）与 box 匹配容差（`_box_in_known` 的 IoU/距离）**。现有落盘数据无法区分两者贡献——这是 K3 探针的存在理由（见设计稿）。

## 4. 阶段④：候选设计稿（≤3 个，详见 speedup_design.md）

| 候选 | 机制 | 预计省 | 风险 | 开关 |
|---|---|---|---|---|
| **K1** known 供给扩容 | locked_boxes 放宽 misses 上限 2→3 + OCCLUDED 短暂牌保留 0.5s | ~13ms/帧（命中 70→80%） | 中低（错名锁死需门禁盯 dense 段） | MAHJONG_KNOWN_SUPPLY_WIDE=0 |
| **K2** AFL 1.8→1.2 | 长尾落后帧走 fast（跳 cls+手牌） | 1-3ms/帧 | 低 | env 直接改 |
| **K3** known 匹配探针 | 观测「容差错失 vs 真新牌」比例，K1 先导 | 0（纯观测） | 零 | MAHJONG_KNOWN_MATCH_PROBE=0 |

不推荐：C1（1390 证伪收益≈0）；fast 常态化（AFL≤0.4 = 全帧 fast，与 known 跳复核高度重叠，风险不成比例）；detect 段（准确率地基，历轮证伪降载/切片）。

## 5. 红线核对

- git pull ✔（HEAD=5ad7289）；禁 git 写 ✔（本轮零 commit）；mahjong/ 与 tests/ 零改动 ✔；禁读 cache_dyn_280_320.pkl ✔（脚本 assert）；不跑真机 ✔；未写 corrections.db ✔；未跑全量 pytest（纯离线分析轮，无代码改动无需跑；若需跑用 `pytest tests -q --basetemp=<临时目录>`，基线 1678 passed, 3 skipped）。
- 已知 flaky 三个未误报（未跑测试）。
