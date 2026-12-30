# RT 第十五轮：帧率解剖报告（只测不改）

- **任务**：持 RT.lock 跑生产臂 60–100s，逐段计时旁路，回答四个问题：每一毫秒去哪了 / 为什么真机 0 个 fast 帧 / 理论最快 dt / 提速候选排序（只建议不实现）。
- **纪律执行**：零 `mahjong/` 源码改动（全部运行时 monkeypatch，finally 还原）；禁 git 写 ✔；禁读留出段 ✔；跑完放锁 ✔（`_cpu_slot/` 已空）。
- **交付**：`frame_budget.json`（每处理帧一行）、`analysis_summary.json`、本报告。

---

## 0. 采集方法与数据可信度

采集脚本 `frame_budget_1x.py`，经 3 趟迭代：

| 趟 | 帧数 | 修复内容 |
|---|---|---|
| v1 | 99 | 首个有效数据；`cls_ms` 只包到 classify_visibility（纯函数）→ 改包 `_classify_tensors` |
| v2 | 99 | 加 cls 调用点归属（`sys._getframe` 区分 stage1/table_refine）+ refine 入口行计数 |
| v3（最终） | 100 | 加 `_stage_table_refine` 层包装直测 known_boxes 命中率 |

最终数据（v3，100 帧，t 60.0→99.6，`麻将素材1.mp4`，cpu_river_fast_rel 预设环境，历轮证伪开关全部显式置 0）：

- 每帧记录：detect/cls/motion/decode/hand_yolo 各段 ms 与调用次数、fast 标志、fast_inputs（chase/dt_target/afl/bucket_fix）、frame_total_ms、n_table、t。
- cls 归属：`cls_ms__stage1_analyze`（手牌 stage1/TTA）vs `cls_ms__table_refine`（桌面复核各批）。
- known_boxes 命中率在 `_stage_table_refine` 层直测（跳过标记发生在此层，refine 层看不到被跳的行）。

---

## 1. 单帧耗时拆解（阶段③）

frame_total 均值 **302.8 ms**（p50 267.5 / p90 442.4 / max 944.6）：

| 段 | 均值 ms | 占比 | p50 | p90 | 备注 |
|---|---|---|---|---|---|
| **detect（D-FINE）** | **163.9** | **54.1%** | 147.6 | 277.5 | 绝对大头；1.1 次调用/帧（11% 帧含 ROI 第二次放大检测） |
| **cls（分类复核）** | **51.9** | **17.1%** | 54.2 | 105.5 | 其中桌面 refine 47.3 ms（91%），手牌 stage1 仅 7.0 ms（p50=0，多数帧 0 张量） |
| decode（read_at） | 28.2 | 9.3% | 21.3 | 37.4 | 偶发尖峰（seek 回退时 max 447ms） |
| motion（estimate_motion） | 23.3 | 7.7% | 18.3 | 24.0 | 同上偶发尖峰（max 488ms） |
| 未归账（memory.update/history 过滤/tail 序列化/调度间隙） | ~35.5 | ~11.7% | — | — | frame_total 减四段之差 |
| hand YOLO | 1.4（摊薄） | ~0.5% | — | — | 仅 1/100 帧触发周期复核（139.7ms/次），pace_v2 生效 |

**三大头 = detect(54%) + cls(17%) + decode+motion(17%)**；不碰 detect 的任何优化，理论上限只能动剩下的 46%。

**理论最快 dt**：
- 背靠背连续处理：≈ **0.30 s/帧（3.3 fps）**——处理耗时本身就是物理下限。
- 本采集 observed dt：p50 **0.375 s**、p90 0.391、max 1.141——恰贴主循环 0.38s 推进节奏与处理耗时的 max()。
- **与第十四轮真机遥测 dt 中位 0.781s 的差**：本次是"理想前端"（每 0.38s 主动推 target）；真机多出的 ~0.4s 来自前端 API 轮询间隔+网络往返。**即：真机 dt ≈ max(处理耗时 0.30s, 前端轮询节奏 ~0.7-0.8s)**——当前瓶颈在前端节拍，不在 CPU；CPU 提速一倍不会让真机 dt 低于轮询节奏，但会把遥测观测的 blink gap（p50 2.77s）按比例压缩（处理帧率↑ → 每秒处理帧↑ → blink 窗口内被处理的帧数↑）。

---

## 2. fast 机制审计（阶段②）：为什么真机 0 个 fast 帧

`_compute_fast = (chase > 0) or (run_t - last_t_seen >= afl)`；`MAHJONG_FAST_BUCKET_FIX=1`（预设内）删掉 last_bucket 触发路。100 帧实测：

| 输入 | 实测 | 结论 |
|---|---|---|
| chase | **0/99 帧非零（恒 0）** | chase 只在 grid 模式跳格时置 1（live_server.py:1307-1329）；非 grid 分支的 chase 循环只在 `now_t - t >= _chase_lag(1.0)` 且能推进整数秒时累加——理想节拍下 target 领先 <1s，永不触发 |
| dt_target | p50 **0.375s**、p90 0.391、max **1.141**；`≥ afl=1.8` 的帧 **0/99** | 落后阈值 1.8s（AUTO_FAST_LAG，live_server.py:238）比任何实测落后都大 1.6 倍，永不满足 |
| bucket_fix | 全部 True | last_bucket 触发路被删除；此开关只删路不加路 |
| fast | **0/100** | 三路全灭 |

**结论**：fast 机制不是被关掉，而是**其设计场景（播放落后/追赶）在理想节拍下不存在**。fast 是"落后补偿"不是"常态提速"——想让 fast 常态化只能把 `AUTO_FAST_LAG` 压到 dt p50（~0.4s）以下，等于把全部帧变 fast 帧（见候选 C2 的风险）。

---

## 3. 分类复核（cls）与 known_boxes 机制实况（阶段④核心证据）

`_stage_table_refine`（vision_analyze.py:355）在 fast=False、非 debug 路径下：known_boxes 命中行标 `cls_skipped=True` 跳过，只把未命中行送 `_refine_table_rows` → `_classify_tensors`（四方向投票）。

100 帧直测：

| 指标 | 数值 |
|---|---|
| 桌面行进 refine 层总数 | 1261（12.6 行/帧） |
| known_boxes 命中（已跳过） | 883（8.8 行/帧） |
| **known_boxes 跳过率** | **30.0%**（每帧均值 31.8%，p50 28.6%） |
| 实际送分类复核 | ~4.4 行/帧 |
| 单行复核成本 | 47.3 ms / 4.4 行 ≈ **10.7 ms/行**（四方向 ONNX） |

**解读**：known_boxes 机制**已在正常工作**（每帧 70% 桌面行是"已知牌"直接跳过复核）；剩下 30% 是新出现/移动过/重现的牌——恰恰是检测标签最不可靠、最需要 cls 兜底的行。cls 17% 的份额已是"跳过机制吃到免费午餐之后"的残值。

---

## 4. 提速候选排序（只建议，不实现）

按「省得多 × 风险可控」排序，全部需过离线门禁（配对均值+sd）+ 全量 pytest 才准上线：

| # | 候选 | 省哪段 | 省多少 | 准确率风险 | 判断 |
|---|---|---|---|---|---|
| C1 | **高置信检测标签免复核**：`det_conf ≥ TABLE_TRUST_CONF` 且非风向牌的 refine 行直接用检测标签，跳过四方向 cls | cls（table_refine） | ≤47 ms/帧（上限，实际取决于高置信行占比，估 20-40 ms） | **中**：新牌跳过 cls=接受检测标签；cls 存在的意义就是修检测错名，历轮 P 基线含 cls 贡献。必须门禁配对 | **首选候选**：省幅最大且不动 detect；改动集中在 `_stage_table_refine` 过滤条件 |
| C2 | **AUTO_FAST_LAG 1.8→0.4**：让 fast 常态化（cls 四方向→单方向、新牌单方向复核） | cls 方向数 | ~30-35 ms/帧 | **中高**：行为大改——fast 路径的 ROI 门控（R8-P15）、手牌复核、`_fast_new_cls` 全部被激活；等于换一条处理路径。fast 设计语义是追赶补偿，挪作常态提速语义不清 | 备选：C1 失败再试；需先跑 fast 路径离线基准 |
| C3 | **ROI 间隔拉大**（ROI_GAP / FAST_ROI_GAP 0.8s→1.6s） | detect 第二次调用 | ~7-9 ms/帧均值（11% 帧各省一次小图 detect） | **低-中**：R8-P15 就是为保小牌召回设的；间隔翻倍=小牌放大检测频率减半，小牌检出率↓ | 低收益低风险，可与其他候选捆绑 |
| C4 | **detect 输入降载**（更低分辨率/FP16/更少 anchor） | detect | 估 20-40% of 164ms（33-66 ms） | **高**：wide640 是历轮准确率基线（静态检出 95.7%），再降分辨率直接掉检出；切片实验（第 1340 轮）已证伪绕路 | 不建议动：detect 是 54% 大头但也是准确率地基 |
| C5 | decode/motion 微优化（seek 策略、帧缓存） | decode+motion | <10 ms/帧 | 低 | 收益太小，不值得 |
| C6 | **真机侧收益最大的其实不在 CPU**：前端轮询节奏（~0.7-0.8s）才是当前真机 dt 瓶颈 | （真机 dt） | CPU 全优化到位，真机 dt 也只从 0.78 → ~0.7（受轮询节奏锁死） | 无准确率风险 | **提请主线注意**：若目标是压缩 blink 窗口，提高前端轮询频率比 CPU 提速先到收益 |

**组合预期**：C1+C3 全吃到的话 ~30-50 ms/帧（302.8 → ~255-270，≈12%），帧率 3.3→3.8 fps；CPU 侧天花板就是 detect 那 164 ms。

---

## 5. 与历轮结论的衔接

- 第十四轮遥测 dt 中位 0.781s 的构成：~0.30s 处理 + ~0.4s 前端轮询/网络 + 间隙——与本轮拆解吻合。
- blink 主因（OCCLUDED 迁移摘行 + 处理空洞）中的"处理空洞"：帧率 3.3fps 意味着 blink 窗口（p50 gap 2.77s）只有 ~9 个处理帧，其中约 34/57 窗口发生摘行。任何把帧率往 4-5fps 推的措施都直接缩小窗口，与第十二/十三轮"状态保留"是不同轴的正交收益（且不碰那个跷跷板）。
- 状态卫生家族（KEEP/MISS_DECAY/墓碑/DisplayHold/稳定器/双冻结/盲区守卫）本轮一律未触碰，全部维持默认关。

## 6. 纪律核对

- `mahjong/` 零改动（git status 应只有 outputs/ 与历轮留档）；本轮文件全部在 `outputs/handoff_1380/RT/`。
- 未读留出段 `cache_dyn_280_320.pkl`。
- RT.lock 已释放（`outputs/pkg_live/_cpu_slot/` 为空）。
- 子进程 `subprocess.run + timeout=600`；所有 monkeypatch 在 finally 还原。
