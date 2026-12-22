# Step 4 诊断报告：检测召回、时间对齐与轨迹身份（2026-12-22）

> 本阶段只做诊断与可对比实验，不改核心代码（`mahjong/` 零改动）。
> - 第一阶段（检测漏检诊断）：`outputs/pkg_step4/report_detection_miss.md`（辅助模型，`diagnose_detection.py`）
> - 第三阶段（视频时间对齐）：`outputs/pkg_step4/report_time_alignment.md`（辅助模型，并行产出）
> - 第二/四阶段（检测召回实验、轨迹身份回放）：本报告第 2、4 节（`exp_detection_recall.py`、`replay_track_switches.py`）

## 0. 核心结论

1. **原始检测召回不是主要瓶颈**：94 帧 / 992 GT 上类别无关检测召回 **97.1%**（45px；30px 96.1%、60px 97.6%）。
   互斥失败类型：`detected_ok` 54.7%、**`merged_box` 34.4%**、`duplicate_det` 7.9%、`no_detection` 2.9%、`detected_cls_wrong` 0.1%。
   → 动态基准里的 `detection_miss`（42%）是**最终输出行**与原始检测的差距（手牌带过滤、ROI 节流、遮挡/轨迹断、
   GT 稀疏），不能全部归因于检测模型漏检。
2. **分层短板**：遮挡「部分」召回 83.6% vs「无」97.9%；区域 副露带 90.5%（下家副露带 81.3%）vs 中间出牌区 96.5%；
   旋转 横 94.2% / 斜 95.7% vs 正 97.9%；类别 南风 81.3%、8筒 83.3%、9条 84.6%、西风 90.8%、白板 93.7%。
3. **第二阶段实验（84 帧 / 502 桌面 GT）**：不改阈值、不换模型；ROI 裁片对桌面中心有召回与检测标签收益
   （ROI 子集召回 97.47% vs 95.85%，检测标签 Top1 58.29% vs 35.25%），但全表会漏 ROI 外、耗时 236–343ms；
   2×2 切片 4 倍耗时无召回收益；低阈值 0.05 召回 +2.2pp 但重复框 +50%。
4. **轨迹身份**：Step 1 的 `ft` 口径 10/16 次 `track_switches` 含匹配假象（`ft` 不是唯一轨迹 ID，同一帧创建的多条轨迹共享 `ft`）。
   真实 `track_id` 回放（0.9s 步长）40–100s **16 次**、280–320s **23 次**；280–320s **全部牌名变化**；
   主因 `recreated_or_swap`（8/12）与 `old_still_alive_new_added`（7/6），切换时约一半带 `collision=True`，
   平均位移 31px（≈0.35 张牌）、IoU 0.27–0.29，切换后 `pending_association` 明显增加。

## 1. 第一阶段：检测漏检诊断（辅助模型，摘要）

- 口径：`labels_v3` 94 帧 / 992 GT；贪心一对一匹配（中心距离，主口径 45px，另报 30/60px）；GT 无框宽高/`pts` 全 null，**未计算旋转 IoU**。
- 总体召回：30px 96.07% / 45px **97.08%** / 60px 97.58%。
- 区域：下家副露带 81.25%、上家副露带 92.68%、我副露带 94.12%、中间出牌区 96.45%、我手牌 98.57%。
- 旋转：横 94.19%、斜 95.65%、正 97.85%、倒 97.87%。
- 遮挡：部分 83.64% vs 无 97.87%。
- 类别最低：4条 0/1、南风 81.25%、8筒 83.33%、9条 84.62%、西风 90.80%、白板 93.65%。
- 失败类型：`detected_ok` 543（54.7%）、`merged_box` 341（34.4%）、`duplicate_det` 78（7.9%）、`no_detection` 29（2.9%）、`detected_cls_wrong` 1（0.1%）；独立 `crop_wrong` 417/992。
- 注意：`merged_box` 按「一个检测框 45px 内覆盖 ≥2 GT」统计，密集牌堆相邻牌中心间距本身常 ≤45px，该数偏高含口径放大；
  但结合动态 23 次切换全部牌名变化，说明**密集牌堆的框/身份分辨**确实是主要问题。

## 2. 第二阶段：检测召回对比实验（84 帧 / 502 桌面 GT）

`exp_detection_recall.py`：同一批标注帧，类别无关 1:1 匹配 45px；`top1_best` = 每个 GT 取 45px 内最高置信度检测的牌名命中率
（避免贪心配到低置信重复框）；`ms_mean` 两次运行中受辅助模型并行推理影响，取较低/清洁值区间（A≈186–233ms）。

| 配置 | 全表 recall | precision | top1_best | ROI 子集 recall | ROI 子集 top1_best | duplicates | merged | 耗时 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A 基线（整帧 conf=0.10） | 0.9562 | 0.2095 | 0.3625 | 0.9585 | 0.3525 | 316 | 188 | 186–233 |
| D1 conf=0.05 | **0.9781** | 0.1634 | 0.3645 | 0.9747 | 0.3548 | **475** | 234 | 218–304 |
| D2 conf=0.15 | 0.9183 | 0.2265 | 0.3625 | 0.9240 | 0.3525 | 213 | 153 | 225–384 |
| C1 ROI 裁片 conf=0.10 | 0.8745 | 0.3864 | 0.5179 | **0.9747** | **0.5829** | 354 | 187 | 237–343 |
| C2 ROI 2×2 切片 conf=0.10 | 0.8586 | 0.3797 | 0.3506 | 0.9562 | 0.3848 | 379 | 221 | 901–1588 |

- **B 更高输入分辨率**：检测模型 ONNX 输入固定 `[1,3,640,640]`，不重导出无法测试（方案已排除直接换模型）。
- **E 旋转框/四角点**：`labels_v3` 无 `pts`，只能按 `orient` 分层（横/斜召回低于正/倒），无法计算真旋转 IoU。
- **D 低阈值**：conf 0.05 召回 +2.2pp，但重复检测 316→475（+50%）、precision 0.21→0.16，下游去重/分类成本与误轨迹风险不划算 → **不建议改**。
- **C ROI 裁片**：对桌面中心（ROI 内）召回 97.47% vs 基线 95.85%（+1.6pp），且检测标签 Top1 58.29% vs 35.25%（ROI 放大明显改善小牌/斜牌检测标签）；但 ROI 外（副露带等）全漏、单次 236–343ms。**保留现有「整帧 + ROI 组合」**，不建议 ROI 单独替代整帧。
- **C2 2×2 切片**：ROI 子集召回 95.62%（低于 C1 97.47%），耗时 901–1588ms（4×），**无收益，不做**。
- 结论：检测侧当前配置（conf 0.10 + 整帧 + 周期 ROI）已是性价比最优；下一步应转向**轨迹关联/遮挡恢复**与**评测口径**。

## 3. 第三阶段：视频时间对齐（辅助模型）

见 `outputs/pkg_step4/report_time_alignment.md`（并行产出）。本报告不重复其数字；核心待验证项：
`labels_v3.t_ms` 与帧文件名毫秒是否一致、`VideoFrameReader.read_at` 的 seek 偏差、HEVC PTS、`dt_or_alignment`
（Step 1 占错例 23–40%）里有多少是采样间隔造成、多少是解码/时间戳问题。

## 4. 第四阶段：密集牌堆轨迹身份关联

### 4.1 先纠正 Step 1 的 `track_switches` 口径
`results_dump` 里的 `ft`（first_t）**不是唯一轨迹 ID**：同一帧创建的多条轨迹共享同一 `ft`
（如 302.735s 有两条不同牌的行都是 `ft=292.735`）。按 `ft` 变化统计的 10/16 次 `track_switches` 中，
有 5/13 次是两条**共存轨迹**（同帧都存活）在 45px 内被贪心最近邻「配错」造成的假切换：
- 40–100s：10 次 = coexist 假互换 5 + 不同牌身份切换 3 + 轨迹重建 2
- 280–320s：16 次 = coexist 假互换 13 + 不同牌身份切换 1 + 同牌重建 1 + 轨迹重建 1
（`outputs/pkg_step4/track_switch_events.csv` / `track_switch_summary.csv`）

### 4.2 真实 track_id 确定性回放
`replay_track_switches.py`：固定 40–100s / 280–320s 每 0.9s 一帧，跑 `analyze_frame(full)` 缓存后喂给与在线相同参数的
`TableMemory`，逐帧记录 `rows()` 的 `track_id/box/tile/det_tile/cls_conf/hits/first_t/src/collision/pending_association/moved/settled/occluded/top3`，
相邻快照 45px 1:1 匹配、`track_id` 变化记一次切换（`track_switch_replay_events.csv`、`track_switch_replay_summary.json`）：

| 段 | 切换数 | 牌名变化 | recreated_or_swap | old_still_alive_new_added | coexist_swap | old_track_replaced | dup_events | 平均位移/IoU | collision(prev/cur) | pending(prev→cur) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 40–100s | 16 | 13 | 8 | 7 | 0 | 1 | 1 | 31.6px / 0.27 | 8 / 10 | 3 → 9 |
| 280–320s | 23 | **23** | 12 | 6 | 3 | 2 | 0 | 30.6px / 0.29 | 12 / 14 | 6 → 10 |

- 切换几乎都发生在 **30px 左右位移（≈0.35 张牌）**、IoU 0.27–0.29，正好贴着 `gate=0.45` 张牌的门限；
  约一半切换伴随 `collision=True`，切换后 `pending_association` 显著增多。
- 280–320s 切换 100% 伴随牌名变化 → 密集牌堆里身份一断，牌名就换到相邻牌上（这是动态 Top1 的主要损失来源）。
- 重复事件：回放口径仅 1 次（40–100s）；`dup_rows_same_ft` 修正口径（同帧同 ft 同牌名 45px 内）为 0。
- 局限：`results_dump` 无 `track_id`，Step 1 的 `wrong_merges` 同样受 `ft` 共享影响偏大；回放步长 0.9s 与在线自适应调度略有差异。

### 4.3 待实施修复（下一轮，按优先级）
1. **轨迹关联增强**：中心距离门限 `gate=0.45` 对 0.35 张牌位移就断轨过紧；建议关联评分加入框尺寸/长宽比、IoU、速度方向连续性（现有 `vel` 仅用于重出现关联），位移 >0.30 张牌时先查「被遮挡/邻近旧轨迹」再决定新建。
2. **遮挡恢复**：`occlude_after=2`（0.9s 采样下 1.8s 就移出 `rows()`）偏激进；遮挡/部分遮挡召回仅 83.6%，建议 OCCLUDED 轨迹保留更久（或保留在内部匹配池）并支持重现时按位置+牌名/尺寸重新绑定原 `track_id`。
3. **密集牌堆共存轨迹**：同一位置 45px 内多条轨迹（`coexist_swap` 3 次/280–320s）时，关联应按 `(位置+尺寸+速度)` 而非纯中心距离，避免身份互换。
4. **评测口径**：`track_switches`/`wrong_merges` 改用真实 `track_id`（或回放）而非 `ft`；动态基准 `results_dump` 建议补 `track_id` 字段（只读导出，不改判定）。
5. 不变量保持：不改已锁牌名（`stale_lock` 已降到 2.6–3.3%）、不改事件绑定/不重复计数、未知归属保留 `owner_unknown`、不降确认门槛、不破坏 Step 2/3。

## 5. 产物清单

- `outputs/pkg_step4/report_detection_miss.md`、`diagnose_detection.py`、`detection_recall_by_stratum.csv`、`detection_failure_types.csv`、`detection_match_detail.jsonl`（辅助模型）
- `outputs/pkg_step4/report_time_alignment.md`、`analyze_time_alignment.py`（辅助模型，并行）
- `outputs/pkg_step4/exp_detection_recall.py`、`detection_exp_results.csv`、`detection_exp_detail.json`
- `outputs/pkg_step4/analyze_track_switches.py`、`track_switch_events.csv`、`track_switch_summary.csv`
- `outputs/pkg_step4/replay_track_switches.py`、`track_switch_replay_events.csv`、`track_switch_replay_summary.json`
