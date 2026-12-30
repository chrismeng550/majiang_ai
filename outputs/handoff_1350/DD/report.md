# DD R16（第十二轮）报告：在线归属链离线验证

日期：2026-12-29　角色：DD　仓库：`D:\ai\majiang_ai`

## 结论（一句话，给数字）
**在线归属链（驱动真实 TableMemory ownership=True）在"缓存无 origin/hand 锚"的条件下不够稳**：跨相位一致率仅 **0.571（稠密）/ 0.50（稀疏）**（目标 ≥0.9），落定后改写率最高 **0.15（稀疏）**（目标 0），owner_source 几乎全是纯轮转（turn/turn_recovered）。→ 轮转链单独用会"换起点就翻脸、落定后仍被改写"；**归属可行性必须靠真机带 origin/hand 强锚复验，离线缓存证不了**（缓存行没有 origin_zone/origin_side）。**未接任何生产代码。**

## 新建文件（只新增、无 git 写、未碰 TableMemory/live_server）
| 文件 | 用途 |
|---|---|
| `outputs/handoff_1350/DD/owner_chain_eval.py` | 纯函数（settle_info/aggregate/align_slots/cross_phase_consistency/anatomy）+ 驱动回放 |
| `outputs/handoff_1350/DD/owner_chain_result.json` | 稠密/稀疏 × 相位 40/50/60 全量结果 |
| `outputs/handoff_1350/DD/owner_shadow_design.md` | 设计稿 v2（含 HUD 影子列展示条件） |
| `tests/test_dd_owner_chain.py` | 12 个纯函数单测（全过） |
| `outputs/handoff_1350/DD/report.md` | 本报告 |

## 阶段①　逐帧采集 owner 链
- 回放稠密 `cache_dyn_40_100_s3.pkl` + 稀疏 `cache_dyn_40_100.pkl`，`E.make_memory(..., ownership=True)`，逐帧读 `history_rows()` 的 `zone/owner_source/owner_conf/owner_unknown`，**按 seq 槽位**记录时间线（first_t/first_box = 该 seq 最早帧）。blink 槽（seq 多 track_id）不影响 seq 锚定。

## 阶段②　核心指标
| 缓存/相位 | 槽数 | 落定率 | 落定后改写率 | 落定后回落率 | owner_source 分布 |
|---|---:|---:|---:|---:|---|
| 稠密 40 | 43 | 0.698 | **0.000** | 0.233 | turn26 / turn_recovered4 |
| 稠密 50 | 42 | 0.738 | 0.065 | 0.226 | turn27 / turn_recovered4 |
| 稠密 60 | 38 | 0.684 | 0.039 | 0.231 | turn26 |
| 稀疏 40 | 24 | 0.833 | **0.150** | 0.05 | turn18 / turn_recovered2 |
| 稀疏 50 | 23 | 0.870 | **0.150** | 0.05 | turn18 / turn_recovered2 |
| 稀疏 60 | 25 | 0.920 | 0.044 | 0.130 | turn23 |
- 落定率可用（0.68–0.92），但**落定后改写率非 0**（稀疏高达 0.15，来源 turn）→ 违反"不可逆"目标。
- 稠密 ~23% 落定槽后续回落 unknown（collision 重标）。
- owner_source 几乎纯 `turn`/`turn_recovered`——因缓存无 origin 数据、无真实手牌减少事件，`hand`/`origin` 两条强锚缺席。

## 阶段③　跨相位一致率（=在线链稳不稳的直接度量，目标 ≥0.9）
| 缓存 | overall | 40\|50 | 40\|60 | 50\|60 |
|---|---:|---:|---:|---:|
| 稠密 | **0.571** | 0.633 | 0.400 | 0.650 |
| 稀疏 | **0.500** | 1.000 | 0.143 | 0.143 |
- 同一局换个起点看，约一半槽位归属翻脸；稀疏 40|50=1.0 但一旦起点差到 60（漏 20s 弃牌）→ 0.14。**纯轮转链不自我锚定相位**。

## 阶段④　失败解剖 + 设计稿 v2
- 稠密 phase40 归因：从未落定 13、落定后回落 unknown 7（collision/歧义）。
- 稀疏 phase40 归因：从未落定 4、**落定后被轮转改写 3（meld 未接管/锚错）**、回落 1。
- 主因：(a) 无 origin/hand 强锚 → 相位漂移；(b) meld 未接管 → 落定后被轮转改写。
- `owner_shadow_design.md` v2 给出：owner 四元组在线产出按 seq 继承（配合 R12 槽位交接）、meld 接管重置轮转指针、hand/origin 强锚定相位；**HUD 影子列展示条件 `owner_locked and owner_conf≥0.80 and owner_source∈{hand,meld_takeover,turn_recovered,turn} and not owner_unknown`**，否则灰显"?"绝不跳变。

## 阶段⑤　测试
- `tests/test_dd_owner_chain.py`：**12 passed**（首次落定/改写/回落/从未落定/aggregate 比率/对齐一对一/相同相位一致率=1/翻转=0/归因/边界/确定性）。
- 全量 `pytest tests/`：**1641 passed, 3 skipped**（含本轮 + R13/R14/R15 新单测），**零回归**（未碰生产）。

## 给主线的决断
- **在线归属链方向对，但"轮转链单腿"不够**：跨相位 0.5、改写非 0。可行性取决于真机的 origin/hand 强锚——**离线缓存证不了**（缺 origin 数据）。
- 下一步应是**真机 rel 配置开 ownership 影子**（落 owner 四元组到 pass、不显示），用本脚本口径测真机跨相位一致率与改写率，过 ≥0.9 / =0 门再上 HUD。
- 关键联动：owner 必须随 seq 在 R12 接管时继承，且 meld 处必须接管轮转指针。

## 红线自查
- 未读 `cache_dyn_280_320.pkl`（`replay_phase` 有 `280_320` 断言）；未跑 1x/ONNX/视频/LiveServer；未占 `_cpu_slot`。
- 未改任何已跟踪文件；无 git 写；`TableMemory/live_server` 一行未碰（仅 import 驱动）。
- 不造假 GT（labels_v4 无 player，用落定/改写/跨相位自洽度量）。结论全给数字。
