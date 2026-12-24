# 独立复现与改前/改后验收报告（真实 1x `_auto_worker`，不改生产文件）

- 日期：2026-12-24；基线提交：`ea9b6ce`（R8-P16）
- 约束遵守：**未修改任何生产文件**（`mahjong/`、`tests/`、`docs/` 已存在文件均未动），未 `git add`/`commit`，所有产物仅新建于 `outputs/pkg_live/indep_1x_audit/` 与 `outputs/pkg_live/indep_1x_audit.py`、`indep_gaze_gap_audit.py`、`indep_1x_report.py`。
- 方法：真实驱动 `mahjong.live_server._auto_worker`（ONNX 实跑、VideoFrameReader 顺序读帧、1x 墙钟推进 `record.target_t`），以 `build_glasses_view(..., owner_enabled=False)` 复现 HUD 未归属栏；运行期包装实例方法记录轨迹创建/改判/位移/调用链，不修改源码。
- 三组对照（均预热 6s 后评估 68–83s）：
  - `pre`：R8-P16 改前（`MAHJONG_HAND_ORDER_STABLE=0`、`MAHJONG_FAST_TABLE_MODE=default`、`MAHJONG_FAST_ROI_GAP=999`；`ledger_keep_on_gap` 为 R8-P15 默认 `True`）
  - `post`：R8-P16 当前默认（`hand_order_stable=1`、`wide_once`、`FAST_ROI_GAP=0.8`、`ledger_keep_on_gap=False`）
  - `gaptrue`：在 `post` 基础上仅把 `TableMemory.__init__` 的 `ledger_keep_on_gap` 默认临时改回 `True`（运行期 monkeypatch，不改文件），用于隔离该单项的影响
- 环境说明：共享 4 核机器有并行 Python 任务，真实墙钟帧率与结果时间戳存在波动；所有延迟/吞吐数字为同机同负载方向性参考，绝对秒数不可跨机复刻。

---

## 0. 1x 全链路运行概况

| 变体 | 快照数 / 采样帧率 | fast 帧占比 | `TableMemory.update()` P50 / P90 (ms) | 轨迹创建数 | 牌名改写事件数 | 平均结果滞后 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre` | 17 / 0.855 fps | 7/17 | 9.1 / 14.2 | 32 | 8 | 1.08 |
| `post` | 20 / 0.992 fps | 5/20 | 8.4 / 26.0 | 45 | 12 | 1.27 |
| `gaptrue` | 27 / 1.403 fps | 2/27 | 8.05 / 15.3 | 43 | 18 | 1.27 |

> `update()` 本身仅 8–9ms，**瓶颈不在 TableMemory 关联**，而在 ONNX 检测/分类与视频解码。R8-P16 的 `wide_once` 主要提升的是 fast 帧的单帧桌面召回（详见交接报告），在本机并发下帧率仅 ~+16%；`gaptrue` 因 fast 帧比例更低（2/27）反而跑出更高帧率，属于负载波动，非算法增益。

---

## 1. 重绑跳位误并清单（独立复现）

完整清单：`indep_rebind_jump_mismerge.csv` / `.json`（43 条：`jump_rebind` 6、`drift_overwrite` 12、`label_overwrite` 25；`GT_match=YES/NO/NO_GT` = 20/0/23）。同时用 `cache_dyn_40_100_s3.pkl` 生产同参确定性回放补上 1x 因跳帧错过的 57–61s 窗口。

### 1.1 跳位（>1 张牌宽）直接改牌名，当前代码仍存在

| 来源 | t | tid | 旧→新牌名 | `label_source` | 跳位(牌宽) | 旧位置→新位置 | GT 新位置 |
| --- | ---: | ---: | --- | --- | ---: | --- | --- |
| 确定性回放 | 74.2 | 68 | `''→3条` | `rule` | 1.579 | (1015,418)→(1088,361) | 无 GT |
| 确定性回放 | 74.8 | 41 | `1条→红中` | `strong_refresh` | 1.200 | (1117,380)→(983,379) | 无 GT |
| 确定性回放 | 92.8 | 2 | `红中→3筒` | `strong_refresh` | 1.590 | (950,379)→(809,345) | 无 GT |
| 确定性回放 | 92.8 | 33 | `北风→8条` | `strong_refresh` | 1.510 | (1005,401)→(953,330) | 无 GT |
| 确定性回放 | 93.1 | 107 | `8条→2条` | `strong_refresh` | 1.175 | (1018,340)→(1148,373) | 无 GT |
| 1x `post` | 76.442 | 19 | `''→北风` | `auto` | 1.360 | (1014,417)→(1093,403) | 北风（YES） |

结论：**>1 张牌宽的跳位后直接覆盖/改判牌名未被 R8-P16 拦住**，正是 C7 `decide_label_overwrite` 针对的病灶；`tid2`/`tid33` 的 `strong_refresh` 长跳改名在确定性回放中稳定复现。

### 1.2 “第 3 个西风”在 1x 真实链路中的独立归因（与离线缓存不同）

- 1x `pre`、`post`、`gaptrue` 在 70–76s 的未归属栏**全部出现 3 个西风**，说明 R8-P16 未根治该现象。
- 以 `post` t=73.133s 为例：`hist_state` 三条西风为
  - `tid1` 西风 @(781,387) `first_t=62.0`
  - `tid3` 西风 @(973,439) `first_t=62.0`
  - `tid18` 西风 @(1252,427) `first_t=72.231`（`label_source=auto`，73.133 确认）
- GT 72.887s 仅 2 张西风：(1252,432) 与 (972,440)，分别对应 `tid18`/`tid3`。**多出的第 3 张是 `tid1` 早期幽灵轨迹**：它 t=62.0 创建于 (923,387) 却被锁成 `西风`（GT 61.884 同位置为 `北风`），随后漂到 (781,387) 并长期留在账本。
- 离线确定性缓存回放中，`tid33` 在 61.3s 经 `reid` 由 `白板→西风`（1.4 张牌宽跳位发生在 57.4→61.0s，61.3s 改名时帧间位移仅 0.048）；当时 GT 61.184 确有 2 张西风，历史也恰为 2 张（tid20 + tid33），74.2s 历史 2 张（tid20/tid65）与 GT 74.326 的 2 张一致。**即离线缓存里 `tid33` 不是“多出的第 3 个西风”，1x 真实链路里的第 3 个西风来自另一条早期错锁幽灵轨迹 `tid1`**。这一差异说明仅靠离线缓存归因会误判病灶，必须以 1x 全链路为准。

---

## 2. 第 3 张同名牌确认延迟（客观代理 + `never_entered` 不丢弃）

GT 物理事件聚合：`labels_v4` 55–90s 非手牌/非区域外行按 `(牌名, 45px, 3s)` 聚类成 29 个物理出牌事件，`t_available` = 首见时刻（GT 稀疏增量，延迟为上界）；`t_ledger` = HUD 未归属首次以正确牌名出现且后续 2s 内不消失的时刻；未进账本单独计 `never_entered`。

| 同名牌序号 | `pre` never / n, P50(s) | `post` never / n, P50(s) | `gaptrue` never / n, P50(s) |
| --- | --- | --- | --- |
| 第 1 张 | 5/11, 4.217 | 4/11, 5.417 | 3/11, 1.272 |
| 第 2 张 | 4/8, 5.375 | 3/8, 5.251 | 2/8, 2.378 |
| **第 3 张** | **3/6, 4.944** | **2/6, 3.534** | **3/6, 2.363** |
| 第 4+ 张 | 1/4, 4.484 | 0/4, 2.075 | 1/4, 0.608 |

- **没有证据表明“第 3 张同名牌”系统性比第 1/2 张更慢**：三组里第 3 张的 P50 与第 1/2 张同量级；真正的问题是 **所有序号都有 25%–50% 的 `never_entered`**，根因是 1x 吞吐（0.85–1.4 fps）远低于 GT 0.3s 采样，跳帧导致新轨迹凑不够确认帧。
- 用户感知的“第 3 张西风半天不出来”由两件事叠加：① 早期幽灵 `tid1` 已占用一个西风名额（第 1.2 节），真牌被认成“多了/错了”；② 播放态 `res_t` 平均滞后 1.08–1.27s，且 `never_entered` 比例高。
- 西风第 3 个物理事件（t=60.0, (975,368)）：`pre`/`post` 均 62.0s 进账本（延迟 2.0s），`gaptrue` 62.901s（2.901s）。`post` 相对 `pre` 把第 3 张 `never_entered` 从 3/6 降到 2/6、P50 4.944→3.534s；`gaptrue` 未进一步改善（3/6）。

---

## 3. 完整口径未归属 precision（并解释与主会话数字的冲突）

### 3.1 口径说明
- `labels_v4` 是稀疏增量标注，**没有人工确认的 20 帧完整桌面 GT**；本验收采用 `labels_v4` 中 ≥5 行的 22 个近完整快照作为主口径，45px 一对一位置匹配（同时报牌名多重集口径）。
- **关键区分**：HUD 未归属栏是**累计已打出账本**（`history_rows`），而 `labels_v4` 快照是**当前可见桌面**。旧打出的牌已离开画面仍留在账本，按“当前可见 GT”打分会结构性压低 precision。因此同时给出“当前可见快照口径”与“创建时刻 GT 核对（辅助）”。

### 3.2 改前/改后实测

| 口径 | `pre` | `post` | `gaptrue` |
| --- | ---: | ---: | ---: |
| 近完整快照 (≥5行, 45px) precision / recall / F1 | **0.9082 / 0.4972 / 0.6421** | **0.7857 / 0.5531 / 0.6485** | 0.7483 / 0.6313 / 0.6854 |
| 22 个共同 GT 帧等采样 precision / recall | 0.9126 / 0.5027 | 0.7939 / 0.5561 | 0.7500 / 0.6257 |
| 稀疏 GT 多重集 precision / recall | 0.6069 / 0.4667 | 0.5450 / 0.5284 | 0.5299 / 0.6174 |
| 物理一致性：同牌同位重复对 / >4 违规 | 0 / 0 | 0 / 0 | 0 / 0 |
| 创建时刻有 GT 且同名率（命名轨迹） | 2/3 | 1/2 | 1/2 |

**独立复现结论与主会话 `0.4655→0.5534` 不一致，且方向相反**：本轮独立 1x 模拟中 `post` 的 recall 提升（0.4972→0.5531，+5.6pp）、`never_entered` 下降，但严格 precision 从 0.9082 降到 0.7857（−12.3pp），因为 `post` 在同样墙钟内确认了更多轨迹（32→45 条），其中包含幽灵/错名条目（如 `tid1`）。主会话此前使用的是**多重集稀疏 GT 且按 GT 帧选最近 snap** 的口径（不惩罚位置错配、且快照数与采样节奏不同），两者不可直接比较；本轮在相同 22 个共同 GT 帧上重算仍为 `pre` 更高，说明**R8-P16 主要改善召回与手牌物理顺序，尚未改善未归属账本的精确率**，需靠 C7 的跳位保护与幽灵清理才能把多出的错牌压下去。

---

## 4. `ledger_keep_on_gap` 默认改回 `False` 对 >30s 视线离开账本保留的影响（独立核对）

脚本：`indep_gaze_gap_audit.py`（自建 60–80s 缓存于 `indep_1x_audit/gaze_cache_60_80.pkl`，只读复用 `eval_gaze_ledger` 函数，未覆盖 C6 交付文件）。全部场景 `gaze_guard=True`，比较 `keep=False`（当前默认）与 `keep=True`（R8-P15 默认）；指标取回来 +2s 快照。

| 场景 | `keep` | resets | 账本保留(track_id / track+tile / pos_ok) | 误新增重复 dup | N0→N1 | 相邻顺序 / Kendall tau |
| --- | --- | ---: | --- | ---: | --- | --- |
| **G1 真实视线离开 40s**（逐帧喂空列表，触发 `away` 冻结，`view_state=away`） | False | 0 | **0.6 / 0.6 / 0.4** | 2 | 5→9 | 0.5 / 0.2 |
| G1 同上 | True | 0 | **0.6 / 0.6 / 0.4** | 2 | 5→9 | 0.5 / 0.2 |
| **G2 直接 +40s 时间跳变**（无中间 away 帧，对应 C6 S3 / seek） | False | **1** | **0.0 / 0.0 / 0.0** | 1 | 5→11 | 0.25 / −0.4 |
| G2 同上 | True | 0 | **0.6 / 0.6 / 0.4** | 2 | 5→9 | 0.5 / 0.2 |
| **G3 暂停 40s 后恢复**（生产 `_auto_worker` 暂停期间不喂帧，等价 G2） | False | **1** | 0.0 / 0.0 / 0.0 | 1 | 5→11 | 0.25 / −0.4 |
| G3 同上 | True | 0 | 0.6 / 0.6 / 0.4 | 2 | 5→9 | 0.5 / 0.2 |
| **G4 发牌已确立：t=10 北风(500,400) → t=100 同位置真西风** | False | 0 | 0.0（正确重建新账本：`西风@100.0`） | 0 | 1→1 | — |
| G4 同上 | True | 0 | **1.0（旧 `北风@10.0` 套在新西风上，错误）** | 0 | 1→1 | — |

**结论（回答“影响”）**：
1. **主会话的论断成立**：真正的视线离开（逐帧有空帧输入，`away` 冻结并把 `_last_t` 连续推进）下，`keep=False` 与 `keep=True` 的结果**逐字段完全一致**（G1：0.6/0.6/0.4、dup=2、N 5→9、tau 0.2），不触发 `reset_gap`，**账本保留不受影响**。
2. **但存在明确代价**：无中间 `away` 帧的 >30s 跳变（G2，即 C6 的 S3；以及生产暂停 40s 后恢复的 G3，`_auto_worker` 在暂停时不调用 `_run`、不推进 `_last_t`）在 `keep=False` 下会触发整桌 `_reset()`，账本保留从 R8-P15 的 0.6 掉到 **0.0**，顺序 tau 从 0.2 降到 −0.4。
3. **收益同样确凿**：G4 证实 `keep=True` 会把 t=10 的旧 `北风` 身份直接套到 t=100 同位置的新 `西风` 上（错误留存 90s 前的牌名）；`keep=False` 正确重建为 `西风@100.0`。因此当前默认 `False` 是“防跨段旧牌名污染”与“长离开保留”之间的明确权衡，而非无代价修复。
4. **建议**：若产品要求“停顿/暂停 >30s 仍保留整桌账本”，应在 `_auto_worker` 暂停期间按墙钟补喂 `away` 空帧（或显式发出会话暂停事件），而不是把 `ledger_keep_on_gap` 改回 `True`；否则必须接受 G2/G3 的账本清零，或用显式 `seek/session` 事件区分换段与停顿。

---

## 5. 交付清单与 Git 自证

新增文件（全部位于 `outputs/pkg_live/`）：
- `indep_1x_audit.py`、`indep_gaze_gap_audit.py`、`indep_1x_report.py`
- `indep_1x_audit/raw_pre.json`、`raw_post.json`、`raw_gaptrue.json`、`raw_post_55.json`
- `indep_1x_audit/indep_1x_audit_summary.json`、`indep_full_precision.json`、`indep_delay_by_ordinal.json`、`indep_rebind_jump_mismerge.csv` / `.json`、`indep_creation_validity.json`、`indep_gaze_gap.json`、`gaze_cache_60_80.pkl`
- `indep_1x_audit/report_indep_1x_acceptance.md`（本报告）

附 `git status --short` 原文（开始前即存在其他并行会话的 `M mahjong/table_memory.py` 与 `eval_rebind_jump_ab.py` 等，均未触及）：见报告末尾追加段落（由最终命令输出）。

## 附：git status --short 原文（验收完成时）
```
 M mahjong/capabilities.py
 M mahjong/glasses_page.py
 M mahjong/live_server.py
 M mahjong/table_memory.py
 M tests/test_annotations.py
 M tests/test_learning.py
 M tests/test_owner_mode.py
 M tests/test_saved_mode.py
?? outputs/pkg_live/indep_1x_audit.py
?? outputs/pkg_live/indep_1x_audit/
?? outputs/pkg_live/indep_1x_report.py
?? outputs/pkg_live/indep_gaze_gap_audit.py
?? outputs/pkg_live/model_rebind_jump_ab.json
?? tests/test_capabilities_stage1.py
```
