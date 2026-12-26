# 主线诊断报告：牌反复重识别、非牌/副露混入、漏检（2026-12-26 下午）

## 0. 本次处理了什么（生产改动清单）

仅改 `mahjong/live_server.py`（未碰 A 的 `glasses_page.py` 与 C 的 `vision_auto.py`）：
1. 新增 `_exclude_meldzone_ledger_rows()`：从 `table_history`（出牌流水，供未归属栏/牌河/记牌器扣除）中排除**中心落在某家副露带多边形内（`meld_zone_of_box`）的未确认成副露行**；用户手动标记/确认行豁免。
   - 默认开启，`MAHJONG_EXCLUDE_MELDZONE_LEDGER=0` 回退。
   - 依据：用户截图（t≈81.76s）里左上未归属 4 张，画面上左中副露带 3 张牌经放大核实是**真正的"白板"碰牌（牌面有白板框花纹，GT 上家副露带 62 条也全是白板）**——牌名认对了，错在副露识别时成时败，未组成 meld 时掉到未归属出牌里反复闪现。缓存里该带 157 条检测行 100% 是白板。
   - 离线缓存 A/B（`meldzone_handover_ab.py`）：对 40–100s 稠密/稀疏 P/R 零变化（pred 305→305、222→222），reentry 略降，无负作用。
2. `TableMemory(..., handover_dist=...)` 支持环境变量 `MAHJONG_HANDOVER_DIST`（**默认保持原值 0.9，不改生产默认**）。
   - 离线 A/B：`0.5` 时稠密 P 0.8689→0.8893（R 不变 0.8104，Top1 0.9636→0.9743），稀疏 R 0.5015→0.5780（P 0.7387→0.7383）。但 1x 线上 ABBA 4 轮未稳定优于基线（见下），按 12-25 纪律**不默认启用**，仅保留实验开关。
3. 新增测试 `tests/test_ledger_meldzone_and_handover.py`（2 个用例）。相关子集（含 A 的 `test_hud_unowned_overlay.py`、table_memory 等）**98 passed**。
4. 未 commit / 未 push（当前工作区同时有 A 与 C 未提交交付及 GPU 补丁，交由用户确认后统一提交）。

## 1. 关键诊断数据（全部有脚本可复现，脚本在 `outputs/handoff_1226/`）

### 1.1 同帧输入 vs 可见行 vs 原始账本（`exact_mem_input_vs_out.py`，真实 1x `_auto_worker` 截获 146 次 `memory.update`）
| 环节 | P | R | Top1 | 正确配对 | 输出总数 |
|---|---:|---:|---:|---:|---:|
| 进记忆前的单帧 dets | 62.7% | 63.0% | 74.2% | 121 | 193 |
| `memory.update` 可见行 | **74.3%** | **72.4%** | **88.0%** | **139** | 187 |
| 原始 `history_rows()` | **48.5%** | 60.4% | 80.0% | 116 | **239** |

解读：记忆跟踪平滑本身是正面的（P+11.6pp、改名 131→12 次、正确 121→139）；问题出在 `history_rows` 把历史/遮挡/removed 残留轨迹堆叠后比可见行多 52 条假条目、并丢了 23 条当前正确牌。
（注意：`history_rows` 含 `track_state=="removed"` 的行（来自 `_gone`，`removed=True` 时 `tr.state` 仍为 `"active"`），而下游 `filter_dead_history_rows` 与 `_drop_stale_occluded_history` 只删 `occluded`，`removed` 行漏删。）

### 1.2 轨迹反复进出（reentry）归因（`diag_step_filters.py`）
离线稠密缓存 40–100s 内 reentry（同 track_id 离开账本后又回来）45 次：
- 消失发生在 `history_rows` 之前/内部（tentative/meld_zone/collision 等非视图过滤步）：27 次离场、20 次 reentry；
- `stale8` 遮挡删除：17 次离场、11 次 reentry；
- 其余视图过滤步（`_filter_hand_band_history` / `apply_fp_filter` 的 `low_conf_pair`、`hide_conflict_mismatch`）合计产生剩余进出。注意 **`apply_fp_filter(hide_conflict_mismatch=True)` 会删 `conflict=True 且 det_tile!=tile` 的行**——锁错名与检测不一致时真牌会被删，松开后又回来（线上重现了用户截图 t≈81.7s 未归属只剩 5 张的现象：`e2e_ledger_ab.py` 改前第一轮 t≈81.70s 账本恰为 5 条）。

### 1.3 被证伪的方案（如实记录，均未接入）
1. "关掉 `hide_occluded` / 放宽 `apply_fp_filter`"（`ledger_reentry_ab.py`）：P1（不隐藏 occluded）correct 265→265 不涨、P 0.8689→0.8466；P2（再关 conflict/low_conf）P 跌到 0.7564（稀疏 0.5986）而 R 仅微升。
2. "严准入（hits>=2/3/4）+ 入河后遮挡保留（防重识别）"（`test_stable_ledger.py`）：闪没确实从 71→17，但**牌名精确率从 0.885 崩到 0.531**（稀疏 0.648 / 位置 P 0.418）。根因是轨迹身份漂移/串牌（12-25 变色龙轨迹改名 4~7 次），保留轨迹即保留错误身份；证明"只增不删/账本级补丁"在串牌未解前必然在 P 与闪烁间跷跷板。
3. 放宽 `_chain` 对 `pending_assoc` 或去掉 `_filter_hand_band_history`：对 GT 快照 recall 几乎零影响。
4. `handover_dist=0.5`：离线双涨，线上 4 轮 ABBA（`e2e_ledger_ab.py`）：
   - A1 改前：更新 4.33/s，correct 102/192，P 0.540
   - B1 改后：更新 4.31/s，correct 103/192，P 0.621
   - B2 改后：更新 3.74/s，correct 95/192，P 0.531
   - A2 改前：更新 3.55/s，correct **39/192**，P 0.239
   **组内波动（改前两轮 102 vs 39）远大于组间差异，且与本轮实际更新率强相关** → 默认回退 0.9。

### 1.4 运行间波动的来源（与 B1 互证）
- B1 已证：`TableMemory` 本身无随机性（同输入 12 次跨进程逐字节一致）；输入帧序列/帧率变化（3.4→1.7→1.1 fps）直接改变 t=78 账本行数与组合。
- 本次 1x 实测：更新率 4.3/s（correct≈102）与 3.55/s（correct=39）差异巨大；非均匀抽帧 0.3~0.9s 在纯离线缓存只使 correct 从 265 降到 227~256（`nonuniform_timing_test.py`），复现不出在线崩到 39 → **在线高波动不仅来自间隔非均匀，还来自"卡顿轮与非卡顿轮输入行质量/是否跳过分类（known 跳过/补帧）与帧落点相位"的复合差异**。固定时间栅格采样 + 在线输入质量一致性是下一步正解。

### 1.5 锁目录坑（已处理并提醒）
13:25 用 `timeout` 强杀一个正持 `mkdir` 目录锁的进程时，进程在建目录后、写 `owner.json` 前被杀，留下**无 owner.json 的空目录死锁**，导致后续所有等待方死等超时。已在确认无 python 进程后清理。
新写了 `outputs/handoff_1226/safe_lock.py`（`msvcrt.locking` 内核文件锁 + 兼容旧目录锁并自动清理死 pid 锁），**后续脚本一律改用它**（旧纯 mkdir 锁被强杀会再留死锁）。

## 2. 真正的下一步（两个互不重叠的新方向）

- **方向 1（B_stab 继续做）**：实时 `_auto_worker` 的**固定时间栅格采样 + 输入行一致性**——消除"推理耗时变化 → 取帧落点随机漂移 → 轨迹关联与过滤时序跟着变"的放大链。目标：独占算力下连续 4 次 1x 回放 t=78 与账本 P/R 稳定（波动远小于本次 A/B 的 102 vs 39），且不掉速。
- **方向 2（C_perc 继续做）**：**开放集"非麻将拒绝门"（is_tile 判别）**——当前分类器是闭集 34 类 softmax，任何非牌框（手/牌墙白侧面/立牌侧边/杂物）都会被强制分进某个牌名（白色块天然像白板），米白连通块过滤拦不住。用现有学习库负样本 + 人工 GT 正样本训练轻量二分类/逻辑回归拒绝头（CPU 分钟级），挂到非牌面过滤后（带环境变量开关），离线+1x 双口径验证 FP 降、R 不降。
