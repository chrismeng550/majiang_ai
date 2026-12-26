# ML R10 报告：冲突感知复核调度（MAHJONG_RECHECK_CONFLICT）候选与验证

角色：ML_r10 ｜ 项目：`D:\AI-Projects\mahjong_ai_v1` ｜ 基线 HEAD：`4d062ed`

## 0. 结论（先说结果）

**候选已被双口径与 1x 联合证伪，默认保持关闭（`MAHJONG_RECHECK_CONFLICT` 默认 `0`），同时 ML R8 替换开关 `MAHJONG_ML_R8_STALE_REPLACE` 也继续保持默认 `0`。**

- **开关关闭与接入前逐字节一致**：`table_memory.py` 的改动为 **53 行纯新增、0 删除**（原 `pick_recheck_ids` 主体一行未改，仅在开关开启时分流到新方法）；改前实测 201 帧回放（含 `pick_recheck_ids` 返回序列、`_recheck_last`、`history`、`fixes`）快照 SHA256：
  - `MAHJONG_ML_R8_STALE_REPLACE=0`：`a7daac2c9897b6685c7aa2886457736bf158b018ba5f5c134fcb5fdad4ccc10d`
  - `MAHJONG_ML_R8_STALE_REPLACE=1`：`f82310c5f4c29ec15e4bcc3e0aec3fecb288c1350e2625eeb617dc5ee6ddf6b3`
  改后在调度 env 未设 / `"0"` / `"false"` 下哈希全部相等，已写进单测硬编码锁定。
- **离线四组合**：两种“调度开”组合在稠密、稀疏上的 **P / R / Top1 全部下降**，`fixed=0`、`broken>0`（稠密 broken 5、稀疏 broken 2），陈旧错名数反而变多（稠密 5→7、稀疏 16→17），churn 闪没/改名/逆序也变差。而且 **ML R8 替换次数没有增加**（稠密仍是 1 次，稀疏仍是 0 次）。
- **1x ABBA（工作台空闲，0 python 进程、端口 8501 未监听、safe_lock）**：双开（B）correct 两轮为 **56 与 101**（均值 78.5、极差 45），双关（A）为 **69 与 72**（均值 70.5、极差 3）。B 组均值看似高 8 对，完全来自 B2=101 的单轮高值而 B1=56 崩低；且 B 组 churn（闪没均值 43.0 vs 26.5）与 reentry（32.5 vs 20.5）明显更差，**四轮 R8 替换均为 0 次**。1x 没有可归因的正向证据。
- 验收门槛「双口径双不降且至少一项双涨 + 1x 有正向证据」**明确未达到**，按纪律默认保持关。未触碰 280–320s 留出段调参。

---

## 1. 实现说明（仅改 `mahjong/table_memory.py`）

开关与状态：
- `__init__` 新增 `self.recheck_conflict = _env_on("MAHJONG_RECHECK_CONFLICT")`（默认 False，仅 `1/true/on/yes` 为开）。
- `locked_boxes` **未改**：原实现本来就接受 `exclude_ids=pick_recheck_ids(...)`，凡被 `pick_recheck_ids` 选中的轨迹 id 会自动排除出跳过分类的已知框，由引擎正常分类。单测 `test_locked_boxes_excludes_picked_conflict_tracks` 已验证。
- `pick_recheck_ids`：`budget <= 0` 时原样返回 `[]`；当 `getattr(self, "recheck_conflict", False)` 为真时进入 `_pick_recheck_ids_conflict(t, int(budget))`，否则**逐字执行原代码**，不增删任何原逻辑。
- `_pick_recheck_ids_conflict`：**资格过滤条件与原实现逐字相同**（label 非空、非 removed/moving、非 `user_fixed/event_frozen/mark_key/claimed/meld_id`、`state == ACTIVE`、`misses <= 1`），**预算上限不变**（`len(picked) <= budget`，绝不扩预算）。只把候选排序键从原 `(prio, last, tid)` 改为 `(rank, last, tid)`：
  - `rank 0`：ML R8 状态机中已有 1 帧高置信冲突证据、正在等下一帧凑满 streak 的轨迹（`ev.streak > 0` 且在 `window_s=3.0` 内、`changes < max_changes`、已过 `cooldown_s=1.5`）——优先让它下一帧连续拿到第 2 次分类；
  - `rank 1`：已有 `label_conflict` 记录、或正处于 `refresh_streak > 0` 稳定刷新证据累积中的轨迹；
  - `rank 2`：`tr.conflict` 或检测标签与锁定牌名不一致（原 `prio=0`）的疑似错名轨迹；
  - `rank 3`：其余普通轨迹按 `_recheck_last` 轮转。同级内按 `_recheck_last` 最久未复核优先。

---

## 2. 验证①：离线双口径四组合（新 HEAD，MAHJONG_WHITE_FIX 默认开）

脚本：`outputs/handoff_1226/ML_r10/scripts/eval_offline_r10.py`；原始数据：`ml_r10_offline_ab.json`。
- 全程 `safe_lock("ML_r10_offline", 1800)`；生产同参 `TableMemory`（与 `L.baseline_frames` 同构，`pick_recheck_ids(t, 4)` 预算 4）；`MAHJONG_WHITE_FIX` 默认 `0.25/0.40` 过滤白板行（基线 `off_r8off` 精确复现收口基线 0.7765/0.8073/0.9635 与 0.6307/0.5902/0.8319）。段 `(40,100)`，labels_v4，45px，`L.eval_frames`。
- `fixed / broken`：相对基线组合 `off_r8off` 按 `(t, GT, 同帧同牌序号)` 对齐两边共有的配对键统计（`on_r8on` 另附相对 `off_r8on` 的 fixed/broken）。
- **复核命中率与预算指标定义**（避免口径含糊，两个一起报）：
  - `冲突目标占预算比`（`conflict_target_share`）：被 `pick_recheck_ids` 选中的轨迹里，选中时刻带有 `label_conflict` / `conflict` / `refresh_streak` / `det_tile != label` 的比例（衡量预算是否优先给冲突目标）；
  - `拿到分类率`（`got_cls_rate`）：被选中轨迹当帧 25px 内确有带 `cls_tile` 且未 `cls_skipped` 的输入行的比例（衡量选中后是否真的拿到了分类输入）。

### 稠密 v5（cache_dyn_40_100_s3_v5.pkl）
| 组合（调度/R8） | P | R | Top1 | correct / gt | pred | churn（闪-改-逆） | 陈旧错名 stale | fixed / broken（vs 00） | R8 替换次数 | 冲突目标占预算比 | 拿到分类率 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 关 / 关 (00) | **0.7765** | **0.8073** | **0.9635** | **264** / 327 | 340 | **[69, 45, 55]** | **5** | 0 / 0 | 0 | 0.7540 | 0.8238 |
| **开 / 关 (10)** | **0.7507** ↓ | **0.7920** ↓ | **0.9453** ↓ | **259** / 327 | 345 | [70, 48, 65] | **7** ↑ | **0 / 5** | 0 | 0.8349 | 0.8317 |
| 关 / 开 (01) | 0.7784 | 0.8165 | 0.9639 | 267 / 327 | 343 | [68, 46, 55] | 5 | 0 / 0 | 1 | 0.7429 | 0.8238 |
| **开 / 开 (11)** | **0.7522** ↓ | **0.7982** ↓ | **0.9457** ↓ | **261** / 327 | 347 | [70, 49, 65] | **7** ↑ | **0 / 5**（vs 01 也是 0/5） | **1（未增）** | 0.8143 | 0.8317 |

### 稀疏 v5（cache_dyn_40_100_v5.pkl）
| 组合（调度/R8） | P | R | Top1 | correct / gt | pred | churn（闪-改-逆） | 陈旧错名 stale | fixed / broken（vs 00） | R8 替换次数 | 冲突目标占预算比 | 拿到分类率 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 关 / 关 (00) | **0.6307** | **0.5902** | **0.8319** | **193** / 327 | 306 | **[34, 25, 13]** | **16** | 0 / 0 | 0 | 0.7100 | 0.7450 |
| **开 / 关 (10)** | **0.6262** ↓ | **0.5841** ↓ | **0.8233** ↓ | **191** / 327 | 305 | [35, 25, 13] | **17** ↑ | **0 / 2** | 0 | 0.7500 | 0.7550 |
| 关 / 开 (01) | **0.6307** | **0.5902** | **0.8319** | **193** / 327 | 306 | **[34, 25, 13]** | **16** | 0 / 0 | 0 | 0.7100 | 0.7450 |
| **开 / 开 (11)** | **0.6262** ↓ | **0.5841** ↓ | **0.8233** ↓ | **191** / 327 | 305 | [35, 25, 13] | **17** ↑ | **0 / 2**（vs 01 也是 0/2） | **0（未增）** | 0.7500 | 0.7550 |

### 为什么调度确实把预算给了冲突轨迹，却更差且替换没增加？
看 `ml_r10_offline_ab.json` 里 `StaleReplaceState.observe` 的原因码计数：
- `off_r8on`（稠密）：`SAME_LABEL 611`、`NO_CLS_EVIDENCE 416`、`WAIT_STREAK 6`、`REPLACE 1`；
- `on_r8on`（稠密）：`SAME_LABEL 613`、`NO_CLS_EVIDENCE 419`、`WAIT_STREAK 5`（反而少 1！）、`REPLACE 1`。
- `NO_CLS_EVIDENCE` 不但没降（416→419），冲突轨迹预算占比从 0.75 升到 0.835 换来的却是全局其他轨迹被挤占。原因分析：
  1. **“挑进 `pick_recheck_ids`” ≠ “当帧一定拿到同一条 `d` 的分类”**：`got_cls_rate` 本身就已高达 0.82（稠密），很多冲突轨迹不是没被挑中，而是当帧匹配到它的 `d` 与邻框归属、`_box_in_known` 重叠或移动态过滤有关；即使拿到分类，`cls_tile` 在相邻帧也可能不持续冲突（分类结果在特定角度/帧下有波动，`SAME_LABEL` 反而多 2 次）。
  2. **挤占了原轮转复核的覆盖面**：原本 `pick_recheck_ids` 按“最久未复核优先”轮询全桌已锁定牌，能定期复核到那些**还没被标记 `label_conflict`、但牌名已经错的轨迹**（稳定刷新 `_maybe_refresh_label` 正是靠这种常规轮转拿到证据改对的，`label_fixes_n` 在 00/10 都是 14，并没有涨，而总 `correct` 掉了 3~5）。冲突优先把预算反复喂给“已经被卡住、且多条不达 det 同向或 <0.97 门槛”的轨迹（`BLOCKED_LOCKED_WEAK_EVIDENCE` 5→6），导致其他潜在错名/边界轨迹少拿复核，P/R/Top1 同步下滑。

---

## 3. 验证②：1x 真实 GPU ABBA

- 机器条件核查：跑前 `tasklist /FI "IMAGENAME eq python.exe"` 输出“没有运行的任务匹配指定标准”（0 个 python 进程），`Get-NetTCPConnection -LocalPort 8501` 无监听（用户 streamlit 工作台未运行）。
- 互斥与时长：全程 `safe_lock("ML_r10_1x_abba", 1800)`，单进程串行 **A1(00) → B1(11) → B2(11) → A2(00)**，A=调度关+R8关，B=调度开+R8开；每轮 41s 起播、42s 墙钟（覆盖 58–62s 与 t=78 段）；`labels_v4` 45px `L.eval_frames((40,100))`。单进程保持 `vision_auto` 已加载模块不变，隔离并行工作改盘影响。
- 脚本 `scripts/e2e_abba_r10.py`，原始数据 `ml_r10_1x_abba.json` 与 4 份 `*_snaps.json`。

| 轮次 | 组合（调度/R8） | 更新数 (率/s) | P | R | Top1 | correct / gt | churn（闪-改-逆） | reentry | 滞后 p50 | R8 替换次数 |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 关/关 | 135 (3.214) | 0.4600 | 0.3594 | 0.4964 | 69/192 | [21, 8, 7] | 22 | 0.296s | **0** |
| B1 | **开/开** | 157 (3.738) | 0.3862 | 0.3077 | 0.4828 | **56**/182 | [42, 12, 13] | 33 | 0.25s | **0** |
| B2 | **开/开** | 152 (3.619) | 0.6779 | 0.5260 | 0.7652 | **101**/192 | [44, 5, 2] | 32 | 0.25s | **0** |
| A2 | 关/关 | 178 (4.238) | 0.4390 | 0.3750 | 0.5180 | 72/192 | [32, 7, 22] | 19 | 0.203s | **0** |

| 分组 | correct（两轮/均值/极差） | P 均值 | R 均值 | Top1 均值 | 更新率均值 | 闪没均值 | reentry 均值 |
|---|---|---|---|---|---|---|---|
| A（双关） | 69, 72 → **70.5**（极差 **3**） | 0.4495 | 0.3672 | 0.5072 | 3.726/s | 26.5 | 20.5 |
| B（双开） | 56, 101 → **78.5**（极差 **45**） | 0.5320 | 0.4168 | 0.6240 | 3.679/s | **43.0（更差）** | **32.5（更差）** |

判读：**B 组没有任何稳定、可归因的正向证据。** 两轮 B 内部相差 45 对（一轮崩到 56、一轮涨到 101），而四轮 `ml_r8_replace` 实际触发全为 **0**——说明开关路径根本没在牌名上落地动作，correct 的高低纯粹来自引擎在不同帧耗时/相位下的感知波动。同时 B 组闪没均值（43 vs 26.5）和 reentry（32.5 vs 20.5）变差，与离线 churn 恶化方向一致。

---

## 4. 单测与全量 pytest

新增 `tests/test_ml_r10_recheck_conflict.py`（**7 个测试**）：
1. 默认关闭 + 改前 201 帧回放/`pick_recheck_ids`/`_recheck_last` 快照 SHA256 逐字节一致锁定（含 R8 开/关两种背景）；
2. 预算上限与资格过滤保护（所有 6 类保护标志 + moving/misses 超限均不会被选入，`budget=0` 返回 `[]`）；
3. `label_conflict` 轨迹优先于久未复核的普通轨迹；
4. ML R8 `WAIT_STREAK` 轨迹下一帧连续优先复核、超过 `max_changes` 后让位给其他冲突轨迹；
5. 选中冲突轨迹后 `locked_boxes(exclude_ids=...)` 正确排除它（保证引擎会分类它）而预算外轨迹不受影响；
6. `conflict` 与 `det_tile != label` 优先于普通轨迹；
7. env 真值解析测试。

**测试过程中的一个插曲（如实记录并已修复）**：首版 `test_default_off_and_snapshot_sha256` 调用快照脚本时直接写 `os.environ` 未恢复原环境，导致 `MAHJONG_ML_R8_STALE_REPLACE="1"` 泄漏给后续 `test_table_memory.py` 的模糊帧用例，全量首轮出现 1 个失败（该用例单跑通过）。已在新测试中用 `try/finally` 恢复原 `os.environ` 快照修复，复跑全部通过。未改任何其他测试文件。

全量 pytest（排除 2 个存量环境失败，指定项目内 `--basetemp` 避开批量删除保护）：
- 改前基线：`1138 passed, 2 deselected`。
- 改后最终结果：**`1153 passed, 2 deselected`，0 failed**（增量 +15 = 本任务新增 `test_ml_r10_recheck_conflict.py` 7 个 + 并行 C_perc_r5 新增 `tests/test_perc_r5_split.py` 8 个，已用 `^def test_` 计数核实）。
- 命令：`.venv/Scripts/python.exe -X utf8 -m pytest -q -p no:cacheprovider --basetemp=outputs/handoff_1226/_pt_r10tmp --deselect tests/test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row --deselect tests/test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models`

---

## 5. 边界纪律与对后续的建议

- 改动仅限 `mahjong/table_memory.py`（+53 行纯新增）、新增 `tests/test_ml_r10_recheck_conflict.py`、`outputs/handoff_1226/ML_r10/`（含 `table_memory.py.bak_before` 与证据脚本/JSON）。工作区 `mahjong/vision_auto.py` 的修改与 `tests/test_perc_r5_split.py`、`C_perception_r5/` 是并行 C_perc_r5 的工作，本轮未碰。未改 `config`/模型/规则/`live_server.py`，未动 `280–320` 留出段和 `outputs/qa_0_75/`，未 git commit/push，全程 safe_lock、0 强杀。
- 两个开关均**默认关**：`MAHJONG_RECHECK_CONFLICT` 默认 `"0"`，`MAHJONG_ML_R8_STALE_REPLACE` 默认 `"0"`。
- 对后续的诚实建议（不落码）：
  1. **这条“在 4 预算内重新排队给同一批冲突轨迹”的路线已被证伪，不建议沿此继续微调档位。** 当前瓶颈并不是“挑没挑中它”（选中率与拿到分类率本就有 ~82%），而是：
     - 要么这条被挑中的轨迹当帧在关联层没有匹配上、或拿到的 `d` 分类没稳定给冲突牌名；
     - 要么它触发了保护/已锁定门槛（如 `label_lock` 或 ML R8 要求 det 同向/`cls>=0.97`），而 `MAHJONG_ML_R8_STALE_REPLACE` 刻意不改这些保护。
  2. 如果未来还想验证“给冲突轨迹额外分类证据”，方向应是**不改 4 次常规轮转预算的分配公平性**（保住现有 `label_fixes` 全桌轮转收益），而由主线评估是否**为确证的冲突单独加极少量专项复核名额**——但这需要改 `live_server.py` 读取复核列表的预算接口（本轮禁改 `live_server.py`，因此仅作为建议记录），且必须先证明能在 1x 产生非零替换后再谈收益。
