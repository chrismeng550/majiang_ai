# ML R9 报告：ML R8 `s2_prod` 接入 `table_memory._observe` 与复测

角色：ML_r9 ｜ 项目：`D:\AI-Projects\mahjong_ai_v1` ｜ 基线 HEAD：`e5e6adb`（接入前 `git rev-parse` 核对）

## 0. 结论先行

1. **已完成生产接入**：`mahjong/table_memory.py` 的 `_observe` 尾部新增开关 `MAHJONG_ML_R8_STALE_REPLACE`，**默认关（`0`）**，仅 `1/true/on/yes` 开启。触发时严格修改 `tr.label` / `label_source="ml_r8_replace"` / `votes`（并重置 `votes={new_tile: conf}`、`conflict=False`、`label_conflict=None`）并 `_add_fix` 留痕（原因 `"R8连续高置信分类冲突替换"`）。
2. **开关关闭与接入前逐字节一致**：`table_memory.py` 的 diff 为 **34 行纯新增、0 行删除**。用改前同脚本生成的 120 帧真实缓存回放快照 SHA256 = `c68b2dbd49046c7a3c0c2f47290c432703cf5deb234118010237e7f8d10ef746`，改后在 env 未设 / `"0"` / `"false"` 下全部完全相同，并已写进单测硬编码锁定。
3. **复测结论：强烈建议保持默认关，不要默认打开。** 按生产真实输入 `d` 接入后，该开关在离线稠密只多触发 **1 次**替换、稀疏 **0 次**；在用户工作台关闭、机器空闲跑的 1x ABBA 中，**开关开的两轮实际替换次数也是 0**，1x 上的开关差异纯属轮间随机波动，与开关无关。
4. **关键取证发现（解释了为什么和 ML_r8 原报告数字差这么多）**：ML_r8 离线脚本在代码层面**并没有只读送入 `_observe` 的 `d`**——`ml_r8_eval.py:137` 调 `_evidence(tr, raw_rows=mem._r8_raw_rows)`，而 `ml_r8_forensics.py:85` 把未剥离分类的原始缓存行 `rows` 存进了 `mem._r8_raw_rows`；这些原行自带离线 `cls_tile/cls_conf` 且没有 `cls_skipped` 标志。所以 ML_r8 的 `s2_prod` 在生产根本不会重新分类的 `cls_skipped` 帧上“偷看”了离线缓存分类结果，导致它报告里的 `s2_prod` 和 `s2_raw` 完全一模一样（都是 3+3 次替换）。
   本次正式生产接入**只取 `_observe` 实收的 `d`**（`cls_skipped=True` 时不给分类证据），完全贴合线上物理可见证据，因此触发率骤降是符合真实条件的，而非接入写错（单测覆盖了开关开时正常触发替换与留痕）。

---

## 1. 接入实现细节

改动仅 `mahjong/table_memory.py` 三处（共 +34 行，0 删除）：
- `__init__`：`self.ml_r8_stale_replace = _env_on("MAHJONG_ML_R8_STALE_REPLACE")`（复用 `capabilities.env_flag_truthy`，默认 False）；`self._stale_replace_state = None`（懒加载，关闭时从不 import 候选模块、不建状态字典）。
- `_reset`：若 `_stale_replace_state` 已创建则清空其 `tracks`（时间回退/重开记忆不残留冷却计数）。
- `_observe` 尾部：在原有 `self._maybe_refresh_label(...)` 之后加 `if getattr(self, "ml_r8_stale_replace", False): self._ml_r8_stale_replace_check(tr, d, t)`。
- `_ml_r8_stale_replace_check`：
  - 入口硬保护：`user_fixed` / `event_frozen` / `mark_key is not None` / `claimed` / `meld_id is not None` / `pending_association` 任一成立直接 `return`（候选模块内部还做了一次同样的保护）；
  - 状态机：`StaleReplaceState()` 默认 `DEFAULT_CFG` 即 `s2_prod`（`streak=2, window_s=3.0, cls_conf=0.90, locked_any_conf=0.97, cooldown_s=1.5, max_changes=2`）；
  - 证据构造：只读 `d`；`cls_skipped` 为真时 `cls_tile=""` / `cls_conf=0`（保证残留字段也不会被误用）；`det_tile` 取 `d["det_tile"] or d["tile"]`；
  - 替换写入：`tr.label = dec.new_tile`、`tr.label_source = "ml_r8_replace"`、`tr.votes = {dec.new_tile: dec.conf}`、`tr.conflict = False`、`tr.label_conflict = None`，并 `self._add_fix(t, tr, old, "R8连续高置信分类冲突替换")`（与 ML_r8 验证脚本完全一致的字段写入）。
- 未改 `pick_recheck_ids` / 分类调度 / `vision_auto.py`（本次替换全部走现有调度给的分类证据，不做 `_raw` 扩调度）。

---

## 2. 离线双口径复测（新 HEAD `e5e6adb`，`MAHJONG_WHITE_FIX` 默认开）

脚本：`outputs/handoff_1226/ML_r9/scripts/eval_offline_r9.py`；原始数据：`ml_r9_offline_ab.json`。
- 全程 `safe_lock("ML_r9_offline", 1800)`；生产同参 `TableMemory`（与 `L.baseline_frames` 同构：`row_box_mode="current"`、`strong_refresh=True` 等、`pick_recheck_ids(t, 4)`、跳过分类行 `_strip_cls`）。
- 因 v5 缓存早于白板抑制开关生成，离线回放按生产默认开关 `MAHJONG_WHITE_FIX=1`（`0.25/0.40`）在 `mem.update` 前过滤白板行（与 C_perc_r3 同法）。**OFF 基线精确复现了收口验收 r3 的数字**（稠密 0.7765/0.8073/0.9635，稀疏 0.6307/0.5902/0.8319），证明管线与当前默认基线完全对齐。
- 口径：`labels_v4.jsonl`、45px、`L.eval_frames`，段 `(40, 100)`；未触碰 280–320s 留出段。
  - `churn` = `[闪没 removed, 改名 renamed, 逆序 order_inversions]`。
  - `wind_pairs`：在全部 45px 匹配对里 `(gt=西风, pred=北风)` 与 `(gt=北风, pred=西风)` 的对数（注：ML_r8 旧报告里的 `west_north_pairs` 只统计错名子集，分母口径不同）。
  - `fixed/broken`：按 `(t, GT, 同帧同牌序号)` 对齐且两边都存在的配对键统计；`correct` 是 `L.eval_frames` 全局正确行数（会受框匹配进出影响）。

| 缓存 | 开关 | P | R | Top1 | correct / gt | pred | churn (闪-改-逆) | 陈旧错名数 (stale) | 错名视图总行 | 西风→北风 对 | 北风→西风 对 | fixed / broken | R8 替换次数 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 稠密 v5 | 关 (0) | 0.7765 | 0.8073 | 0.9635 | 264 / 327 | 340 | [69, 45, 55] | 5 | 10 | 0 | 0 | — | 0 |
| 稠密 v5 | 开 (1) | **0.7784** | **0.8165** | **0.9639** | **267** / 327 | 343 | [68, 46, 55] | 5 | 10 | 0 | 0 | 0 / 0 | **1** |
| 稀疏 v5 | 关 (0) | 0.6307 | 0.5902 | 0.8319 | 193 / 327 | 306 | [34, 25, 13] | 16 | 36 | 0 | 3 | — | 0 |
| 稀疏 v5 | 开 (1) | **0.6307** | **0.5902** | **0.8319** | **193** / 327 | 306 | **[34, 25, 13]** | **16** | 36 | **0** | **3** | 0 / 0 | **0** |

（`wrong_label_cases` 为 45px 匹配到的错名视图行总数，“陈旧错名数 (stale)” 为 ML_r8 取证口径剔除“旧行错位/均无正确证据”后的案例数。）
- 唯一一次真实替换：稠密 `t=78.4s`，轨迹 `#1` `9万 → 8条`（conf 高、连续 2 帧、恰在分类复核帧拿到 `d` 的 cls 证据）。陈旧错名数在稠密仍为 5（替换的是另一处或视图已改对），稀疏仍为 16 不变。
- 稀疏开启后与基线**逐项完全相同**。

### 为什么触发这么少？拦截分解（`ml_r9_blocked_breakdown.json`）
在回放中对进入 `_ml_r8_stale_replace_check` 的每次调用统计（只统计不改行为）：

| 项 | 稠密次数 | 稀疏次数 |
|---|---:|---:|
| 进入钩子（非 cls 跳过过滤前的匹配轨迹观测） | 1241 | 344 |
| 被保护名单拦截（副露 `meld_id` / 待确认 `pending_association` / 认领 `claimed` 合计） | 168（`meld_id` 113、`pending_assoc` 54、`claimed` 1） | 66（`meld_id` 25、`pending_assoc` 41） |
| 进入 `StaleReplaceState.observe` 后的返回原因：`SAME_LABEL` | 611 | 191 |
| `NO_CLS_EVIDENCE`（该帧 `cls_skipped` 或 `d` 无分类结果） | 416 | 63 |
| `LOW_CLS_CONF`（有 cls 但 <0.90） | 34 | 15 |
| `BLOCKED_LOCKED_WEAK_EVIDENCE`（已锁定需 det 同向或 ≥0.97） | 5 | 4 |
| `WAIT_STREAK`（高置信冲突但仅第 1 帧） | 6 | 5 |
| `REPLACE_CONFLICT_STREAK`（真正触发替换） | **1** | **0** |

结论：真正拦住它的不是冷却或 2 次上限（这两个一次都没触发拦截），而是 **① `d` 在 `cls_skipped` 帧根本没有新分类证据（`NO_CLS` 416/63 次）② 有 `d` 分类证据时行牌名多数已与 `label` 一致（`SAME_LABEL` 611/191 次）③ 真正形成冲突证据的极少（稠密只有 6 帧 `WAIT_STREAK`，只有 1 次在 3s 窗口内凑够第 2 帧）**。

---

## 3. 1x 真实 GPU ABBA（用户工作台空闲）

- 时机核查：开跑前执行 `tasklist /FI "IMAGENAME eq python.exe"`，输出“没有运行的任务匹配指定标准”（用户 streamlit 工作台 PID 6100/840 已退出，机器上 **0 个 python 进程**，GPU 空闲）。跑前离线评测也已释放锁。
- 执行：`safe_lock("ML_r9_1x_abba", 1800)`，单进程串行 A1(关)→B1(开)→B2(开)→A2(关)（标准 ABBA），同段 **41s 起播、每轮 42s 墙钟**（覆盖 58–62s 风牌问题段与 t=78 段），`labels_v4` 45px `L.eval_frames((40,100))`。脚本 `scripts/e2e_abba_r9.py`，数据 `ml_r9_1x_abba.json` + 4 个 `*_snaps.json`。
- 单进程内保持 `vision_auto` 已加载模块实例不变（隔离 C_perc_r4 并行改盘影响），每轮新建 `LiveSessionRecord` / `TableMemory` 读取当轮 env。全程 0 次强杀。

| 轮次 | 开关 | 更新数 (率/s) | P | R | Top1 | correct / gt | churn (闪-改-逆) | reentry | 西风→北风 / 北风→西风 对 | 滞后 p50 | R8 替换次数 | t≈78 账本牌名 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 关 | 137 (3.262) | 0.4972 | 0.4635 | 0.5597 | 89/192 | [24, 5, 14] | 17 | 17 / 11 | 0.297s | **0** | 西风 发财 北风 北风 发财 西风 1条 9筒 9筒 |
| B1 | **开** | 149 (3.548) | 0.5796 | 0.4740 | 0.6364 | 91/192 | [30, 6, 20] | 19 | 0 / 13 | 0.25s | **0** | 西风 西风 北风 发财 1条 西风 9筒 9筒 白板 |
| B2 | **开** | 181 (4.31) | 0.4975 | 0.5104 | 0.6405 | 98/192 | [39, 4, 26] | 21 | 0 / 11 | 0.203s | **0** | 西风 西风 1条 9筒 9筒 发财 红中 |
| A2 | 关 | 169 (4.024) | 0.5238 | 0.4583 | 0.6617 | 88/192 | [30, 7, 6] | 25 | 0 / 14 | 0.25s | **0** | 西风 北风 发财 西风 9筒 白板 西风 7条 |

分组均值：
| 组 | correct 均值（各轮） | P 均值 | R 均值 | Top1 均值 | 更新率均值 |
|---|---|---|---|---|---|
| 关 (A) | **88.5**（89, 88） | 0.5105 | 0.4609 | 0.6107 | 3.643/s |
| 开 (B) | **94.5**（91, 98） | 0.5385 | 0.4922 | 0.6384 | 3.929/s |

**如何解读（不夸大、不归错因）**：
- 开组均值比关组高 6.0 对（94.5 vs 88.5），**但不能归功于 ML_r8 开关**——因为开关开的两轮里钩子实际替换次数均为 **0**，两轮行为与关组在 `_observe` 上完全一致。
- 差异来源是已知的 1x 运行间波动：开组自身两轮 `correct` 就差 7（91 vs 98）、更新率差 0.76/s（3.548 vs 4.31）；风牌对“西风→北风”关组两轮也是 17 vs 0，毫无可重复的方向性。
- 既没有出现“开关开导致来回改判或 correct 下降”的证据，也**完全没看到任何正向效果**（0 次触发）。因此无论离线还是 1x，当前都不具备默认打开的理由，**默认保持 `0`**。

补充 1x 原因诊断（脚本 `scripts/diag_1x_reasons.py`，结果 `diag_1x_reasons.json`）：在 55–85s 共 30s 1x 回放里，钩子仅进入状态机 **42 次**（约 1.4 次/s，受保护名单与跟踪匹配限制），且 **42 次全部返回 `SAME_LABEL`**，分类冲突帧 0 次，最终 `label_sources` 中也没有 `ml_r8_replace`。线上一层里许多轨迹处于副露/待确认/已认领等保护态，且被跳分类轨迹上挂错名时，现有每帧仅 4 个的 `pick_recheck_ids` 复核预算很少在 3 秒窗口内给它连续 2 次高置信分类证据。

---

## 4. 单测与全量回归

新增 `tests/test_ml_r9_stale_replace_integration.py`（**8 个测试，全部通过**）：
1. 开关默认值与 env 解析（默认 False，`1/true/on/yes` 为开）；
2. **改前回放快照 SHA256 逐字节一致锁定**（硬编码改前实测哈希 `c68b2dbd...`）；
3. 开关开时触发替换、写对 `label/label_source/votes` 并 `_add_fix`；
4. 六项保护名单逐一测试全部绝不改判、不留 fix；
5. 冷却 1.5s 内不触发、冷却后第二次触发、单轨迹第 3 次（`max_changes=2`）永久拦截；
6. `cls_skipped=True` 帧即使残留 `cls_tile` 也不作为分类证据；
7. `reset()` 清空状态、`ml_r8_stale_replace` 运行中置 False 立即停止；
8. `mem.update` 端到端关 vs 开行为差异测试。

全量 pytest（指定 `--basetemp=outputs/handoff_1226/_pt_r9tmp` 避开批量删除保护）：
- 改前基线：`1122 passed, 2 deselected`（按收口 r3 惯例排除 2 个已知存量环境失败：`test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、`test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models`）。
- 改后全量：**`1138 passed, 2 deselected`，0 新增失败**。增量 `+16` 精确拆解 = 本任务新增 `test_ml_r9_stale_replace_integration.py` 8 个 + 本轮执行期间 C_perc_r4 并行新增的 `tests/test_perc_r4_fast_wind.py` 8 个（已用 `^def test_` 计数核实）。
- 命令：`.venv/Scripts/python.exe -X utf8 -m pytest -q -p no:cacheprovider --basetemp=outputs/handoff_1226/_pt_r9tmp --deselect tests/test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row --deselect tests/test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models`

---

## 5. 边界、纪律与建议

- 改动文件：仅 `mahjong/table_memory.py`（+34 行纯新增）与新增 `tests/test_ml_r9_stale_replace_integration.py`、`outputs/handoff_1226/ML_r9/` 证据目录（含 `table_memory.py.bak_before` 备份）。
- 未改 `config` / 模型 / 规则；未改 `vision_auto.py`（工作区该文件的 diff 是 C_perc_r4 并行工作）、未改 `live_server.py`；未碰 280–320s 留出段；未动 `outputs/qa_0_75/`；全程未 git commit/push/checkout/reset，未强杀任何进程；所有离线批量与 1x 回放均走 `safe_lock`。
- **建议**：保持 `MAHJONG_ML_R8_STALE_REPLACE` **默认关（`0`）**。若后续仍想救“陈旧错名”，关键不在状态机本身，而在于它在线上看不到冲突分类证据——需要先有选择地让 `label_conflict` / `label_lock` 挡住的疑似错名轨迹进入 `pick_recheck_ids`（即把分类调度预算给它们，由感知/主线另行评估 A/B），或改用不依赖跳分类的感知侧首帧链修正（C_perc_r4 方向）。这是本轮复测给出的明确事实方向，但超出本轮改动范围，未接入。
