# DD R15 报告：打牌归属（谁打的）影子原型 —— 纯离线，零生产接线

日期：2026-12-29　角色：辅助模型 DD　仓库：`D:\ai\majiang_ai`

## 结论（一句话，给数字）
**从真机 pass 账本行离线重建归属不可行**：轮转链归属**跨趟一致率仅 0.087/0.077**（换一趟就翻脸 = 会"重新识别"），与进入侧证据 agreement 仅 0.27–0.43（4 家基线 0.25，近随机）；进入侧位置归属**跨趟很稳（0.909/0.875）**但**分辨率不足**（牌河横向宽，我/对家上下象限仅 4–7 槽、center/unknown 13–15 槽）。→ 归属必须由**在线轮转链状态**产出并按 seq 槽位戳记（见 `owner_shadow_design.md`），不能离线从 seq 反推。**未接任何生产代码。**

## 新建文件（只新增、无 git 写、未碰 TableMemory/live_server）
| 文件 | 用途 |
|---|---|
| `outputs/handoff_1340/DD/owner_shadow.py` | 纯函数 + CLI：build_slots / rotation_owners / entry_side_owner / best_phase / agreement_report / align_slots / cross_pass_consistency / anatomy |
| `outputs/handoff_1340/DD/owner_shadow_stab.json` / `owner_shadow_decay.json` | 两视频目录逐趟 + 跨趟结果 |
| `outputs/handoff_1340/DD/owner_shadow_design.md` | 生产接线设计稿（只写不接） |
| `tests/test_dd_owner_shadow.py` | 12 个纯合成单测（全过） |
| `outputs/handoff_1340/DD/report.md` | 本报告 |

## 阶段①　原型（seq 槽位 + 轮转链）
- 数据：`ab_stab_1x/pass_{00,02,04}_rel_r12.json`、`ab_decay_1x/pass_{00,02,04}_rel_r12.json`；行仅 `tile/box/track_id/seq`（**无 first_t、无 meld 标记**）。
- 处理：**按 seq 聚合**为槽位（first_t/first_box = 该 seq 最早出现帧的 t/box）；轮转链 `player = turn_order[(idx+phase)%4]`，庄家锚点 `turn_order[0]=我`；**无 meld 标记 → 纯轮转 + 全部标 `meld_uncertain=True`**（按任务兜底）。
- 验证 seq 是稳定锚：每趟 4–6 个 seq 出现 >1 track_id（blink），证明**归属只能锚 seq、绝不能锚 track_id**。

## 阶段②　独立证据（进入侧 vs 轮转）
| pass | slots | agreement(对齐相位) | agreement(原始phase0) | best_phase | side_unknown |
|---|---:|---:|---:|---:|---:|
| stab/00 | 26 | 0.4286 | 0.2381 | 1 | 5 |
| stab/02 | 31 | 0.3846 | 0.3846 | 0 | 5 |
| stab/04 | 28 | 0.3600 | 0.1600 | 2 | 3 |
| decay/00 | 33 | 0.3333 | 0.1852 | 2 | 6 |
| decay/02 | 26 | 0.2727 | 0.2727 | 0 | 4 |
| decay/04 | 29 | 0.3750 | 0.2500 | 3 | 5 |
- 进入侧象限分布（合并）：左 61 / 右 63 / center 28 / 下 12 / 上 9 → **我/对家（上下）几乎分不开**，center 判 unknown。
- best_phase 每趟不同（1/0/2/2/0/3）→ 绝对轮相位不可靠（录制从 t=60 中段起 + 无 meld）。
- 结论：轮转链与位置证据 agreement ~0.36（对齐后），**未显著优于 4 家随机 0.25**，说明纯轮转链（无 meld 接管）本就错。

## 阶段③　跨趟自洽（=「会不会重新识别」的直接度量）
| 目录 | rotation_consistency | side_consistency | 对齐槽数 |
|---|---:|---:|---:|
| ab_stab_1x（3 趟） | **0.087** | **0.909** | 23 / 22 |
| ab_decay_1x（3 趟） | **0.077** | **0.875** | 26 / 24 |
- **轮转归属跨趟一致率 <0.09**：换一趟 pass（漏检/多检一张）→ 后续所有槽位 idx 位移 → 归属全乱。这是"重新识别"的量化铁证。
- **进入侧归属跨趟一致率 ~0.9**：位置稳（身份层已达标），但稳≠对（见②分辨率不足）。

## 阶段④　分歧解剖 + 设计稿
- 分歧槽位归因（合并，disagree 槽）：`center/无框(看不到进入侧)` 最多（center 28 槽 agreement=0）；其次 `疑似副露断链`（无 meld 标记，纯轮转遇吃碰必错）；`blink 换槽` 少量；`首帧太晚/仅一帧` 少量。
- 修法（写进 `owner_shadow_design.md`）：
  1. 归属**读在线轮转链状态**（zone/owner_source/owner_conf，生产已算）并按 **seq 槽位戳记**，不离线重算。
  2. 与 **R12 槽位交接**配合：owner 随 seq 继承（身份换绑不清 owner），否则接管即"重新识别"。
  3. **meld 接管**用在线 `tm_melds` 事件（碰/杠→牌主接管下一手），补上离线缺的那块。
  4. 进入侧(位置)只作**校验器/低置信标注**，不做主判（分辨率不足）。
  5. 分步：先影子（落 owner 字段不显示）→ 测在线跨趟一致率（目标 ≥0.95）→ 再 HUD 影子列（`owner_stable and owner_conf≥阈值`才显示）。回退 `MAHJONG_PLAYER_OWNERSHIP=0` 默认关、行结构逐位不变。

## 阶段⑤　测试
- `tests/test_dd_owner_shadow.py`：**12 passed**（seq 聚合/blink 不拆槽/槽身份只用 seq/四象限/center/相位/对齐一对一/相同两趟一致率=1/归因/确定性）。
- 全量回归：`pytest tests/` → **1629 passed, 3 skipped**（含本轮 + R13/R14 新单测），**零回归**（未碰生产）。

## 红线自查
- 未读 `cache_dyn_280_320.pkl`（脚本只读 handoff pass JSON，无留出路径）。
- 未跑 1x/ONNX/视频/LiveServer；未占 `_cpu_slot`（本任务纯读 JSON，未用 safe_lock，无重计算）。
- 未改任何已跟踪文件；无 git 写；`TableMemory/live_server` 一行未碰；归属一律锚 seq 槽位、绝不锚 track_id。
- 不造假 GT（labels_v4 无 player，v0 用双证据自洽 + 跨趟一致，未编造玩家标签）。
- 结论全部给数字。
