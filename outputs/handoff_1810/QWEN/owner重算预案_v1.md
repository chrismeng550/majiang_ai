# owner 指标重算预案 v1（GT 定版 + 仲裁后）

（Qwen 1810 第十一轮任务③。触发事实：新3 第十轮 `df016b5` 将 GT 定版——105/105 陪跑核完（keep1/delete94/edit10/pending0，含 9 条盲判翻案），`gt_checked_v1` 导出 declaration **owner_unverified_count=0**，gate OPEN，判据段存活 **11 个独立 GT 事件**。本预案声明旧口径作废并固化重算命令，仲裁后待命复跑。）

## 1. 旧 denom 32 作废声明（必须这样读）

- 旧数字：`owner_agree_resolved_rate = 15/32 = 0.4688`（comparator v2/v3 于 GT 校对**滚动中间态**测得，当时 declaration 未核 91→82）。
- **作废理由**（三条，任一条即不可作判据）：
  1. 分母含与"owner 未核 GT 条目"的匹配，真值半悬空；
  2. GT 事件集本身在校对中增删改名（翻案 9 条），匹配数 32 是快照噪声，不是稳定分母；
  3. GT 定版后同一命令实测分母变为 **3**（见 §2）——旧 32 与定版口径无对应关系，引用它即引用一个已不存在的 GT 状态。
- 作废**不追溯改写**历史报告：`Qwen_20270101_2035/20270102_0940/1105/1255` 中的 0.4194→0.4688 序列保留为"GT 滚动期审计轨迹"，后续引用一律加注口径与 GT 快照日。

## 2. GT 定版后的同口径重算（已执行，存证）

- 命令（与判据段完全同口径，无新代码）：
  ```bash
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/comparator_v3.py
  ```
- 存证：`comparator_v3_stdout_r11.log`、刷新后 `comparator_v3_report.json`。
- 新数字（gt_checked_v1 定版快照，2027-01-02）：
  - GT 事件 11（owner_unverified 0）；
  - 影子 active discard 115 → GT 同名 ±2.0s 贪心匹配 **3 行**：1条@69.41 下家✓、发财@67.25 我✓、白板@75.20 我✓；
  - `owner_coverage 0.913`（不变，影子内部口径）；
  - `owner_agree_resolved_rate = 3/3 = 1.0`、`agree_rate = 1.0`（unverified 分支 0 条）。
- **如实标注**：denom 3 无统计意义（GT 存活事件仅 11，影子 discard 115 行中仅 3 行能与 GT 事件同名同刻匹配——GT 是"用户校对存活事件"口径，非全量牌河真值）。1.0 只说明"已核对的都对"，不外推。

## 3. 仲裁后重算预案（待命，不预判）

适用场景：大脑对以下任一项作出仲裁后，须复跑并出对照表：

| 仲裁项 | 对 owner 指标的传导 | 复跑命令 | 新口径增补 |
|---|---|---|---|
| 9筒 两对 out_of_space 定性（感知错牌 vs 独立事件） | 若判"独立事件"→ GT 侧或影子侧行集变化 → 匹配数可能 3→5 | comparator_v3 | 无需改代码；结果与本报告 §2 数字并列对照 |
| 影子 owner 求解仲裁法（unknown 1 行 + contradiction 行的裁决） | resolved 集合变化 → coverage/agree 分母变化 | comparator_v3 + owner_phase_offset_analysis.py | 相位分析脚本同步复跑（GT 定版后其 caveat 已动态读 declaration，可直接复判） |
| GT 扩充（360–460 新预标段或 160–260 素材段校对） | 分母扩大，首次获得有统计意义的 agree 率 | comparator_v3（GT_CHECKED 路径换定版新文件，命名仍 gt_checked_v1/v2，**不混预标名**） | 报告须写 GT 快照日与事件数 |

## 4. 纪律挂钩

- 判据只用 `gt_checked_v1` 定版文件（`outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json`）；`gt_v1_pre`/GEMMA 预标只作来源注记，不入判据。
- 留出段 280–320 禁入不变；owner 重算不新增 flags；影子门维持默认关。
- 旧 denom 32 若在任何后续文档再次出现，必须带"作废（GT 滚动期口径）"前缀。
