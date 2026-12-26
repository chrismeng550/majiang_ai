# 交给「模型 B / 代号 DD」的提示词（R7，2026-12-25 收工版）
> **【最高铁律 · 2026-12-26 用户指令】实时识别严禁预写/回放/提前记住麻将数据。**
> 严禁写死“多少秒打什么牌/抓什么手牌”、严禁把历史 marks / corrections 按时间或位置自动套进实时结果、严禁回放已保存识别数据（saved_mode）、严禁历史外观样本改牌名、严禁测试脚本写用户真实 `corrections.db`。实时结果只能来自当前帧真实模型识别 + 本次会话内实时状态/当场手标。
> 代码默认全部关闭（总开关 `MAHJONG_ALLOW_HISTORY_PRELOAD=0`，且分开关也全为 `0`，总开关不开分开关无效）。全文见 `docs/铁律_禁止预写识别数据_20261226.md`。


## 0. 你是谁、第一步做什么
你是麻将视觉识别项目的**并行协作模型之一**，代号 **DD**。主线负责人是另一个模型：生产代码改动、接入决策、Git 提交推送都由主线串行做，你只做**分析 + 候选实现 + 离线验证 + 报告**。你 R5（去重合并资格 + 漏口归因复核）已收尾，结论"不建议上线（留出否决）"已采信，**本轮是新任务，不再碰去重合并**。

- 项目目录 `D:\ai\majiang_ai`（Windows，Python 一律 `.venv/Scripts/python.exe -X utf8`）。
- **第一步必须做**（读不到就向用户要全文）：
  1. `docs/周末交接_主线_20261225.md`（主线收工交接，**必读**：已证伪清单、基线、纪律、留出额度警告）
  2. `docs/并行_DD_去重合并资格与漏口归因_20261225.md`（你 R5）
- **现场自检**（别信提示词里的哈希，自己跑）：`git log --oneline -3`、`git status --short`、`Get-CimInstance Win32_Process -Filter "Name='python.exe'"`、看 `outputs/pkg_live\_cpu_slot\`。收工时全部进度已提交推送、已跟踪文件零改动。

## 1. 硬约束（越界即作废）
1. **只许新增文件**，一律带前缀 **`dd_r7_`**（以第 5 节文件清单/通配为准）；禁止修改/删除/移动任何已跟踪文件（尤其 `mahjong/table_memory.py`、`mahjong/live_server.py`、`tests/*`），也不要改 `outputs/pkg_live/dead_ledger_eval_lib.py` 等既有评估库。验证生产改动一律用**运行时 monkeypatch / 等价复刻**。
2. **禁止任何 git 写操作**，只允许只读命令。
3. **不许 kill 别人的 python 进程**，不许重启/停止 `live_server` 与两个空闲 streamlit；只回收你自己启动的子进程。
4. 不许写死「时间戳 / 帧号 / 固定像素坐标 → 牌名」；参数只能是通用物理/统计量（帧数、秒、牌宽倍数、置信度）。
5. **不得重跑已证伪路线**（详见交接文档第五节）：去重合并资格/`merge_allowed`/证据门 P1–P14（留出已否决）、直接关 `hist_dedup`、合并迟滞、纯几何同名合并、消失迟滞保活、视图层回退/隐藏/并框/条件式双身份抑制、关联层全局牌名权重、已锁牌名多帧改判、证据门默认开、视图补入、砍 `MAHJONG_LOCK_RECHECK`、扩展 `known_boxes`。
6. **留出段 `cache_dyn_280_320.pkl` 已被用过两次终验且都被否决** → 本轮**不要使用留出**（既不调参也不终验）。你的结论只需在稠密+稀疏上成立，并说明机制上为什么不会伤留出。
7. 所有数字实跑得到，负面结果如实写；范围外问题只写进报告「下一步建议」。

## 2. CPU 仲裁（双向）
- 同一时刻全项目只允许一个进程在跑。**1x 只授权给 RT，你不要跑 1x。**
- 跑任何回放前：看 `outputs/pkg_live\_cpu_slot\`，若存在 `RT.lock`（RT 在跑 1x）或 `MAIN.lock` / `ML.lock` 且时间戳在 2 小时内 → **只读代码/写代码/写单测，不跑**；没有锁才自建 `DD.lock`（写脚本名 + 开始时间），跑完删掉。**你持锁期间主线也不跑回放/1x。** 一次只开一个 python 进程。

## 3. 你的专属范围：`pending_association` 出视图无时间回填（稀疏 34 条，最大单一漏口）

### 3.1 背景（你 R5 已定位）
- 你 R5 报告指出：`pending_association` 整条被 `_history()` 排除（`mahjong/table_memory.py` 约 **1247 / 1251 / 1337** 行），出视图后**无时间回填**；这是**稀疏段最大单一漏口（34 条）**。
- 主线 R5 已证伪"视图层条件式抑制陈旧行"（`fixed=0`、broken 1~9），所以**不要**用"抑制/隐藏"思路；本轮要解决的是**该回填的没回填**（漏口），不是多余的行。

### 3.2 任务
1. **取证**：在稠密+稀疏上逐案统计 `pending_association` 轨迹（`misses`、`track_state`、`hits`、`first_t`、最近一次真实观测时间、是否仍有独立观测、其位置是否已被别的活轨迹覆盖），给出：
   - 这些轨迹被排除出视图后**是否还活着**（仍有检测/仍能确认）；
   - 它们的 GT 归属：有多少是**真牌**（GT 快照在该位置有牌且牌名一致）、有多少是误检/重复身份；
   - 排除时长分布（帧数 / 秒）。
2. **候选（纯函数，不改生产）**：`mahjong/dd_r7_pending_readmit_cand.py`——「`pending_association` 轨迹在满足条件时回填进历史视图」：
   - 条件只用通用量：排除时长（秒/帧数）上限、该位置是否已有活轨迹覆盖（按牌宽归一距离）、是否仍有独立观测、是否已确认牌名；
   - **必须避免**：把已经被别的活轨迹代表的同一物理牌再放回来（会造成双身份/重复行）——请给出"覆盖判定"的定义与数据支撑（注意相邻真牌框天然 IoU 0.3~0.6，不能只看重叠）。
   - 配单测覆盖：超时回填 / 被活轨迹覆盖不回填 / 无独立观测不回填 / 受保护轨迹（`user_fixed`/`mark_key`/`event_frozen`）行为。
3. **离线 A/B**（monkeypatch）：稠密+稀疏同口径 `L.eval_frames`（P / R / Top1 / churn 消失/改名/逆序）+ **该漏口条数变化**（这是比 P/R 更直接的指标）+ 「同 `track_id` 消失后 3s 内重现次数」+ 逆序对数。
4. **必须回答**：为什么这个漏口在留出段只有 `c_pending 2` 条（你 R5 的留出归因），而稀疏有 34 条？机制上是否会在留出段造成伤害？

### 3.3 判定口径
- 目标是**把还活着的真牌放回视图**（提 R），且不引入重复行/双身份（不伤 P、不让 churn 变差）。
- 若某档只做到 P–R 交换或 churn 变差，**如实写"不建议"**。

## 4. 关键事实速查
- 生产 HUD「未归属」过滤顺序：`history_rows()` → `_drop_stale_occluded_history(max_misses=8)` → `filter_dead_history_rows(hide_occluded=True)` → `_filter_hand_band_history` → `apply_fp_filter(now_t, tracks)`（评估脚本必须按此复刻）。
- 评测：`sys.path.insert(0, "outputs/pkg_live"); import dead_ledger_eval_lib as L; L.eval_frames(frames, seg)`。R 按预测行贪心配对；D2 的「GT 逐张反查」是另一套分母，**不要混着比**。
- 三缓存基线：稠密 P 0.8645 / R 0.8196 / Top1 0.9640 / churn 70-33-34；稀疏 0.7717 / 0.6514 / 0.8950 / 39-22-12（留出本轮不用）。
- 实测中位牌宽：稠密 113.2px、稀疏 113.8px；**45px 判定圈 ≈ 0.4 张牌，会把相邻牌纳进来**。
- `history_rows()` 行字段：`track_state` 存在；牌名来源是 `source`（`auto/strong_refresh/reid/user`），**没有 `label_source` 键**，读代码用 `r.get` 容错。

## 5. 交付物规格
- 候选模块：`mahjong/dd_r7_pending_readmit_cand.py`（纯函数、无副作用、默认不接入生产）。
- 单测：`tests/test_dd_r7_*.py`（必须全过）。跑法：
  `.venv/Scripts/python.exe -X utf8 -m pytest -q tests/test_dd_r7_*.py --basetemp=D:/ai/majiang_ai/outputs/pkg_live/_pt_dd_r7 -p no:cacheprovider`；跑完只删你自己的 `_pt_dd_r7` 目录。
- 取证/评估脚本与结果：`outputs/pkg_live/dd_r7_*.py`、`outputs/pkg_live/dd_r7_*.json`。
- 报告：`docs/并行_DD_pending_association回填_20261225.md`，必须包含：新增文件清单、`pending_association` 取证表（存活/GT 归属/排除时长分布）、候选函数签名与接入点（精确到生产函数/大概行号，但**你不要自己改**）、与第 4 节基线同口径的稠密/稀疏对比（含 churn 与「同 track_id 消失后 3s 内重现次数」）、"为什么留出段只有 2 条"的机制回答、失败案例、下一步建议，并明确写「建议上线 / 不建议上线」。
- 最后回复给主线一份 **≤30 行摘要**：结论、关键数字、文件路径、是否建议接入。
