# GT 校对工具 · 大白话 5 分钟上手（新3 · gt_review v2）

## 这是什么

GEMMA 把视频里"以为的每次打牌"列成了清单（首段 105 条 / 扩段 170 条），但机器猜的归属可能错三成。
这个小工具让你**对着视频逐条核对**：留（对的）/ 删（不是打牌）/ 改（认错了），
还能补漏、双人对比、仲裁出最终 GT 文件。全程**不会改动 GEMMA 原文件**。

**文件名怎么看（gt 命名链，不混用）**：
- `gt_v1` = 首段 60–160s 预标（GEMMA 产出，待校对）
- `gt_v2` = 扩段 160–260s / 260–360s 预标（GEMMA 产出，待校对）
- `gt_checked_v1` = **校对后的产物**（本工具导出），文件名形如 `gt_checked_60-160_gt_v1.json`
  （`gt_checked_<段>_<校对版本>`，与 DS A/B 引用同名）

## 三步干活（单人校对）

前提：项目根目录下打开命令行（开始菜单搜 cmd，或用 Git Bash）。

### 第 1 步：导入清单（10 秒）

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\gt_review.py init --src outputs\handoff_1610\GEMMA\gt_prelabel_60_160_gt_v1_校对清单.csv --work work_我的名字 --video data\uploads\麻将素材1.mp4
```

- `--work` 你的校对工作目录，名字随意（进度都存这里）
- `--video` 本地视频路径，配了之后每条都会提示"跳到几秒、看哪几秒"（工具不放视频，只是提示时间点）
- 扩段清单（带 `seg` 列的 11 列 CSV）直接同样导入；`review` 时可用 `--seg 160-260` 只校一段

### 第 2 步：逐条校对（主要工作量）

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\gt_review.py review --work work_我的名字
```

每条会显示：**第几条、哪个 pass、哪一段(seg)、几秒、什么牌、谁打的、置信度、待补标记**，
以及视频提示（如"跳到 63.55s，重点看 61.55~65.55s"）。

按单字母回车：

| 键 | 意思 |
|---|---|
| `k` | **留**（这条对的）。注意：GEMMA 标了"待核归属"的条目直接留，导出时会**显式记为 owner 未核**（工具会提醒你） |
| `d` | **删**（这条不是打牌，机器多标的） |
| `e` | **改**（信息错了）→ 按提示填改后值，格式 `tile=5条;owner=上家`（分号分隔，可只改一个）。**owner 拿不准就写 `owner=unknown`**（协议 v2 存疑约定） |
| `a` | **补漏**（视频里打了但清单没有）→ 依次填 pass 名、seg 名（回车照抄）、秒数、牌名、谁打的 |
| `n` / 回车 | 下一条；`b` 上一条；`g 50` 跳到第 50 条 |
| `w` | 看进度统计（含 owner 未核条数）；`s` 手动保存；`h` 帮助；`q` 保存退出 |

**随时中断都不怕**：每条判定自动保存，重跑同一条命令就从断点继续。
协议 v2 要求 **owner 逐条核、不许抽查**——工具不会替你跳过，但没核到的条目导出时会亮明身份，绝不静默混进 GT。

### 第 3 步：导出（10 秒）

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\gt_review.py export --work work_我的名字 --out work_我的名字\export_我的名字 --reviewer 你的名字
```

产出（每段一个 GT 文件）：
- `export_我的名字.json` —— 你的全部判定（双人对比要用它）
- `export_我的名字_gt_checked_60-160_gt_v1.json` —— **GT 校对产物**（给主线/下游用；文件头声明 owner 未核条数，逐条带 `owner_unverified` 与 `arb` 标记）
- `export_我的名字_校对后.csv` —— 协议 v2 §5 表头（含 seg 时 11 列）+ `arb` 回填列（肉眼复核用）

没校完就急着导出：加 `--allow-pending`——未校条目判定列**留空**、逐条标 `owner_unverified=true`、文件头单独计数，一眼就能认出来。

## 两个人分开校对 + 仲裁（首段协议 v2 §4）

1. 两人各自跑上面的三步（用不同的 `--work` 目录），得到 `export_小明.json` 和 `export_小红.json`。
2. 对比分歧 + 看一致率：

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\dual_review.py compare --a work_小明\export_小明.json --b work_小红\export_小红.json
```

会列出：分歧条目（谁跟谁不一样、差在哪）、事件级/owner/tile 三个一致率（小样本会提示"仅参考"）。

3. 仲裁落盘（**不加 --pick 就是交互模式**）：分歧逐条显示两侧，你按
   `a`（按 A）/ `b`（按 B）/ `s`（**存疑**：owner 记 unknown、`arb=disputed`，回看视频 3 遍还定不了就用它，协议不许强行二选一）/ `c`（自定义填 `tile=..;owner=..`）：

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\dual_review.py arbitrate --a work_小明\export_小明.json --b work_小红\export_小红.json --out work_仲裁 --reviewer 用户本人
```

产出 `arbitration_decision.json`（仲裁决定与记录）+ 仲裁版 gt_checked 三件套（`arb` 列已回填）。

## 想自己验证工具没坏？

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\selfcheck.py
```

用合成示例数据把 留/删/改/补漏/导出/断点续校/双人分歧/交互仲裁/独立事件计数/owner 未核标记/扩段导入 全流程跑一遍，
逐项打印 PASS/FAIL（任何 FAIL 都会如实报）。结束时还会对 GEMMA 真实清单做**只读**
导入冒烟并核对原文件指纹没变。

## `o` 命令（打开视频）怎么验证？

- 自检已用 mock 证明调用路径（开关开 → `os.startfile` 收到视频路径；开关关 → 不调用）。
- **人工验证步骤（一次即可）**：
  1. 命令行执行 `set MAHJONG_GT_REVIEW_TOOL=1`（Git Bash 用 `export MAHJONG_GT_REVIEW_TOOL=1`）；
  2. `review` 里配好 `--video` 后按 `o`；
  3. 预期：系统默认播放器弹出该视频（提示的时间点需手动拖动，工具不控制播放器进度）。
  4. 验证完 `set MAHJONG_GT_REVIEW_TOOL=` 撤掉（或关掉命令行）。

## 附录 A：一致率分母口径（已冻结，大脑裁决"维持现口径"，协议 v2 附录引用本定义）

- **owner 一致率 / tile 一致率**：分母 = 双方都保留（keep/edit）**且对齐成功**的条目对；
  分子 = 其中最终值（edit 生效后）相等的对数。
- **事件级判定一致率**：分母 = 全部对齐的原始预标条目；分子 = 双方判定（留/删/改）相同的条数。
- **对齐规则**：原始预标条目按（pass 名, 原始序号）一一对齐；补漏条目按（牌名, t±2s）
  一对一贪心最近匹配、带 used 标记禁多对一。
- 对齐条目对 < 30 时输出自动标注"小样本仅参考，不作为结论性数字"。

## 附录 B：独立事件数口径（协议 v2 §1）

独立事件数 = 校对完成后各趟存活事件（留/改），跨 pass 按（牌名, t±2s）**一对一带 used 标记**
最近匹配去重后的数目：配上的算 1 个，只在一趟出现的也单独算 1。命令：
`gt_review.py count-events --src <work目录或JSON>`。预标条数 ≠ 独立事件数，不预估。

## 常见问题

- **每条里的"待补牌名"是什么？** GEMMA 没认出牌名（清单里是 `?`），你看视频那一秒补上；
  实在看不清就保持 `?`（保时间与归属，不算废标）。
- **owner 到底写什么？** 四方位 `我`/`下家`/`对家`/`上家`；看不清、两人定不了案就写 `unknown`。
- **`o` 键没反应？** 先设 `MAHJONG_GT_REVIEW_TOOL=1`（默认关防误触），见上节人工验证步骤。
- **改错了怎么办？** 校对完导出前都可以再 `g 序号` 跳回去重按 k/d/e。
- **扩段怎么只校一段？** `review --seg 160-260`（或 260-360），进度互不影响。

## 边界（写死的）

- GEMMA 预标原文件**只读**：导入、冒烟都会核对文件指纹（sha256）前后一致。
- 留出段（280–320s）封存：工具不读不调不标注；导入条目若落入该窗口会**直接拒收**（上游漏剔除时的兜底防线）。
- 工具不内嵌视频解码/抽帧，只提示时间点（可选帮你打开播放器）。
- 只依赖 Python 标准库，不需要装任何新包。
