# GT 校对工具 · 大白话 5 分钟上手（新3 · gt_review v1）

## 这是什么

GEMMA 把视频里"以为的每次打牌"列成了清单（105 条），但机器猜的归属可能错三成。
这个小工具让你**对着视频逐条核对**：留（对的）/ 删（不是打牌）/ 改（认错了），
还能补漏、双人对比、自动仲裁出最终 GT 文件。全程**不会改动 GEMMA 原文件**。

## 三步干活（单人校对）

前提：项目根目录下打开命令行（开始菜单搜 cmd，或用 Git Bash）。

### 第 1 步：导入清单（10 秒）

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\gt_review.py init --src outputs\handoff_1610\GEMMA\gt_prelabel_60_160_gt_v1_校对清单.csv --work work_我的名字 --video data\uploads\麻将素材1.mp4
```

- `--work` 你的校对工作目录，名字随意（进度都存这里）
- `--video` 本地视频路径，配了之后每条都会提示"跳到几秒、看哪几秒"（工具不放视频，只是提示时间点）

### 第 2 步：逐条校对（主要工作量）

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\gt_review.py review --work work_我的名字
```

每条会显示：**第几条、哪个 pass、几秒、什么牌、谁打的、置信度、待补标记**，
以及视频提示（如"跳到 63.55s，重点看 61.55~65.55s"）。

按单字母回车：

| 键 | 意思 |
|---|---|
| `k` | **留**（这条对的） |
| `d` | **删**（这条不是打牌，机器多标的） |
| `e` | **改**（信息错了）→ 按提示填改后值，格式 `owner=上家;tile=5条`（分号分隔，可只改一个，如只写 `owner=上家`） |
| `a` | **补漏**（视频里打了但清单没有）→ 依次填 pass 名（回车照抄）、秒数、牌名、谁打的 |
| `n` / 回车 | 下一条；`b` 上一条；`g 50` 跳到第 50 条 |
| `w` | 看进度统计；`s` 手动保存；`h` 帮助；`q` 保存退出 |

**随时中断都不怕**：每条判定自动保存，重跑同一条命令就从断点继续。

### 第 3 步：导出（10 秒）

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\gt_review.py export --work work_我的名字 --out work_我的名字\export_我的名字 --reviewer 你的名字
```

产出 3 个文件：
- `export_我的名字.json` —— 你的全部判定（双人对比要用它）
- `export_我的名字_gt_v2_candidate.json` —— **GT 候选**（给主线/下游用，含每条变更记录）
- `export_我的名字_校对后.csv` —— 和 GEMMA 清单表头一样的 CSV（肉眼复核用）

## 两个人分开校对 + 仲裁（首段协议 v2 要求）

1. 两人各自跑上面的三步（用不同的 `--work` 目录），得到 `export_小明.json` 和 `export_小红.json`。
2. 对比分歧 + 看一致率：

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\dual_review.py compare --a work_小明\export_小明.json --b work_小红\export_小红.json
```

会列出：分歧条目（谁跟谁不一样、差在哪）、事件级/owner/tile 三个一致率（小样本会提示"仅参考"）。

3. 仲裁落盘（分歧逐条选 a/b，或 `--pick a` 全按某人）：

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\dual_review.py arbitrate --a work_小明\export_小明.json --b work_小红\export_小红.json --out work_仲裁 --reviewer 大脑
```

产出 `arbitrated.json`（含仲裁记录）+ 仲裁版 GT 候选三件套。

## 想自己验证工具没坏？

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\selfcheck.py
```

用合成示例数据把 留/删/改/补漏/导出/断点续校/双人分歧/仲裁 全流程跑一遍，
逐项打印 PASS/FAIL（任何 FAIL 都会如实报）。结束时还会对 GEMMA 真实清单做一次**只读**
导入冒烟并核对原文件指纹没变。

## 常见问题

- **每条里的"待补牌名"是什么？** GEMMA 没认出牌名（清单里是 `?`），你看视频那一秒补上；
  实在看不清就 `e` 改成 `tile=看不清`，不算废标。
- **`o` 键是干嘛的？** 直接用系统默认播放器打开视频（要先设环境变量 `MAHJONG_GT_REVIEW_TOOL=1`，
  默认关是为了防误触；不想用就手动拖播放器到提示的秒数）。
- **改错了怎么办？** 校对完导出前都可以再 `g 序号` 跳回去重按 k/d/e。
- **这条到底是谁打的看不清？** 按 `e` 改 `owner=?`，或在仲裁阶段让第二个人帮忙定。

## 边界（写死的）

- GEMMA 预标原文件**只读**：导入、冒烟都会核对文件指纹（sha256）前后一致。
- 工具不内嵌视频解码/抽帧，只提示时间点（可选帮你打开播放器）。
- 只依赖 Python 标准库，不需要装任何新包。
