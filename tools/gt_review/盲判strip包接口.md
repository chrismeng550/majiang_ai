# 盲判 strip 包生成工具 · 接口文档（接口冻结 v1）

> 工具：`tools/gt_review/make_strips.py`（新3 第十六轮 · 并行上屏轮冻结）
> 用途：为盲判校对/中央评测/归属仲裁生成"5 帧时间条"图包 + 可直接落库的判定表。
> 前身：第九/十轮 OpenCV 一次性脚本（strips_nt9/ strips_nt82/ 生成器，未入库），本轮 argparse 化冻结为 v1。

## 1. 接口冻结承诺

以下面为 v1 冻结面。**任何变更 = 新版本（strip_pack_v2 起）+ 交付报告声明**，不得原地改语义：

| 冻结项 | v1 值 |
|---|---|
| CLI 必需参数 | `--work`（校对工作目录）/ `--video`（视频文件）/ `--out`（输出目录） |
| CLI 可选参数 | `--seg`（段过滤）/ `--verdicts`（判定状态过滤，默认 `pending`）/ `--batch-size`（默认 62）/ `--frames`（默认 5）/ `--start` / `--end` / `--limit`（默认 0=不限） |
| 时间条规格 | 每条目 t−1.5s ~ t+1.0s 窗口等距 N 帧；N≤5 横排（每帧 512×288，5 帧=2560×288）；N>5 按 3 列网格；帧左上角黄字时间戳 `t=<秒>`（2 位小数），帧序时间递增 |
| 条图命名 | `strip_t<g>s.jpg`（%g 去尾零，如 `strip_t101.83s.jpg` / `strip_t60s.jpg`） |
| 产物结构 | `<out>/batch_<k>/`（k 从 1 起）：条图 × 本批条数 + `判定表.csv` + `README.txt` |
| 判定表列 | `条号,idx,t_s,预标牌名,预标owner,判定,改后牌名,改后owner,note`（utf-8-sig；与 `apply_verdicts.py` 九列契约逐字一致） |
| 判定表预填 | 前五列由 work 直读预填；`条号` = work 全局序号（idx+1），**分批不重编**（四元断言按 work 全局口径校验） |
| 用户填列 | 只填 `判定/改后牌名/改后owner/note` 四列；判定 ∈ `keep/delete/edit/不确定删` |
| 退出码 | 0=成功；1=数据拒绝（缺 work/无条目/防呆触发）；2=环境（缺 opencv/视频打不开） |
| 批大小默认 | 62 张/批（第九/十轮实测用户盲判吞吐） |

## 2. 三步闭环用法

```bash
# 1) 生成 strip 包（work 只读，视频只读）
.venv\Scripts\python.exe -X utf8 tools\gt_review\make_strips.py ^
    --work tools\gt_review\user_first_run_work ^
    --video data\uploads\麻将素材1.mp4 ^
    --out outputs\handoff_1720\X3\strip_pack_v1

# 2) 用户盲判：逐张看图，在每批 判定表.csv 填 判定/改后牌名/改后owner/note 四列
#    判定标准（第九/十轮沿用，AI 零代判）：
#      留(keep)       = 人和牌名都看清了
#      删(delete)     = 明确没有打牌动作
#      不确定删       = 有动作但看不清牌名（落库=delete，note 前缀"不确定删:"自动加）
#      改(edit)       = 牌名或归属错了 → 填改后牌名/改后owner；owner 存疑填 unknown

# 3) 落库（四元断言防呆：条号=idx+1 / t_s±0.02 / 预标牌名 / 预标owner 全匹配才写）
.venv\Scripts\python.exe -X utf8 tools\gt_review\apply_verdicts.py ^
    --work tools\gt_review\user_first_run_work ^
    --file outputs\handoff_1720\X3\strip_pack_v1\batch_1\判定表.csv --dry-run
# dry-run 无误后去掉 --dry-run 正式落库；只交已填判定的行（空判定行会整行拒绝）
```

## 3. 三种场景参数速查

| 场景 | 命令差异 | 说明 |
|---|---|---|
| gt_v2 扩段盲判校对（B0 步） | `--work <扩段work> --seg 160-260`（或 260-360） | 默认 verdicts=pending 只出未决条目；170 条 ≈ 3 批 |
| 中央评测存活条目复看 | `--verdicts keep,edit` | 只出存活事件的时间条（对照 GT 定版产物） |
| 归属仲裁密集帧 | `--verdicts keep,edit --frames 9 --limit <n>` | 9 帧 3×3 网格 1536×864，窗口不变（±1.5/+1.0s）；第 33 条仲裁包（arb_c33_strip_A/B）即此形态前身 |

## 4. 真机打开方式（验收画面说明）

1. 命令行跑上面第 1 步命令（真机示例：首段 105 条全核完，pending=0，可用 `--verdicts all --limit 4` 快速验收）。
2. 打开 `<out>\batch_1\`，双击任一 `strip_t*.jpg`：
   - **预期画面**：横向 5 格（每格 512×288），同一机位连续 2.5 秒（t−1.5s → t+1.0s），
     每格左上角黄字时间戳（如 `t=58.50s … t=61.00s`），能看清打牌手部动作连续性；
   - 与第十轮 strips_nt82/ 已入库 62 张（如 `strip_t101.83s.jpg`）画面规格逐像素同规格
     （同尺寸 2560×288、同窗口、同时间戳样式）。
3. 打开同目录 `判定表.csv`（Excel/WPS）：前五列已预填（灰底不改），只填后四列。
4. 跑第 3 步 dry-run：预期逐行 `[dry]` 打印；故意改错前五列任一格 → 预期 `[拒]` 并报行号（防呆生效）。

## 5. 离线量化（小样本声明）

- **生成耗时（真机实测，本轮验收）**：4 条 / 2 批 ≈ 数秒级；第十轮 62 条 310 帧口径线性外推
  ≈ 1~2 分钟/百条（视频 seek 主导）。扩段 170 条预估 ≈ 2~4 分钟（**预案数，未实跑**）。
- **盲判人力（历史实测口径）**：62 张/批 = 用户单批吞吐（第十轮实测）；扩段 170 条 ≈ 2~3 批
  （**预案数**，与 gt_v2扩段校对队列预案 一致）。
- **denom 小样本声明**：本工具为帧图生成器，不产任何统计指标；上文耗时/吞吐数字均基于
  n=1（首段 105 条）单次实测与小样本外推，**不构成性能结论**；扩段实跑后以实跑数字为准。
- **正确性闭环（本轮实测）**：生成 → 填表 → apply_verdicts 落库三步在合成 work 上端到端
  验证（S23d–h）：判定表预填五元组逐字过四元断言、落库 verdict/edited/note 逐字段吻合。

## 6. 纪律边界（写死的）

- **work 只读**：`gt_items.json` 零写入（S23h 断言）；`--out` 落在 work 内直接拒绝（S23j）。
- **留出段封存**：任何待产出条目落入封存窗口即整体拒绝（复用 `gt_review.HOLDOUT_WINDOW`
  符号，S23k 断言；代码本体零留出段数值引用，S8 口径）。
- **GEMMA 预标原文件零接触**（work 由 init 只读导入而来，本工具再只读 work）。
- **生产链路零改动**：不 import mahjong 生产包、flags.py 零新增；依赖 = 标准库 + opencv-python
  （软依赖，缺失时退出码 2 给安装提示）。
- **AI 零代判**：本工具只出图和预填防呆键，判定四列永远留白待用户。

## 7. 自检

`S23`（selfcheck 编号冻结规则内追加，S1–S22 基线 131 项不动）共 13 断言：
模块可加载 / 接口默认值冻结 / 判定表九列契约 / 条图命名 / 端到端 run()（有 opencv+视频时）
/ 批目录三件套 / 判定表预填 / 时间条尺寸 2560×288 / work 只读 / 缺 work 拒绝 /
out∈work 拒绝 / 留出段拒绝 / 冒烟目录清理。

```
.venv\Scripts\python.exe -X utf8 tools\gt_review\selfcheck.py   # 预期 144 PASS / 0 FAIL
```
