# 分工总控（2026-12-21）

> 主模型（大脑）= 本会话，负责核心调取、地基与验收。两个执行模型：**GLM-5.4（强）**、**GLM-5.3-Flash（一般）**。
> 提示词文件（中文名与 ASCII 名内容相同，任选其一）：`提示词_强模型_GLM54.md`（= `prompt_strong_GLM54.md`）、`提示词_一般模型_GLM53Flash.md`（= `prompt_normal_GLM53Flash.md`），整段复制给对应模型即可。

## 0. 本机环境（两份提示词共用，已核实）

- 工作目录：`D:\ai\majiang_ai`（注意：历史文档里的 `D:/AI-Projects/mahjong_ai_v1`、桌面副本都是**另一台机器**的路径，本机一律用 `D:\ai\majiang_ai`）。
- Git：`main` @ `ba3837b`，工作区干净（除地基新增 `scripts/eval_dump.py`）。**执行模型不推送**，本地提交即可，由用户 review 后推送。
- Python：`.venv/Scripts/python.exe`（3.12.10），命令一律带 `-X utf8`。8 逻辑核（E3-1230 v3），CPU-only。
- 模型：`models/` 下 3 个 ONNX **齐全**（detect 640 / cls 224 / yolo-s）。
- 视频：`data/uploads/沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4`（1920×1080、29.97fps、446340 帧 ≈ 4h08m）。**内容与历史文档里的 `麻将素材1.mp4` 是同一段**（已用评测 manifest 逐帧核对），只是文件名不同；文档里提到 `麻将素材1.mp4` 的命令，本机要换成这个文件名。
- 全量测试基线（2026-12-21 实测）：**474 passed / 2 failed**。两个失败是既存环境失败（`tests/test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、`tests/test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models`），与识别代码无关，交接时以此为基线，不得新增失败。
- 用户数据红线：`data/learning/`、`data/uploads/`、`data/games/` 不可改删；验证用临时目录。

## 1. 主模型已打好的地基（执行模型直接用，不要重做）

- `scripts/eval_dump.py`（新增）：评测共享地基，三个子命令
  - `frames`：按 manifest 重抽 320 帧（已抽好，`outputs/eval_bench/frames/` 89MB，帧号已核对）；
  - `dump`：对帧跑诊断识别，输出 JSONL（含每行 **34 维分类概率**、四方向概率、检测标签/置信度）；
  - `check`：由 dump 重建 preds → 用 `outputs/eval_bench/score.py` 口径评分。
- 产物 `outputs/eval_bench/dump/`：
  - `labeled.jsonl` + `labeled.meta.json`：59 个已标注帧的诊断 dump。离线复现 **Top1 173/294 = 58.8%**（原基线 167 = 56.8%；逐行比对 94.5% 牌名一致，差异主要来自 debug 模式保留高置信检测标签——这本身说明"高置信检测标签被分类复核改写"可能是净负收益，见强模型 P2）。
  - `labeled_off-500_-250_0_250_500.jsonl` + `.meta.json`：同 59 帧 ±0.25s/±0.5s 多帧偏移 dump（多帧投票实验数据，295 帧推理）。
- 重要事实：**现有基线 preds（`preds_baseline*.jsonl`）没有概率**；所有需要概率的实验都用 dump，不要再自己跑推理。执行模型**一律不跑识别引擎**（省时省额度），只做 dump 上的离线分析或单元测试（测试不需要模型）。

## 2. 分包与文件所有权（写权限不重叠）

| 包 | 模型 | 内容 | 只许写 | 依赖 |
|---|---|---|---|---|
| P1 串牌守卫收尾 | 强 | 同牌名长跳落点被占 / 近距牌名冲突释放（table_memory） | `mahjong/table_memory.py`、`tests/test_jump_guard_v2.py`（新） | 无 |
| P3 pending 回退排查 | 强 | "confirmed 又弹回待确认"定位 + 修复 | `mahjong/glasses.py`、`mahjong/live_server.py`、`mahjong/glasses_page.py`、新测试文件、`docs/` 新文档 | 无（先于 P2） |
| P2 类先验校准 | 强 | 34 类偏置校准：离线定策略 → 接入 vision_auto | `mahjong/vision_auto.py`、`mahjong/label_calibration.py`（新）、`config/label_calibration.json`（新）、`tests/test_label_calibration.py`（新）、`outputs/calib/` | 用 dump；**排在 P1/P3 之后做** |
| F1 朝向/遮挡错例拆解 | 一般 | 斜 32%/倒 0/8/遮挡 11% 的错例归因 + 旋转天花板量化 | `outputs/pkg_orient_occ/`（新目录） | dump/labeled.jsonl |
| F2 多帧投票离线实验 | 一般 | ±0.5s 概率/投票融合，回答"值不值得进 table_memory" | `outputs/pkg_multiframe/`（新目录） | dump/labeled_off-*.jsonl |

- 强模型按 **P1 → P3 → P2** 顺序，每包独立提交（`git commit`，不 push）。
- 一般模型按 **F1 → F2** 顺序，纯只读分析，输出只进自己目录；**绝不覆盖** `outputs/eval_bench/report.md` / `per_class.csv`（score.py 默认会写这两个文件，必须用 `--report`/`--per-class` 指到自己的目录，或 import score 模块内存调用）。
- 两个模型互不等待；完成后回报的内容按各提示词"验收并回报"一节。

## 3. 验收口径（主模型复核时用）

- 全量测试不新增失败（基线 474P/2F）。
- 识别相关改动必须给出 59 帧 dump 口径的 Top1 对比（56.8% 基线 / 58.8% debug 口径，写在 `outputs/eval_bench/report.md` 历史里）。
- 分析类包（F1/F2）的每个数字要能在自己的 CSV/脚本里复算出来。
