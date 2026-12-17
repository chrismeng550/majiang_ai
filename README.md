# Mahjong AI v1.2｜海南麻将离线复盘、实时模拟与概率基础设施

> 当前版本是可运行、可测试、可继续扩展的**离线复盘 + 实时模拟（虚拟时钟）+ 纠错留痕 + 接口基础设施**，不是完整的自动麻将 AI。自动识牌模型、完整海南麻将规则引擎、行为模型、真实手机端与智能眼镜端尚未实现。
> 详细设计与模块说明见 [`docs/开发文档.md`](docs/开发文档.md)，规则核实方法见 [`docs/海南麻将规则核实清单.md`](docs/海南麻将规则核实清单.md)。

## 1. 本版（v1.2）做了什么

在 v1.1（规则配置、事件模型、状态机、守恒、抽帧标注、标准 JSON、视觉/概率接口、测试与文档）的基础上，v1.2 新增：

1. **实时模拟（眼镜视角）**：新增 `mahjong/replay.py` 的 `ReplaySession` 与工作台第一个标签页“实时模拟（眼镜视角）”。把第一视角视频当作智能眼镜的实时输入：虚拟时钟可播放/暂停/步进/跳转/调速度，画面按虚拟时间读取，并可叠加模拟 HUD（时间、牌墙、可见事件数、当前行动方、守恒状态）。
2. **防未来泄漏**：任意虚拟时刻 `t` 的状态与概率分析只使用 `timestamp <= t` 的事件，未来事件全部隐藏（`events_up_to()` / `future_events_count()` / `state_at_current()`），从机制上避免“偷看未来”。
3. **纠错留痕**：事件可编辑（时间、玩家、动作、关键牌、副露、来源、置信度、确认状态、备注）并填写纠错原因；纠错和删除都会写入 `GameDocument.corrections` 日志（保存修改前后事件、原因、时间、帧信息），纠错后后续状态与概率自动基于修正后的历史重算。
4. **实时面板联动**：可把当前虚拟时间带入“牌局事件”页补录、把当前时点之前的事件带到纠错区、对当前时点运行概率基线（仍为未校准的均匀蒙特卡洛基线）。
5. **本地视频直选**：工作台可直接从 `data/uploads/` 选择本地视频（例如 `麻将素材1.mp4`），无需在浏览器重复上传大文件。
6. **测试扩展**：新增 `tests/test_replay.py`（9 个测试）与实时模拟/纠错相关的 `AppTest` 冒烟测试，全量测试见第 4 节。

v1.1 已完成并保留的能力：规则配置结构（18 项待核实清单）、事件模型、公开状态机、牌张守恒、视频抽帧与人工标注、标准牌局 JSON、自动识牌接口与多帧稳定器、概率接口与均匀基线、CLI、中文文档。

## 2. 重要规则声明

海南麻将可能存在地方/家庭/平台规则差异，B 站视频标题或标签不能证明具体玩法。当前配置中：

- `basic_136`（34 种基础牌 × 4 张）、起手 13 张、庄家先摸、逆时针轮转等只是**工作假设**；
- `verification_status = "pending"`，所有 18 个规则问题均未回答；
- 是否吃牌、是否用花牌/癞子、胡牌条件、番型、计分、抢杠胡、杠上开花、海底等全部标记为待确认；
- 当前系统只做**记录、状态维护与牌张守恒**，不做“是否合法胡牌/番型/计分”的结论。

确认规则后，请按 `docs/海南麻将规则核实清单.md` 更新配置和证据，再把 `verification_status` 改为 `confirmed`。

## 3. Windows 11 安装与启动

推荐 Python 3.11 或 3.12（本次交付在 Python 3.12.10 上实际验证）。CPU 即可，无需 GPU、付费 API 或付费 Token。

```powershell
# 进入项目根目录（路径按你的实际位置调整）
cd D:\AI-Projects\mahjong_ai_v1

# 创建虚拟环境
py -3.12 -m venv .venv

# 激活环境（PowerShell）
.\.venv\Scripts\Activate.ps1

# 如果 PowerShell 禁止执行脚本，可临时绕过：
# Set-ExecutionPolicy -Scope Process Bypass

# 安装依赖
python -m pip install --upgrade pip
pip install -r requirements.txt

# 启动离线复盘工作台
streamlit run app.py
```

**更简单的方式：直接双击项目根目录的 `start_workbench.bat`**。脚本会自动定位项目目录、检查 `.venv` 与依赖（缺失时尝试自动创建/安装）、启动 Streamlit 并打开浏览器页面；使用期间保持黑色命令行窗口打开，关闭窗口或按 `Ctrl+C` 即停止服务。若工作台已在运行，再次双击只会打开浏览器页面而不会重复启动。

浏览器访问 Streamlit 输出的本地地址（通常为 `http://localhost:8501`）。

> 如果 `opencv-python-headless` 下载缓慢，可先只安装核心依赖运行测试：
> `pip install pytest numpy pandas`，此时视频测试会自动跳过；安装 OpenCV 后即可运行视频相关功能与测试。

### 用“麻将素材1.mp4”做实时模拟的步骤

1. 把第一视角视频放到 `data/uploads/`（当前 `data/uploads/麻将素材1.mp4` 已在位，约 2.4 GB、1920×1080、29.97fps、约 4.14 小时）。
2. 启动 `streamlit run app.py`，进入 **实时模拟（眼镜视角）** 页。
3. 在“本地视频”中选择视频，设置片段起始时间与长度（例如 0~300 秒），点击 **开始实时模拟**。
4. 用 **播放/暂停**、**前进/后退**、**回到片段起点**、**播放速度**、**单步秒数** 控制虚拟时钟；画面会显示对应虚拟时间的视频帧与模拟 HUD。
5. 发现当前画面有事件时，点击 **把当前时间带入事件录入**，切到“牌局事件”页补录（吃/碰/杠需选完整副露牌张）。
6. 若发现已录入事件分析不对：在实时页选中该事件点 **带到纠错区**，或在“牌局事件”页的“纠错编辑选中事件”修改并填写原因后 **保存纠错**；后续状态与概率自动重算，纠错记录可在实时页与事件页查看。
7. 可随时点击 **对当前时点运行概率基线** 查看当前时点（未校准）概率基线；最后在侧边栏下载/保存牌局 JSON（含纠错日志）与 CSV。

> 当前**没有接入自动牌面识别模型**：视频只提供第一视角画面，事件仍需人工（或后续模型）补录；实时模拟验证的是“虚拟时钟 + 状态/概率按时间切片 + 纠错重算”的完整链路。

### 运行测试

```powershell
# 在项目根目录、虚拟环境激活状态下
pytest -q
```

### 命令行工具

```powershell
# 查看规则状态与待确认项
python -m mahjong.cli info

# 生成合成示例牌局（60 条事件，含摸、打、碰、暗杠、自摸）
python -m mahjong.cli demo --out data/samples/demo_game.json

# 校验标准牌局 JSON（规则结构 + 事件 + 牌张守恒）
python -m mahjong.cli validate --game data/samples/demo_game.json

# 查看四家牌河、副露、牌墙与守恒报告
python -m mahjong.cli stats --game data/samples/demo_game.json

# 运行均匀蒙特卡洛基线（明确未校准）
python -m mahjong.cli predict --game data/samples/demo_game.json `
  --own-hand "1万 2万 3万 4万 5万 6万 7万 8万 9万 1筒 2筒 3筒 东风 东风" `
  --samples 1000 --top 8

# 从视频抽帧
python -m mahjong.cli extract --video data/uploads/demo.mp4 --out data/frames/demo --interval 2.0

# 导出事件 CSV（UTF-8 BOM，Excel 可直接打开）
python -m mahjong.cli export-csv --game data/samples/demo_game.json --out data/samples/demo_events.csv
```

也可以使用 `python -m mahjong ...` 调用同一套命令。

## 4. 本次真实测试结果

测试环境：Windows 11、Python 3.12.10、pytest 9.2.0、numpy 2.5.5、pandas 3.1.2、opencv-python-headless 5.1.0.95、streamlit 1.68.0。

```text
$ pytest -q
229 passed in 13.45s
```

其中包含：

- `tests/test_replay.py`：9 个测试，覆盖虚拟时钟校验、步进/跳转/播放推进/结尾自动停止、未来事件隐藏与边界包含、未确认事件隔离、纠错改变后续状态、删除事件纠错、摘要 JSON 可序列化、非法 seek；
- `tests/test_app.py`：6 个 Streamlit `AppTest` 冒烟测试，覆盖应用 5 个标签页启动、载入示例牌局并运行概率基线、表单添加/撤销事件、未确认事件不进入状态、事件纠错写入纠错日志，以及在合成测试视频上的实时模拟（选择视频 → 开始模拟 → 步进 → 带入事件录入 → 当前时点概率基线）；
- `tests/test_video.py`：使用 OpenCV 现场生成合成 MP4 并实际抽帧、旋转、裁剪、缩放、读取清单与 CLI 抽帧命令；
- `tests/test_cli.py`：CLI 的 `info`、`demo`、`validate`、`stats`、`predict`、`export-csv` 与错误退出码；
- `tests/test_state.py`：状态机全部转移、严格模式回滚、守恒超限、示例牌局 60 条事件完整回放；
- 其余为牌张、规则、事件、标准 JSON、推断、概率、视觉稳定器、标注辅助测试。

另外做了真实服务冒烟检查：`streamlit run app.py --server.headless true` 启动后，`/_stcore/health` 返回 `ok`，首页 HTTP 200。示例牌局回放结果：60 条事件全部应用，牌墙剩余 55 张，四家暗手 `我=14、下家=13、对家=7、上家=13`，守恒通过，结果为“我 自摸 东风”。

对真实视频 `data/uploads/麻将素材1.mp4` 的冒烟实测：
- `video_info` 返回 `1920×1080`、`29.97fps`、`frames=446340`、`duration_seconds=14892.892`（约 4.14 小时）、`codec=hevc`，耗时 0.15s；
- `read_frame_at_time` 在 `5s / 60s / 3600s` 三个时间点均返回 `(1080, 1920, 3)` 帧，分别耗时 0.81s / 0.67s / 0.41s；
- 用 `AppTest` 在真实应用里选择该视频 → 开始实时模拟（片段 0~180s）→ 前进 1s → 把当前时间带入事件录入，全程无异常，`ev_timestamp` 正确变为 1.0，总耗时约 2.8s。

> 说明：在没有 OpenCV 的机器上，`tests/test_video.py` 与实时模拟界面测试会跳过（`skipped`），其余核心测试仍可运行；这不算测试失败，但视频功能需要在安装 OpenCV 后再验证。

## 5. 功能清单

### 已实现并测试

| 模块 | 功能 |
|---|---|
| 牌张模型 | 34 种基础牌 + 8 种花牌；136 / 144 两套牌池；中文别名；花色/点数/排序 |
| 规则配置 | 结构校验；`RuleSet` 查询；18 项核实清单；逐字段 `verification`；事件规则校验与提醒 |
| 事件模型 | 14 种动作；多张副露；来源玩家；置信度；确认状态；帧号/路径/bbox；增删改/撤销；JSON 往返 |
| 状态机 | 暗手张数、牌河（鸣牌移除）、副露、暗杠、花牌、牌墙、轮次、结果；警告与跳过记录；严格模式回滚 |
| 守恒校验 | 总牌数=暗手+牌河+副露+花牌+牌墙；超限牌、负手牌、手牌超上限、牌墙负数检查 |
| 实时模拟 | `ReplaySession` 虚拟时钟（播放/暂停/步进/跳转/速度）；按时间切片重放；未来事件隐藏；当前时点状态、守恒与概率基线；模拟 HUD 叠加 |
| 纠错留痕 | 事件编辑/删除写入 `corrections`（修改前后、原因、时间、帧信息）；纠错后状态自动重算；界面展示纠错记录 |
| 标准牌局 JSON | `mahjong_game/v1`；读写、校验、诊断、CSV、规则快照、纠错日志 |
| 视频 | 视频信息；顺序解码抽帧（小数间隔）；旋转/裁剪/缩放；帧清单；指定时间读帧；中文路径保存 |
| 人工标注 | 参考帧带入；完整副露；来源玩家；确认/取消确认；删除/撤销/清空；逐条校验提示；本地大视频直选 |
| 视觉接口 | `BBox`/`Detection`/`FrameObservation`；`VisionRecognizer` 抽象接口；多帧稳定器；低置信度隔离；候选人工确认；JSONL |
| 概率接口 | `InferenceRequest`、`HandPrediction`、`TileBelief`；`HiddenHandPredictor`/`BehaviorModel`/`RiskAnalyzer` 抽象接口；均匀蒙特卡洛基线；Brier Score 工具 |
| 界面 | Streamlit 五页工作台：实时模拟（眼镜视角）、视频与画面、牌局事件、牌池与概率基线、项目说明 |
| 命令行 | `info`/`demo`/`validate`/`stats`/`predict`/`extract`/`export-csv` |
| 测试与文档 | 229 个通过测试；中文开发文档；规则核实清单 |

### 尚未实现（不要误认为已有）

- 自动牌面检测/分类模型（YOLO/ONNX 等）训练与推理；
- 自动座位识别、动作识别、手部遮挡处理；
- 完整海南麻将规则引擎：胡牌判定、听牌枚举、番型、计分；
- 玩家行为模型、贝叶斯/粒子滤波、听牌概率、出牌风险分析；
- 真实手机实时端与智能眼镜硬件端（当前“实时模拟/HUD”是电脑上的软件模拟，不是眼镜设备）；
- 真实牌局回测与概率校准（Brier Score、可靠性曲线等流程）。

## 6. 目录结构

```text
mahjong_ai_v1/
├─ app.py                       # Streamlit 离线复盘与实时模拟工作台
├─ requirements.txt             # 免费开源依赖
├─ README.md
├─ .gitignore
├─ config/
│  └─ hainan_rules.json         # 待核实规则模板（结构完整）
├─ data/
│  ├─ samples/demo_game.json    # 合成示例牌局（60 条事件）
│  ├─ uploads/                  # 上传/本地视频（含 麻将素材1.mp4）
│  ├─ frames/                   # 抽帧输出
│  └─ games/                    # 保存的牌局 JSON
├─ docs/
│  ├─ 开发文档.md
│  └─ 海南麻将规则核实清单.md
├─ mahjong/
│  ├─ __init__.py / __main__.py
│  ├─ errors.py                 # 统一异常
│  ├─ tiles.py                  # 牌张模型
│  ├─ events.py                 # Event / EventLog
│  ├─ rules.py                  # 规则配置与事件校验
│  ├─ state.py                  # 公开状态机与守恒
│  ├─ inference.py              # 剩余牌池与抽样
│  ├─ probability.py            # 概率接口与均匀基线
│  ├─ game_io.py                # 标准牌局 JSON 与纠错日志
│  ├─ replay.py                 # 实时模拟回放（虚拟时钟、防未来泄漏）
│  ├─ demo.py                   # 合成示例牌局
│  ├─ video.py                  # 视频抽帧与帧清单
│  ├─ annotation.py             # 人工标注辅助
│  ├─ vision.py                 # 识别接口与多帧稳定器
│  ├─ logging_config.py
│  └─ cli.py                    # 命令行工具
└─ tests/                       # 按模块拆分的 pytest 测试
```

## 7. 数据格式速览

标准牌局 JSON（`mahjong_game/v1`）顶层字段：`schema`、`format_version`、`game_id`、`created_at`、`updated_at`、`rules_id`、`rules_snapshot`、`video`、`setup`、`frame_manifest`、`events`、`corrections`、`notes`、`metadata`。示例见 `data/samples/demo_game.json`，完整字段说明见 `docs/开发文档.md` 第 6 节。

事件关键约定：
- `tile` 是关键牌/被鸣牌；`tiles` 是完整副露牌张（吃 3、碰 3、杠 4）；
- `confirmed=False` 的事件可保存但不进入状态机；
- `source` 可为 `manual` / `vision` / `imported`；
- `event_id` 唯一，`seq` 表示录入顺序，用于撤销和同时间戳排序。

纠错日志 `corrections` 每条记录包含：`correction_id`、`created_at`、`event_id`、`action`（`update` 修改 / `delete` 删除）、`reason`、`frame_index`、`frame_path`、`before`、`after`；旧文档缺少该字段时按空列表加载。界面上的“保存纠错”“删除选中事件”“撤销最近录入”都会写入纠错日志；清空全部事件不写入。

## 8. 已知问题与限制

1. 规则模板未核实，当前不能用于判断合法胡牌、番型或计分。
2. 自动识牌尚未实现，`vision.py` 仅提供接口与多帧稳定逻辑；实时模拟中事件仍需人工/后续模型补录。
3. “实时模拟（眼镜视角）”是电脑端对第一视角视频的虚拟时钟回放与 HUD 叠加，不是真实智能眼镜设备；`ReplaySession.advance()` 在 Streamlit 定时刷新下推进，刷新间隔与系统负载会影响流畅度。
4. 视频按虚拟时间读帧使用 `CAP_PROP_POS_MSEC` seek；实测 `麻将素材1.mp4` 在 5s/60s/3600s 读帧为 0.4~0.8s，但超长 HEVC 视频在不同时间点/机器上定位耗时可能波动、部分编码下时间定位精度有限；批量抽帧仍建议用顺序解码。
5. 状态机按“四家 13 张、庄家先摸”的工作假设建模；补花按“从牌墙摸出”处理，补摸需另记 `draw`；实际规则确认后需要调整。
6. `public` 信息视角下，暗杠的具体牌面未知，但暗杠占用 4 张牌；当前基线只给出牌墙数量不一致提醒，尚未实现“未知牌面暗杠”的严格边缘化。
7. 视频顺序解码，长视频抽帧速度受解码限制；尚未支持实时流、多进程/GPU 解码。
8. 状态机只做牌种数量守恒，不做同一张物理牌的逐张追踪；事件去重依赖人工或 `TemporalEventStabilizer`。
9. 均匀蒙特卡洛基线未校准，不能解释为真实对手持牌概率或实战决策依据。
10. 手机与智能眼镜硬件端尚未开始；需要先确认具体硬件的摄像头、SDK、视频传输与 HUD 能力。

## 9. 下一阶段计划

- **P0 真实素材标注**：用“实时模拟（眼镜视角）”配合人工补录/纠错，把 `麻将素材1.mp4` 中的若干局录成标准牌局 JSON（含纠错日志），作为规则核实与后续识牌评估的真实数据。
- **P1 规则确认**：按 18 项清单核对视频，更新 `hainan_rules.json` 与 `verification`/`pending_questions`。
- **P2 规则引擎**：新增独立的海南麻将规则模块，实现胡牌、听牌、番型、计分，并配大量单元测试。
- **P3 自动识牌**：建立牌面数据集，训练检测/分类模型，实现 `VisionRecognizer` 并接入多帧稳定器与 `ReplaySession`；用人工标注评估准确率。
- **P4 概率推演与回测**：行为模型、粒子滤波/贝叶斯更新、听牌范围、危险牌与出牌风险；严格按时间点回测（复用 `ReplaySession` 的防泄漏切片），评估 Brier Score 与可靠性曲线。
- **P5 手机实时版与智能眼镜**：手机相机流与异步推理，眼镜 SDK/视频传输/HUD，低延迟、续航与发热优化。

## 10. 隐私与使用边界

- 仅在所有参与者知情同意的训练/复盘场景中采集视频与行为数据。
- 不秘密采集他人面部或心理信息；不把表情直接解释为手牌或牌型事实。
- 行为特征只能作为弱证据，不能替代牌局规则和公开牌张信息。
- 所有概率输出必须附带假设与不确定性说明；没有真实标签时不得宣称预测准确率。
