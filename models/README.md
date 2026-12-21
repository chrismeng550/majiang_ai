# 自动识别模型（本地 ONNX，未随仓库提交）

> 2026-12-18 已完成一轮识别链路优化（低阈值检测、手牌候选聚类+翻转/多裁剪分类融合、桌面牌旋转复核），
> 在真实视频 6 个标注帧上手牌 58/58 张全对、t=90 帧桌面牌 11 张全部框出（牌名 5/11）；倾斜桌面牌牌名仍是短板，计划继续替换/微调模型。
> 评测命令：`python -m mahjong.vision_eval`（标注在 `config/vision_eval.json`，说明见 `docs/项目进度与交接说明.md` 第 4 节）。
> 为避免把 83MB 第三方模型二进制写进 Git 历史，`models/*.onnx` 已在 `.gitignore` 中忽略；
> 新克隆仓库后按下面命令下载即可恢复现有识别链路，或直接替换成你自己的模型。

## 当前使用的 3 个模型

| 文件 | 用途 | 大小 | 来源（下载地址） |
|---|---|---|---|
| `mahjong-detect-ed-s-640.onnx` | D-FINE 整帧检测（34 类） | 41 MB | `https://hf-mirror.com/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-640/rf100vl-mahjong-ed-s-640.onnx`（原始：`https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-640/rf100vl-mahjong-ed-s-640.onnx`） |
| `mahjong-cls-ed-s-224.onnx` | 单张牌分类（34 类） | 7.5 MB | `https://hf-mirror.com/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-224-cls/rf100vl-mahjong-ed-s-224-cls.onnx`（原始：`https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-224-cls/rf100vl-mahjong-ed-s-224-cls.onnx`） |
| `mahjong-yolo-s.onnx` | 本家手牌补充检测（YOLO11s，35 类含 UNKNOWN） | 38 MB | `https://raw.githubusercontent.com/z2lab-plus/Mahjong-YOLO/main/models/mahjong-yolo-s.onnx`（国内可用 `https://ghproxy.net/` 前缀） |

## 本地可选：分类器线性探针头（2026-12-21）

原版 `mahjong-cls-ed-s-224.onnx` 的 1024 维特征（`/net/Flatten_output_0`）其实分得开西风/南风/北风，
只是最后那层 `net.fc` 权重偏得厉害。用 294 条人工标注（旋转 + ±15° 抖动增强）以残差方式重训 fc 层后，
分类器级准确率从 63.3% 提到时间分块 CV 80.6%（同段视频新帧），留出 fold0 帧端到端单帧 62.8% → 90.7%。

- 权重：`outputs/pkg_finetune/head_weights.npz`（全量 294 行，部署用）、`head_weights_trainfold.npz`（只用 fold1-3，干净评测用）
- 生成模型：`python outputs/pkg_finetune/make_probe_model.py` → `models/mahjong-cls-ed-s-224-probe.onnx`
- 生效规则：`mahjong/vision_auto.py::default_classifier_path()` 依次取 环境变量 `MAHJONG_CLS_MODEL` → 本地探针模型 → 原版模型；
  即把探针模型放到 `models/` 下即自动启用，删掉即回退原版，图结构与输入输出契约不变。
- 实验脚本与报告：`outputs/pkg_finetune/`（`report.md`）。

## 下载命令

PowerShell（在项目根目录执行）：

```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
curl.exe -L -C - -o models/mahjong-detect-ed-s-640.onnx "https://hf-mirror.com/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-640/rf100vl-mahjong-ed-s-640.onnx"
curl.exe -L -C - -o models/mahjong-cls-ed-s-224.onnx "https://hf-mirror.com/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-224-cls/rf100vl-mahjong-ed-s-224-cls.onnx"
curl.exe -L -C - -o models/mahjong-yolo-s.onnx "https://raw.githubusercontent.com/z2lab-plus/Mahjong-YOLO/main/models/mahjong-yolo-s.onnx"
```

Bash（Git Bash / Linux / macOS）：

```bash
mkdir -p models
curl -L -C - -o models/mahjong-detect-ed-s-640.onnx "https://hf-mirror.com/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-640/rf100vl-mahjong-ed-s-640.onnx"
curl -L -C - -o models/mahjong-cls-ed-s-224.onnx "https://hf-mirror.com/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-224-cls/rf100vl-mahjong-ed-s-224-cls.onnx"
curl -L -C - -o models/mahjong-yolo-s.onnx "https://raw.githubusercontent.com/z2lab-plus/Mahjong-YOLO/main/models/mahjong-yolo-s.onnx"
```

依赖：`onnxruntime`、`easydetect`（见 `requirements.txt`）。

## 替换模型时改哪里

- 只换权重、保持输入输出结构不变：直接覆盖同名文件，或修改 `mahjong/vision_auto.py` 顶部的
  `DETECTOR_MODEL` / `CLASSIFIER_MODEL` / `HAND_DETECTOR_MODEL` 路径；如果是新的 YOLO 权重，注意同步修改 `_YOLO_NAMES` 与 `_YOLO_Z` 的类别顺序（当前 `mahjong-yolo-s.onnx` 元数据顺序为 `1m,1p,1s,1z,2m,...`，与 `_YOLO_NAMES` 一致）。
- 换整套模型/框架（YOLO、RT-DETR、PaddleOCR、自训练模型等）：重写 `mahjong/vision_auto.py` 的
  `GlassesVision`，只要 `available`、`warmup()`、`analyze_frame(frame, rules)` 返回结构保持兼容，
  服务端（`mahjong/live_server.py` 的 `_auto_worker`）与 HUD（`mahjong/glasses.py`、
  `mahjong/glasses_page.py`）无需改动。接口字段说明见 `docs/项目进度与交接说明.md` 第 5 节。
- 换完后先跑 `.\.venv\Scripts\python.exe -X utf8 -m mahjong.vision_eval` 对比手牌/桌面牌指标与耗时。
