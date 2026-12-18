# 自动识别模型（本地 ONNX，未随仓库提交）

> 当前自动识别效果不达预期（见 `docs/项目进度与交接说明.md` 第 4 节），计划替换/优化模型。
> 为避免把 83MB 第三方模型二进制写进 Git 历史，`models/*.onnx` 已在 `.gitignore` 中忽略；
> 新克隆仓库后按下面命令下载即可恢复现有识别链路，或直接替换成你自己的模型。

## 当前使用的 3 个模型

| 文件 | 用途 | 大小 | 来源（下载地址） |
|---|---|---|---|
| `mahjong-detect-ed-s-640.onnx` | D-FINE 整帧检测（34 类） | 41 MB | `https://hf-mirror.com/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-640/rf100vl-mahjong-ed-s-640.onnx`（原始：`https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-640/rf100vl-mahjong-ed-s-640.onnx`） |
| `mahjong-cls-ed-s-224.onnx` | 单张牌分类（34 类） | 7.5 MB | `https://hf-mirror.com/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-224-cls/rf100vl-mahjong-ed-s-224-cls.onnx`（原始：`https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/rf100vl-mahjong/ed-s-224-cls/rf100vl-mahjong-ed-s-224-cls.onnx`） |
| `mahjong-yolo-s.onnx` | 本家手牌补充检测（YOLO11s，35 类含 UNKNOWN） | 38 MB | `https://raw.githubusercontent.com/z2lab-plus/Mahjong-YOLO/main/models/mahjong-yolo-s.onnx`（国内可用 `https://ghproxy.net/` 前缀） |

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
  `DETECTOR_MODEL` / `CLASSIFIER_MODEL` / `HAND_DETECTOR_MODEL` 路径。
- 换整套模型/框架（YOLO、RT-DETR、PaddleOCR、自训练模型等）：重写 `mahjong/vision_auto.py` 的
  `GlassesVision`，只要 `available`、`warmup()`、`analyze_frame(frame, rules)` 返回结构保持兼容，
  服务端（`mahjong/live_server.py` 的 `_auto_worker`）与 HUD（`mahjong/glasses.py`、
  `mahjong/glasses_page.py`）无需改动。接口字段说明见 `docs/项目进度与交接说明.md` 第 5 节。
