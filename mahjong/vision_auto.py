# -*- coding: utf-8 -*-
"""自动牌面识别（本地 ONNX 模型，无需联网）。

模型
----
- 检测：``models/mahjong-detect-ed-s-640.onnx``（easydetect D-FINE，34 类麻将牌，640 输入）；
- 分类：``models/mahjong-cls-ed-s-224.onnx``（麻将牌单张分类，224 输入，用于手牌/桌面牌复核）；
- 手牌补充：``models/mahjong-yolo-s.onnx``（YOLO11s，34 类 + UNKNOWN，用于补 D-FINE 漏检的手牌框）。

识别流程（2026-12-18 调优，离线评测见 ``mahjong/vision_eval.py``）
-----------------------------------------------------------------
1. 整帧 D-FINE 以较低阈值（``DETECT_CONF``）检测，得到手牌候选与桌面牌候选；
   easydetect 默认 conf=0.5 会漏掉大量倾斜/偏小的桌面牌。
2. 本家手牌：合并 D-FINE 与 YOLO 的手牌候选框，剔除把相邻多张牌框成一张的“合并框”
   （宽高比超出 ``HAND_RATIO``）；同一张牌的多个候选框聚成一簇。
   首轮每簇用各候选框各裁 1 张（等比补边、上下扩 4%）送分类器、概率取平均；
   首轮置信度低于 ``HAND_TTA_CONF`` 的牌再用最高置信度框做 3 种裁剪 × 水平翻转共 6 张融合，
   平均概率最大的类即牌名（低于 ``HAND_CLS_MIN`` 时回退到检测模型牌名）。
3. 桌面可见牌：整帧低阈值候选 + 中央牌堆区域局部放大候选 → 非牌面过滤（面积上限
   ``TABLE_MAX_AREA_FRAC``、绿色牌背、必须有大片连通的米白牌面 ``TABLE_FACE_MIN``、
   不在本家手牌横带内）→ 去重（IoU / 中心落入对方框 / 同牌名近中心）→ 牌名复核
   （每个框按 stretch 拉伸裁剪做 0°/90°/180°/270° 四方向分类并投票；高置信度检测标签只在
   四方向一致且置信度 >= ``TABLE_CLS_STRONG`` 时才被改判）
   → 按画面区域粗分“我/下家/对家/上家”（只是猜测；“谁打的”由 ``table_memory`` 按轮转规则判定）。

能力与边界
----------
- 本家手牌（画面下方、正面朝向镜头）：可见时给出逐张牌名，支持副露后的 7/10/11 张等形态；
- 桌面可见牌：给出正面可见的牌（含倾斜牌），被手/牌墙完全遮挡的牌仍会漏检；
  挤在一起/斜放的牌仍可能认错牌名或漏检（2026-12-20 加入局部放大检测 + stretch 四方向投票后，
  真实帧上可检出的桌面牌与牌名正确率明显改善，但尚未做固定评测集的整体准确率评测）；
- 不做动作/回合追踪，“谁打出的”仍只是按画面坐标粗分，不是逐张出牌记录；
  暗牌推断在 ``hand_analysis`` 中按未见牌池做概率估计。
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

import numpy as np

from mahjong.label_calibration import calibrate as _calibrate_tile_label
from mahjong.label_calibration import remap_trusted_det as _remap_trusted_det
from mahjong.table_regions import MELD_ZONES

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
DETECTOR_MODEL = MODEL_DIR / "mahjong-detect-ed-s-640.onnx"
CLASSIFIER_MODEL = MODEL_DIR / "mahjong-cls-ed-s-224.onnx"
# 线性探针头模型（同一骨干 + 用 294 条标注重训的 fc 层，见 outputs/pkg_finetune/）：
# 本地存在时优先使用；环境变量 MAHJONG_CLS_MODEL 可强制指定任意分类器权重（离线实验用）
PROBE_CLASSIFIER_MODEL = MODEL_DIR / "mahjong-cls-ed-s-224-probe.onnx"
HAND_DETECTOR_MODEL = MODEL_DIR / "mahjong-yolo-s.onnx"

# ---------------------------------------------------------------- 识别参数
DETECT_CONF = 0.10            # D-FINE 输出阈值（默认 0.5 会漏掉大量桌面牌；0.10 + 后续过滤，评测配对 277→285）
HAND_ZONE_Y = 0.67            # 画面纵向超过该比例的区域视为本家手牌区
HAND_RATIO = (0.45, 1.08)     # 手牌单张宽高比；多张牌被框成一张时宽高比 > 1.1，直接剔除
HAND_MIN_CONF = 0.10          # 手牌候选框最低检测置信度（与 DETECT_CONF 一致放宽，候选聚类+分类复核兜底）
HAND_TTA_CONF = 0.30          # 手牌首轮分类置信度低于该值时，追加翻转/多裁剪融合
HAND_CLS_MIN = 0.05           # 手牌分类置信度低于该值时回退到检测模型牌名（兜底）
TABLE_MIN_CONF = 0.10         # 桌面牌最低检测置信度（0.10；漏检靠非牌面过滤/去重/分类投票兜底，桌面行 8.2→9.8/帧）
TABLE_TRUST_CONF = 0.90       # 桌面牌检测置信度达到该值视为高置信度检测标签（只在四方向强一致时才改判）
                              # R8 阈值 A/B（eval_acc_thresholds.py，单帧精确 GT 时刻）：0.65→0.90 后 40–100
                              # raw 0.887→0.8899 / 去噪 0.935→0.9412 / Top1 0.9714→0.9777，280–320 留出不变；
                              # 0.80 同 raw/去噪但 Top1 略低（0.9746），故取 0.90。
TABLE_CLS_ACCEPT = 0.55       # 2/4 方向一致时采用分类器牌名所需的最低最高置信度
TABLE_CLS_MIN = 0.30          # 3/4 及以上方向一致时采用分类器牌名所需的最低最高置信度
TABLE_CLS_STRONG = 0.80       # 覆盖高置信度检测标签所需的四方向一致置信度（实测 9万 0.97 可纠正 5万 0.69）
TABLE_CLS_ROTATIONS = (0, 90, 180)   # 桌面牌分类复核方向（动态实测 0/90/180 与四方向 Top1 0.948 vs 0.956，耗时省约 25%）
TABLE_CLS_CASCADE_CONF = 0.85  # 级联早停门槛：非 trusted 行前两方向同牌且高置信时跳过后续方向（默认关，A/B 验证）
TABLE_ROI = (0.27, 0.20, 0.80, 0.58)      # 桌面牌局部放大检测区域（画面比例 x1, y1, x2, y2）
# ---------------------------------------------------------------- 画面质量评估（Step 2）
QUALITY_SHARP_MIN = 40.0      # 裁片拉普拉斯方差低于该值视为模糊：只用于位置追踪，不作为牌名投票证据
                              # （labels_v3 GT 裁片 p1≈120；动态密片段 52–72s p1≈38，阈值只拦最模糊的约 1–2.5%）
QUALITY_BRIGHT_MIN = 35.0     # 裁片平均亮度过低（欠曝）同样不作为牌名证据
QUALITY_BRIGHT_MAX = 230.0    # 裁片平均亮度过高（过曝）
TABLE_NMS_IOU = 0.45          # 桌面牌去重 IoU 阈值
TABLE_SAME_LABEL_IOU = 0.30   # 同牌名重复框的 IoU 阈值（不同牌名只按 TABLE_NMS_IOU 合并，避免把挤在一起的相邻牌并掉）
HAND_BAND_OVERLAP = 0.20      # 手牌横带内与已识别手牌框的 IoU 低于此值 → 视为副露/漏检手牌，保留而不是按手牌丢弃
TABLE_MAX_AREA_FRAC = 0.012   # 桌面牌检测框面积上限（占整幅画面）：一张牌不可能这么大，超出的是骰子盘/整段牌墙
TABLE_FACE_MIN = 0.20         # 框内“连通的米白牌面”至少占多少比例：牌面必有大片浅色底，骰子盘/空桌垫/手没有
# 幽灵白板防护（withhold_ghost_white）：判成白板但检测置信度低且框内几乎无边框/刻字纹理 → 多为无纹理
# 白色侧壁/筹码/牌背被分类器认成白板。三缓存 A/B 选 det<0.40 & sharp<150：40–100 稠密/稀疏、280–320
# 的 GT 正确率 0 损失（0.7664/0.6638/0.8557 不变），非 GT 白板行 244→211、fp 396→372、账本幽灵白板 3→2。
TABLE_GHOST_WHITE_DET_CONF = 0.40
TABLE_GHOST_WHITE_SHARPNESS = 150.0
CLS_INPUT_SIZE = 224
CLS_BATCH_SIZE = 4            # 分类模型批量大小（实测 4 张/批吞吐最好）

# 手牌裁剪变体：(左右各裁掉的比例, 上下各外扩的比例)
HAND_CROP_VARIANTS = ((0.0, 0.0), (0.0, 0.04), (0.05, 0.04))
# 手牌漏检/合并框修复：按相邻牌等宽间距拆开合并框、补相邻牌之间的缺口
HAND_REPAIR_MIN_ROWS = 5       # 至少认出这么多张手牌才启用修复（避免开局/副露后误补）
HAND_OVERSIZE_SLACK = 0.08     # 手牌带上方多少画面高度内，被桌面牌 oversize 拒掉的框按手牌回收
HAND_OVERSIZE_MAX_W = 2.4      # 回收框宽度上限（× 手牌中位宽度），超过按牌墙/三张以上不救
HAND_SPLIT_RATIO = 1.55        # 框宽超过中位牌宽的这么多倍 → 可能是两张牌挤成一个框
HAND_SPLIT_MIN = 0.35          # 拆开后每个子框分类置信度至少达到此值才采用
HAND_GAP_MIN_RATIO = 1.60      # 相邻中心距超过正常间距的 1.6 倍 → 中间可能漏了一张
HAND_GAP_MAX_RATIO = 2.60      # 超过 2.6 倍说明不是单纯少一张，不补
HAND_GAP_MIN = 0.45            # 缺口补漏的分类置信度门槛（宁缺毋滥）
HAND_YOLO_SKIP_MIN = 10        # D-FINE 已给出这么多手牌候选时不再跑 YOLO 补充检测（省 ~170ms/帧；D-FINE 少时仍跑 YOLO 兜底）

_YOLO_NAMES: list[str] = []
for _r in range(1, 8):
    _YOLO_NAMES += [f"{_r}m", f"{_r}p", f"{_r}s", f"{_r}z"]
_YOLO_NAMES += ["8m", "8p", "8s", "9m", "9p", "9s", "UNKNOWN"]
_YOLO_Z = {"1z": "东风", "2z": "南风", "3z": "西风", "4z": "北风",
           "5z": "红中", "6z": "发财", "7z": "白板"}


def _yolo_name_to_tile(name: str) -> Optional[str]:
    if name in _YOLO_Z:
        return _YOLO_Z[name]
    if len(name) == 2 and name[0] in "123456789" and name[1] in "mps":
        suit = {"m": "万", "p": "筒", "s": "条"}[name[1]]
        return f"{name[0]}{suit}"
    return None


# 模型 34 类 → 项目标准牌名
_CLASS_TO_TILE: dict[str, str] = {}
for _i in range(1, 10):
    _CLASS_TO_TILE[f"Bamboo {_i}"] = f"{_i}条"
    _CLASS_TO_TILE[f"Character {_i}"] = f"{_i}万"
    _CLASS_TO_TILE[f"Circle {_i}"] = f"{_i}筒"
_CLASS_TO_TILE.update({
    "East": "东风",
    "South": "南风",
    "West": "西风",
    "North": "北风",
    "Red": "红中",
    "Green": "发财",
    "White": "白板",
})

# 分类模型输出 34 维的固定顺序（来自模型元数据 easydetect.names）
CLS_ORDER = (
    [f"Bamboo {i}" for i in range(1, 10)]
    + [f"Character {i}" for i in range(1, 10)]
    + [f"Circle {i}" for i in range(1, 10)]
    + ["East", "Green", "North", "Red", "South", "West", "White"]
)

ZONE_LABELS = ("我", "下家", "对家", "上家")


def class_to_tile(name: str) -> Optional[str]:
    return _CLASS_TO_TILE.get(str(name))


# P2 校准用的类别顺序（牌名），与 CLS_ORDER / 34 维概率一一对应
_TILE_CLASSES = [class_to_tile(c) or "" for c in CLS_ORDER]


def _top3_probs(
    probs: Any, allowed: Optional[set[str]] = None, k: int = 3
) -> list[dict[str, Any]]:
    """34 维分类概率 → Top-k 牌名 ``[{"tile": ..., "p": ...}]``（诊断用，不参与判定）。"""
    try:
        arr = np.asarray(probs, dtype=np.float32).reshape(-1)
    except Exception:
        return []
    if arr.size == 0:
        return []
    order = np.argsort(-arr)
    out: list[dict[str, Any]] = []
    for idx in order:
        i = int(idx)
        if i < 0 or i >= len(CLS_ORDER):
            continue
        tile = class_to_tile(CLS_ORDER[i])
        if not tile:
            continue
        if allowed is not None and tile not in allowed:
            continue
        out.append({"tile": tile, "p": round(float(arr[i]), 3)})
        if len(out) >= max(1, int(k)):
            break
    return out


def zone_of_box(cx: float, cy: float, width: int, height: int) -> str:
    """按画面位置粗略判断牌属于哪个区域（不是精确的玩家归属）。"""
    nx = cx / max(1.0, float(width))
    ny = cy / max(1.0, float(height))
    if ny >= HAND_ZONE_Y:
        return "hand"
    if ny >= 0.50 and 0.28 <= nx <= 0.82:
        return "我"
    if nx < 0.30:
        return "上家"
    if nx > 0.70:
        return "下家"
    if ny < 0.48:
        return "对家"
    return "对家" if ny < 0.54 else "我"


# ---------------------------------------------------------------------------
# 裁剪 / 预处理
# ---------------------------------------------------------------------------
def _crop_region(
    frame: np.ndarray,
    box: Sequence[float],
    trim_x: float = 0.0,
    pad_y: float = 0.0,
    rot_k: int = 0,
) -> Optional[np.ndarray]:
    """按框裁剪牌面：``trim_x`` 左右各收进的比例，``pad_y`` 上下各外扩的比例。"""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx1 = max(0, int(round(x1 + bw * trim_x)))
    cx2 = min(w, int(round(x2 - bw * trim_x)))
    cy1 = max(0, int(round(y1 - bh * pad_y)))
    cy2 = min(h, int(round(y2 + bh * pad_y)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    if rot_k % 4:
        crop = np.rot90(crop, rot_k).copy()
    return crop


def _to_cls_tensor(crop: np.ndarray, mode: str = "letter", size: int = CLS_INPUT_SIZE) -> np.ndarray:
    """把 BGR 裁剪图转成分类模型输入（CHW，[-1, 1]）。

    ``letter`` 保持长宽比、四周补灰边（不把竖长的牌压扁）；``stretch`` 直接拉伸到正方形。
    """
    ch, cw = crop.shape[:2]
    if mode == "stretch":
        img = cv2.resize(crop, (size, size))
    else:
        r = min(size / max(1, ch), size / max(1, cw))
        nh, nw = max(1, int(round(ch * r))), max(1, int(round(cw * r)))
        img = np.full((size, size, 3), 114, dtype=np.uint8)
        top, left = (size - nh) // 2, (size - nw) // 2
        img[top:top + nh, left:left + nw] = cv2.resize(crop, (nw, nh))
    rgb = img[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
    return np.transpose(rgb, (2, 0, 1))


class _ThreadMutedStdout:
    """只静音“当前线程”的 stdout 代理。

    ``contextlib.redirect_stdout`` 换的是整个进程的 ``sys.stdout``：识别线程每次推理的那零点几秒里，
    别的线程（HTTP 接口、日志、测试）的输出会被一起吞掉。这里按线程记一个静音标记，别的线程照常输出。
    """

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._local = threading.local()

    def set_muted(self, muted: bool) -> None:
        self._local.muted = bool(muted)

    def _muted(self) -> bool:
        return bool(getattr(self._local, "muted", False))

    def write(self, s: str) -> int:
        if self._muted():
            return len(s)
        return self._stream.write(s)

    def flush(self) -> None:
        if not self._muted():
            self._stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


_MUTED_STDOUT_INSTALLED = False


def install_thread_muted_stdout() -> None:
    """给 ``sys.stdout`` 套上按线程静音的代理（服务进程启动识别线程前调用一次）。"""
    global _MUTED_STDOUT_INSTALLED
    stream = sys.stdout
    if stream is None or isinstance(stream, _ThreadMutedStdout):
        return
    _MUTED_STDOUT_INSTALLED = True
    sys.stdout = _ThreadMutedStdout(stream)


@contextlib.contextmanager
def _muted_stdout() -> Iterator[None]:
    """跑推理时不出进度行。只静音当前线程；stdout 被别的框架接管时宁可不静音，也不整进程吞输出。"""
    stream = sys.stdout
    if isinstance(stream, _ThreadMutedStdout):
        stream.set_muted(True)
        try:
            yield
        finally:
            stream.set_muted(False)
    elif _MUTED_STDOUT_INSTALLED:
        yield
    else:
        # 单线程入口（Streamlit 页面、命令行工具）：整进程静音没有副作用
        with contextlib.redirect_stdout(io.StringIO()):
            yield


def default_classifier_path() -> Path:
    """分类器权重选择：环境变量 MAHJONG_CLS_MODEL > 本地探针头模型 > 原版模型。"""
    env = str(os.environ.get("MAHJONG_CLS_MODEL") or "").strip()
    if env:
        return Path(env)
    if PROBE_CLASSIFIER_MODEL.exists():
        return PROBE_CLASSIFIER_MODEL
    return CLASSIFIER_MODEL


def is_ghost_white_row(
    row: Mapping[str, Any],
    *,
    det_conf_max: float = TABLE_GHOST_WHITE_DET_CONF,
    sharpness_max: float = TABLE_GHOST_WHITE_SHARPNESS,
) -> bool:
    """是否为“幽灵白板”候选行：判白板 + 检测置信度低 + 框内几乎无纹理。

    依据（缓存 40–100 稠密 201 帧）：非 GT 白板行 204 个中命中 48 个（多为白色侧壁/筹码/牌背误认），
    GT 白板正确项 0 误伤；280–320 非 GT 白板 12 个命中 6 个、GT 白板 0 个。
    """
    if str(row.get("tile") or "") != "白板":
        return False
    dc = float(row.get("det_conf") if row.get("det_conf") is not None else (row.get("conf") or 0.0))
    sharp = float(row.get("sharpness") or 0.0)
    return dc < float(det_conf_max) and sharp < float(sharpness_max)


def withhold_ghost_white_rows(
    rows: list[dict[str, Any]],
    *,
    det_conf_max: float = TABLE_GHOST_WHITE_DET_CONF,
    sharpness_max: float = TABLE_GHOST_WHITE_SHARPNESS,
    reason: str = "low_conf_low_texture_white",
) -> int:
    """原地把幽灵白板行的牌名改成 ``'?'``（位置框保留给跟踪保活，原判名记 ``candidate_tile``）。

    返回改写的行数。调用方需自行重排行顺序（conf 可能不变，但 tile 变了）。
    """
    n = 0
    for r in rows:
        if is_ghost_white_row(r, det_conf_max=det_conf_max, sharpness_max=sharpness_max):
            r["candidate_tile"] = "白板"
            r["withhold_reason"] = reason
            r["tile"] = "?"
            r["vis_state"] = "side"
            r["readable"] = False
            r["cls_top3"] = list(r.get("class_top3") or [])
            n += 1
    return n


def _register_cuda_dll_dirs() -> None:
    """把 pip 装的 nvidia-*-cu12 运行库目录注册进 DLL 搜索路径（Windows）。

    onnxruntime-gpu 的 CUDA provider 在创建 session 时才加载 cudnn/cublas DLL，
    必须在建 session 之前注册，否则报 "cublasLt64_12.dll is missing"。
    """
    import os as _os
    import site as _site
    from pathlib import Path as _Path

    dirs = []
    for getter in ("getsitepackages", "getusersitepackages"):
        fn = getattr(_site, getter, None)
        if not callable(fn):
            continue
        try:
            bases = fn() if getter == "getsitepackages" else [fn()]
        except Exception:
            continue
        for base in bases:
            nv = _Path(base) / "nvidia"
            if not nv.exists():
                continue
            for sub in nv.iterdir():
                b = sub / "bin"
                if b.exists():
                    dirs.append(str(b))
    for d in dirs:
        try:
            _os.add_dll_directory(d)
        except Exception:
            pass
        if d not in _os.environ.get("PATH", ""):
            _os.environ["PATH"] = d + _os.pathsep + _os.environ.get("PATH", "")


def _ort_providers() -> list[str]:
    """ONNX Runtime 执行提供程序：优先 CUDA，否则 CPU。

    说明：
    - 检测器（D-FINE）必须走 CUDA；DirectML 上 GridSample 数值错误（框宽高符号翻转、分数塌陷），不可用。
    - 环境变量 MAHJONG_ORT_EP=cpu 可强制回退 CPU（排查/对照用）。
    """
    import os as _os
    if str(_os.environ.get("MAHJONG_ORT_EP", "auto")).strip().lower() == "cpu":
        return ["CPUExecutionProvider"]
    try:
        _register_cuda_dll_dirs()
        import onnxruntime as _ort
        if "CUDAExecutionProvider" in _ort.get_available_providers():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    return ["CPUExecutionProvider"]


def _perc_fast1_gate() -> bool:
    """C2 候选：收紧 fast 帧单方向分类复核的覆盖条件（默认关，MAHJONG_PERC_FAST1_GATE=1 开）。"""
    return str(os.environ.get("MAHJONG_PERC_FAST1_GATE", "0")).strip().lower() not in ("0", "false", "off", "no", "")


def _perc_fast1_accept(det_tile: str, cls_tile: str, cls_conf: float) -> bool:
    """单方向复核只有在「高置信且检测同向」或「极高置信」时才允许覆盖检测标签。"""
    c = float(cls_conf)
    if c >= 0.95:
        return True
    return c >= 0.85 and str(det_tile or "") == str(cls_tile or "")


def _perc_rot4_gate() -> bool:
    """C2 候选：只对 0/90/180 投票不稳的非 trusted 行补 270 方向（默认关，MAHJONG_PERC_ROT4_GATE=1 开）。"""
    return str(os.environ.get("MAHJONG_PERC_ROT4_GATE", "0")).strip().lower() not in ("0", "false", "off", "no", "")


def _perc_rot4_needed(row: Mapping[str, Any], chunk: Sequence[np.ndarray], allowed: set[str]) -> bool:
    """三方向投票不稳（不足 3 票一致或最高置信 <0.85）且非高置信检测标签 → 补 270 方向。"""
    if len(chunk) != 3:
        return False
    det_c = float(row.get("det_conf") if row.get("det_conf") is not None else (row.get("conf") or 0.0))
    if det_c >= TABLE_TRUST_CONF:
        return False
    tiles = []
    for p in chunk:
        t = class_to_tile(CLS_ORDER[int(np.argmax(p))])
        if t in allowed:
            tiles.append(t)
    if len(tiles) != 3:
        return True
    top_tile, votes = Counter(tiles).most_common(1)[0]
    best_conf = max(float(p[int(np.argmax(p))]) for p in chunk
                    if class_to_tile(CLS_ORDER[int(np.argmax(p))]) == top_tile)
    return votes < 3 or best_conf < 0.85


def _tile_gate_enabled() -> bool:
    """开放集"是否牌面"门是否启用（默认关，MAHJONG_TILE_GATE=1 开），且模型可用。"""
    try:
        from . import tile_gate
        return tile_gate.enabled() and tile_gate.load() is not None
    except Exception:
        return False


def _apply_tile_gate(rows: list[dict]) -> tuple[list[dict], int]:
    """用 tile_gate 过滤桌面候选行，返回 (保留行, 丢弃数)。模型缺失/异常 → 原样放行。"""
    try:
        from . import tile_gate
        model = tile_gate.load()
        if not model:
            return rows, 0
        return tile_gate.gate_rows(rows, model)
    except Exception:
        return rows, 0


def _white_fix_enabled() -> bool:
    """C_perc_r3 候选A：骰子盘/白色固定物被认成"白板"的抑制门。
    已通过双口径验收（稠密 P+4.3/R+0.6/Top1+3.4、稀疏 P+7.6/R+9.2/Top1+3.7、复现点白板FP消失且真西风保留），
    故默认开（MAHJONG_WHITE_FIX=0 可一键回退）。"""
    return str(os.environ.get("MAHJONG_WHITE_FIX", "1")).strip().lower() not in ("0", "false", "off", "no", "")


def _white_fixture_reject(rows: list[dict]) -> tuple[list[dict], int]:
    """丢弃"检测置信很低 + 牌面米白连通占比也低"的白板行——真白板牌面 face_score 中位数约 0.87，
    而骰子盘/白侧面误判白板 face_score 常 0.27~0.32、det_conf 0.12~0.19。阈值可用
    MAHJONG_WHITE_FIX_DET / MAHJONG_WHITE_FIX_FACE 覆盖。只针对白板，不动其它牌名。"""
    try:
        dt = float(os.environ.get("MAHJONG_WHITE_FIX_DET", "0.25") or 0.25)
        ft = float(os.environ.get("MAHJONG_WHITE_FIX_FACE", "0.40") or 0.40)
    except ValueError:
        dt, ft = 0.25, 0.40
    kept: list[dict] = []
    rej = 0
    for r in rows:
        is_white = str(r.get("tile") or "") == "白板" or str(r.get("cls_tile") or "") == "白板"
        if is_white:
            dc = float(r.get("det_conf") or 0.0)
            fs = float(r.get("face_score") or 0.0)
            if dc < dt and fs < ft:
                rej += 1
                continue
        kept.append(r)
    return kept, rej


def _hand_back_gate_enabled() -> bool:
    """手牌绿背门（默认开，MAHJONG_HAND_BACK_GATE=0 回退）：丢弃拍到绿色牌背的手牌行。"""
    return str(os.environ.get("MAHJONG_HAND_BACK_GATE", "1")).strip().lower() not in ("0", "false", "off", "no", "")


def _hand_back_reject(frame: Any, rows: list[dict]) -> tuple[list[dict], int]:
    """扣着的手牌露出绿色牌背时，闭集分类器会硬判成白板/2条等并给 0.99 置信度。

    实测：绿背手牌框绿色像素占比 0.41+，而真实牌面手牌框绿色占比都 <=0.045（默认阈值 0.2，裕度很大）。
    用纯 numpy 颜色比判断，不额外跑模型；只作用于手牌行。
    """
    if frame is None or not rows:
        return rows, 0
    try:
        thr = float(os.environ.get("MAHJONG_HAND_BACK_GREEN", "0.2") or 0.2)
    except ValueError:
        thr = 0.2
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    kept: list[dict] = []
    rej = 0
    for r in rows:
        b = r.get("box")
        if not b or len(b) < 4:
            kept.append(r)
            continue
        x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
        x2, y2 = min(fw, int(b[2])), min(fh, int(b[3]))
        if x2 <= x1 or y2 <= y1:
            kept.append(r)
            continue
        crop = frame[y1:y2, x1:x2]
        if crop is None or crop.size == 0 or crop.ndim != 3:
            kept.append(r)
            continue
        bch, g, rc = crop[:, :, 0].astype(np.float32), crop[:, :, 1].astype(np.float32), crop[:, :, 2].astype(np.float32)
        green_ratio = float(((g > rc * 1.25) & (g > bch * 1.15) & (g > 70)).mean())
        if green_ratio >= thr:
            rej += 1
            continue
        kept.append(r)
    return kept, rej


# C_perc_r4 候选B：风向牌（东南西北）在 fast 单方向复核里易被 0° 误判并首帧锁名 → 走多方向投票。
_WIND_TILES = frozenset({"东", "南", "西", "北", "东风", "南风", "西风", "北风"})


def _fast_wind_full_enabled() -> bool:
    """fast 帧风向牌是否走多方向复核（默认关，MAHJONG_FAST_WIND_FULL=1 开）。"""
    return str(os.environ.get("MAHJONG_FAST_WIND_FULL", "0")).strip().lower() not in ("0", "false", "off", "no", "")


def _partition_fast_rows(rows: list[dict], enabled: bool) -> tuple[list[dict], list[dict]]:
    """关闭时 → (空, 全部)（fast 路径行为与原来完全一致）；开启时按 det_tile 是否风向牌拆分。"""
    if not enabled:
        return [], list(rows)
    wind_ids = {id(r) for r in rows if str(r.get("det_tile") or "") in _WIND_TILES}
    wind = [r for r in rows if id(r) in wind_ids]
    other = [r for r in rows if id(r) not in wind_ids]
    return wind, other


def _split_merged_enabled() -> bool:
    """C_perc_r5 候选：挤牌重叠的合并宽框拆分（默认关，MAHJONG_SPLIT_MERGED=1 开）。"""
    return str(os.environ.get("MAHJONG_SPLIT_MERGED", "0")).strip().lower() not in ("0", "false", "off", "no", "")


def _roi_redetect_enabled() -> bool:
    """C_perc_r6 候选：桌面牌堆放大二次检测（默认关，MAHJONG_ROI_REDETECT=1 开）。"""
    return str(os.environ.get("MAHJONG_ROI_REDETECT", "0")).strip().lower() not in ("0", "false", "off", "no", "")


def _roi_redetect_cfg() -> tuple[float, float, int, int]:
    """返回 (放大倍数, 二次检测最低置信, 触发所需候选框数, 横向分块数)。"""
    try:
        scale = max(1.0, min(2.5, float(os.environ.get("MAHJONG_ROI_REDETECT_SCALE", "1.5") or 1.5)))
        conf = max(0.10, min(0.90, float(os.environ.get("MAHJONG_ROI_REDETECT_CONF", "0.25") or 0.25)))
        min_dets = max(0, int(os.environ.get("MAHJONG_ROI_REDETECT_MIN_DETS", "6") or 6))
        parts = max(1, min(4, int(os.environ.get("MAHJONG_ROI_REDETECT_PARTS", "2") or 2)))
    except ValueError:
        return 1.5, 0.25, 6, 2
    return scale, conf, min_dets, parts


def _roi_redetect_subboxes(
    roi: tuple[int, int, int, int], parts: int, overlap: float = 0.15
) -> list[tuple[int, int, int, int]]:
    """把桌面 ROI 横向切成带重叠的 `parts` 个子区，使检测框在牌堆区域的相对分辨率提高。"""
    x1, y1, x2, y2 = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
    rw = x2 - x1
    if parts <= 1 or rw <= 0:
        return [(x1, y1, x2, y2)]
    seg = rw / float(parts)
    pad = seg * overlap
    out = []
    for i in range(parts):
        sx1 = max(x1, int(round(x1 + i * seg - (pad if i > 0 else 0))))
        sx2 = min(x2, int(round(x1 + (i + 1) * seg + (pad if i < parts - 1 else 0))))
        if sx2 - sx1 >= 80:
            out.append((sx1, y1, sx2, y2))
    return out


class GlassesVision:
    """自动识别引擎：封装 ONNX 检测器与分类器（线程安全，懒加载）。"""

    def __init__(
        self,
        detector_path: str | Path = DETECTOR_MODEL,
        classifier_path: str | Path | None = None,
    ) -> None:
        self.detector_path = Path(detector_path)
        self.classifier_path = Path(classifier_path) if classifier_path else default_classifier_path()
        self._lock = threading.Lock()
        self._detector: Any = None
        self._classifier: Any = None
        self._hand_detector: Any = None
        self._ov_cls: Any = None
        self._ov_out: Any = None
        self._warmed = False
        self.load_error: Optional[str] = None
        self._meld_roi_count = 0   # Step 5A-R2：副露带 ROI 每 4 个 ROI 帧追加一次（下家/对家）

    @property
    def available(self) -> bool:
        return self.detector_path.exists() and self.classifier_path.exists() and cv2 is not None

    @property
    def warmed(self) -> bool:
        return self._warmed

    def _ensure_loaded(self) -> None:
        if self._detector is not None and self._classifier is not None:
            return
        if not self.available:
            raise RuntimeError(
                "自动识别模型文件缺失：请确认 models/ 下存在 "
                f"{self.detector_path.name} 与 {self.classifier_path.name}"
            )
        from easydetect import Detector  # 延迟导入
        import onnxruntime as ort

        self._detector = Detector(str(self.detector_path), verbose=False)
        self._classifier = ort.InferenceSession(
            str(self.classifier_path), providers=_ort_providers()
        )
        # 分类器默认再编译一份 OpenVINO CPU 版本（实测 88 张桌面牌 4 方向裁片 641ms → 344ms，
        # 输出与 ONNX Runtime 逐元素一致 maxdiff<1e-5）；OpenVINO 不可用/编译失败自动只用 ORT。
        # MAHJONG_CLS_BACKEND=onnx 可强制关闭 OpenVINO（排查/对照用）。
        self._ov_cls = None
        self._ov_out = None
        backend = str(os.environ.get("MAHJONG_CLS_BACKEND", "auto")).strip().lower()
        if backend != "onnx":
            try:
                import openvino as ov  # type: ignore
                core = ov.Core()
                model = core.read_model(str(self.classifier_path))
                compiled = core.compile_model(model, "CPU")
                self._ov_cls = compiled
                self._ov_out = compiled.output(0)
            except Exception:
                self._ov_cls = None
                self._ov_out = None
        if HAND_DETECTOR_MODEL.exists():
            self._hand_detector = ort.InferenceSession(
                str(HAND_DETECTOR_MODEL), providers=_ort_providers()
            )

    def warmup(self) -> bool:
        """预热模型（首次推理 ONNX 需要数秒），可在后台线程调用。"""
        if self._warmed:
            return True
        if not self.available:
            return False
        try:
            with self._lock:
                self._ensure_loaded()
                blank = np.zeros((640, 640, 3), dtype=np.uint8)
                with _muted_stdout():
                    self._detector(blank, conf=DETECT_CONF)
                if self._ov_cls is not None:
                    self._ov_cls(np.zeros((1, 3, 224, 224), dtype=np.float32))
                else:
                    self._classifier.run(None, {"image": np.zeros((1, 3, 224, 224), dtype=np.float32)})
                if self._hand_detector is not None:
                    self._hand_detector.run(
                        None, {"images": np.zeros((1, 3, 640, 640), dtype=np.float32)}
                    )
                self._warmed = True
            return True
        except Exception as exc:  # pragma: no cover - 取决于本机模型
            self.load_error = str(exc)
            return False

    # ------------------------------------------------------------------ 基础推理
    def _detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        self._ensure_loaded()
        with _muted_stdout():
            result = self._detector(frame, conf=DETECT_CONF)[0]
        dets: list[dict[str, Any]] = []
        for item in result.summary():
            box = item.get("box") or {}
            try:
                x1, y1, x2, y2 = float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])
            except (KeyError, TypeError, ValueError):
                continue
            tile = class_to_tile(str(item.get("name") or ""))
            if tile is None:
                continue
            dets.append({
                "tile": tile,
                "raw_name": str(item.get("name") or ""),
                "conf": float(item.get("confidence") or 0.0),
                "box": [x1, y1, x2, y2],
            })
        return dets

    def _detect_hand_yolo(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """用 YOLO 手牌模型补充检测画面下方的手牌（对完整手牌覆盖更好）。"""
        if self._hand_detector is None:
            return []
        h, w = frame.shape[:2]
        imgsz = 640
        r = min(imgsz / h, imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(frame, (nw, nh))
        x = np.transpose(canvas[:, :, ::-1].astype(np.float32) / 255.0, (2, 0, 1))[None].copy()
        out = self._hand_detector.run(None, {"images": x})[0][0]
        cx, cy, bw, bh = out[0].copy(), out[1].copy(), out[2].copy(), out[3].copy()
        scores = out[4:].T.copy()
        cls = scores.argmax(1)
        confs = scores.max(1)
        keep = confs > 0.25
        cx, cy, bw, bh, cls, confs = cx[keep], cy[keep], bw[keep], bh[keep], cls[keep], confs[keep]
        if len(cx) == 0:
            return []
        xywh = [[float((a - c / 2) / r), float((b - d / 2) / r), float(c / r), float(d / r)]
                for a, b, c, d in zip(cx, cy, bw, bh)]
        idxs = cv2.dnn.NMSBoxes(xywh, confs.tolist(), 0.25, 0.40)
        rows: list[dict[str, Any]] = []
        for i in (np.array(idxs).flatten() if len(idxs) else []):
            tile = _yolo_name_to_tile(_YOLO_NAMES[int(cls[i])])
            if tile is None:
                continue
            bx, by, bw_, bh_ = xywh[i]
            ccx, ccy = bx + bw_ / 2, by + bh_ / 2
            if ccy < HAND_ZONE_Y * h:
                continue
            if bw_ < 0.025 * w or bw_ > 0.18 * w or bh_ < 0.10 * h or bh_ > 0.25 * h:
                continue
            if not (HAND_RATIO[0] <= bw_ / max(1.0, bh_) <= HAND_RATIO[1] + 0.07):
                continue
            rows.append({
                "tile": tile,
                "raw_name": tile,
                "conf": float(confs[i]),
                "box": [float(bx), float(by), float(bx + bw_), float(by + bh_)],
                "src": "yolo",
            })
        return rows

    def _classify_tensors(self, tensors: Sequence[np.ndarray], batch_size: int = CLS_BATCH_SIZE) -> list[np.ndarray]:
        """对一批已预处理的分类输入（CHW，[-1, 1]）做推理，返回每张图的 34 维概率向量。"""
        if not tensors:
            return []
        self._ensure_loaded()
        out: list[np.ndarray] = []
        ov_cls = getattr(self, "_ov_cls", None)
        if ov_cls is not None:
            for start in range(0, len(tensors), batch_size):
                chunk = tensors[start:start + batch_size]
                batch = np.stack(chunk).astype(np.float32)
                res = ov_cls(batch)
                probs = np.asarray(res[self._ov_out], dtype=np.float32)
                out.extend(np.asarray(row, dtype=np.float32) for row in probs)
            return out
        for start in range(0, len(tensors), batch_size):
            chunk = tensors[start:start + batch_size]
            batch = np.stack(chunk).astype(np.float32)
            probs = self._classifier.run(None, {"image": batch})[0]
            out.extend(np.asarray(row, dtype=np.float32) for row in probs)
        return out

    def _classify_probs(
        self, crops: Sequence[np.ndarray], mode: str = "letter", batch_size: int = CLS_BATCH_SIZE
    ) -> list[np.ndarray]:
        """对一批 BGR 裁剪图做单张分类，返回每张图的 34 维概率向量。"""
        if not crops:
            return []
        return self._classify_tensors([_to_cls_tensor(c, mode=mode) for c in crops], batch_size)

    def embed_crop(
        self, crop: np.ndarray, rotations: Sequence[int] = (0, 90, 180, 270)
    ) -> Optional[np.ndarray]:
        """分类模型的概率特征（34 维）：多方向平均后 L2 归一化，用于“按我教过的样本”相似度比对。

        实测同一张牌跨帧余弦相似度 0.95~1.0，不同牌平均 0.09（95 分位 0.27），比旧的 40×40 灰度模板
        稳定得多；旋转平均让斜着放的桌面牌也能和教过的样本对上。
        """
        if crop is None or getattr(crop, "size", 0) == 0:
            return None
        variants = [crop]
        for deg in rotations:
            k = int(round(float(deg) / 90.0)) % 4
            if k:
                variants.append(np.ascontiguousarray(np.rot90(crop, k)))
        try:
            probs = self._classify_probs(variants)
        except Exception:
            return None
        if not probs:
            return None
        vec = np.mean(np.stack([np.asarray(p, dtype=np.float32) for p in probs]), axis=0)
        vec = np.maximum(vec, 1e-6)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return None
        return (vec / norm).astype(np.float32)

    def _classify_crops(self, frame: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[tuple[str, float]]:
        """对裁剪出的牌面做单张分类，返回 (raw_name, prob)；保留旧接口供外部/测试使用。"""
        crops: list[np.ndarray] = []
        for box in boxes:
            crop = _crop_region(frame, box, trim_x=0.06, pad_y=0.06)
            if crop is None:
                crop = np.zeros((224, 224, 3), dtype=np.uint8)
            crops.append(crop)
        res: list[tuple[str, float]] = []
        for probs in self._classify_probs(crops):
            idx = int(np.argmax(probs))
            res.append((CLS_ORDER[idx], float(probs[idx])))
        return res

    # ------------------------------------------------------------------ 手牌
    def _hand_candidates(
        self, frame: np.ndarray, dets: Sequence[Mapping[str, Any]], allowed: set[str]
    ) -> list[dict[str, Any]]:
        """汇总 D-FINE 与 YOLO 的手牌候选框（已剔除合并框与越界框）。"""
        h, w = frame.shape[:2]
        cands: list[dict[str, Any]] = []
        for d in dets:
            if d["tile"] not in allowed:
                continue
            x1, y1, x2, y2 = (float(v) for v in d["box"])
            bw, bh = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if cy < HAND_ZONE_Y * h:
                continue
            if bw < 0.025 * w or bw > 0.18 * w or bh < 0.10 * h or bh > 0.25 * h:
                continue
            if not (HAND_RATIO[0] <= bw / max(1.0, bh) <= HAND_RATIO[1]):
                continue
            if float(d.get("conf") or 0.0) < HAND_MIN_CONF:
                continue
            cands.append({**d, "src": "det"})
        if len(cands) >= HAND_YOLO_SKIP_MIN:
            # D-FINE 已经覆盖整排手牌（实测多数帧识别结果与叠加 YOLO 完全一致）：不再跑 YOLO（~170ms）。
            # 只有 D-FINE 手牌候选不足（被手挡/只认出几张）时才用 YOLO 补充检测兜底。
            return cands
        for d in self._detect_hand_yolo(frame):
            if d["tile"] in allowed:
                cands.append(d)
        return cands

    @staticmethod
    def _cluster_candidates(cands: Sequence[Mapping[str, Any]]) -> list[list[dict[str, Any]]]:
        """把指向同一张牌的多个候选框（不同模型/锚点）聚成一簇。"""
        clusters: list[list[dict[str, Any]]] = []
        for c in sorted(cands, key=lambda r: -float(r.get("conf") or 0.0)):
            for cl in clusters:
                if _same_tile(c["box"], cl[0]["box"]):
                    cl.append(dict(c))
                    break
            else:
                clusters.append([dict(c)])
        return clusters

    @staticmethod
    def _hand_stage1_tensors(frame: np.ndarray, cluster: Sequence[Mapping[str, Any]]) -> list[np.ndarray]:
        """手牌首轮：簇内每个候选框裁 1 张（等比补边、上下扩 4%）。"""
        tensors: list[np.ndarray] = []
        for cand in cluster:
            crop = _crop_region(frame, cand["box"], trim_x=0.0, pad_y=0.04)
            if crop is not None:
                tensors.append(_to_cls_tensor(crop, mode="letter"))
        return tensors

    @staticmethod
    def _hand_tta_tensors(frame: np.ndarray, cluster: Sequence[Mapping[str, Any]]) -> list[np.ndarray]:
        """手牌复核：最高置信度候选框 × 多种裁剪（含水平翻转），用于首轮置信度低的牌。"""
        best = max(cluster, key=lambda c: float(c.get("conf") or 0.0))
        tensors: list[np.ndarray] = []
        for trim_x, pad_y in HAND_CROP_VARIANTS:
            base = _crop_region(frame, best["box"], trim_x=trim_x, pad_y=pad_y)
            if base is None:
                continue
            tensors.append(_to_cls_tensor(base, mode="letter"))
            tensors.append(_to_cls_tensor(cv2.flip(base, 1), mode="letter"))
        return tensors

    @staticmethod
    def _table_crop_tensors(
        frame: np.ndarray, row: Mapping[str, Any], rotations: Sequence[int] = TABLE_CLS_ROTATIONS,
        use_perspective: bool = False,
    ) -> list[np.ndarray]:
        """桌面牌裁剪：收紧左右 6%、上下不补边，直接拉伸成正方形（stretch），按旋转角度裁多张。

        桌面牌框多为横长条（约 2:1）。实测 letterbox（等比缩到 224 后上下补灰边）会让牌面只占
        中间一条，分类器在真实牌堆上几乎全错（1条→9万、红中→白板）；stretch 后同一批牌框能稳定认对。

        ``use_perspective=True``（默认关）时先尝试透视四点校正后 warp 到正方形；四边形不可信回退原裁剪。
        """
        tensors: list[np.ndarray] = []
        if use_perspective:
            from .perspective_crop import crop_tensor_perspective

            ts, info = crop_tensor_perspective(
                frame, row["box"], rotations,
                fallback_fn=lambda f, b, rots: [
                    _to_cls_tensor(c, mode="stretch")
                    for r in rots
                    if (c := _crop_region(f, b, trim_x=0.06, pad_y=0.0, rot_k=int(r) // 90)) is not None
                ],
            )
            row["_persp_fallback"] = bool(info.get("fallback", True))
            if info.get("angle_deg") is not None and not info.get("fallback"):
                row["_persp_angle_deg"] = float(info["angle_deg"])
            return ts
        for rot in rotations:
            crop = _crop_region(frame, row["box"], trim_x=0.06, pad_y=0.0, rot_k=int(rot) // 90)
            if crop is not None:
                tensors.append(_to_cls_tensor(crop, mode="stretch"))
        return tensors

    # ------------------------------------------------------------------ 对外接口
    def analyze_frame(
        self,
        frame: np.ndarray,
        rules: Mapping[str, Any],
        fast: bool = False,
        known_boxes: Optional[Sequence[Sequence[float]]] = None,
        debug: bool = False,
        skip_hand: bool = False,
        hand_boxes_hint: Optional[Sequence[Sequence[float]]] = None,
        roi: Optional[bool] = None,
        cluster_duplicates: bool = False,
        table_detect_mode: str = "default",
        cls_cascade: bool = False,
        strict_readability: bool = False,
        use_perspective_crop: bool = False,
        withhold_plain_white: bool = False,
        withhold_ghost_white: bool = False,
    ) -> dict[str, Any]:
        """识别一帧：本家手牌 + 桌面可见牌（按区域）。

        ``fast=True`` 时跳过桌面牌的分类复核（只用检测标签），用于播放时识别线程跟不上、
        需要优先保证画面与结果新鲜的场景；手牌识别流程不受影响。

        ``known_boxes``：牌桌记忆里已锁定的牌框（当前帧坐标）。与这些框重合的桌面牌
        不再送分类复核（牌名/归属由记忆负责），只保留检测结果用于位置匹配，省分类耗时。

        ``skip_hand=True``：跳过本家手牌整条分支（YOLO 手牌检测 + 聚类 + 分类），返回空的
        ``hand``/``hand_tiles`` 且 ``hand_skipped=True``。只给“手牌已锁定”的快速帧用：
        手牌锁定后不再逐帧重认，省掉约 0.45s/帧（见 live_server 的 fast 帧）。
        ``hand_boxes_hint``：跳过手牌识别时，用上一帧手牌框（可经运动矩阵变换）继续做
        “手牌横带”过滤，避免手拿得高时手牌被当成桌面牌。

        ``debug=True``：识别诊断模式。对**所有**桌面牌候选都跑一次分类、记录分类 Top3 概率，
        并返回每个原始检测的 ``det_diag``（含被过滤掉的框及原因）。不改变任何识别结果，
        只在诊断开启时使用（关闭时不产生额外推理）。

        可选实验开关（默认全部关闭，保持默认行为不变）：
        - ``table_detect_mode="wide_once"``：桌面候选只用一次覆盖中央与四家副露带的宽 ROI 放大检测；
          当 ``skip_hand=True`` 且非 ``debug`` 时整帧 ``_detect`` 对手牌无用途，一并跳过（少跑一次 D-FINE）。
        - ``cls_cascade=True``：桌面分类级联早停（首跑 0/90 两方向，非 trusted 行同牌高置信直过，其余补 180°）。
        - ``use_perspective_crop=True``：桌面分类裁剪改用透视四点校正（失败回退普通 stretch）。
        - ``strict_readability=True``：``readable=False`` 的桌面行不放进主 ``table``，移入 ``table_withheld``。
        - ``withhold_plain_white=True``：判白板但拉普拉斯清晰度 <150（多为无纹理白色侧面）时把该行牌名改为 ``'?'``
          （位置框保留给跟踪保活，原判名记 ``candidate_tile``，``readable=False``、``vis_state='side'``）。
        - ``withhold_ghost_white=True``：幽灵白板防护。判白板且 ``det_conf < 0.40`` 且 ``sharpness < 150``
          （低检测置信 + 无纹理，典型为白色侧壁/筹码/牌背误认）时把该行牌名改为 ``'?'``
          （同样保留位置框、原判名记 ``candidate_tile``、``withhold_reason='low_conf_low_texture_white'``）。
        """
        from .rules import get_tile_spec

        spec = get_tile_spec(rules)
        allowed = set(spec.tiles)
        h, w = frame.shape[:2]
        tmode = str(table_detect_mode or "default")
        wide_once = tmode == "wide_once"
        roi_only = tmode == "roi_only"
        # skip_hand=True 时手牌候选/救援均不用整帧 dets；wide_once/roi_only 下桌面也不用整帧 → 整帧检测可跳过
        skip_full_detect = bool((wide_once or roi_only) and skip_hand and not debug)
        if skip_full_detect:
            dets = []
        else:
            with self._lock:
                dets = self._detect(frame)
            dets = [d for d in dets if d["tile"] in allowed]

        # 1) 本家手牌：候选框聚类 → 分类（低置信度追加翻转/多裁剪复核）→ 按从左到右排序
        #    skip_hand：手牌已锁定，跳过整条手牌分支（连 YOLO 手牌检测也不跑）
        clusters = [] if skip_hand else self._cluster_candidates(
            self._hand_candidates(frame, dets, allowed)
        )
        clusters.sort(key=lambda cl: -max(float(c.get("conf") or 0.0) for c in cl))
        clusters = clusters[:14]
        clusters.sort(key=lambda cl: min(float(c["box"][0]) for c in cl))

        stage1_tensors: list[np.ndarray] = []
        stage1_spans: list[tuple[int, int]] = []
        for cl in clusters:
            ts = self._hand_stage1_tensors(frame, cl)
            stage1_spans.append((len(stage1_tensors), len(stage1_tensors) + len(ts)))
            stage1_tensors.extend(ts)
        stage1_probs = self._classify_tensors(stage1_tensors)
        cluster_probs: list[Optional[np.ndarray]] = []
        for start, end in stage1_spans:
            chunk = stage1_probs[start:end]
            cluster_probs.append(np.mean(np.stack(chunk), axis=0) if chunk else None)

        tta_tensors: list[np.ndarray] = []
        tta_spans: list[tuple[int, int, int]] = []
        for i, cl in enumerate(clusters):
            probs = cluster_probs[i]
            if probs is not None and float(probs.max()) >= HAND_TTA_CONF:
                continue
            ts = self._hand_tta_tensors(frame, cl)
            tta_spans.append((i, len(tta_tensors), len(tta_tensors) + len(ts)))
            tta_tensors.extend(ts)
        if tta_tensors:
            tta_probs = self._classify_tensors(tta_tensors)
            for i, start, end in tta_spans:
                chunk = tta_probs[start:end]
                if chunk:
                    cluster_probs[i] = np.mean(np.stack(chunk), axis=0)

        hand_rows: list[dict[str, Any]] = []
        for cl, probs in zip(clusters, cluster_probs):
            best = max(cl, key=lambda c: float(c.get("conf") or 0.0))
            if probs is None:
                tile, conf = str(best["tile"]), float(best.get("conf") or 0.0)
            else:
                idx = int(np.argmax(probs))
                conf = float(probs[idx])
                tile = class_to_tile(CLS_ORDER[idx]) or str(best["tile"])
                if conf < HAND_CLS_MIN:
                    tile, conf = str(best["tile"]), float(best.get("conf") or 0.0)
            if tile not in allowed:
                continue
            # 用簇内检测框的并集作为展示框（YOLO 框可能偏紧、D-FINE 框可能偏松）
            xs1 = min(float(c["box"][0]) for c in cl)
            ys1 = min(float(c["box"][1]) for c in cl)
            xs2 = max(float(c["box"][2]) for c in cl)
            ys2 = max(float(c["box"][3]) for c in cl)
            hand_rows.append({
                "tile": tile,
                "conf": round(float(conf), 3),
                "box": [round(xs1, 1), round(ys1, 1), round(xs2, 1), round(ys2, 1)],
            })
        hand_rows.sort(key=lambda r: r["box"][0])
        # 手牌绿背门（默认开 MAHJONG_HAND_BACK_GATE=1）：扣着的手牌露出绿背被误分类成白板等，直接丢行
        if _hand_back_gate_enabled():
            hand_rows, _hb_rej = _hand_back_reject(frame, hand_rows)
        # 按相邻牌等宽间距拆开合并框、检查缺口补漏检（只在高置信度时补，补不到就保持原样）
        hand_rows, repaired = ([], 0) if skip_hand else self._repair_hand_rows(frame, hand_rows, allowed)
        hand_rows.sort(key=lambda r: r["box"][0])
        # 1b) 手牌带上方被当桌面牌 oversize 拒掉的手牌/手牌合并框回收（实测 f0061 5条、f0064 5条+白板）：
        #     手拿高时手牌中心会高过 HAND_ZONE_Y，进不了手牌候选，又被桌面牌面积上限拒掉。
        late_rows, rescued_ids = ([], set()) if skip_hand else self._rescue_hand_oversize(
            frame, dets, hand_rows, allowed
        )
        if late_rows:
            hand_rows = sorted(hand_rows + late_rows, key=lambda r: r["box"][0])
            repaired += len(late_rows)
        # 绿背门复查（关键）：_repair_hand_rows 的缺口补漏/拆框与 oversize 回收都在前置门之后追加行，
        # 实测绿背期会在补漏阶段重新补出 2 个绿背框并标成白板（repaired=True，绿占比 0.43）。最终输出前必须再过一遍。
        if _hand_back_gate_enabled():
            hand_rows, _hb_rej2 = _hand_back_reject(frame, hand_rows)
        hand_tiles = [r["tile"] for r in hand_rows]

        # skip_hand：手牌框用上一帧的提示框（已按运动变换）继续做横带过滤，只用于过滤、不输出
        band_src: list[Any] = hand_rows
        if skip_hand:
            band_src = [
                {"box": [float(v) for v in b[:4]]}
                for b in (hand_boxes_hint or ())
                if b is not None and len(b) >= 4
            ]

        # 2) 桌面可见牌（手牌区域之外）：整帧候选 + 中央区域局部放大候选 → 非牌面过滤 → 去重 → 分类复核
        table_rows: list[dict[str, Any]] = []
        rejected = {"oversize": 0, "back": 0, "face": 0, "hand": 0}
        debug_dets: dict[int, dict[str, str]] = {}   # 仅诊断模式：det_id → 处理结果
        # 本家手牌在画面里实际占的横带：手拿高/拿低时界线上移，手牌会被当成桌面牌
        hand_band = _hand_band(band_src)
        # 桌面牌候选：整帧检测 + 中央牌堆区域的局部放大检测。
        # 整帧检测输入被缩到 640 宽，牌堆里每张牌只剩 ~35×20 像素，斜着挤在一起的牌经常被框成
        # 两三张一张的大框或直接漏检；把中央区域裁出来放大再检测一次，同样的模型能多检出 1 倍以上
        # 的单张框。局部检测只在真实模型加载后、且不是 fast 模式时做（fast 模式优先保证画面新鲜）。
        table_dets: list[dict[str, Any]] = []
        use_roi = (not fast) if roi is None else bool(roi)
        if wide_once:
            # 桌面候选只来自单次宽桌 ROI（覆盖中央 + 上/下/对/我副露带），不再混入整帧桌面小框
            wroi = _wide_table_roi_box(w, h, hand_band)
            if wroi is not None and getattr(self, "_detector", None) is not None:
                rx1, ry1, rx2, ry2 = wroi
                with self._lock:
                    w_dets = self._detect(frame[ry1:ry2, rx1:rx2])
                for i, d in enumerate(w_dets):
                    if str(d["tile"]) not in allowed:
                        continue
                    bx = d["box"]
                    table_dets.append({
                        "tile": d["tile"], "raw_name": d.get("raw_name", ""),
                        "conf": float(d["conf"]),
                        "box": [bx[0] + rx1, bx[1] + ry1, bx[2] + rx1, bx[3] + ry1],
                        "_det_id": i, "_roi": True,
                    })
        elif not roi_only:
            for i, d in enumerate(dets):
                dd = dict(d)
                dd["_det_id"] = i
                dd["_roi"] = False
                table_dets.append(dd)
        # ``roi=False``：跳过中央牌堆局部放大检测（约 200ms/帧），仍保留桌面牌分类复核；
        # 在线调度隔帧开启（见 live_server），兼顾召回与帧率。缺省 None = 旧行为（非 fast 才做 ROI）。
        if (not wide_once) and use_roi and getattr(self, "_detector", None) is not None:
            roi = _table_roi_box(w, h, hand_band)
            if roi is not None:
                rx1, ry1, rx2, ry2 = roi
                with self._lock:
                    roi_dets = self._detect(frame[ry1:ry2, rx1:rx2])
                next_id = len(table_dets)
                for d in roi_dets:
                    bx = d["box"]
                    table_dets.append({
                        "tile": d["tile"],
                        "raw_name": d.get("raw_name", ""),
                        "conf": float(d["conf"]),
                        "box": [bx[0] + rx1, bx[1] + ry1, bx[2] + rx1, bx[3] + ry1],
                        "_det_id": next_id,
                        "_roi": True,
                    })
                    next_id += 1
                # Step 5A-R2：副露带 ROI（下家/对家）。副露带召回仅 81.3%，中心牌堆 ROI 覆盖不到；
                # 每 4 个 ROI 帧追加一次（控制 ~2 次额外裁切的摊销成本），MAHJONG_MELD_ROI=0 回退。
                if _meld_roi_enabled():
                    self._meld_roi_count += 1
                    if self._meld_roi_count % 4 == 0:
                        for mb in _meld_roi_boxes(w, h):
                            mx1, my1, mx2, my2 = mb
                            with self._lock:
                                meld_dets = self._detect(frame[my1:my2, mx1:mx2])
                            for d in meld_dets:
                                bx = d["box"]
                                table_dets.append({
                                    "tile": d["tile"],
                                    "raw_name": d.get("raw_name", ""),
                                    "conf": float(d["conf"]),
                                    "box": [bx[0] + mx1, bx[1] + my1, bx[2] + mx1, bx[3] + my1],
                                    "_det_id": next_id,
                                    "_roi": True,
                                })
                                next_id += 1
        # C_perc_r6 候选：挤牌重叠漏检（框偏移/漏框）的检测输入侧补救——对桌面牌堆 ROI 做
        # 横向分块 + 放大二次检测，提高稠密牌区在检测器 640 输入中的相对分辨率。默认关，
        # 关闭时零额外调用、零字典键变化；触发需当前帧候选数达到拥挤门限，避免空桌增耗时/增 FP。
        if _roi_redetect_enabled() and not fast and getattr(self, "_detector", None) is not None:
            _scale, _conf, _min_dets, _parts = _roi_redetect_cfg()
            _rroi = _wide_table_roi_box(w, h, hand_band) or _table_roi_box(w, h, hand_band)
            if _rroi is not None and len(table_dets) >= _min_dets:
                _next = len(table_dets)
                for _sx1, _sy1, _sx2, _sy2 in _roi_redetect_subboxes(_rroi, _parts):
                    _crop = frame[_sy1:_sy2, _sx1:_sx2]
                    if _crop.size == 0:
                        continue
                    if _scale != 1.0:
                        _crop = cv2.resize(_crop, None, fx=_scale, fy=_scale, interpolation=cv2.INTER_LINEAR)
                    with self._lock:
                        _sub_dets = self._detect(_crop)
                    for d in _sub_dets:
                        if float(d.get("conf") or 0.0) < _conf:
                            continue
                        bx = d["box"]
                        table_dets.append({
                            "tile": d["tile"],
                            "raw_name": d.get("raw_name", ""),
                            "conf": float(d["conf"]),
                            "box": [bx[0] / _scale + _sx1, bx[1] / _scale + _sy1,
                                    bx[2] / _scale + _sx1, bx[3] / _scale + _sy1],
                            "_det_id": _next,
                            "_roi": True,
                            "_roi2": True,
                        })
                        _next += 1
        rescued_boxes = (
            [dets[k]["box"] for k in range(len(dets)) if k in rescued_ids]
            if rescued_ids and (wide_once or roi_only) and not skip_hand else []
        )
        for d in table_dets:
            det_i = int(d["_det_id"])
            is_rescued = (det_i in rescued_ids) if not (wide_once or roi_only) else any(
                _iou(d["box"], rb) > 0.5 for rb in rescued_boxes
            )
            if is_rescued:
                if debug:
                    debug_dets[det_i] = {"status": "hand", "reject_reason": "oversize_hand_rescued"}
                continue
            x1, y1, x2, y2 = d["box"]
            bw, bh = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            zone = zone_of_box(cx, cy, w, h)
            if zone == "hand":
                if debug:
                    debug_dets[det_i] = {"status": "hand", "reject_reason": "hand_zone"}
                continue
            if _in_hand_band(d["box"], hand_band):
                # 与已识别手牌框几乎不重叠的检测，多半是摆在手牌前的副露（碰/吃/杠）或漏检的手牌；
                # 不能整条横带一刀切（实测 f0302/f0303 的碰 2万×3、3/4/5条 都被 hand_band 丢掉了）。
                if _hand_band_overlap(d["box"], band_src) >= HAND_BAND_OVERLAP:
                    rejected["hand"] += 1
                    if debug:
                        debug_dets[det_i] = {"status": "rejected", "reject_reason": "hand_band"}
                    continue
            if float(d["conf"]) < TABLE_MIN_CONF:
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "low_conf"}
                continue
            if bw < 0.02 * w or bh < 0.015 * h or bw > 0.30 * w:
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "size"}
                continue
            # 一张牌的框不可能占到画面 1.2% 以上：桌面中央骰子盘常被整体框成“一张牌”（实测 388×188，
            # 是真牌的 3 倍），这种大框还会在跟踪时把旁边的真牌检测吸走
            if bw * bh > TABLE_MAX_AREA_FRAC * w * h:
                rejected["oversize"] += 1
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "oversize"}
                continue
            if _looks_like_tile_back(frame, d["box"]):
                rejected["back"] += 1
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "tile_back"}
                continue
            # Step R6（方案B-2/3）：桌面中央“宽扁夹具”门——骰子盘常被框成局部大框
            # （实测 [790,364,972,433] 宽高比2.64，中心(0.46,0.37)）被分类器读成 1筒0.908，
            # 开局就污染牌池。真麻将牌宽高比 <2（立牌更高）；中心椭圆内宽高比>=2.2 的框判为夹具。
            # 注意：阈值为经验值（骰子盘宽高比临界在 2.4~2.6），误杀率待 Phase A 可见性数据集标定；
            # 默认关（=0）：R8 实测该门在 280–320s 把中央横放的真牌（宽高比>2.2）当夹具拒掉，
            # 桌面行 16→12、配对召回 0.84→0.46；需要时 MAHJONG_FIXTURE_GATE=1 手动开启。
            if str(os.environ.get("MAHJONG_FIXTURE_GATE", "0")).strip().lower() not in ("0", "false", "off", "no", ""):
                _cxn = ((x1 + x2) / 2.0) / float(w)
                _cyn = ((y1 + y2) / 2.0) / float(h)
                if bw >= 2.2 * bh and abs(_cxn - 0.46) <= 0.12 and abs(_cyn - 0.37) <= 0.10:
                    rejected["fixture"] = rejected.get("fixture", 0) + 1
                    if debug:
                        debug_dets[det_i] = {"status": "rejected", "reject_reason": "center_fixture"}
                    continue
            # Step 5B-R5：贴画面左右边缘的细长“立牌条”剔除——牌墙/侧立牌的白色侧面
            # 是一大片米白（通过牌面过滤），被分类器读成“白板”等（实测 t=44 右侧
            # [1874,282,1920,380] 宽46高98 → 白板0.985）。真牌河牌不会紧贴画面边且高宽比>1.6。
            _touches_edge = d["box"][0] <= 2 or d["box"][2] >= w - 2
            if _touches_edge and bh > 1.6 * bw:
                rejected["edge"] = rejected.get("edge", 0) + 1
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "edge_sliver"}
                continue
            face_s = float(tile_face_fraction(frame, d["box"]))
            if face_s < TABLE_FACE_MIN:
                rejected["face"] += 1
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "not_tile_face"}
                continue
            if debug:
                debug_dets[det_i] = {"status": "kept", "reject_reason": ""}
            q = _crop_quality(frame, d["box"])
            table_rows.append({
                "tile": d["tile"],
                "zone": zone,
                "conf": round(float(d["conf"]), 3),
                "box": [round(v, 1) for v in d["box"]],
                # 诊断/追踪用：检测编号、检测置信度与检测标签（分类复核前的原值）
                "det_id": det_i,
                "det_conf": round(float(d["conf"]), 3),
                "det_tile": str(d["tile"]),
                "roi": bool(d.get("_roi")),
                "face_score": round(face_s, 3),
                # 画面质量（清晰度/亮度/对比度/综合分）：供 TableMemory 决定该帧是否作牌名证据
                "sharpness": q["sharpness"],
                "brightness": q["brightness"],
                "contrast": q["contrast"],
                "quality": q["quality"],
            })
        # 桌面牌挤在一起（斜视角）时，旧规则里的“中心落在对方框内”会把相邻牌当重复框丢掉
        # （实测 59 帧里 24 条标注因此变成漏检）；生产改只用 IoU + 同牌名 IoU 去重。
        table_rows = _dedupe_rows(
            table_rows, TABLE_NMS_IOU, same_iou=TABLE_SAME_LABEL_IOU, geometric=False,
            center_dup_dist=float(os.environ.get("MAHJONG_CENTER_DUP_DIST", "0") or 0),
        )
        if not fast or debug:
            if known_boxes and not debug:
                known = [list(b[:4]) for b in known_boxes if b is not None and len(b) >= 4]
                for r in table_rows:
                    if _box_in_known(r["box"], known):
                        r["cls_skipped"] = True   # 已知牌框：未做分类复核，牌名只是检测标签
                todo = [r for r in table_rows if not r.get("cls_skipped")]
            elif known_boxes and debug:
                # 诊断模式：已锁定的牌也要看到“分类模型会认成什么”（否则无法判断分类错还是记忆保护）
                known = [list(b[:4]) for b in known_boxes if b is not None and len(b) >= 4]
                locked_rows = [r for r in table_rows if _box_in_known(r["box"], known)]
                todo = [r for r in table_rows if not _box_in_known(r["box"], known)]
                if locked_rows:
                    self._refine_table_rows(frame, locked_rows, allowed, debug=True, classify_only=True)
            else:
                todo = table_rows
            self._refine_table_rows(
                frame, todo, allowed, debug=debug, cluster_duplicates=bool(cluster_duplicates),
                cls_cascade=cls_cascade, use_perspective=use_perspective_crop,
            )
        elif _fast_new_cls_enabled() and table_rows:
            # fast 追赶帧：已锁定牌跳过分类，但新出现的牌仍做一次单方向分类复核（比检测标签准得多），
            # 避免 fast 帧新牌只用检测标签导致牌名错后锁错。MAHJONG_FAST_NEW_CLS=0 回退旧行为。
            known_fast = [list(b[:4]) for b in (known_boxes or ()) if b is not None and len(b) >= 4]
            todo_fast = ([r for r in table_rows if not _box_in_known(r['box'], known_fast)]
                         if known_fast else list(table_rows))
            if todo_fast:
                # 候选B：det 标签是风向牌的行走多方向复核（0/90/180），避免单方向 0° 误判并首帧锁名；
                # 其余行仍走单方向 fast。默认关（MAHJONG_FAST_WIND_FULL=0）时 _partition 返回 (空, 全部)，
                # 只走一次单方向 refine，行为与原来完全一致。
                wind_rows, other_rows = _partition_fast_rows(todo_fast, _fast_wind_full_enabled())
                if other_rows:
                    self._refine_table_rows(
                        frame, other_rows, allowed, debug=False,
                        cluster_duplicates=bool(cluster_duplicates), rotations=(0,),
                    )
                if wind_rows:
                    self._refine_table_rows(
                        frame, wind_rows, allowed, debug=False,
                        cluster_duplicates=bool(cluster_duplicates), rotations=TABLE_CLS_ROTATIONS,
                    )
        table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        # C_perc_r5 候选：挤牌重叠的合并宽框拆分（默认关 MAHJONG_SPLIT_MERGED=0）。
        # 只在开启时把"一个宽框盖住两张相邻牌"的框拆成两个并分类，补回被挤掉的漏检；关闭时逐字节不变。
        if _split_merged_enabled():
            table_rows, _sp_ev = self._det_box_split(frame, table_rows, allowed)
            if _sp_ev:
                rejected["box_split"] = rejected.get("box_split", 0) + len(_sp_ev)
                table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        # 可见性七态分级与标准输入字段（新增键，不改变原 tile/conf/box 语义）
        widths = sorted(
            (float(r["box"][2]) - float(r["box"][0])) for r in table_rows
            if r.get("box") and len(r["box"]) >= 4 and float(r["box"][2]) > float(r["box"][0])
        )
        median_w = widths[len(widths) // 2] if widths else None
        for r in table_rows:
            vis = classify_visibility(frame, r, median_w=median_w)
            r["vis_state"] = vis["vis_state"]
            r["readable"] = vis["readable"]
            r["angle_deg"] = vis["angle_deg"]
            r["angle_kind"] = vis["angle_kind"]
            r["face_score"] = vis["face_score"]
            r["cls_top3"] = list(r.get("class_top3") or [])
            if "_persp_fallback" in r:
                r.pop("_persp_fallback", None)
        # 无纹理白块防「白侧面误认白板」：判白板但框内几乎没有边框/刻字纹理（sharpness<150）时，
        # 输出 '?'（位置观测保留给 TableMemory 保活，不给具体牌名，原判名记 candidate_tile）。
        # 依据：实测真白板 GT 因边框线 sharpness 多在 392–1462，白侧面误认 sharpness 34–122。
        if withhold_plain_white:
            for r in table_rows:
                if str(r.get("tile") or "") == "白板" and float(r.get("sharpness") or 0.0) < 150.0:
                    r["candidate_tile"] = "白板"
                    r["withhold_reason"] = "low_texture_white"
                    r["tile"] = "?"
                    r["vis_state"] = "side"
                    r["readable"] = False
                    r["cls_top3"] = list(r.get("class_top3") or [])
            table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        # 幽灵白板防护：低检测置信 + 无纹理的“白板”多为白色侧壁/筹码/牌背误认；同样输出 '?' 保位置不给牌名。
        if withhold_ghost_white:
            if withhold_ghost_white_rows(table_rows):
                table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        # C_perc_r3 候选A：骰子盘/白色固定物被认成"白板"的抑制（默认开 MAHJONG_WHITE_FIX=1，=0 回退）。
        # 只丢"低 det_conf + 低 face_score"的白板行，真白板有其它高 face 帧支撑，轨迹仍会确认。
        if _white_fix_enabled():
            table_rows, _wf_rej = _white_fixture_reject(table_rows)
            if _wf_rej:
                rejected["white_fixture"] = rejected.get("white_fixture", 0) + _wf_rej
                table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        # 开放集"是否牌面"拒绝门（C_perc_r2，默认关 MAHJONG_TILE_GATE=0）：用行字段给每张桌面候选
        # 打 p(是牌面)，低于阈值判为非牌整行丢弃，治"牌墙白侧面/立牌侧边/手/杂物被认成麻将"。
        # 只丢整行、不改任何保留行的 tile/conf/box；模型缺失或关闭时行为与原来完全一致。
        if _tile_gate_enabled():
            table_rows, _tg_rej = _apply_tile_gate(table_rows)
            if _tg_rej:
                rejected["tile_gate"] = rejected.get("tile_gate", 0) + _tg_rej
                table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        table_withheld: list[dict[str, Any]] = []
        if strict_readability:
            keep_rows = []
            for r in table_rows:
                if r.get("readable"):
                    keep_rows.append(r)
                else:
                    r["candidate_tile"] = r.get("tile")
                    r["withhold_reason"] = r.get("vis_state")
                    table_withheld.append(r)
            table_rows = keep_rows
        by_zone: dict[str, list[str]] = {}
        for row in table_rows:
            by_zone.setdefault(row["zone"], []).append(row["tile"])

        det_diag: list[dict[str, Any]] = []
        if debug:
            by_det = {r.get("det_id"): r for r in (table_rows + table_withheld)}
            for d in table_dets:
                det_i = int(d["_det_id"])
                info = debug_dets.get(det_i) or {"status": "rejected", "reject_reason": "filtered"}
                row = by_det.get(det_i)
                det_diag.append({
                    "det_id": det_i,
                    "box": [round(float(v), 1) for v in d["box"]],
                    "tile": str(d["tile"]),
                    "conf": round(float(d["conf"]), 3),
                    "status": info["status"] if row is not None else (
                        info["status"] if info["status"] != "kept" else "duplicate"
                    ),
                    "reject_reason": info["reject_reason"] if row is not None or info["status"] != "kept" else "dedupe",
                    "class_top3": list(row.get("class_top3") or []) if row else [],
                    "class_conf": row.get("cls_conf") if row else None,
                    "class_tile": row.get("cls_tile", "") if row else "",
                    "zone": row.get("zone", "") if row else "",
                    "roi": bool(d.get("_roi")),
                })

        hand_conf = (
            sum(r["conf"] for r in hand_rows) / len(hand_rows) if hand_rows else 0.0
        )
        out: dict[str, Any] = {
            "hand": hand_rows,
            "hand_tiles": hand_tiles,
            "hand_conf": round(float(hand_conf), 3),
            "hand_repaired": repaired,
            "hand_skipped": bool(skip_hand),
            "table": table_rows,
            "table_by_zone": by_zone,
            "n_dets": len(dets),
            "table_rejected": rejected,
            # 原图宽高：HUD 把检测框（原图坐标）映射到 contain 显示的画面时使用
            "frame_w": int(w),
            "frame_h": int(h),
        }
        if strict_readability:
            out["table_withheld"] = table_withheld
        if debug:
            out["det_diag"] = det_diag
        return out

    @staticmethod
    def _rows_likely_same(a: Mapping[str, Any], b: Mapping[str, Any], label_a: str, label_b: str) -> bool:
        """两个桌面行是否指向同一张牌（用于动态链路只分类一次代表框）。"""
        ba, bb = a.get("box") or [], b.get("box") or []
        if len(ba) < 4 or len(bb) < 4:
            return False
        acx, acy = (float(ba[0]) + float(ba[2])) / 2.0, (float(ba[1]) + float(ba[3])) / 2.0
        bcx, bcy = (float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0
        aw, ah = max(1.0, float(ba[2]) - float(ba[0])), max(1.0, float(ba[3]) - float(ba[1]))
        bw, bh = max(1.0, float(bb[2]) - float(bb[0])), max(1.0, float(bb[3]) - float(bb[1]))
        dist = max(abs(acx - bcx) / max(aw, bw), abs(acy - bcy) / max(ah, bh))
        same_label = bool(label_a and label_b and label_a == label_b)
        if same_label and dist <= 0.42:
            return True
        if dist <= 0.28:
            return True
        if same_label:
            a_area, b_area = aw * ah, bw * bh
            a_in_b = (bb[0] <= acx <= bb[2] and bb[1] <= acy <= bb[3])
            b_in_a = (ba[0] <= bcx <= ba[2] and ba[1] <= bcy <= ba[3])
            if a_in_b and a_area <= 0.72 * b_area:
                return True
            if b_in_a and b_area <= 0.72 * a_area:
                return True
        return False

    def _classify_boxes_single(
        self, frame: np.ndarray, boxes: Sequence[Sequence[float]], allowed: set[str]
    ) -> list[Optional[tuple[str, float]]]:
        """对一组手牌子框逐个分类，返回 ``[(牌名, 置信度) 或 None]``。"""
        crops: list[np.ndarray] = []
        for box in boxes:
            crop = _crop_region(frame, box, trim_x=0.0, pad_y=0.04)
            if crop is None:
                crop = np.zeros((224, 224, 3), dtype=np.uint8)
            crops.append(crop)
        out: list[Optional[tuple[str, float]]] = []
        for probs in self._classify_probs(crops):
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            tile = class_to_tile(CLS_ORDER[idx])
            if tile in allowed:
                out.append((tile, conf))
            else:
                out.append(None)
        return out

    def _rescue_hand_oversize(
        self, frame: np.ndarray, dets: Sequence[Mapping[str, Any]],
        hand_rows: Sequence[Mapping[str, Any]], allowed: set[str],
    ) -> tuple[list[dict[str, Any]], set[int]]:
        """把紧贴手牌带、被桌面牌 oversize 规则拒掉的检测框按手牌回收。

        条件：面积超过 ``TABLE_MAX_AREA_FRAC``（本来会被桌面牌拒掉）、框底进入手牌带或中心距
        ``HAND_ZONE_Y`` 不超过 ``HAND_OVERSIZE_SLACK``、高度在手牌范围内、宽度不超过
        ``HAND_OVERSIZE_MAX_W`` 张手牌、检测置信度 >= ``HAND_MIN_CONF``。
        宽度超过 ``HAND_SPLIT_RATIO`` 张手牌时按等宽拆成 2 张分别分类；任一子框置信度低于
        ``HAND_SPLIT_MIN`` 就整框不回收（宁缺毋滥）。已被手牌候选收进去的框（中心落在某张已识别
        手牌框内或与之高度重合）跳过，避免同一张牌在手牌结果里出现两次。
        返回 ``(新行, 被回收的检测下标集合)``。
        """
        h, w = frame.shape[:2]
        zone_y = HAND_ZONE_Y * h
        widths = sorted(float(r["box"][2]) - float(r["box"][0]) for r in hand_rows if r.get("box"))
        med_w = widths[len(widths) // 2] if widths else 0.075 * w
        if med_w <= 1.0:
            return [], set()
        rows: list[dict[str, Any]] = []
        ids: set[int] = set()
        known_boxes = [r["box"] for r in hand_rows if r.get("box") and len(r["box"]) >= 4]
        for i, d in enumerate(dets):
            if d.get("tile") not in allowed:
                continue
            x1, y1, x2, y2 = (float(v) for v in d["box"])
            bw, bh = x2 - x1, y2 - y1
            if bw * bh <= TABLE_MAX_AREA_FRAC * w * h:
                continue
            # 已在手牌候选里（中心落在某张已识别手牌框内 / 与手牌框 IoU 高）的框不再回收，避免重复输出
            if _box_in_known(d["box"], known_boxes) or any(
                _iou(d["box"], kb) >= 0.5 for kb in known_boxes
            ):
                continue
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            if y2 < zone_y or cy < zone_y - HAND_OVERSIZE_SLACK * h:
                continue
            if bh < 0.10 * h or bh > 0.25 * h:
                continue
            if bw > 2.0 * bh:
                continue                      # 扁平宽框是横放的副露/桌面牌，不是立着的手牌
            if bw > HAND_OVERSIZE_MAX_W * med_w:
                continue
            if float(d.get("conf") or 0.0) < HAND_MIN_CONF:
                continue
            k = 2 if bw > HAND_SPLIT_RATIO * med_w else 1
            step = bw / k
            sub_boxes = [[x1 + step * j, y1, x1 + step * (j + 1), y2] for j in range(k)]
            preds = self._classify_boxes_single(frame, sub_boxes, allowed)
            if any(p is None or p[1] < HAND_SPLIT_MIN for p in preds):
                continue
            for box, pred in zip(sub_boxes, preds):
                tile, conf = pred
                rows.append({
                    "tile": tile, "conf": round(float(conf), 3),
                    "box": [round(float(v), 1) for v in box],
                    "repaired": "oversize", "model_tile": str(d.get("tile") or ""),
                })
            ids.add(i)
        return rows, ids

    def _repair_hand_rows(
        self, frame: np.ndarray, rows: Sequence[Mapping[str, Any]], allowed: set[str]
    ) -> tuple[list[dict[str, Any]], int]:
        """按相邻牌等宽间距修手牌检测：拆开“两张挤成一个宽框”、补上相邻牌之间的缺口漏检。

        - 合并框：宽度 > 1.55 × 中位牌宽 → 按等宽切成 2~3 个子框分别分类，全部子框置信度
          ≥ ``HAND_SPLIT_MIN`` 才替换（否则保持原框，避免把倾斜的大牌拆坏）；
        - 缺口：相邻两框中心距在 1.6~2.6 倍中位间距之间（正好少一张牌的位置）→ 裁中间那块
          分类，置信度 ≥ ``HAND_GAP_MIN`` 才补上（带 ``repaired="gap"`` 标记）。
        返回 ``(新的行列表, 修复数量)``。
        """
        items = [dict(r) for r in rows if isinstance(r, Mapping) and r.get("box")]
        if len(items) < HAND_REPAIR_MIN_ROWS:
            return items, 0
        widths = sorted(float(r["box"][2]) - float(r["box"][0]) for r in items)
        heights = sorted(float(r["box"][3]) - float(r["box"][1]) for r in items)
        med_w = widths[len(widths) // 2]
        med_h = heights[len(heights) // 2]
        if med_w <= 1.0 or med_h <= 1.0:
            return items, 0
        repaired = 0

        # 1) 拆合并框
        split_items: list[dict[str, Any]] = []
        for r in items:
            x1, y1, x2, y2 = (float(v) for v in r["box"])
            bw = x2 - x1
            if bw > HAND_SPLIT_RATIO * med_w:
                k = int(round(bw / med_w))
                k = max(2, min(3, k))
                sub_boxes = []
                step = bw / k
                for j in range(k):
                    sub_boxes.append([x1 + step * j, y1, x1 + step * (j + 1), y2])
                preds = self._classify_boxes_single(frame, sub_boxes, allowed)
                if all(p is not None and p[1] >= HAND_SPLIT_MIN for p in preds):
                    for box, (tile, conf) in zip(sub_boxes, preds):
                        split_items.append({
                            "tile": tile, "conf": round(float(conf), 3),
                            "box": [round(float(v), 1) for v in box],
                            "repaired": "split", "model_tile": str(r.get("tile") or ""),
                        })
                    repaired += 1
                    continue
            split_items.append(r)
        items = sorted(split_items, key=lambda r: float(r["box"][0]))

        # 2) 检查缺口：相邻中心距明显大于正常间距 → 中间缺了一张
        if len(items) < 2:
            return items, repaired
        centers = [(float(r["box"][0]) + float(r["box"][2])) / 2.0 for r in items]
        gaps = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
        pos_gaps = sorted(g for g in gaps if g > 0.5 * med_w)
        if not pos_gaps:
            return items, repaired
        med_gap = pos_gaps[len(pos_gaps) // 2]
        if med_gap <= 1.0:
            return items, repaired
        gap_boxes: list[tuple[int, list[float]]] = []
        for i, gap in enumerate(gaps):
            if len(gap_boxes) >= 2:
                break
            if HAND_GAP_MIN_RATIO * med_gap <= gap <= HAND_GAP_MAX_RATIO * med_gap:
                mid = (centers[i] + centers[i + 1]) / 2.0
                x1 = mid - med_w / 2.0
                x2 = mid + med_w / 2.0
                y1 = min(float(items[i]["box"][1]), float(items[i + 1]["box"][1]))
                y2 = y1 + med_h
                gap_boxes.append((i, [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]))
        if not gap_boxes:
            return items, repaired
        preds = self._classify_boxes_single(frame, [b for _, b in gap_boxes], allowed)
        additions: dict[int, list[dict[str, Any]]] = {}
        for (idx, box), pred in zip(gap_boxes, preds):
            if pred is None or pred[1] < HAND_GAP_MIN:
                continue
            tile, conf = pred
            additions.setdefault(idx, []).append({
                "tile": tile, "conf": round(float(conf), 3), "box": box,
                "repaired": "gap",
            })
            repaired += 1
        if additions:
            merged: list[dict[str, Any]] = []
            for i, r in enumerate(items):
                merged.append(r)
                merged.extend(additions.get(i, []))
            items = merged
        return items, repaired

    def _det_box_split(self, frame: np.ndarray, rows: list[dict], allowed: set[str]) -> tuple[list[dict], list]:
        """C_perc_r5 候选：把挤在一起的合并宽框拆成两张牌（复用 det_box_split，带子框分类复核）。
        关闭/异常/无模块 → 原样返回 (rows, [])，与不启用逐字节一致。"""
        try:
            from .det_box_split import split_rows
        except Exception:
            return rows, []

        def _cls(fr, box):
            try:
                res = self._classify_crops(fr, [box])
                if not res:
                    return "", 0.0
                raw, conf = res[0]
                tile = class_to_tile(raw) or ""
                return (tile, float(conf)) if tile in allowed else ("", 0.0)
            except Exception:
                return "", 0.0

        try:
            return split_rows(rows, frame=frame, classify=_cls)
        except Exception:
            return rows, []

    def _refine_table_rows(
        self, frame: np.ndarray, rows: list[dict[str, Any]], allowed: set[str],
        debug: bool = False, classify_only: bool = False, cluster_duplicates: bool = False,
        rotations: Optional[Sequence[int]] = None,
        cls_cascade: bool = False, use_perspective: bool = False,
    ) -> None:
        """桌面牌牌名复核（原地修改 ``rows``）。

        每个框按 stretch 拉伸裁剪（收紧左右 6%）做 0°/90°/180°/270° 四个方向的分类，按方向投票：
        - 至少 3 个方向一致且最高置信度 >= ``TABLE_CLS_MIN`` → 采用该牌名；
        - 2 个方向一致且最高置信度 >= ``TABLE_CLS_ACCEPT`` → 采用该牌名；
        - 高置信度检测标签（det_conf >= ``TABLE_TRUST_CONF``）只在四方向一致且置信度
          >= ``TABLE_CLS_STRONG`` 时才改判（避免分类器低置信度猜测覆盖可靠的检测标签）；
        - 其余保留检测模型牌名/置信度。

        ``cluster_duplicates=True``（动态链路）：同一张牌被整帧/局部放大检测重复框了多次时，
        只对每簇置信度最高的代表框做四方向分类，其余重复框直接复制代表框结果——牌名精度不变，
        但桌面牌多/重复框多时分类耗时按比例下降；动态模式下也避免重复框拿到不同牌名而互相碰撞。

        ``debug=True``（识别诊断）：记录 ``class_top3`` / ``cls_conf``；高置信度检测标签不改判。
        ``classify_only=True``：只记录分类结果，绝不改写牌名/置信度。
        """
        if not rows:
            return
        rotations = tuple(rotations) if rotations is not None else TABLE_CLS_ROTATIONS
        if cluster_duplicates and len(rows) > 1:
            order = sorted(range(len(rows)), key=lambda i: -float(rows[i].get("conf") or 0.0))
            groups: list[list[int]] = []
            for idx in order:
                row = rows[idx]
                label = str(row.get("det_tile") or row.get("tile") or "")
                placed = False
                for g in groups:
                    if any(self._rows_likely_same(row, rows[j], label, str(rows[j].get("det_tile") or rows[j].get("tile") or "")) for j in g):
                        g.append(idx)
                        placed = True
                        break
                if not placed:
                    groups.append([idx])
            if any(len(g) > 1 for g in groups):
                reps = [g[0] for g in groups]
                self._refine_table_rows(
                    frame, [rows[i] for i in reps], allowed, debug=debug, classify_only=classify_only,
                    rotations=rotations, cls_cascade=cls_cascade, use_perspective=use_perspective,
                )
                for g in groups:
                    if len(g) < 2:
                        continue
                    rep = rows[g[0]]
                    for i in g[1:]:
                        row = rows[i]
                        for key in ("tile", "conf", "class_top3", "cls_conf", "cls_tile", "cls_source", "_persp_angle_deg"):
                            if key in rep:
                                row[key] = rep[key]
                return

        cascade_active = (
            cls_cascade and not debug and not classify_only and tuple(rotations) == (0, 90, 180)
        )
        if cascade_active:
            first_dir = (rotations[0], rotations[1])
            t_first: list[np.ndarray] = []
            s_first: list[tuple[int, int]] = []
            for row in rows:
                ts = self._table_crop_tensors(frame, row, rotations=first_dir, use_perspective=use_perspective)
                s_first.append((len(t_first), len(t_first) + len(ts)))
                t_first.extend(ts)
            p_first = self._classify_tensors(t_first)
            rest_rot = tuple(rotations[2:])
            t_rest: list[np.ndarray] = []
            rest_plan: list[tuple[dict[str, Any], list[np.ndarray], int, int]] = []
            early_done: list[tuple[dict[str, Any], list[np.ndarray]]] = []
            for row, (s, e) in zip(rows, s_first):
                chunk12 = list(p_first[s:e])
                if _can_early_stop_row(row, chunk12, allowed):
                    early_done.append((row, chunk12))
                    continue
                ts = self._table_crop_tensors(frame, row, rotations=rest_rot, use_perspective=use_perspective)
                s_idx = len(t_rest)
                t_rest.extend(ts)
                rest_plan.append((row, chunk12, s_idx, len(t_rest)))
            p_rest = self._classify_tensors(t_rest)
            for row, chunk12 in early_done:
                _apply_cls_vote_row(row, chunk12, allowed, debug=debug, classify_only=classify_only, rotations=rotations)
            for row, chunk12, s, e in rest_plan:
                _apply_cls_vote_row(row, chunk12 + list(p_rest[s:e]), allowed, debug=debug, classify_only=classify_only, rotations=rotations)
            return

        tensors: list[np.ndarray] = []
        spans: list[tuple[int, int]] = []
        for row in rows:
            ts = self._table_crop_tensors(frame, row, rotations=rotations, use_perspective=use_perspective)
            spans.append((len(tensors), len(tensors) + len(ts)))
            tensors.extend(ts)
        probs = self._classify_tensors(tensors)

        done4: set[int] = set()
        if (_perc_rot4_gate() and not cascade_active and tuple(rotations) == TABLE_CLS_ROTATIONS
                and not debug and not classify_only):
            need4 = []
            for row, (start, end) in zip(rows, spans):
                chunk = list(probs[start:end])
                if _perc_rot4_needed(row, chunk, allowed):
                    need4.append((row, chunk))
            if need4:
                t4: list[np.ndarray] = []
                s4: list[tuple[int, int]] = []
                for row, _ in need4:
                    ts = self._table_crop_tensors(frame, row, rotations=(270,), use_perspective=use_perspective)
                    s4.append((len(t4), len(t4) + len(ts)))
                    t4.extend(ts)
                p4 = self._classify_tensors(t4)
                for (row, chunk), (a, b) in zip(need4, s4):
                    _apply_cls_vote_row(row, chunk + list(p4[a:b]), allowed,
                                        debug=debug, classify_only=classify_only,
                                        rotations=(0, 90, 180, 270))
                    done4.add(id(row))

        for row, (start, end) in zip(rows, spans):
            if id(row) in done4:
                continue
            _apply_cls_vote_row(row, list(probs[start:end]), allowed, debug=debug, classify_only=classify_only, rotations=rotations)


def _can_early_stop_row(row: Mapping[str, Any], chunk: list[np.ndarray], allowed: set[str]) -> bool:
    """级联早停判定（纯概率）：两方向同牌且达高置信，且非高置信检测标签行（trusted 行仍需全方向一致）。"""
    if len(chunk) != 2:
        return False
    det_c = float(row.get("det_conf") if row.get("det_conf") is not None else (row.get("conf") or 0.0))
    if det_c >= TABLE_TRUST_CONF:
        return False
    i1, i2 = int(np.argmax(chunk[0])), int(np.argmax(chunk[1]))
    if i1 != i2:
        return False
    tile = class_to_tile(CLS_ORDER[i1])
    conf = float(chunk[0][i1])
    return tile in allowed and conf >= TABLE_CLS_CASCADE_CONF


def _apply_cls_vote_row(
    row: dict[str, Any], chunk: list[np.ndarray], allowed: set[str], *,
    debug: bool, classify_only: bool, rotations: Sequence[int],
) -> None:
    """单行分类投票与校准（从 _refine_table_rows 原投票循环原样提取，逻辑完全不变）。"""
    if not chunk:
        return
    preds: list[tuple[str, float, np.ndarray]] = []
    for p in chunk:
        idx = int(np.argmax(p))
        tile = class_to_tile(CLS_ORDER[idx])
        if tile in allowed:
            preds.append((tile, float(p[idx]), p))
    if not preds:
        return
    if len(preds) == 1 and len(rotations) == 1 and not classify_only and not debug:
        # 单方向快速复核（fast 帧新牌专用）：置信度门槛把关，不够就保留检测标签
        det_c = float(row.get('det_conf') if row.get('det_conf') is not None else (row.get('conf') or 0.0))
        tr1 = det_c >= TABLE_TRUST_CONF
        tile1, conf1, probs1 = preds[0]
        accept1 = conf1 >= (TABLE_CLS_STRONG if tr1 else TABLE_CLS_ACCEPT)
        if _perc_fast1_gate():
            accept1 = accept1 and _perc_fast1_accept(str(row.get('det_tile') or row.get('tile') or ''), tile1, conf1)
        if accept1:
            cal_t, _ = _calibrate_tile_label(tile1, conf1, probs1, _TILE_CLASSES)
            row['tile'] = cal_t
            row['conf'] = round(float(conf1), 3)
            row['cls_source'] = 'cls_fast1'
        # 注意：本分支刻意不改 class_top3/cls_conf/cls_tile 原写入条件，保证 TableMemory 默认记忆输入完全不变。
        return
    counts = Counter(tile for tile, _, _ in preds)
    if len(chunk) == 4 and _perc_rot4_gate():
        top_n = max(counts.values())
        tied = [t for t, n in counts.items() if n == top_n]
        top_tile = max(tied, key=lambda t: max(c for tt, c, _ in preds if tt == t))
        votes = counts[top_tile]
    else:
        top_tile, votes = counts.most_common(1)[0]
    best_conf, best_probs = max(
        ((c, p) for t, c, p in preds if t == top_tile), key=lambda x: x[0]
    )
    if debug or row.get("class_top3") is None:
        row["class_top3"] = _top3_probs(best_probs, allowed)
        row["cls_conf"] = round(best_conf, 3)
        row["cls_tile"] = top_tile
    if classify_only:
        return
    det_conf = float(
        row.get("det_conf") if row.get("det_conf") is not None else (row.get("conf") or 0.0)
    )
    trusted = det_conf >= TABLE_TRUST_CONF
    if trusted:
        if debug:
            return
        accept = votes >= len(chunk) and best_conf >= TABLE_CLS_STRONG
        if not accept:
            det_tile0 = str(row.get("det_tile") or row.get("tile") or "")
            new_tile, new_conf = _remap_trusted_det(
                det_tile0, det_conf, top_tile, votes, best_conf,
            )
            if new_tile != str(row.get("tile") or ""):
                row["tile"] = new_tile
                row["conf"] = round(float(new_conf), 3)
                row["cls_source"] = "det_remap"
            return
    else:
        accept = (
            (votes >= 3 and best_conf >= TABLE_CLS_MIN)
            or (votes >= 2 and best_conf >= TABLE_CLS_ACCEPT)
        )
        if not accept:
            return
    if best_probs is not None:
        cal_tile, cal_conf = _calibrate_tile_label(top_tile, best_conf, best_probs, _TILE_CLASSES)
        if cal_tile != top_tile:
            top_tile, best_conf = cal_tile, cal_conf
    if top_tile != str(row.get("tile") or ""):
        row["tile"] = top_tile
        row["conf"] = round(best_conf, 3)
        row["cls_source"] = "cls_vote"
    else:
        row["conf"] = round(max(float(row.get("conf") or 0.0), best_conf), 3)
        row["cls_source"] = row.get("cls_source") or "cls_vote"


def _fast_new_cls_enabled() -> bool:
    return str(os.environ.get('MAHJONG_FAST_NEW_CLS', '1')).strip().lower() not in ('0', 'false', 'off', 'no', '')


def _meld_roi_enabled() -> bool:
    """副露带 ROI 是否启用（默认开；MAHJONG_MELD_ROI=0 一键回退，省额外裁切）。"""
    return str(os.environ.get("MAHJONG_MELD_ROI", "1")).strip().lower() not in ("0", "false", "off", "no", "")


def _meld_roi_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """下家/对家副露带的局部放大检测裁切框（原图像素）。

    用 table_regions.MELD_ZONES 的副露带分区比例围出外接矩形（画面太小时返回空，跳过）。
    """
    if width < 640 or height < 360:
        return []
    boxes: list[tuple[int, int, int, int]] = []
    for player in ("下家", "对家"):
        poly = MELD_ZONES.get(player) or []
        if not poly:
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x1 = max(0, int(round(width * min(xs))))
        x2 = min(width, int(round(width * max(xs))))
        y1 = max(0, int(round(height * min(ys))))
        y2 = min(height, int(round(height * max(ys))))
        if x2 - x1 < 120 or y2 - y1 < 60:
            continue
        boxes.append((x1, y1, x2, y2))
    return boxes


def _table_roi_box(
    width: int, height: int, hand_band: Optional[tuple[float, float, float, float]] = None,
) -> Optional[tuple[int, int, int, int]]:
    """桌面牌局部放大检测的裁切区域 ``(x1, y1, x2, y2)``（原图像素）。

    取画面中央牌堆区域（比例见 ``TABLE_ROI``）；下沿不超过本家手牌横带上沿，避免把手牌裁进去。
    区域太小（画面异常/手牌带过高）时返回 None，跳过局部检测。
    """
    x1 = int(round(width * TABLE_ROI[0]))
    x2 = int(round(width * TABLE_ROI[2]))
    y1 = int(round(height * TABLE_ROI[1]))
    y2 = int(round(height * TABLE_ROI[3]))
    if hand_band is not None:
        y2 = min(y2, int(round(float(hand_band[0]))))
    if x2 - x1 < 160 or y2 - y1 < 80:
        return None
    return (max(0, x1), max(0, y1), min(int(width), x2), min(int(height), y2))


def _hand_band(hand_rows: Sequence[Mapping[str, Any]]) -> Optional[tuple[float, float, float, float]]:
    """本家手牌在画面里占的横带 ``(上沿, 下沿, 左沿, 右沿)``；手牌不足 3 张时返回 None。

    ``HAND_ZONE_Y`` 是按画面比例定的死线，手拿高一点、线以上的手牌就会被当成桌面牌。
    这里改用识别到的手牌框本身围出这条横带（上下各外扩 0.6 张手牌的高度）。
    """
    rows = [r for r in (hand_rows or ()) if r.get("box") and len(r["box"]) >= 4]
    if len(rows) < 3:
        return None
    top = min(float(r["box"][1]) for r in rows)
    bottom = max(float(r["box"][3]) for r in rows)
    left = min(float(r["box"][0]) for r in rows)
    right = max(float(r["box"][2]) for r in rows)
    heights = sorted(float(r["box"][3]) - float(r["box"][1]) for r in rows)
    pad = 0.6 * max(1.0, heights[len(heights) // 2])
    return (top - pad, bottom + pad, left - pad, right + pad)


def _in_hand_band(box: Sequence[float], band: Optional[tuple[float, float, float, float]]) -> bool:
    """检测框是否落在手牌横带里（高度的一半以上在带内、横向不超出手的范围）。"""
    if band is None:
        return False
    top, bottom, left, right = band
    height = max(1.0, float(box[3]) - float(box[1]))
    overlap = max(0.0, min(float(box[3]), bottom) - max(float(box[1]), top))
    cx = (float(box[0]) + float(box[2])) / 2.0
    return overlap >= 0.5 * height and left <= cx <= right


def _hand_band_overlap(box: Sequence[float], hand_rows: Sequence[Mapping[str, Any]]) -> float:
    """检测框与已识别手牌框的最大 IoU；用来区分“重复的手牌框”和“副露/漏检手牌”。"""
    best = 0.0
    for h in hand_rows or ():
        hb = h.get("box") if isinstance(h, Mapping) else None
        if not hb or len(hb) < 4:
            continue
        best = max(best, _iou(box, hb))
    return best


def _crop_quality(frame: Any, box: Sequence[float]) -> dict[str, float]:
    """裁片质量评估：清晰度（拉普拉斯方差）/ 亮度 / 对比度，CPU 成本 < 1ms/张。

    只读画面像素，不参与识别判定；结果随桌面行进入 ``TableMemory``，由
    ``quality_weighting`` 决定低质量帧是否只做位置追踪、不作牌名投票证据。
    """
    zero = {"sharpness": 0.0, "brightness": 0.0, "contrast": 0.0, "quality": 0.0}
    if cv2 is None or frame is None or not box or len(box) < 4:
        return zero
    try:
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, int(round(float(box[0])))))
        y1 = max(0, min(h - 1, int(round(float(box[1])))))
        x2 = max(x1 + 1, min(w, int(round(float(box[2])))))
        y2 = max(y1 + 1, min(h, int(round(float(box[3])))))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return zero
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        bright = float(gray.mean())
        contrast = float(gray.std())
        q_sharp = max(0.0, min(1.0, sharp / max(1.0, 3.0 * QUALITY_SHARP_MIN)))
        q_bright = 1.0
        if bright < QUALITY_BRIGHT_MIN:
            q_bright = max(0.0, bright / max(1.0, QUALITY_BRIGHT_MIN))
        elif bright > QUALITY_BRIGHT_MAX:
            q_bright = max(0.0, (255.0 - bright) / max(1.0, 255.0 - QUALITY_BRIGHT_MAX))
        return {
            "sharpness": round(sharp, 1),
            "brightness": round(bright, 1),
            "contrast": round(contrast, 1),
            "quality": round(0.7 * q_sharp + 0.3 * q_bright, 3),
        }
    except Exception:
        return zero


def _box_in_known(box: Sequence[float], known: Sequence[Sequence[float]]) -> bool:
    """检测框是否就是某个已知（已锁定）牌框——同一张牌本帧的检测框。

    旧实现只看“中心落在已知框外扩 15% 内”：牌堆密集时相邻牌（中心只差 0.5~0.8 张牌）
    也会落进邻牌的外扩框里，于是整排牌都被当成“已识别过”跳过分类复核，只能沿用检测模型
    原始牌名（实测动态回放里大量“东风→南风”“发财→西风”就是这么来的）。
    现在要求：IoU 足够高，或中心几乎重合且尺寸相近（同一张牌的检测抖动）。
    """
    if not known:
        return False
    bcx = (float(box[0]) + float(box[2])) / 2.0
    bcy = (float(box[1]) + float(box[3])) / 2.0
    bw = max(1.0, float(box[2]) - float(box[0]))
    bh = max(1.0, float(box[3]) - float(box[1]))
    b_area = bw * bh
    for kb in known:
        if len(kb) < 4:
            continue
        kw = max(1.0, float(kb[2]) - float(kb[0]))
        kh = max(1.0, float(kb[3]) - float(kb[1]))
        if _iou(box, kb) >= 0.30:
            return True
        kcx = (float(kb[0]) + float(kb[2])) / 2.0
        kcy = (float(kb[1]) + float(kb[3])) / 2.0
        dx = abs(bcx - kcx) / max(bw, kw)
        dy = abs(bcy - kcy) / max(bh, kh)
        ratio = b_area / max(1.0, kw * kh)
        if dx <= 0.25 and dy <= 0.25 and 0.55 <= ratio <= 1.8:
            return True
    return False


def _nms_rows(rows: Sequence[dict[str, Any]], iou_thr: float) -> list[dict[str, Any]]:
    """按置信度做 NMS，去掉重叠的重复检测框（保留置信度更高的）。"""
    kept: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: -float(r.get("conf") or 0.0)):
        if any(_iou(row["box"], k["box"]) > iou_thr for k in kept):
            continue
        kept.append(row)
    return kept


def _dedupe_rows(
    rows: Sequence[dict[str, Any]], iou_thr: float = 0.35, center_ratio: float = 0.60,
    same_label_ratio: float = 0.40, same_iou: float = 0.0, geometric: bool = True,
    center_dup_dist: float = 0.0,
) -> list[dict[str, Any]]:
    """去掉指向同一张牌的重复检测框（保留置信度更高的）。

    桌面牌是斜着摆的，同一个牌面常被检出 2~3 个不同角度/大小的框：它们的 IoU 可能不高，
    但中心几乎重合（实测同一张牌两个框中心只差 10~60px）。默认（``geometric=True``）同时按
    IoU、“中心落在对方框内（按较小边长比例）”、“一个框的中心落在另一个框里（外扩 8%）
    且两框面积相差不超过 1.8 倍”，以及“同牌名且中心极近（≤0.4 倍最大边长）”去重，
    解决一张牌叠好几个框的问题。

    ``geometric=False`` 是桌面牌生产口径：只按 ``IoU > iou_thr`` 合并，另外同牌名且
    ``IoU > same_iou`` 也算重复。几何包含规则在牌挤在一起时会把相邻的不同牌当重复框删掉
    （实测 59 帧丢 24 条标注），生产不用；默认值保持旧行为，兼容既有测试/调用。
    """
    kept: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: -float(r.get("conf") or 0.0)):
        box = row["box"]
        dup = False
        for k in kept:
            kb = k["box"]
            iou = _iou(box, kb)
            if iou > iou_thr:
                dup = True
                break
            tile_a, tile_b = str(row.get("tile") or ""), str(k.get("tile") or "")
            if not geometric:
                if same_iou > 0.0 and tile_a and tile_a == tile_b and iou > same_iou:
                    dup = True
                    break
                # Step R6（方案 B，数据驱动）：中心距去重——密集牌河一张牌常被检出 2~3 个
                # 不同角度/大小的框，IoU 可能 <0.45 但中心几乎重合（实测同牌两框中心差 10~60px，
                # 相邻真牌中心差 >=90px）。center_dup_dist>0 时按归一化中心距合并，砍重复框 FP
                # 又不删挤在一起的相邻牌（审计实测中央牌河占 FP 80%）。默认 0=关，兼容既有行为。
                if center_dup_dist > 0.0:
                    ax, ay = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
                    bx, by = (kb[0] + kb[2]) / 2.0, (kb[1] + kb[3]) / 2.0
                    aw, ah = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
                    bw, bh = max(1.0, kb[2] - kb[0]), max(1.0, kb[3] - kb[1])
                    dist = max(abs(ax - bx) / max(aw, bw), abs(ay - by) / max(ah, bh))
                    if dist <= center_dup_dist:
                        dup = True
                        break
                continue
            ax, ay = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            bx, by = (kb[0] + kb[2]) / 2.0, (kb[1] + kb[3]) / 2.0
            aw, ah = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
            bw, bh = max(1.0, kb[2] - kb[0]), max(1.0, kb[3] - kb[1])
            if (abs(ax - bx) <= center_ratio * min(aw, bw)
                    and abs(ay - by) <= center_ratio * min(ah, bh)):
                dup = True
                break
            if (tile_a and tile_a == tile_b
                    and abs(ax - bx) <= same_label_ratio * max(aw, ah, bw, bh)
                    and abs(ay - by) <= same_label_ratio * max(aw, ah, bw, bh)):
                dup = True
                break
            a_area, b_area = aw * ah, bw * bh
            if max(a_area, b_area) / max(1.0, min(a_area, b_area)) <= 1.8:
                a_in_b = (kb[0] - 0.08 * bw <= ax <= kb[2] + 0.08 * bw
                          and kb[1] - 0.08 * bh <= ay <= kb[3] + 0.08 * bh)
                b_in_a = (box[0] - 0.08 * aw <= bx <= box[2] + 0.08 * aw
                          and box[1] - 0.08 * ah <= by <= box[3] + 0.08 * ah)
                if a_in_b or b_in_a:
                    dup = True
                    break
        if not dup:
            kept.append(row)
    return kept


def tile_face_fraction(frame: np.ndarray, box: Sequence[float], max_side: int = 112) -> float:
    """检测框里“最大的一片连通米白牌面”占框内区域的比例。

    正面朝上的牌必有一大片相连的浅色底（米白/乳白），刻字只占中间一小块；骰子盘（深色）、
    空桌垫（灰褐）、手（肤色偏饱和）都没有这样一片。筹码堆虽然也有浅色，但被彩色格纹切碎，
    连不成一大片。在真实视频上实测：123 个真牌样本最低 0.305，76 个误检样本里 62 个低于 0.20。
    """
    if cv2 is None or frame is None:
        return 1.0  # 没法判断时不要误拦
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    ix1, iy1 = max(0, int(round(x1 + bw * 0.08))), max(0, int(round(y1 + bh * 0.08)))
    ix2, iy2 = min(w, int(round(x2 - bw * 0.08))), min(h, int(round(y2 - bh * 0.08)))
    crop = frame[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return 0.0
    r = min(1.0, float(max_side) / float(max(1, max(crop.shape[:2]))))
    if r < 1.0:
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * r)), max(1, int(crop.shape[0] * r))),
                          interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    cream = ((hsv[:, :, 2] >= 125) & (hsv[:, :, 1] <= 80)).astype(np.uint8)
    cream = cv2.morphologyEx(cream, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _lab, stats, _ = cv2.connectedComponentsWithStats(cream, connectivity=8)
    if n <= 1:
        return 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    # 字把牌面切成的几块（比如“北”字横贯牌面）算同一片牌面
    return float(sum(int(a) for a in areas if a >= 0.2 * areas.max())) / float(cream.size)


def _looks_like_tile_face(frame: np.ndarray, box: Sequence[float]) -> bool:
    """检测框里是否有一大片正面朝上的牌面（见 ``tile_face_fraction``）。"""
    if cv2 is None or frame is None:
        return True
    return tile_face_fraction(frame, box) >= TABLE_FACE_MIN


def _looks_like_tile_back(frame: np.ndarray, box: Sequence[float]) -> bool:
    """检测框里是否主要是绿色牌背/牌墙（不是牌面）。

    牌背是整片饱和绿色，牌面是米白底 + 彩色图案。取框内缩 15% 的区域统计
    “绿色占优”像素比例，超过一半就当作牌背过滤掉，避免把牌墙当牌面识别。
    """
    if cv2 is None or frame is None:
        return False
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx1 = max(0, int(x1 + bw * 0.15))
    cx2 = min(w, int(x2 - bw * 0.15))
    cy1 = max(0, int(y1 + bh * 0.15))
    cy2 = min(h, int(y2 - bh * 0.15))
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return False
    crop = frame[cy1:cy2, cx1:cx2].astype(np.float32)
    b, g, r = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    green = (g > 1.15 * r) & (g > 1.15 * b) & (g > 45)
    return bool(float(green.mean()) > 0.5)


def _wide_table_roi_box(
    width: int, height: int, hand_band: Optional[Sequence[float]] = None
) -> Optional[tuple[int, int, int, int]]:
    """覆盖中央牌堆与四家副露带外接矩形的单次放大检测 ROI（比例几何，纯规则）。

    解决固定 ``TABLE_ROI`` 只盖住部分副露带、导致还要额外跑整帧/副露 ROI 的问题：
    单次宽 ROI 替代「整帧桌面候选 + 中央 ROI + 副露 ROI」多次放大检测。
    """
    xs_min = [TABLE_ROI[0]]
    ys_min = [TABLE_ROI[1]]
    xs_max = [TABLE_ROI[2]]
    ys_max = [TABLE_ROI[3]]
    for poly in (MELD_ZONES or {}).values():
        if not poly:
            continue
        xs_min.append(min(float(p[0]) for p in poly))
        xs_max.append(max(float(p[0]) for p in poly))
        ys_min.append(min(float(p[1]) for p in poly))
        ys_max.append(max(float(p[1]) for p in poly))
    x1 = max(0.0, min(xs_min) - 0.01)
    y1 = max(0.0, min(ys_min) - 0.01)
    x2 = min(1.0, max(xs_max) + 0.01)
    y2 = min(0.635, max(ys_max) + 0.01)
    # 注意：不按 hand_band[0] 截短 ROI 裁切下沿（手牌举高时会把底部副露/河牌裁出 ROI）；
    # 手牌仍由后面 _in_hand_band / _hand_band_overlap 按框过滤，不误收手牌。
    rx1, ry1 = int(round(width * x1)), int(round(height * y1))
    rx2, ry2 = int(round(width * x2)), int(round(height * y2))
    if rx2 - rx1 < 160 or ry2 - ry1 < 80:
        return None
    return (max(0, rx1), max(0, ry1), min(int(width), rx2), min(int(height), ry2))


def classify_visibility(
    frame: Any, row: Mapping[str, Any], *, median_w: Optional[float] = None
) -> dict[str, Any]:
    """牌面可见性七态分级（纯几何与像素统计，不看牌名结果，不读 GT）。

    七态：``front / back / side / tilted / occluded_partial / merged_suspect / unreadable``。
    ``readable``：牌面信息是否足以支持判名（供 ``strict_readability=True`` 隔离使用）。
    """
    box = row.get("box") or []
    bw = max(1.0, float(box[2]) - float(box[0])) if len(box) >= 4 else 1.0
    bh = max(1.0, float(box[3]) - float(box[1])) if len(box) >= 4 else 1.0
    face_s = float(row.get("face_score") if row.get("face_score") is not None else 0.0)
    if "face_score" not in row and frame is not None and cv2 is not None and len(box) >= 4:
        try:
            face_s = float(tile_face_fraction(frame, box))
        except Exception:
            face_s = 0.0
    quality = float(row.get("quality") if row.get("quality") is not None else 0.5)
    # 角度：优先用透视校正得到的四边形长边角，否则标记为轴对齐粗角
    angle_deg = row.get("_persp_angle_deg")
    angle_kind = "perspective_quad_long_edge"
    if angle_deg is None:
        angle_deg = 0.0
        angle_kind = "box_axis_aligned"

    is_back = False
    if frame is not None and cv2 is not None and len(box) >= 4:
        try:
            is_back = bool(_looks_like_tile_back(frame, box))
        except Exception:
            is_back = False

    state = "front"
    if is_back:
        state = "back"
    elif face_s < 0.20 and quality < 0.35:
        state = "unreadable"
    elif (bw < 0.78 * bh and face_s < 0.45) or (bw / bh < 0.45):
        # 窄高条且米白牌面占比不高：更像侧立牌的白色侧面/侧面残条
        state = "side"
    elif median_w and bw > 1.55 * median_w and face_s >= 0.25:
        state = "merged_suspect"
    elif face_s < 0.35 or quality < 0.30:
        state = "occluded_partial"
    elif abs(float(angle_deg)) >= 12.0:
        state = "tilted"

    if state in ("back", "unreadable"):
        readable = False
    elif state in ("side", "merged_suspect"):
        readable = False
    elif state == "occluded_partial":
        # 部分遮挡里只有分类置信度较高时才认为可读（概率来自分类器，不涉及 GT）
        cc = row.get("cls_conf")
        readable = bool(cc is not None and float(cc) >= 0.85)
    else:
        readable = True
    return {
        "vis_state": state, "readable": bool(readable),
        "face_score": round(face_s, 3), "quality": round(quality, 3),
        "angle_deg": round(float(angle_deg), 2), "angle_kind": angle_kind,
    }


def _same_tile(a: Sequence[float], b: Sequence[float]) -> bool:
    """判断两个框是否指向同一张牌：中心距离小于约半张牌宽/高。"""
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    aw, ah = max(1.0, a[2] - a[0]), max(1.0, a[3] - a[1])
    bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
    if _iou(a, b) > 0.30:
        return True
    return abs(acx - bcx) < 0.50 * max(aw, bw) and abs(acy - bcy) < 0.55 * max(ah, bh)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


_ENGINE_LOCK = threading.Lock()
_ENGINE: Optional[GlassesVision] = None


def get_vision_engine() -> GlassesVision:
    """进程内共享的自动识别引擎（首次调用只加载，不预热）。"""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = GlassesVision()
        return _ENGINE


def reset_vision_engine() -> None:
    """测试/清理用：丢弃已加载的引擎。"""
    global _ENGINE
    with _ENGINE_LOCK:
        _ENGINE = None
