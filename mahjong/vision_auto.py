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
3. 桌面可见牌：低阈值候选 → 非牌面过滤（面积上限 ``TABLE_MAX_AREA_FRAC``、绿色牌背、
   必须有大片连通的米白牌面 ``TABLE_FACE_MIN``、不在本家手牌横带内）→ NMS 去重 → 牌名复核
   （检测置信度 >= ``TABLE_TRUST_CONF`` 直接采用；否则 0° 单张分类，>= ``TABLE_CLS_ACCEPT`` 采用；
   仍不确定的取检测置信度最低的至多 ``TABLE_TTA_MAX_ROWS`` 张补 90°/180°/270° 复核）
   → 按画面区域粗分“我/下家/对家/上家”（只是猜测；“谁打的”由 ``table_memory`` 按轮转规则判定）。

能力与边界
----------
- 本家手牌（画面下方、正面朝向镜头）：可见时给出逐张牌名，支持副露后的 7/10/11 张等形态；
- 桌面可见牌：给出正面可见的牌（含倾斜牌），被手/牌墙完全遮挡的牌仍会漏检；
- 不做动作/回合追踪，“谁打出的”仍只是按画面坐标粗分，不是逐张出牌记录；
  暗牌推断在 ``hand_analysis`` 中按未见牌池做概率估计。
"""
from __future__ import annotations

import contextlib
import io
import sys
import threading
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
DETECTOR_MODEL = MODEL_DIR / "mahjong-detect-ed-s-640.onnx"
CLASSIFIER_MODEL = MODEL_DIR / "mahjong-cls-ed-s-224.onnx"
HAND_DETECTOR_MODEL = MODEL_DIR / "mahjong-yolo-s.onnx"

# ---------------------------------------------------------------- 识别参数
DETECT_CONF = 0.22            # D-FINE 输出阈值（默认 0.5 会漏掉大量桌面牌）
HAND_ZONE_Y = 0.67            # 画面纵向超过该比例的区域视为本家手牌区
HAND_RATIO = (0.45, 1.08)     # 手牌单张宽高比；多张牌被框成一张时宽高比 > 1.1，直接剔除
HAND_MIN_CONF = 0.20          # 手牌候选框最低检测置信度
HAND_TTA_CONF = 0.30          # 手牌首轮分类置信度低于该值时，追加翻转/多裁剪融合
HAND_CLS_MIN = 0.05           # 手牌分类置信度低于该值时回退到检测模型牌名（兜底）
TABLE_MIN_CONF = 0.25         # 桌面牌最低检测置信度
TABLE_TRUST_CONF = 0.65       # 桌面牌检测置信度达到该值时直接采用检测模型牌名（省一次分类）
TABLE_CLS_ACCEPT = 0.50       # 桌面牌 0° 分类置信度达到该值时直接采用
TABLE_CLS_MIN = 0.35          # 桌面牌四方向复核后采用分类器牌名的最低置信度
TABLE_TTA_MAX_ROWS = 10       # 每帧最多对多少张“不确定”桌面牌做三方向旋转复核（控制耗时）
TABLE_NMS_IOU = 0.45          # 桌面牌去重 IoU 阈值
TABLE_MAX_AREA_FRAC = 0.012   # 桌面牌检测框面积上限（占整幅画面）：一张牌不可能这么大，超出的是骰子盘/整段牌墙
TABLE_FACE_MIN = 0.20         # 框内“连通的米白牌面”至少占多少比例：牌面必有大片浅色底，骰子盘/空桌垫/手没有
CLS_INPUT_SIZE = 224
CLS_BATCH_SIZE = 4            # 分类模型批量大小（实测 4 张/批吞吐最好）

# 手牌裁剪变体：(左右各裁掉的比例, 上下各外扩的比例)
HAND_CROP_VARIANTS = ((0.0, 0.0), (0.0, 0.04), (0.05, 0.04))
# 手牌漏检/合并框修复：按相邻牌等宽间距拆开合并框、补相邻牌之间的缺口
HAND_REPAIR_MIN_ROWS = 5       # 至少认出这么多张手牌才启用修复（避免开局/副露后误补）
HAND_SPLIT_RATIO = 1.55        # 框宽超过中位牌宽的这么多倍 → 可能是两张牌挤成一个框
HAND_SPLIT_MIN = 0.35          # 拆开后每个子框分类置信度至少达到此值才采用
HAND_GAP_MIN_RATIO = 1.60      # 相邻中心距超过正常间距的 1.6 倍 → 中间可能漏了一张
HAND_GAP_MAX_RATIO = 2.60      # 超过 2.6 倍说明不是单纯少一张，不补
HAND_GAP_MIN = 0.45            # 缺口补漏的分类置信度门槛（宁缺毋滥）
TABLE_TTA_ROTATIONS = (90, 180, 270)      # 桌面牌不确定时的补充复核方向（0° 首轮已算）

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


class GlassesVision:
    """自动识别引擎：封装 ONNX 检测器与分类器（线程安全，懒加载）。"""

    def __init__(
        self,
        detector_path: str | Path = DETECTOR_MODEL,
        classifier_path: str | Path = CLASSIFIER_MODEL,
    ) -> None:
        self.detector_path = Path(detector_path)
        self.classifier_path = Path(classifier_path)
        self._lock = threading.Lock()
        self._detector: Any = None
        self._classifier: Any = None
        self._hand_detector: Any = None
        self._warmed = False
        self.load_error: Optional[str] = None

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
            str(self.classifier_path), providers=["CPUExecutionProvider"]
        )
        if HAND_DETECTOR_MODEL.exists():
            self._hand_detector = ort.InferenceSession(
                str(HAND_DETECTOR_MODEL), providers=["CPUExecutionProvider"]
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
        frame: np.ndarray, row: Mapping[str, Any], rotations: Sequence[int] = (0,)
    ) -> list[np.ndarray]:
        """桌面牌裁剪：等比补边、上下扩 8%，可按旋转角度裁多张。"""
        tensors: list[np.ndarray] = []
        for rot in rotations:
            crop = _crop_region(frame, row["box"], trim_x=0.0, pad_y=0.08, rot_k=int(rot) // 90)
            if crop is not None:
                tensors.append(_to_cls_tensor(crop, mode="letter"))
        return tensors

    # ------------------------------------------------------------------ 对外接口
    def analyze_frame(
        self,
        frame: np.ndarray,
        rules: Mapping[str, Any],
        fast: bool = False,
        known_boxes: Optional[Sequence[Sequence[float]]] = None,
        debug: bool = False,
    ) -> dict[str, Any]:
        """识别一帧：本家手牌 + 桌面可见牌（按区域）。

        ``fast=True`` 时跳过桌面牌的分类复核（只用检测标签），用于播放时识别线程跟不上、
        需要优先保证画面与结果新鲜的场景；手牌识别流程不受影响。

        ``known_boxes``：牌桌记忆里已锁定的牌框（当前帧坐标）。与这些框重合的桌面牌
        不再送分类复核（牌名/归属由记忆负责），只保留检测结果用于位置匹配，省分类耗时。

        ``debug=True``：识别诊断模式。对**所有**桌面牌候选都跑一次分类、记录分类 Top3 概率，
        并返回每个原始检测的 ``det_diag``（含被过滤掉的框及原因）。不改变任何识别结果，
        只在诊断开启时使用（关闭时不产生额外推理）。
        """
        from .rules import get_tile_spec

        spec = get_tile_spec(rules)
        allowed = set(spec.tiles)
        h, w = frame.shape[:2]
        with self._lock:
            dets = self._detect(frame)
        dets = [d for d in dets if d["tile"] in allowed]

        # 1) 本家手牌：候选框聚类 → 分类（低置信度追加翻转/多裁剪复核）→ 按从左到右排序
        clusters = self._cluster_candidates(self._hand_candidates(frame, dets, allowed))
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
        # 按相邻牌等宽间距拆开合并框、检查缺口补漏检（只在高置信度时补，补不到就保持原样）
        hand_rows, repaired = self._repair_hand_rows(frame, hand_rows, allowed)
        hand_rows.sort(key=lambda r: r["box"][0])
        hand_tiles = [r["tile"] for r in hand_rows]

        # 2) 桌面可见牌（手牌区域之外）：低阈值候选 → 非牌面过滤 → NMS → 分类复核
        table_rows: list[dict[str, Any]] = []
        rejected = {"oversize": 0, "back": 0, "face": 0, "hand": 0}
        debug_dets: dict[int, dict[str, str]] = {}   # 仅诊断模式：det_id → 处理结果
        # 本家手牌在画面里实际占的横带：手拿高/拿低时界线上移，手牌会被当成桌面牌
        hand_band = _hand_band(hand_rows)
        for det_i, d in enumerate(dets):
            x1, y1, x2, y2 = d["box"]
            bw, bh = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            zone = zone_of_box(cx, cy, w, h)
            if zone == "hand":
                if debug:
                    debug_dets[det_i] = {"status": "hand", "reject_reason": "hand_zone"}
                continue
            if _in_hand_band(d["box"], hand_band):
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
            if not _looks_like_tile_face(frame, d["box"]):
                rejected["face"] += 1
                if debug:
                    debug_dets[det_i] = {"status": "rejected", "reject_reason": "not_tile_face"}
                continue
            if debug:
                debug_dets[det_i] = {"status": "kept", "reject_reason": ""}
            table_rows.append({
                "tile": d["tile"],
                "zone": zone,
                "conf": round(float(d["conf"]), 3),
                "box": [round(v, 1) for v in d["box"]],
                # 诊断/追踪用：检测编号、检测置信度与检测标签（分类复核前的原值）
                "det_id": det_i,
                "det_conf": round(float(d["conf"]), 3),
                "det_tile": str(d["tile"]),
            })
        table_rows = _dedupe_rows(table_rows, TABLE_NMS_IOU)
        if not fast or debug:
            if known_boxes and not debug:
                known = [list(b[:4]) for b in known_boxes if b is not None and len(b) >= 4]
                todo = [r for r in table_rows if not _box_in_known(r["box"], known)]
            elif known_boxes and debug:
                # 诊断模式：已锁定的牌也要看到“分类模型会认成什么”（否则无法判断分类错还是记忆保护）
                known = [list(b[:4]) for b in known_boxes if b is not None and len(b) >= 4]
                locked_rows = [r for r in table_rows if _box_in_known(r["box"], known)]
                todo = [r for r in table_rows if not _box_in_known(r["box"], known)]
                if locked_rows:
                    self._refine_table_rows(frame, locked_rows, allowed, debug=True, classify_only=True)
            else:
                todo = table_rows
            self._refine_table_rows(frame, todo, allowed, debug=debug)
        table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        by_zone: dict[str, list[str]] = {}
        for row in table_rows:
            by_zone.setdefault(row["zone"], []).append(row["tile"])

        det_diag: list[dict[str, Any]] = []
        if debug:
            by_det = {r.get("det_id"): r for r in table_rows}
            for det_i, d in enumerate(dets):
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
                })

        hand_conf = (
            sum(r["conf"] for r in hand_rows) / len(hand_rows) if hand_rows else 0.0
        )
        out: dict[str, Any] = {
            "hand": hand_rows,
            "hand_tiles": hand_tiles,
            "hand_conf": round(float(hand_conf), 3),
            "hand_repaired": repaired,
            "table": table_rows,
            "table_by_zone": by_zone,
            "n_dets": len(dets),
            "table_rejected": rejected,
            # 原图宽高：HUD 把检测框（原图坐标）映射到 contain 显示的画面时使用
            "frame_w": int(w),
            "frame_h": int(h),
        }
        if debug:
            out["det_diag"] = det_diag
        return out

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

    def _refine_table_rows(
        self, frame: np.ndarray, rows: list[dict[str, Any]], allowed: set[str],
        debug: bool = False, classify_only: bool = False,
    ) -> None:
        """桌面牌牌名复核（原地修改 ``rows``）。

        - 检测置信度 >= ``TABLE_TRUST_CONF``：直接采用检测模型牌名（实测倾斜牌上高置信度标签可靠）；
        - 其余先做一次 0° 分类，置信度 >= ``TABLE_CLS_ACCEPT`` 直接采用；
        - 仍不确定的按检测置信度从低到高取前 ``TABLE_TTA_MAX_ROWS`` 张，补 90°/180°/270° 三个方向复核
          （复用 0° 概率），最高置信度 >= ``TABLE_CLS_MIN`` 才采用，否则保留检测模型牌名。

        ``debug=True``（识别诊断）：所有行都跑 0° 分类并记录 ``class_top3`` / ``cls_conf``（不改变
        “信任检测标签”的结果）；``classify_only=True`` 时只记录分类结果、绝不改写牌名/置信度。
        """
        if debug:
            pending = list(rows)
        else:
            pending = [r for r in rows if float(r.get("conf") or 0.0) < TABLE_TRUST_CONF]
        if not pending:
            return
        tensors: list[np.ndarray] = []
        spans: list[tuple[int, int]] = []
        for row in pending:
            ts = self._table_crop_tensors(frame, row, rotations=(0,))
            spans.append((len(tensors), len(tensors) + len(ts)))
            tensors.extend(ts)
        probs0 = self._classify_tensors(tensors)

        low: list[tuple[float, int, np.ndarray]] = []
        for i, (row, (start, end)) in enumerate(zip(pending, spans)):
            chunk = probs0[start:end]
            if not chunk:
                continue
            p = chunk[0]
            idx = int(np.argmax(p))
            tile = class_to_tile(CLS_ORDER[idx])
            conf = float(p[idx])
            if debug or row.get("class_top3") is None:
                row["class_top3"] = _top3_probs(p, allowed)
                row["cls_conf"] = round(conf, 3)
                row["cls_tile"] = tile or ""
            if classify_only:
                continue
            trusted = float(row.get("det_conf") if row.get("det_conf") is not None else row.get("conf") or 0.0) >= TABLE_TRUST_CONF
            if tile in allowed and conf >= TABLE_CLS_ACCEPT and not (debug and trusted):
                row["tile"] = tile
                row["conf"] = round(conf, 3)
                row["cls_source"] = "cls0"
            else:
                low.append((float(row.get("conf") or 0.0), i, p))
        if classify_only or not low:
            return
        low.sort(key=lambda item: item[0])
        low = low[:TABLE_TTA_MAX_ROWS]

        rot_tensors: list[np.ndarray] = []
        rot_spans: list[tuple[int, int]] = []
        for _, i, _ in low:
            ts = self._table_crop_tensors(frame, pending[i], rotations=TABLE_TTA_ROTATIONS)
            rot_spans.append((len(rot_tensors), len(rot_tensors) + len(ts)))
            rot_tensors.extend(ts)
        rot_probs = self._classify_tensors(rot_tensors)
        for (_, i, p0), (start, end) in zip(low, rot_spans):
            trusted = float(
                pending[i].get("det_conf") if pending[i].get("det_conf") is not None
                else (pending[i].get("conf") or 0.0)
            ) >= TABLE_TRUST_CONF
            if debug and trusted:
                # 诊断模式：高置信度检测标签本来就会被采用，Top3 已在首轮记录；这里不改判
                continue
            best_tile, best_conf = None, 0.0
            best_probs = p0
            for p in [p0, *rot_probs[start:end]]:
                idx = int(np.argmax(p))
                conf = float(p[idx])
                tile = class_to_tile(CLS_ORDER[idx])
                if tile in allowed and conf > best_conf:
                    best_tile, best_conf = tile, conf
                    best_probs = p
            if debug:
                pending[i]["class_top3"] = _top3_probs(best_probs, allowed)
                pending[i]["cls_conf"] = round(float(np.max(best_probs)), 3)
                pending[i]["cls_tile"] = best_tile or ""
                pending[i]["cls_source"] = "tta"
            if best_tile is not None and best_conf >= TABLE_CLS_MIN:
                pending[i]["tile"] = best_tile
                pending[i]["conf"] = round(best_conf, 3)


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


def _box_in_known(box: Sequence[float], known: Sequence[Sequence[float]]) -> bool:
    """检测框中心是否落在任一已知（已锁定）牌框内（略外扩）——同一张牌的重复检测。"""
    if not known:
        return False
    bcx = (float(box[0]) + float(box[2])) / 2.0
    bcy = (float(box[1]) + float(box[3])) / 2.0
    bw = max(1.0, float(box[2]) - float(box[0]))
    bh = max(1.0, float(box[3]) - float(box[1]))
    for kb in known:
        kw = max(1.0, float(kb[2]) - float(kb[0]))
        kh = max(1.0, float(kb[3]) - float(kb[1]))
        if (float(kb[0]) - 0.15 * kw <= bcx <= float(kb[2]) + 0.15 * kw
                and float(kb[1]) - 0.15 * kh <= bcy <= float(kb[3]) + 0.15 * kh):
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
    rows: Sequence[dict[str, Any]], iou_thr: float = 0.35, center_ratio: float = 0.60
) -> list[dict[str, Any]]:
    """去掉指向同一张牌的重复检测框（保留置信度更高的）。

    桌面牌是斜着摆的，同一个牌面常被检出 2~3 个不同角度/大小的框：它们的 IoU 可能不高，
    但中心几乎重合（实测同一张牌两个框中心只差 10~60px）。这里同时按 IoU 和
    “中心落在对方框内（按较小边长比例）”去重，解决一张牌叠好几个框的问题。
    """
    kept: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: -float(r.get("conf") or 0.0)):
        box = row["box"]
        dup = False
        for k in kept:
            kb = k["box"]
            if _iou(box, kb) > iou_thr:
                dup = True
                break
            ax, ay = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            bx, by = (kb[0] + kb[2]) / 2.0, (kb[1] + kb[3]) / 2.0
            aw, ah = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
            bw, bh = max(1.0, kb[2] - kb[0]), max(1.0, kb[3] - kb[1])
            if (abs(ax - bx) <= center_ratio * min(aw, bw)
                    and abs(ay - by) <= center_ratio * min(ah, bh)):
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
