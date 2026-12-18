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
3. 桌面可见牌：低阈值候选 → NMS 去重 → 牌名复核（检测置信度 >= ``TABLE_TRUST_CONF`` 直接采用；
   否则 0° 单张分类，>= ``TABLE_CLS_ACCEPT`` 采用；仍不确定的取检测置信度最低的至多
   ``TABLE_TTA_MAX_ROWS`` 张补 90°/180°/270° 复核）→ 按画面区域粗分“我/下家/对家/上家”。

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
import threading
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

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
CLS_INPUT_SIZE = 224
CLS_BATCH_SIZE = 4            # 分类模型批量大小（实测 4 张/批吞吐最好）

# 手牌裁剪变体：(左右各裁掉的比例, 上下各外扩的比例)
HAND_CROP_VARIANTS = ((0.0, 0.0), (0.0, 0.04), (0.05, 0.04))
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
                with contextlib.redirect_stdout(io.StringIO()):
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
        with contextlib.redirect_stdout(io.StringIO()):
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
    ) -> dict[str, Any]:
        """识别一帧：本家手牌 + 桌面可见牌（按区域）。

        ``fast=True`` 时跳过桌面牌的分类复核（只用检测标签），用于播放时识别线程跟不上、
        需要优先保证画面与结果新鲜的场景；手牌识别流程不受影响。

        ``known_boxes``：牌桌记忆里已锁定的牌框（当前帧坐标）。与这些框重合的桌面牌
        不再送分类复核（牌名/归属由记忆负责），只保留检测结果用于位置匹配，省分类耗时。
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
        hand_tiles = [r["tile"] for r in hand_rows]

        # 2) 桌面可见牌（手牌区域之外）：低阈值候选 → NMS → 分类复核
        table_rows: list[dict[str, Any]] = []
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            bw, bh = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            zone = zone_of_box(cx, cy, w, h)
            if zone == "hand":
                continue
            if float(d["conf"]) < TABLE_MIN_CONF:
                continue
            if bw < 0.02 * w or bh < 0.015 * h or bw > 0.30 * w:
                continue
            if _looks_like_tile_back(frame, d["box"]):
                continue
            table_rows.append({
                "tile": d["tile"],
                "zone": zone,
                "conf": round(float(d["conf"]), 3),
                "box": [round(v, 1) for v in d["box"]],
            })
        table_rows = _dedupe_rows(table_rows, TABLE_NMS_IOU)
        if not fast:
            if known_boxes:
                known = [list(b[:4]) for b in known_boxes if b is not None and len(b) >= 4]
                todo = [r for r in table_rows if not _box_in_known(r["box"], known)]
            else:
                todo = table_rows
            self._refine_table_rows(frame, todo, allowed)
        table_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
        by_zone: dict[str, list[str]] = {}
        for row in table_rows:
            by_zone.setdefault(row["zone"], []).append(row["tile"])

        hand_conf = (
            sum(r["conf"] for r in hand_rows) / len(hand_rows) if hand_rows else 0.0
        )
        return {
            "hand": hand_rows,
            "hand_tiles": hand_tiles,
            "hand_conf": round(float(hand_conf), 3),
            "table": table_rows,
            "table_by_zone": by_zone,
            "n_dets": len(dets),
            # 原图宽高：HUD 把检测框（原图坐标）映射到 contain 显示的画面时使用
            "frame_w": int(w),
            "frame_h": int(h),
        }

    def _refine_table_rows(
        self, frame: np.ndarray, rows: list[dict[str, Any]], allowed: set[str]
    ) -> None:
        """桌面牌牌名复核（原地修改 ``rows``）。

        - 检测置信度 >= ``TABLE_TRUST_CONF``：直接采用检测模型牌名（实测倾斜牌上高置信度标签可靠）；
        - 其余先做一次 0° 分类，置信度 >= ``TABLE_CLS_ACCEPT`` 直接采用；
        - 仍不确定的按检测置信度从低到高取前 ``TABLE_TTA_MAX_ROWS`` 张，补 90°/180°/270° 三个方向复核
          （复用 0° 概率），最高置信度 >= ``TABLE_CLS_MIN`` 才采用，否则保留检测模型牌名。
        """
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
            if tile in allowed and conf >= TABLE_CLS_ACCEPT:
                row["tile"] = tile
                row["conf"] = round(conf, 3)
            else:
                low.append((float(row.get("conf") or 0.0), i, p))
        if not low:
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
            best_tile, best_conf = None, 0.0
            for p in [p0, *rot_probs[start:end]]:
                idx = int(np.argmax(p))
                conf = float(p[idx])
                tile = class_to_tile(CLS_ORDER[idx])
                if tile in allowed and conf > best_conf:
                    best_tile, best_conf = tile, conf
            if best_tile is not None and best_conf >= TABLE_CLS_MIN:
                pending[i]["tile"] = best_tile
                pending[i]["conf"] = round(best_conf, 3)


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
