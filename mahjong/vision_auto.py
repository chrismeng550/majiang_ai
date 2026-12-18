# -*- coding: utf-8 -*-
"""自动牌面识别（本地 ONNX 模型，无需联网）。

模型
----
- 检测：``models/mahjong-detect-ed-s-640.onnx``（easydetect D-FINE，34 类麻将牌，640 输入）；
- 分类：``models/mahjong-cls-ed-s-224.onnx``（麻将牌单张分类，224 输入，用于本家手牌复核）。

能力与边界
----------
- 本家手牌（画面下方、正面朝向镜头）：检测 + 单张分类复核，可见时自动给出 13/14 张牌；
- 桌面可见牌：对整帧检测，按画面区域粗略归属（我 / 下家 / 对家 / 上家），
  被手遮挡、角度过大或太小的牌会漏检，分类也可能出错，界面会标注“自动识别（可见部分）”；
- 不做动作/回合识别，也不做真实牌面追踪；暗牌推断在 ``hand_analysis`` 中按未见牌池做概率估计。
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

_YOLO_NAMES = (
    [f"{r}m" for r in range(1, 10) for _ in range(1)]  # 占位，下面按模型元数据顺序重建
)
_YOLO_NAMES = []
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
_CLASS_TO_TILE = {}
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
    if ny >= 0.67:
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

        self._detector = Detector(str(self.detector_path))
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
                    self._detector(blank)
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
            result = self._detector(frame)[0]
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
            if ccy < 0.67 * h:
                continue
            if bw_ < 0.025 * w or bw_ > 0.18 * w or bh_ < 0.10 * h or bh_ > 0.25 * h:
                continue
            if not (0.50 <= bw_ / max(1.0, bh_) <= 2.0):
                continue
            rows.append({
                "tile": tile,
                "raw_name": tile,
                "conf": float(confs[i]),
                "box": [float(bx), float(by), float(bx + bw_), float(by + bh_)],
            })
        return rows

    def _classify_crops(self, frame: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[tuple[str, float]]:
        """对裁剪出的牌面做单张分类，返回 (tile, prob)。"""
        if not boxes:
            return []
        self._ensure_loaded()
        h, w = frame.shape[:2]
        batch = []
        for x1, y1, x2, y2 in boxes:
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            pad_x, pad_y = bw * 0.06, bh * 0.06
            cx1 = max(0, int(round(x1 - pad_x)))
            cy1 = max(0, int(round(y1 - pad_y)))
            cx2 = min(w, int(round(x2 + pad_x)))
            cy2 = min(h, int(round(y2 + pad_y)))
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                crop = np.zeros((224, 224, 3), dtype=np.uint8)
            img = cv2.resize(crop, (224, 224))
            rgb = img[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
            batch.append(np.transpose(rgb, (2, 0, 1)))
        probs = self._classifier.run(None, {"image": np.stack(batch).astype(np.float32)})[0]
        out: list[tuple[str, float]] = []
        for row in probs:
            idx = int(np.argmax(row))
            out.append((CLS_ORDER[idx], float(row[idx])))
        return out

    # ------------------------------------------------------------------ 对外接口
    def analyze_frame(self, frame: np.ndarray, rules: Mapping[str, Any]) -> dict[str, Any]:
        """识别一帧：本家手牌 + 桌面可见牌（按区域）。"""
        from .rules import get_tile_spec

        spec = get_tile_spec(rules)
        allowed = set(spec.tiles)
        h, w = frame.shape[:2]
        with self._lock:
            dets = self._detect(frame)
        dets = [d for d in dets if d["tile"] in allowed]
        if not dets:
            return {
                "hand": [], "hand_tiles": [], "hand_conf": 0.0,
                "table": [], "table_by_zone": {}, "n_dets": 0,
            }

        # 1) 本家手牌：画面下方、面积适中、横向排列的牌 → 单张分类复核
        hand_candidates: list[dict[str, Any]] = []
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            bw, bh = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if cy < 0.67 * h:
                continue
            if bw < 0.025 * w or bw > 0.18 * w or bh < 0.10 * h or bh > 0.25 * h:
                continue
            if not (0.50 <= bw / max(1.0, bh) <= 2.0):
                continue
            hand_candidates.append(d)
        # 2) YOLO 手牌模型补充（D-FINE 偶有漏检时补齐）
        for d in self._detect_hand_yolo(frame):
            if d["tile"] in allowed:
                hand_candidates.append(d)
        hand_candidates.sort(key=lambda d: -d["conf"])
        # 去重叠：两个检测框中心足够近、尺寸相近时视为同一张牌（不同模型/锚点可能重复）
        kept: list[dict[str, Any]] = []
        for d in hand_candidates:
            if any(_same_tile(d["box"], k["box"]) for k in kept):
                continue
            kept.append(d)
        kept = kept[:14]
        kept.sort(key=lambda d: d["box"][0])
        hand_tiles: list[str] = []
        hand_rows: list[dict[str, Any]] = []
        if kept:
            cls_res = self._classify_crops(frame, [d["box"] for d in kept])
            for d, (cls_raw, cls_prob) in zip(kept, cls_res):
                cls_tile = class_to_tile(cls_raw)
                final_tile = cls_tile if (cls_tile in allowed and cls_prob >= 0.20) else d["tile"]
                hand_rows.append({
                    "tile": final_tile,
                    "conf": round(float(cls_prob if final_tile == cls_tile else d["conf"]), 3),
                    "box": [round(v, 1) for v in d["box"]],
                })
                hand_tiles.append(final_tile)

        # 2) 桌面可见牌（手牌区域之外）
        table_rows: list[dict[str, Any]] = []
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            bw, bh = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            zone = zone_of_box(cx, cy, w, h)
            if zone == "hand":
                continue
            if d["conf"] < 0.45:
                continue
            if bw < 0.02 * w or bh < 0.015 * h or bw > 0.30 * w:
                continue
            table_rows.append({
                "tile": d["tile"],
                "zone": zone,
                "conf": round(float(d["conf"]), 3),
                "box": [round(v, 1) for v in d["box"]],
            })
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
