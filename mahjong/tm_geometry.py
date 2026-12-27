# -*- coding: utf-8 -*-
"""牌桌记忆的几何与帧间运动工具（从 table_memory.py 抽出的纯函数层）。

只包含无业务状态的几何计算与 ORB 全局运动估计，不依赖 TableMemory 或任何
识别/数据库模块。原 ``table_memory.py`` 通过 re-export 保持全部对外导入路径不变。
"""
from __future__ import annotations

import threading
from typing import Any, Optional, Sequence

import numpy as np

try:  # 与 video.py 一致：OpenCV 可选
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 取决于本机环境
    cv2 = None  # type: ignore


# ---------------------------------------------------------------------------
# 几何工具
# ---------------------------------------------------------------------------

def as_box(value: Any) -> Optional[list[float]]:
    """把 [x1,y1,x2,y2] 解析成合法的框；无效返回 None。"""
    if not value or not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        box = [float(v) for v in value[:4]]
    except (TypeError, ValueError):
        return None
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _size(box: Sequence[float]) -> tuple[float, float]:
    return (max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1]))


def tile_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """两个框中心的距离，以“一张牌”为单位（1.0 ≈ 错开一整张牌）。"""
    acx, acy = _center(a)
    bcx, bcy = _center(b)
    aw, ah = _size(a)
    bw, bh = _size(b)
    return max(abs(acx - bcx) / max(aw, bw), abs(acy - bcy) / max(ah, bh))


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def box_covered(box: Sequence[float], known: Sequence[Sequence[float]], expand: float = 0.25) -> bool:
    """``box`` 的中心是否落在任一 ``known`` 框（外扩 ``expand``）里——同一张牌的重复检测。"""
    cx, cy = _center(box)
    for k in known or ():
        kw, kh = _size(k)
        if (k[0] - kw * expand <= cx <= k[2] + kw * expand
                and k[1] - kh * expand <= cy <= k[3] + kh * expand):
            return True
    return False


def warp_box(box: Sequence[float], matrix: Any) -> Optional[list[float]]:
    """用 2×3 仿射或 3×3 单应矩阵变换框的四个角，返回变换后的外接框。"""
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape == (2, 3):
        m = np.vstack([m, [0.0, 0.0, 1.0]])
    if m.shape != (3, 3):
        return None
    pts = np.array(
        [[box[0], box[1], 1.0], [box[2], box[1], 1.0], [box[2], box[3], 1.0], [box[0], box[3], 1.0]]
    )
    out = pts @ m.T
    if not np.all(np.isfinite(out)):
        return None
    w = out[:, 2]
    if np.any(np.abs(w) < 1e-9):
        return None
    xs, ys = out[:, 0] / w, out[:, 1] / w
    moved = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
    if moved[2] - moved[0] < 1.0 or moved[3] - moved[1] < 1.0:
        return None
    return moved


# ---------------------------------------------------------------------------
# 帧间运动估计（镜头补偿）
# ---------------------------------------------------------------------------

_ORB: Any = None
_ORB_LOCK = threading.Lock()


def _small_gray(frame: Any, max_side: int = 640) -> Optional[np.ndarray]:
    """整帧转灰度并缩到最长边 ``max_side``（运动估计用，返回前会拷贝避免引用整段视频帧）。"""
    if cv2 is None or frame is None or getattr(frame, "size", 0) == 0:
        return None
    h, w = frame.shape[:2]
    r = min(1.0, float(max_side) / max(1.0, float(max(h, w))))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if r < 1.0:
        gray = cv2.resize(gray, (max(1, int(round(w * r))), max(1, int(round(h * r)))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(gray)


def _plausible(matrix: np.ndarray, width: int, height: int) -> bool:
    """变换后的画面不能跑出原画面太远，也不能缩放得离谱。"""
    corners = np.array([[0, 0, 1.0], [width, 0, 1.0], [width, height, 1.0], [0, height, 1.0]])
    out = corners @ matrix.T
    if not np.all(np.isfinite(out)) or np.any(np.abs(out[:, 2]) < 1e-9):
        return False
    pts = out[:, :2] / out[:, 2:3]
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    if not (-0.5 * width <= cx <= 1.5 * width and -0.5 * height <= cy <= 1.5 * height):
        return False
    area = 0.5 * abs(float(np.dot(pts[:, 0], np.roll(pts[:, 1], 1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], 1))))
    ratio = area / max(1.0, float(width * height))
    return 0.2 <= ratio <= 5.0


def estimate_motion(
    prev_gray: Any,
    gray: Any,
    orig_size: Optional[Sequence[int]] = None,
) -> Optional[np.ndarray]:
    """估计 ``prev_gray`` → ``gray`` 的全局运动，返回 3×3 单应矩阵；估不出返回 None。

    用 ORB 特征 + 比率筛选 + RANSAC 单应（桌面近似平面，镜头平移/转动/轻微缩放都适用），
    手、挥动的牌等运动物体是 RANSAC 的外点，不影响结果。

    ``orig_size`` 为原图 ``(width, height)``：传入缩略灰度图时，返回矩阵会换算回原图坐标；
    不传则按传入灰度图的坐标返回。
    """
    global _ORB
    if cv2 is None or prev_gray is None or gray is None:
        return None
    if prev_gray.shape != gray.shape:
        return None
    height, width = gray.shape[:2]
    with _ORB_LOCK:
        if _ORB is None:
            _ORB = cv2.ORB_create(nfeatures=800)
        orb = _ORB
    ka, da = orb.detectAndCompute(prev_gray, None)
    kb, db = orb.detectAndCompute(gray, None)
    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    candidates = []
    homography, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if homography is not None and inliers is not None and int(inliers.sum()) >= 10:
        candidates.append(homography)
    affine, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if affine is not None and inliers is not None and int(inliers.sum()) >= 6:
        candidates.append(np.vstack([affine, [0.0, 0.0, 1.0]]))
    if not candidates:
        return None
    if orig_size is not None:
        ow, oh = float(orig_size[0]), float(orig_size[1])
        sx = ow / max(1.0, float(width))
        sy = oh / max(1.0, float(height))
        scale = np.diag([sx, sy, 1.0])
        inv_scale = np.diag([1.0 / sx, 1.0 / sy, 1.0])
        check_w, check_h = int(ow), int(oh)
    else:
        scale = inv_scale = None
        check_w, check_h = int(width), int(height)
    # 缩略图坐标 → 原图坐标：H_full = S · H_small · S⁻¹
    for matrix in candidates:
        full = matrix if scale is None else (scale @ matrix @ inv_scale)
        if _plausible(full, check_w, check_h):
            return full
    return None


# ---------------------------------------------------------------------------
# 跟踪辅助
# ---------------------------------------------------------------------------

def _area(box: Sequence[float]) -> float:
    return max(1.0, float(box[2]) - float(box[0])) * max(1.0, float(box[3]) - float(box[1]))


def _adjacent(a: Sequence[float], b: Sequence[float], dist_thr: float, ratio_thr: float) -> bool:
    """两个框是否挨着：中心距离不超过 ``dist_thr`` 张牌，且大小相差不超过 ``ratio_thr`` 倍。"""
    ratio = _area(a) / _area(b)
    if ratio > ratio_thr or ratio < 1.0 / ratio_thr:
        return False
    return tile_distance(a, b) <= dist_thr
