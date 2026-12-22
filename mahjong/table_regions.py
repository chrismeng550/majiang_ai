# -*- coding: utf-8 -*-
"""牌桌区域锁定与“谁的手伸进来”判定（第一视角/手持镜头）。

为什么需要它
------------
在这段第一视角视频里，三家打出的牌都落在骰子盘旁边同一小块区域（中心相差不到 100 像素），
**按“牌落在哪个区域”分不出是谁打的**；能分清的是“谁的手/袖子从哪一侧伸进来把牌放下”。
本模块提供两件事：

1. **区域锁定（RegionLock）**
   - 开局用颜色找绿色/蓝色牌墙，围出的范围就是牌桌；据此把画面划成
     上=对家、左=上家、右=下家、下=本家 四块区域（归一化坐标 0~1，和分辨率无关）。
   - 按视频保存一次（``data/learning/regions/<video_key>.json``）；之后每帧用帧间运动矩阵
     把区域跟着镜头一起推；镜头大范围转动（位移超过阈值）时用当前画面重新锁定。
   - 区域只用于“牌出现在哪一片”“手从哪边来”的提示，**不直接决定归属**（归属还结合手牌证据
     与轮转校验，见 ``table_memory``）。

2. **手来向判定（detect_hand_origin）**
   - 新牌出现时回看前 2~3 秒的几帧：找“在动的肤色区域”（手/手臂），看它从画面哪一侧伸进来：
     上 → 对家、左 → 上家、右 → 下家、下 → 我。
   - 返回玩家、置信度、得票；看不清/没拍到返回空玩家（调用方应把归属标“?”等用户点一下）。

本模块不依赖识别模型；OpenCV 延迟导入，缺 OpenCV 时区域/手来向函数会安全返回空结果。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

try:  # 与 video.py 一致：OpenCV 可选
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 取决于本机环境
    cv2 = None  # type: ignore

from .learning import resolve_dir, video_key

ZONES = ("我", "下家", "对家", "上家")
SIDE_TO_PLAYER = {"top": "对家", "left": "上家", "right": "下家", "bottom": "我"}
REGION_VERSION = 1
# 镜头单帧位移超过画面短边的这个比例 → 认为镜头大范围转动，需要重新锁定区域
RELOCK_SHIFT = 0.16


# ---------------------------------------------------------------------------
# 基础几何
# ---------------------------------------------------------------------------

# 第一视角牌桌的副露带（归一化坐标 0~1，基于 1920x1080 实测，见 outputs/region_design/regions.json）。
# 碰/吃/杠 的明牌摆在各家牌墙前方这一条带里，不是打出去的牌；用于把副露从“牌河归属”里区分出来。
MELD_ZONES: dict[str, list[list[float]]] = {
    # 本家副露带：实测（labels_v3 120/180/300/308/311s）本家亮出的碰/吃牌摆在立着手牌正上方
    # 这一横排（x≈0.41~0.71、y≈0.586~0.598），不是打出去的牌。
    "我": [[0.36, 0.555], [0.78, 0.555], [0.78, 0.625], [0.36, 0.625]],
    "上家": [[0.15, 0.24], [0.35, 0.24], [0.35, 0.43], [0.15, 0.43]],
    "对家": [[0.36, 0.205], [0.65, 0.205], [0.65, 0.265], [0.36, 0.265]],
    "下家": [[0.66, 0.24], [0.86, 0.24], [0.86, 0.45], [0.66, 0.45]],
}


def meld_zone_at(nx: float, ny: float) -> str:
    """归一化点落在哪一家的副露带里；不在任何副露带返回 ""。"""
    for player in ZONES:
        poly = MELD_ZONES.get(player)
        if poly and _point_in_poly(float(nx), float(ny), poly):
            return player
    return ""


def meld_zone_of_box(box: Sequence[float], frame_w: int, frame_h: int) -> str:
    """像素框中心落在哪一家的副露带里；框无效或不在副露带返回 ""。"""
    if not box or len(box) < 4 or frame_w <= 0 or frame_h <= 0:
        return ""
    cx = (float(box[0]) + float(box[2])) / 2.0 / float(frame_w)
    cy = (float(box[1]) + float(box[3])) / 2.0 / float(frame_h)
    return meld_zone_at(cx, cy)


def _norm_rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    x0, x1 = max(0.0, min(1.0, min(x0, x1))), max(0.0, min(1.0, max(x0, x1)))
    y0, y1 = max(0.0, min(1.0, min(y0, y1))), max(0.0, min(1.0, max(y0, y1)))
    return [[round(x0, 4), round(y0, 4)], [round(x1, 4), round(y0, 4)],
            [round(x1, 4), round(y1, 4)], [round(x0, 4), round(y1, 4)]]


def _point_in_poly(x: float, y: float, poly: Sequence[Sequence[float]]) -> bool:
    """射线法判断点是否在多边形内（归一化坐标）。"""
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _poly_center(poly: Sequence[Sequence[float]]) -> tuple[float, float]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _apply_h(matrix: Any, x: float, y: float) -> Optional[tuple[float, float]]:
    try:
        m = np.asarray(matrix, dtype=np.float64)
        if m.shape == (2, 3):
            m = np.vstack([m, [0.0, 0.0, 1.0]])
        if m.shape != (3, 3):
            return None
        out = m @ np.array([x, y, 1.0], dtype=np.float64)
        if abs(out[2]) < 1e-9:
            return None
        return float(out[0] / out[2]), float(out[1] / out[2])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 区域锁定
# ---------------------------------------------------------------------------

@dataclass
class RegionLock:
    """一次牌桌区域锁定（全部坐标为画面归一化 0~1）。"""

    method: str = "fallback"          # auto（牌墙颜色自动）/ manual（人工给四点）/ fallback（整帧兜底）
    reference_t: float = 0.0          # 锁定时对应的视频时间（秒）
    quad: list[list[float]] = field(default_factory=list)       # 牌桌外框四点多边形
    zones: dict[str, list[list[float]]] = field(default_factory=dict)  # 玩家 → 区域多边形
    confidence: float = 0.0
    video_key: str = ""
    version: int = REGION_VERSION

    def zone_at(self, x: float, y: float) -> str:
        """归一化坐标点属于哪家区域（本家/下家/对家/上家）；中间牌河/桌外返回 ""。"""
        for player in ("对家", "上家", "下家", "我"):
            poly = self.zones.get(player)
            if poly and _point_in_poly(x, y, poly):
                return player
        return ""

    def zone_of_box(self, box: Sequence[float], frame_w: int, frame_h: int) -> str:
        """像素框中心落在哪家区域。"""
        if not box or len(box) < 4 or frame_w <= 0 or frame_h <= 0:
            return ""
        cx = (float(box[0]) + float(box[2])) / 2.0 / float(frame_w)
        cy = (float(box[1]) + float(box[3])) / 2.0 / float(frame_h)
        return self.zone_at(cx, cy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": int(self.version),
            "method": self.method,
            "reference_t": float(self.reference_t),
            "quad": [[float(p[0]), float(p[1])] for p in self.quad],
            "zones": {k: [[float(p[0]), float(p[1])] for p in v] for k, v in self.zones.items()},
            "confidence": float(self.confidence),
            "video_key": self.video_key,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RegionLock":
        zones: dict[str, list[list[float]]] = {}
        raw_zones = data.get("zones") or {}
        if isinstance(raw_zones, Mapping):
            for player, poly in raw_zones.items():
                if player in ZONES and isinstance(poly, (list, tuple)) and len(poly) >= 3:
                    zones[str(player)] = [[float(p[0]), float(p[1])] for p in poly]
        quad = [[float(p[0]), float(p[1])] for p in (data.get("quad") or []) if len(p) >= 2]
        return cls(
            method=str(data.get("method") or "fallback"),
            reference_t=float(data.get("reference_t") or 0.0),
            quad=quad,
            zones=zones,
            confidence=float(data.get("confidence") or 0.0),
            video_key=str(data.get("video_key") or ""),
            version=int(data.get("version") or REGION_VERSION),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "locked": bool(self.zones),
            "method": self.method,
            "confidence": round(float(self.confidence), 3),
            "reference_t": round(float(self.reference_t), 3),
            "zones": {k: v for k, v in self.zones.items()},
            "quad": self.quad,
        }


def wall_mask(frame: Any) -> Optional[np.ndarray]:
    """绿色/蓝色牌墙的颜色掩码（0/255），用于自动找牌桌范围。"""
    if cv2 is None or frame is None or getattr(frame, "size", 0) == 0:
        return None
    try:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, np.array([35, 55, 35]), np.array([92, 255, 255]))
        blue = cv2.inRange(hsv, np.array([92, 50, 35]), np.array([132, 255, 255]))
        mask = cv2.bitwise_or(green, blue)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return mask
    except Exception:
        return None


def detect_table_quad_norm(frame: Any) -> tuple[list[list[float]], float]:
    """从绿/蓝牌墙自动找牌桌外框（归一化四点 + 置信度）；找不到返回 ([], 0)。"""
    mask = wall_mask(frame)
    if mask is None or cv2 is None:
        return [], 0.0
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return [], 0.0
    try:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    except Exception:
        return [], 0.0
    min_area = 0.0015 * w * h
    keep = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not keep:
        return [], 0.0
    pts = np.vstack([c.reshape(-1, 2) for c in keep]).astype(np.float32)
    if len(pts) < 4:
        return [], 0.0
    # 用分位数取外框（抗零星误检），牌墙围出的范围略大于实际桌面
    x0, x1 = np.percentile(pts[:, 0], [2, 98])
    y0, y1 = np.percentile(pts[:, 1], [2, 98])
    bw, bh = float(x1 - x0) / w, float(y1 - y0) / h
    if bw < 0.25 or bh < 0.25:
        return [], 0.0
    # 牌墙在桌面上，向外扩一点让四家的牌河/手都落在框内
    x0n = max(0.0, float(x0) / w - 0.02)
    x1n = min(1.0, float(x1) / w + 0.02)
    y0n = max(0.0, float(y0) / h - 0.02)
    y1n = min(1.0, float(y1) / h + 0.02)
    quad = _norm_rect(x0n, y0n, x1n, y1n)
    wall_frac = float(np.count_nonzero(mask)) / float(w * h)
    confidence = min(1.0, 0.45 + wall_frac * 8.0) * min(1.0, (bw * bh) / 0.30)
    return quad, round(float(confidence), 3)


def _zones_from_quad(quad: Sequence[Sequence[float]]) -> dict[str, list[list[float]]]:
    """按牌桌外框划出四家区域：上=对家、左=上家、右=下家、下=我，中间留给牌河。"""
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return {
        "对家": _norm_rect(cx - 0.36 * w, y0, cx + 0.36 * w, y0 + 0.30 * h),
        "上家": _norm_rect(x0, y0 + 0.06 * h, x0 + 0.24 * w, y1 - 0.18 * h),
        "下家": _norm_rect(x1 - 0.24 * w, y0 + 0.06 * h, x1, y1 - 0.18 * h),
        "我": _norm_rect(cx - 0.42 * w, y1 - 0.22 * h, cx + 0.42 * w, 1.0),
    }


def build_region_lock(
    frame: Any,
    t: float = 0.0,
    manual_quad: Optional[Sequence[Sequence[float]]] = None,
    video_path: Optional[str | Path] = None,
) -> RegionLock:
    """锁定牌桌区域：优先用人工四点，其次自动找牌墙，找不到时用整帧兜底。"""
    vkey = video_key(video_path) if video_path is not None else ""
    if manual_quad is not None and len(manual_quad) >= 4:
        quad = [[float(p[0]), float(p[1])] for p in manual_quad[:4]]
        return RegionLock(
            method="manual", reference_t=float(t), quad=quad,
            zones=_zones_from_quad(quad), confidence=1.0, video_key=vkey,
        )
    quad, conf = detect_table_quad_norm(frame)
    if quad:
        return RegionLock(
            method="auto", reference_t=float(t), quad=quad,
            zones=_zones_from_quad(quad), confidence=float(conf), video_key=vkey,
        )
    fallback = _norm_rect(0.02, 0.04, 0.98, 0.96)
    return RegionLock(
        method="fallback", reference_t=float(t), quad=fallback,
        zones=_zones_from_quad(fallback), confidence=0.2, video_key=vkey,
    )


def warp_region_lock(
    lock: RegionLock, motion: Any, frame_w: int, frame_h: int,
) -> RegionLock:
    """用帧间运动矩阵（像素坐标 2×3/3×3）把区域跟着镜头一起推。"""
    if motion is None or frame_w <= 0 or frame_h <= 0:
        return lock

    def _warp_poly(poly: Sequence[Sequence[float]]) -> list[list[float]]:
        out: list[list[float]] = []
        for p in poly:
            px, py = float(p[0]) * frame_w, float(p[1]) * frame_h
            moved = _apply_h(motion, px, py)
            if moved is None:
                return [[float(q[0]), float(q[1])] for q in poly]
            out.append([round(max(0.0, min(1.0, moved[0] / frame_w)), 4),
                        round(max(0.0, min(1.0, moved[1] / frame_h)), 4)])
        return out

    return RegionLock(
        method=lock.method, reference_t=lock.reference_t,
        quad=_warp_poly(lock.quad),
        zones={k: _warp_poly(v) for k, v in lock.zones.items()},
        confidence=lock.confidence, video_key=lock.video_key, version=lock.version,
    )


def motion_shift(motion: Any, frame_w: int, frame_h: int) -> float:
    """运动矩阵造成的画面位移（按画面短边归一化；0 表示没动）。"""
    if motion is None or frame_w <= 0 or frame_h <= 0:
        return 0.0
    base = min(frame_w, frame_h)
    pts = [(frame_w * 0.5, frame_h * 0.5), (frame_w * 0.15, frame_h * 0.15),
           (frame_w * 0.85, frame_h * 0.15), (frame_w * 0.15, frame_h * 0.85),
           (frame_w * 0.85, frame_h * 0.85)]
    shifts: list[float] = []
    for x, y in pts:
        moved = _apply_h(motion, x, y)
        if moved is None:
            continue
        shifts.append(math.hypot(moved[0] - x, moved[1] - y) / base)
    return max(shifts) if shifts else 0.0


def should_relock(lock: RegionLock, motion: Any, frame_w: int, frame_h: int) -> bool:
    """镜头大范围转动/位移时重新锁定区域。"""
    if lock.method == "manual":
        return False   # 人工标定的四点：仍跟随运动矩阵，不自动覆盖
    return motion_shift(motion, frame_w, frame_h) >= RELOCK_SHIFT


# ---------------------------------------------------------------------------
# 区域锁定的按视频保存
# ---------------------------------------------------------------------------

def _regions_dir(learning_dir: Optional[str | Path] = None) -> Path:
    return resolve_dir(learning_dir) / "regions"


def save_region_lock(
    video_path: str | Path,
    lock: RegionLock,
    learning_dir: Optional[str | Path] = None,
) -> str:
    """按视频保存区域锁定（同一视频只保存一份，下次打开直接复用）。"""
    ldir = resolve_dir(learning_dir)
    out_dir = ldir / "regions"
    out_dir.mkdir(parents=True, exist_ok=True)
    vkey = video_key(video_path)
    lock.video_key = vkey
    path = out_dir / f"{vkey}.json"
    path.write_text(json.dumps(lock.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def load_region_lock(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> Optional[RegionLock]:
    """读取本视频保存的区域锁定；没有/损坏返回 None。"""
    path = _regions_dir(learning_dir) / f"{video_key(video_path)}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        lock = RegionLock.from_dict(data)
        if not lock.zones:
            return None
        return lock
    except Exception:
        return None


def clear_region_lock(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> bool:
    path = _regions_dir(learning_dir) / f"{video_key(video_path)}.json"
    if path.exists():
        try:
            path.unlink()
            return True
        except Exception:
            return False
    return False


# ---------------------------------------------------------------------------
# 手来向：看谁的手/袖子从哪一侧伸进来放牌
# ---------------------------------------------------------------------------

def skin_mask(frame: Any) -> Optional[np.ndarray]:
    """肤色掩码（YCrCb 阈值 + 形态学去噪），用于找画面里的手/手臂。"""
    if cv2 is None or frame is None or getattr(frame, "size", 0) == 0:
        return None
    try:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, np.array([35, 133, 77]), np.array([255, 180, 130]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return mask
    except Exception:
        return None


def _side_of_point(cx: float, cy: float) -> str:
    """归一化点最靠近画面哪条边：top/left/right/bottom。"""
    dists = {"top": cy, "bottom": 1.0 - cy, "left": cx, "right": 1.0 - cx}
    return min(dists, key=dists.get)


def detect_hand_origin(
    frames: Sequence[tuple[float, Any]],
    tile_box: Optional[Sequence[float]] = None,
    min_area_frac: float = 0.0006,
) -> dict[str, Any]:
    """回看最近几帧，判断牌是从哪一侧的手伸进来放的。

    参数:
        frames: ``[(t, frame), ...]`` 按时间从旧到新，frame 为 BGR；所有帧与 ``tile_box`` 同一坐标系。
        tile_box: 新牌在画面里的像素框 ``[x1, y1, x2, y2]``；None 时用整帧最大运动区域。
        min_area_frac: 手部运动区域的最小面积占比（低于此视为没看到手）。

    返回:
        ``{"player": "对家"/"上家"/"下家"/"我" 或 "", "side": ..., "confidence": 0~1,
        "samples": 有效帧数, "votes": {玩家: 票数}}``；没拍到/看不清时 ``player=""``。
    """
    empty = {"player": "", "side": "", "confidence": 0.0, "samples": 0, "votes": {}}
    if cv2 is None or not frames:
        return empty
    votes: dict[str, float] = {}
    sides: list[str] = []
    hand_distances: list[float] = []
    prev_gray = None
    tile_cx = tile_cy = None
    for _t, frame in frames:
        if frame is None or getattr(frame, "size", 0) == 0:
            continue
        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            continue
        if tile_box is not None and len(tile_box) >= 4:
            tile_cx = (float(tile_box[0]) + float(tile_box[2])) / 2.0
            tile_cy = (float(tile_box[1]) + float(tile_box[3])) / 2.0
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        except Exception:
            continue
        mask = skin_mask(frame)
        if mask is None:
            continue
        moving = np.zeros_like(mask)
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            _, moved = cv2.threshold(diff, 12, 255, cv2.THRESH_BINARY)
            moving = cv2.bitwise_and(mask, moved)
            moving = cv2.dilate(moving, np.ones((5, 5), np.uint8), iterations=1)
        prev_gray = gray
        # 只用运动中的肤色区域。静止手/袖子只是画面内容，不能证明有人正在出牌。
        source = moving
        try:
            contours, _ = cv2.findContours(source, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        except Exception:
            continue
        if not contours:
            continue
        best = None
        best_score = -1.0
        diag = math.hypot(w, h)
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < min_area_frac * w * h:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            cx, cy = x + bw / 2.0, y + bh / 2.0
            score = area
            if tile_cx is not None and tile_cy is not None:
                dist = math.hypot(cx - tile_cx, cy - tile_cy)
                if dist > 0.75 * diag:
                    continue   # 离牌太远的东西（桌上的手、背景海报）不算
                # 越靠近牌的肤色运动区域越可能是“正在放牌的那只手”；面积只作次要权重
                score = area / (0.08 * diag + dist) ** 1.5
            if score > best_score:
                best, best_score = (cx, cy, area), score
        if best is None:
            continue
        cx, cy, area = best
        if tile_cx is not None and tile_cy is not None:
            hand_distances.append(math.hypot(cx - tile_cx, cy - tile_cy))
        side = ""
        if tile_cx is not None and tile_cy is not None:
            # 以“牌”为中心看手在哪一侧：手在牌的右边 → 下家伸进来的，左边 → 上家，上边 → 对家
            dx, dy = cx - tile_cx, cy - tile_cy
            if max(abs(dx), abs(dy)) >= 0.035 * min(w, h):
                if abs(dx) >= abs(dy):
                    side = "right" if dx > 0 else "left"
                else:
                    side = "top" if dy < 0 else "bottom"
        if not side:
            side = _side_of_point(cx / w, cy / h)
        player = SIDE_TO_PLAYER[side]
        votes[player] = votes.get(player, 0.0) + max(1.0, best_score)
        sides.append(side)
    # 单次运动或静止遮挡都不足以确定出牌人；需要至少两个连续运动样本。
    if len(sides) < 2:
        return empty
    # 还需看到手部运动总体接近目标牌，避免把路过/离开的手当成出牌动作。
    if tile_cx is not None and tile_cy is not None:
        diag = math.hypot(w, h)
        if len(hand_distances) < 2 or hand_distances[0] - hand_distances[-1] < 0.035 * diag:
            return empty
    if not votes:
        return empty
    total = sum(votes.values())
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    player, top_votes = ranked[0]
    side = next((s for s, p in SIDE_TO_PLAYER.items() if p == player), "")
    second = float(ranked[1][1]) if len(ranked) >= 2 else 0.0
    # 多只手同时在动：第二名票数占比够高时不能确定是谁的手，交给上层标 owner_unknown
    ambiguous = bool(len(ranked) >= 2 and second >= 0.35 * total)
    return {
        "player": player,
        "side": side,
        "confidence": round(float(top_votes / total), 3),
        "samples": len(sides),
        "votes": {k: round(v, 1) for k, v in votes.items()},
        "ambiguous": ambiguous,
    }
