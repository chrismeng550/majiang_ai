# -*- coding: utf-8 -*-
"""牌桌记忆：把逐帧检测变成“桌上有哪些牌、谁打的、什么顺序”。

为什么需要
----------
自动识别每秒给出一帧的桌面牌检测结果（牌名、归属、置信度、框）。同一个模型对同一张静止
的牌，不同帧可能给出不同牌名，逐帧展示就会“闪烁”，用户的纠正也只能管几秒。牌打上桌后
没人要就不会动，所以正确的做法是**记住这张牌**，而不是每一帧重新认一遍。

做法
----
1. **跟踪**：每张上桌的牌是一条 ``TileTrack``。镜头会动，所以先用特征点估计上一帧到
   当前帧的全局运动（``estimate_motion``），把旧牌的位置推到当前帧，再按位置匹配。
2. **证据累加与锁定**：未确认的牌把每帧的牌名按置信度加权投票，份额达到阈值就“锁定”；
   锁定的牌不再重新分类，后续帧只更新位置（识别线程也据此跳过这些牌的分类复核）。
3. **容错**：只出现一帧的检测不显示（挡掉闪烁的误检）；被手挡住几帧的牌保留为“遮挡”，
   不会因为暂时看不到就消失；长时间消失才移除（被吃/碰/杠拿走）。
4. **归属**：新牌紧挨着已有牌河时，归属跟最近的那张牌走，比按屏幕比例硬分稳。
5. **规则纠错**：同一种牌（含本家手牌）不可能超过 4 张；超出的那张把置信度最低的改判为
   它的次选牌名，并记一条可解释的“自动纠正”。本家刚打出的牌（手牌增减得到）直接用来
   确认自己牌河里最新的那张。
6. **用户纠正按牌保存**：用户确认/忽略的是这条 track（而不是某一秒的某个框），这张牌后续
   一直有效；回放后同一时刻再次出现时通过 ``memory_lookup`` 自动恢复。

本模块只做逻辑（运动估计用到 OpenCV），不依赖识别模型与数据库；持久化由调用方通过
``memory_lookup`` / ``on_user_fix`` 回调接入。
"""
from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

try:  # 与 video.py 一致：OpenCV 可选
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 取决于本机环境
    cv2 = None  # type: ignore

ZONES = ("我", "下家", "对家", "上家")

TENTATIVE = "tentative"   # 只看到一帧，还不确定是不是真的牌
ACTIVE = "active"         # 连续看到，位置稳定
OCCLUDED = "occluded"     # 暂时被挡住，但牌还在桌上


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
# 跟踪
# ---------------------------------------------------------------------------

@dataclass
class TileTrack:
    """桌上一张物理牌的记忆。"""

    track_id: int
    seq: int                       # 首次出现的顺序（牌河顺序）
    box: list[float]               # 最近一次在当前帧坐标里的框
    zone: str                      # 归属：我 / 下家 / 对家 / 上家
    first_t: float                 # 第一次被看到的时间（秒）
    first_box: list[float]         # 第一次被看到时的框（用于回放后恢复用户纠正）
    last_t: float
    zone_source: str = "det"       # 归属来源：turn（按轮转推断）/ det（画面区域）/ hand（手牌增减）/ user
    votes: dict[str, float] = field(default_factory=dict)   # 牌名 → 累计证据（置信度加权票数）
    hits: int = 0                  # 被检测到的帧数
    misses: int = 0                # 连续漏检帧数
    state: str = TENTATIVE
    label: Optional[str] = None    # 锁定后的牌名；None = 未锁定
    label_source: str = ""         # auto / user / rule / hand / memory
    user_fixed: bool = False       # 用户确认过：牌名与归属不再被自动改
    fix_id: Optional[int] = None   # 对应学习库里纠正记录的 id（撤销用）
    hidden: bool = False           # 用户标记“不是牌”
    removed: bool = False          # 已离开桌面（被吃/碰/杠拿走、换局）
    conflict: bool = False         # 规则矛盾且无法自动解决，等用户处理
    settled: bool = False          # 落定：连续稳定若干帧后冻结位置，抖动不再改写
    settled_box: Optional[list[float]] = None   # 落定时冻结的框
    stable_streak: int = 0         # 连续稳定帧数
    move_streak: int = 0           # 落定后连续大位移帧数（超过阈值则解锁重识别）

    @property
    def live(self) -> bool:
        return not self.hidden and not self.removed


class TableMemory:
    """线程安全的牌桌状态：跟踪、锁定、规则纠错、按牌保存用户纠正。"""

    def __init__(
        self,
        copies: Optional[Mapping[str, int]] = None,
        *,
        turn_order: Sequence[str] = ZONES,
        start_player: Optional[str] = None,
        lock_share: float = 0.70,     # 锁定所需的票数份额
        lock_votes: float = 1.50,     # 锁定所需的累计证据（约两帧 0.75 的置信度）
        lock_fallback_hits: int = 4,  # 连续看到这么多帧仍锁不上时按最高票锁定，避免标签来回跳
        min_hits: int = 2,            # 连续看到几帧才算真的牌
        occlude_after: int = 2,       # 连续漏检几帧算“被遮挡”
        remove_after: int = 20,       # 未锁定的牌连续漏检几帧后移除
        remove_locked_after: int = 45,  # 已锁定的牌更耐漏检（远处牌检测时有时无）
        gate: float = 0.80,           # 匹配门限（单位：一张牌）
        zone_radius: float = 1.60,    # 新牌离已有牌河多近就跟随其归属（单位：一张牌）
        fast_weight: float = 0.50,    # 快速模式（只有检测牌名）的证据权重
        hand_window: float = 8.0,     # 本家出牌后几秒内出现的新牌算作这次出牌
        reset_gap: float = 30.0,      # 向前跳超过多少秒视为换了一段画面，整桌重来
        settle_frames: int = 6,       # 连续稳定多少帧后“落定”（冻结位置）
        settle_tol: float = 0.25,     # 帧间位移小于多少张牌算稳定
        unlock_move: float = 0.70,    # 落定后位移超过多少张牌算被推动
        unlock_frames: int = 3,       # 连续几帧都大位移才解锁重识别（防单帧抖动）
        memory_lookup: Optional[Callable[[float, Sequence[float]], Optional[Mapping[str, Any]]]] = None,
        on_user_fix: Optional[Callable[[TileTrack, str, Any], Optional[int]]] = None,
    ) -> None:
        self._copies = dict(copies or {})
        order = tuple(str(p) for p in (turn_order or ZONES) if str(p) in ZONES) or tuple(ZONES)
        self.turn_order = order
        self.start_player = str(start_player) if str(start_player) in order else order[0]
        self.lock_share = float(lock_share)
        self.lock_votes = float(lock_votes)
        self.lock_fallback_hits = int(lock_fallback_hits)
        self.min_hits = int(min_hits)
        self.occlude_after = int(occlude_after)
        self.remove_after = int(remove_after)
        self.remove_locked_after = int(remove_locked_after)
        self.gate = float(gate)
        self.zone_radius = float(zone_radius)
        self.fast_weight = float(fast_weight)
        self.hand_window = float(hand_window)
        self.reset_gap = float(reset_gap)
        self.settle_frames = int(settle_frames)
        self.settle_tol = float(settle_tol)
        self.unlock_move = float(unlock_move)
        self.unlock_frames = int(unlock_frames)
        self.memory_lookup = memory_lookup
        self.on_user_fix = on_user_fix
        self._lock = threading.RLock()
        self._tracks: dict[int, TileTrack] = {}
        self._next_id = 1
        self._next_seq = 1
        self._last_t: Optional[float] = None
        self._next_player = self.start_player
        self._pending_claim = False
        self._used_fix_ids: set[int] = set()
        self.fixes: list[dict[str, Any]] = []

    @property
    def last_t(self) -> Optional[float]:
        with self._lock:
            return self._last_t

    # ------------------------------------------------------------------ 内部
    def copies_of(self, tile: str) -> int:
        return int(self._copies.get(tile, 4))

    @staticmethod
    def _top(track: TileTrack) -> tuple[Optional[str], float, float]:
        """(票数最高的牌名, 它的份额, 总票数)。"""
        total = float(sum(track.votes.values()))
        if not track.votes or total <= 0.0:
            return None, 0.0, 0.0
        label = max(track.votes, key=lambda k: track.votes[k])
        return label, track.votes[label] / total, total

    def _reset(self) -> None:
        self._tracks.clear()
        self._next_seq = 1
        self._next_player = self.start_player
        self._pending_claim = False
        self._used_fix_ids.clear()
        self.fixes.clear()

    def _add_fix(self, t: float, track: TileTrack, old: Optional[str], reason: str) -> None:
        self.fixes.append({
            "t": round(float(t), 3), "track_id": track.track_id, "zone": track.zone,
            "from": old or "", "to": track.label or "", "reason": reason,
        })
        self.fixes = self.fixes[-20:]

    def _update_settle(
        self, track: TileTrack, prev_box: Sequence[float], box: Sequence[float], t: float
    ) -> None:
        """落定即锁定：连续稳定 ``settle_frames`` 帧后冻结位置，检测抖动不再改写；
        被后续打的牌顶走（连续 ``unlock_frames`` 帧位移超过 ``unlock_move`` 张牌）才解锁重新识别。
        用户手动确认过的轨迹不自动解锁。
        """
        if track.label is None or track.user_fixed:
            return
        if track.settled:
            ref = track.settled_box if track.settled_box else prev_box
            if tile_distance(box, ref) > self.unlock_move:
                track.move_streak += 1
                if track.move_streak >= self.unlock_frames:
                    old = track.label
                    track.settled = False
                    track.settled_box = None
                    track.move_streak = 0
                    track.stable_streak = 0
                    track.label = None
                    track.label_source = ""
                    track.votes = {}
                    track.hits = 1
                    self._add_fix(t, track, old, "位置大幅移动，解锁重新识别")
            else:
                track.move_streak = 0
            return
        if tile_distance(box, prev_box) <= self.settle_tol:
            track.stable_streak += 1
            if track.stable_streak >= self.settle_frames:
                track.settled = True
                track.settled_box = [round(float(v), 1) for v in box]
                track.move_streak = 0
        else:
            track.stable_streak = 0

    def _live(self) -> list[TileTrack]:
        return [tr for tr in self._tracks.values() if tr.live]

    def _restore(self, track: TileTrack) -> None:
        """新出现的牌如果以前被用户确认/忽略过（回放、重开视频），直接恢复。"""
        if self.memory_lookup is None:
            return
        try:
            saved = self.memory_lookup(track.first_t, track.first_box)
        except Exception:
            saved = None
        if not saved:
            return
        fix_id = saved.get("id")
        if fix_id is not None:
            if int(fix_id) in self._used_fix_ids:
                return  # 同一条纠正记录只恢复给一条轨迹，避免套到旁边的新牌上
            self._used_fix_ids.add(int(fix_id))
        track.user_fixed = True
        track.fix_id = fix_id
        if saved.get("hide"):
            track.hidden = True
            return
        tile = str(saved.get("tile") or "")
        if tile:
            track.label = tile
            track.label_source = "memory"
        zone = str(saved.get("zone") or "")
        if zone in ZONES:
            track.zone = zone

    def _nearest_zone(self, box: Sequence[float], among: Sequence[TileTrack]) -> Optional[TileTrack]:
        best, best_d = None, self.zone_radius
        for tr in among:
            if tr.state == TENTATIVE or tr.hits < self.min_hits:
                continue
            d = tile_distance(box, tr.box)
            if d <= best_d:
                best, best_d = tr, d
        return best

    def _lock_ready(self, track: TileTrack) -> None:
        if track.label is not None or track.state == TENTATIVE or track.hidden:
            return
        label, share, total = self._top(track)
        if not label or track.hits < self.min_hits or total < self.lock_votes:
            return
        # 证据一致时两帧就锁定；模型反复改口的牌看到 lock_fallback_hits 帧后按最高票锁定，
        # 之后不再重新识别/不再跳标签（矛盾交给 4 张规则或用户纠正处理）。
        if share >= self.lock_share or track.hits >= self.lock_fallback_hits:
            track.label = label
            track.label_source = "auto"

    def _label_from_hand(self, t: float, discard: str) -> None:
        """本家刚打出 ``discard``：自己牌河里最新的那张就是它（手牌识别比桌面牌可靠）。"""
        cands = [
            tr for tr in self._live()
            if not tr.user_fixed
            and (tr.label is None or tr.label_source == "auto")
            and float(t) - tr.first_t <= self.hand_window
        ]
        if not cands:
            return
        track = max(cands, key=lambda tr: tr.seq)
        old = track.label or self._top(track)[0] or ""
        track.zone = "我"
        track.zone_source = "hand"
        if old == discard:
            track.label, track.label_source = discard, "hand"
            return
        track.label, track.label_source = discard, "hand"
        track.conflict = False
        self._add_fix(t, track, old, f"与本家手牌刚打出的 {discard} 一致")

    def _apply_copies_rule(self, t: float, hand_tiles: Sequence[str]) -> None:
        """同一种牌不可能超过 4 张：超出时把证据最弱的那张改判为还有余量的次选牌名。"""
        tracks = [tr for tr in self._live() if tr.state != TENTATIVE]
        seen: Counter[str] = Counter(str(x) for x in (hand_tiles or ()))

        def current_label(tr: TileTrack) -> Optional[str]:
            return tr.label or self._top(tr)[0]

        for tr in tracks:
            label = current_label(tr)
            if label:
                seen[label] += 1
        for label, count in list(seen.items()):
            limit = self.copies_of(label)
            while count > limit:
                offenders = sorted(
                    (tr for tr in tracks if current_label(tr) == label and not tr.user_fixed),
                    key=lambda tr: self._top(tr)[1],
                )
                moved = False
                for tr in offenders:
                    ranked = sorted(tr.votes.items(), key=lambda kv: -kv[1])
                    for alt, _ in ranked:
                        if alt == label or seen[alt] >= self.copies_of(alt):
                            continue
                        tr.label, tr.label_source, tr.conflict = alt, "rule", False
                        self._add_fix(t, tr, label, f"{label} 已出现 {count} 张（最多 {limit} 张），按次选牌名改判")
                        seen[label] -= 1
                        seen[alt] += 1
                        moved = True
                        break
                    if moved:
                        break
                if moved:
                    count -= 1
                    continue
                # 没有可改判的牌：把证据最弱、未由用户确认的那张标成矛盾，等用户处理
                for tr in offenders:
                    tr.conflict = True
                break

    def _prune_duplicates(self) -> None:
        """两个 track 高度重叠说明是同一张牌的重复检测：保留先出现的，合并证据。"""
        tracks = sorted(self._live(), key=lambda tr: tr.seq)
        for i, a in enumerate(tracks):
            for b in tracks[i + 1:]:
                if not b.live or box_iou(a.box, b.box) < 0.60:
                    continue
                if a.label is None and not a.user_fixed:
                    for tile, v in b.votes.items():
                        a.votes[tile] = a.votes.get(tile, 0.0) + v
                b.removed = True

    def _row(self, track: TileTrack) -> dict[str, Any]:
        label, share, total = self._top(track)
        locked = track.label is not None
        cands: list[dict[str, Any]] = []
        if not locked and total > 0.0:
            ranked = sorted(track.votes.items(), key=lambda kv: -kv[1])[:3]
            cands = [{"tile": tile, "share": round(v / total, 3)} for tile, v in ranked]
        return {
            "tile": track.label or label or "?",
            "conf": round(share if not locked else max(share, 0.999 if track.user_fixed else share), 3),
            "share": round(share, 3),
            "uncertain": bool(not track.user_fixed and share < self.lock_share),
            "box": [round(v, 1) for v in (track.settled_box if (track.settled and track.settled_box) else track.box)],
            "zone": track.zone,
            "zone_source": track.zone_source,
            "track_id": track.track_id,
            "seq": track.seq,
            "first_t": round(float(track.first_t), 3),
            "locked": locked,
            "settled": bool(track.settled),
            "tentative": track.state == TENTATIVE,
            "occluded": track.state == OCCLUDED,
            "user": track.user_fixed,
            "corrected": bool(track.user_fixed),
            "correction_id": track.fix_id,
            "source": track.label_source,
            "conflict": track.conflict,
            "hits": track.hits,
            "candidates": cands,
        }

    # ------------------------------------------------------------------ 对外
    def update(
        self,
        t: float,
        rows: Sequence[Mapping[str, Any]],
        *,
        motion: Any = None,
        fast: bool = False,
        hand_tiles: Sequence[str] = (),
        hand_discard: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """并入一帧的桌面牌检测结果，返回当前画面里可见的牌（按上桌顺序）。

        ``rows`` 是 ``GlassesVision.analyze_frame`` 的 ``table`` 行；``motion`` 是上一帧到
        本帧的运动矩阵（``estimate_motion`` 的结果，None 表示按镜头没动处理）。
        """
        t = float(t)
        dets: list[dict[str, Any]] = []
        for r in rows or ():
            box = as_box(r.get("box"))
            if box is None:
                continue
            zone = str(r.get("zone") or "我")
            dets.append({
                "box": box,
                "tile": str(r.get("tile") or ""),
                "zone": zone if zone in ZONES else "我",
                "conf": max(0.0, min(1.0, float(r.get("conf") or 0.0))),
                "new": False,
            })
        dets.sort(key=lambda d: -d["conf"])

        with self._lock:
            # 回拖或大跳：画面换了一段，之前的跟踪位置已无意义，整桌重来
            if self._last_t is not None and (
                t < self._last_t - 0.5 or t - self._last_t > self.reset_gap
            ):
                self._reset()
            self._last_t = t

            tracks = self._live()
            visible_before = [tr for tr in tracks if tr.state != OCCLUDED]
            if motion is not None:
                for tr in tracks:
                    moved = warp_box(tr.box, motion)
                    if moved is not None:
                        tr.box = moved

            used: set[int] = set()
            matched: dict[int, dict[str, Any]] = {}
            for d in dets:
                best, best_d = None, self.gate
                for tr in tracks:
                    if tr.track_id in used:
                        continue
                    dist = tile_distance(d["box"], tr.box)
                    if dist <= best_d:
                        best, best_d = tr, dist
                if best is None:
                    d["new"] = True
                else:
                    used.add(best.track_id)
                    matched[best.track_id] = d

            # 原本可见的牌大部分对不上、画面里又有不少牌：换局或镜头突变，整桌重来更安全
            if (
                len(visible_before) >= 6 and len(dets) >= 3
                and len(matched) <= max(1, int(0.3 * len(visible_before)))
            ):
                self._reset()
                tracks = []
                matched = {}
                for d in dets:
                    d["new"] = True

            weight = self.fast_weight if fast else 1.0
            for tr in tracks:
                d = matched.get(tr.track_id)
                if d is None:
                    tr.misses += 1
                    limit = self.remove_locked_after if tr.label is not None else self.remove_after
                    if tr.state == TENTATIVE or tr.misses >= limit:
                        # 只出现一帧的“新牌”其实是误检：它占用的轮转顺序要还回去
                        if tr.state == TENTATIVE and tr.zone_source in ("turn", "hand") and tr.zone in self.turn_order:
                            self._next_player = tr.zone
                        # 已锁定的牌消失：可能被吃/碰/杠拿走，下一次新牌改用画面区域判断归属
                        if tr.label is not None:
                            self._pending_claim = True
                        tr.removed = True
                    elif tr.misses >= self.occlude_after:
                        tr.state = OCCLUDED
                    continue
                prev_box = list(tr.box)
                tr.box = list(d["box"])
                tr.last_t = t
                tr.hits += 1
                tr.misses = 0
                tr.state = ACTIVE
                if tr.label is None and d["tile"]:
                    tr.votes[d["tile"]] = tr.votes.get(d["tile"], 0.0) + d["conf"] * weight
                self._update_settle(tr, prev_box, d["box"], t)

            new_dets = [d for d in dets if d["new"]]
            if fast:
                # 快速帧只有检测牌名（没有分类复核），不创建新记忆，避免把错牌名/误检写进牌桌
                new_dets = []
            single_new = len(new_dets) == 1
            for d in new_dets:
                if single_new:
                    if hand_discard:
                        # 本家手牌刚少了一张：这张新上桌的牌就是我打的，下一位是下家
                        zone, zone_source = "我", "hand"
                        self._pending_claim = False
                        if "我" in self.turn_order:
                            idx = self.turn_order.index("我")
                            self._next_player = self.turn_order[(idx + 1) % len(self.turn_order)]
                    elif self._pending_claim:
                        # 上一张牌被拿走（吃/碰/杠）：轮转顺序被打断，先用画面区域，再按该玩家续轮转
                        zone = d["zone"]
                        zone_source = "det"
                        self._pending_claim = False
                        if zone in self.turn_order:
                            idx = self.turn_order.index(zone)
                            self._next_player = self.turn_order[(idx + 1) % len(self.turn_order)]
                    else:
                        zone = self._next_player
                        zone_source = "turn"
                        idx = self.turn_order.index(zone)
                        self._next_player = self.turn_order[(idx + 1) % len(self.turn_order)]
                else:
                    # 同一帧冒出多张牌（开局/跳转后的已有牌河）：顺序与归属无法推断，先按画面区域
                    zone = d["zone"]
                    zone_source = "det"
                track = TileTrack(
                    track_id=self._next_id, seq=self._next_seq, box=list(d["box"]),
                    zone=zone, zone_source=zone_source,
                    first_t=t, first_box=list(d["box"]), last_t=t,
                )
                self._next_id += 1
                self._next_seq += 1
                track.hits = 1
                if d["tile"]:
                    track.votes[d["tile"]] = d["conf"] * weight
                self._restore(track)
                self._tracks[track.track_id] = track

            live = self._live()
            for tr in live:
                self._lock_ready(tr)
            if hand_discard:
                self._label_from_hand(t, str(hand_discard))
            self._apply_copies_rule(t, hand_tiles)
            self._prune_duplicates()

            for tr in list(self._tracks.values()):
                if tr.removed:
                    del self._tracks[tr.track_id]
                    continue
                if len(tr.votes) > 4:
                    keep = sorted(tr.votes.items(), key=lambda kv: -kv[1])[:4]
                    tr.votes = dict(keep)
            return self._rows_locked()

    def _rows_locked(self) -> list[dict[str, Any]]:
        return [
            self._row(tr) for tr in sorted(self._live(), key=lambda tr: tr.seq)
            if tr.state in (ACTIVE, TENTATIVE)
        ]

    def rows(self) -> list[dict[str, Any]]:
        """当前画面里可见的牌（含只看到一帧的 tentative），按上桌顺序。"""
        with self._lock:
            return self._rows_locked()

    def counted_tiles(self) -> list[str]:
        """参与记牌的牌：已确认且仍在桌上的（含被手暂时挡住的）。"""
        with self._lock:
            return [
                tr.label for tr in sorted(self._live(), key=lambda tr: tr.seq)
                if tr.label and tr.state != TENTATIVE
            ]

    def locked_boxes(self, motion: Any = None) -> list[list[float]]:
        """已确认的牌在（按 ``motion`` 推算后的）当前帧里的框，供识别线程跳过这些牌的分类复核。"""
        with self._lock:
            boxes: list[list[float]] = []
            for tr in self._live():
                if tr.label is None:
                    continue
                box = warp_box(tr.box, motion) if motion is not None else list(tr.box)
                if box is not None:
                    boxes.append(box)
            return boxes

    def confirm(
        self, track_id: int, tile: Optional[str] = None, zone: Optional[str] = None,
        hide: bool = False, frame: Any = None,
    ) -> Optional[dict[str, Any]]:
        """用户确认一张牌（改牌名/归属）或标记“不是牌”。返回保存信息；track 不存在返回 None。"""
        with self._lock:
            track = self._tracks.get(int(track_id))
            if track is None or not track.live:
                return None
            old = track.label or self._top(track)[0] or ""
            kind = "track_hide"
            if not hide:
                if tile:
                    track.label = str(tile)
                if zone in ZONES:
                    track.zone = str(zone)
                    track.zone_source = "user"
                track.label_source = "user"
                kind = "track"
            track.user_fixed = True
            track.hidden = bool(hide)
            track.conflict = False
            info: dict[str, Any] = {
                "track_id": track.track_id, "kind": kind, "tile": track.label or "", "zone": track.zone,
                "old": old, "first_t": track.first_t, "box": list(track.box),
                "first_box": list(track.first_box), "state": track.state,
            }
            if self.on_user_fix is not None:
                try:
                    info["id"] = self.on_user_fix(track, kind, frame)
                except Exception:
                    info["id"] = None
            track.fix_id = info.get("id")
            return info

    def revert(self, fix_id: Optional[int] = None) -> int:
        """撤销用户确认（按学习库记录 id；None 表示全部），这些牌恢复为自动识别。返回条数。"""
        with self._lock:
            n = 0
            for tr in self._tracks.values():
                if not tr.user_fixed or (fix_id is not None and tr.fix_id != int(fix_id)):
                    continue
                tr.user_fixed = False
                tr.hidden = False
                tr.fix_id = None
                if tr.label_source in ("user", "memory"):
                    tr.label = None
                    tr.label_source = ""
                n += 1
            return n

    def reset(self) -> None:
        with self._lock:
            self._reset()
            self._last_t = None

    def get(self, track_id: int) -> Optional[TileTrack]:
        with self._lock:
            return self._tracks.get(int(track_id))

    def summary(self) -> dict[str, Any]:
        """给 HUD 的概览：各状态的张数、最近的自动纠正、最近一张上桌的牌。"""
        with self._lock:
            live = self._live()
            rows = [self._row(tr) for tr in sorted(live, key=lambda tr: tr.seq)]
            placed = [r for r in rows if r["locked"] and not r["tentative"] and not r["occluded"]]
            return {
                "tracks": sum(1 for r in rows if not r["tentative"]),
                "locked": sum(1 for r in rows if r["locked"] and not r["tentative"]),
                "uncertain": sum(1 for r in rows if not r["locked"] and not r["tentative"] and not r["occluded"]),
                "tentative": sum(1 for r in rows if r["tentative"]),
                "occluded": sum(1 for r in rows if r["occluded"]),
                "conflict": sum(1 for r in rows if r["conflict"]),
                "fix_seq": len(self.fixes),
                "fixes": [dict(f) for f in self.fixes[-4:]],
                "next_player": self._next_player,
                "pending_claim": bool(self._pending_claim),
                "last_placed": ({
                    "player": placed[-1]["zone"], "tile": placed[-1]["tile"],
                    "t": placed[-1]["first_t"], "source": placed[-1]["source"],
                } if placed else None),
            }


# ---------------------------------------------------------------------------
# 本家手牌稳定器
# ---------------------------------------------------------------------------

class HandStabilizer:
    """让本家手牌不闪烁，并从手牌增减得出“我打了什么”。

    - 变长（摸牌）立即采用：多看到一张牌只可能是遮挡解除；
    - 变短或换牌需要连续两帧一致才采用：单帧的少牌/换牌多半是手指遮挡或一帧误识别；
    - “打出一张 + 摸进一张”夹在一帧里时（14→13→14），按链式变化一次确认。
    """

    def __init__(self, empty_after: int = 8) -> None:
        self.empty_after = int(empty_after)
        self._lock = threading.RLock()
        self.current: list[str] = []
        self._pending: Optional[list[str]] = None
        self._empty = 0

    def reset(self, tiles: Optional[Sequence[str]] = None) -> None:
        """清空或以一组牌为起点（用户手动纠正手牌后从这里继续跟）。"""
        with self._lock:
            self.current = [str(x) for x in (tiles or [])]
            self._pending = None
            self._empty = 0

    def _result(self, held: bool, removed: Sequence[str] = (), added: Sequence[str] = ()) -> dict[str, Any]:
        return {
            "tiles": list(self.current), "held": bool(held),
            "removed": list(removed), "added": list(added),
            "changed": bool(removed or added),
        }

    def _accept(self, tiles: Sequence[str], base: Optional[Sequence[str]] = None) -> dict[str, Any]:
        old = Counter(self.current)
        ref = Counter(base if base is not None else self.current)
        new = Counter(tiles)
        self.current = [str(x) for x in tiles]
        self._pending = None
        return self._result(False, sorted((ref - new).elements()), sorted((new - ref).elements()))

    def update(self, t: float, tiles: Sequence[str]) -> dict[str, Any]:
        """喂入一帧识别出的手牌，返回稳定后的手牌与相对上一稳定状态的变化。"""
        tiles = [str(x) for x in (tiles or [])]
        with self._lock:
            if not tiles:
                self._empty += 1
                if self.current and self._empty >= self.empty_after:
                    removed = list(self.current)
                    self.current = []
                    self._pending = None
                    return self._result(False, removed, [])
                return self._result(bool(self.current))
            self._empty = 0
            if not self.current:
                return self._accept(tiles, base=[])
            if tiles == self.current:
                self._pending = None
                return self._result(False)
            if len(tiles) > len(self.current):
                return self._accept(tiles)
            if self._pending == tiles:
                return self._accept(tiles)
            pending = self._pending
            if pending is not None and len(tiles) == len(pending) + 1 and not (Counter(pending) - Counter(tiles)):
                return self._accept(tiles, base=pending)
            self._pending = tiles
            return self._result(True)
