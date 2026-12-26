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
   当前帧的全局运动（``estimate_motion``），把旧牌的位置推到当前帧，再按位置一对一匹配。
   同一张牌在相邻两帧里框可能跳半个牌位，而紧挨着落下的两张新牌中心也只差半个牌位，
   光看位置分不清——所以“老牌刚才还在、这一帧没看到，旁边却冒出一个孤立的新框”先当作
   “同牌换框”嫌疑，连续几帧只在嫌疑位置看到才认定是同一张牌；主框和嫌疑框连续几帧同时
   出现才拆成两张牌。
2. **证据累加与锁定**：未确认的牌把每帧的牌名按置信度加权投票，份额达到阈值就“锁定”；
   锁定的牌不再重新分类，后续帧只更新位置（识别线程也据此跳过这些牌的分类复核）。
3. **容错**：只出现一帧的检测不建记忆；被手挡住几帧的牌保留为“遮挡”，不会因为暂时看不到
   就消失；长时间消失才移除（被吃/碰/杠拿走）。
4. **归属按麻将轮转规则判定**：一张牌连续看到几帧、确认是桌上真实的牌之后，才判定是谁打的
   （手牌证据 → 轮转顺序 → 吃碰），见 ``TableMemory``。误检、重复框不会再把“轮到谁”推乱。
5. **规则纠错**：同一种牌（含本家手牌）不可能超过 4 张；超出的那张把置信度最低的改判为
   它的次选牌名，并记一条可解释的“自动纠正”。
6. **用户纠正按牌保存**：用户确认/忽略的是这条 track（而不是某一秒的某个框），这张牌后续
   一直有效；被忽略的东西继续吸收同位置的检测，不用反复忽略。回放后同一时刻再次出现时通过
   ``memory_lookup`` 自动恢复；改了某张牌的归属，后面的牌按新顺序自动重推。

本模块只做逻辑（运动估计用到 OpenCV），不依赖识别模型与数据库；持久化由调用方通过
``memory_lookup`` / ``on_user_fix`` 回调接入。
"""
from __future__ import annotations

import contextlib
import math
import os
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from .capabilities import env_flag_truthy, env_release_hits
from .diagnostics import event_status_of, owner_confidence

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

def _area(box: Sequence[float]) -> float:
    return max(1.0, float(box[2]) - float(box[0])) * max(1.0, float(box[3]) - float(box[1]))


def _adjacent(a: Sequence[float], b: Sequence[float], dist_thr: float, ratio_thr: float) -> bool:
    """两个框是否挨着：中心距离不超过 ``dist_thr`` 张牌，且大小相差不超过 ``ratio_thr`` 倍。"""
    ratio = _area(a) / _area(b)
    if ratio > ratio_thr or ratio < 1.0 / ratio_thr:
        return False
    return tile_distance(a, b) <= dist_thr


@dataclass
class TileTrack:
    """桌上一张物理牌的记忆。"""

    track_id: int
    seq: int                       # 首次出现的顺序（牌河顺序）
    box: list[float]               # 最近一次在当前帧坐标里的框
    zone: str                      # 归属：我 / 下家 / 对家 / 上家；"" = 还没判定
    first_t: float                 # 第一次被看到的时间（秒）
    first_box: list[float]         # 第一次被看到时的框（用于回放后恢复用户纠正）
    last_t: float
    zone_source: str = "det"       # 归属来源：turn（按轮转）/ hand（手牌证据）/ claim / det（画面区域猜测）/ user
    det_zone: str = ""             # 画面区域给出的归属猜测，只是猜测
    votes: dict[str, float] = field(default_factory=dict)   # 牌名 → 累计证据（置信度加权票数）
    hits: int = 0                  # 被检测到的帧数
    misses: int = 0                # 连续漏检帧数
    state: str = TENTATIVE
    label: Optional[str] = None    # 锁定后的牌名；None = 未锁定
    label_source: str = ""         # auto / user / rule / hand / memory
    user_fixed: bool = False       # 用户确认过：牌名与归属不再被自动改
    fix_id: Optional[int] = None   # 对应学习库里纠正记录的 id（撤销用）
    hidden: bool = False           # 用户标记“不是牌”：不显示、不计数，但继续吸收同位置的检测
    hidden_by: str = ""            # user
    removed: bool = False          # 已离开桌面（被吃/碰/杠拿走、换局）
    conflict: bool = False         # 规则矛盾且无法自动解决，等用户处理
    settled: bool = False          # 落定：连续稳定若干帧后冻结位置，抖动不再改写
    settled_box: Optional[list[float]] = None   # 落定时冻结的框
    stable_streak: int = 0         # 连续稳定帧数
    move_streak: int = 0           # 落定后连续大位移帧数（超过阈值则解锁重识别）
    confirmed: bool = False        # 已确认是桌上真实的一张牌（进入牌河顺序）
    confirm_t: Optional[float] = None
    confirm_frame: int = 0
    retracted: bool = False        # 确认后几秒就消失，已判为误检撤回
    decided: bool = False          # 归属已判定
    zone_uncertain: bool = False   # 归属只是猜测，等用户确认
    owner_locked: bool = False     # live_tracking：自动判定为“确定”的归属在后续自动重排中保持稳定（用户纠正时才重排）
    ev_hand: bool = False          # 判定时的证据：本家手牌刚好少了一张
    ev_claim: bool = False         # 判定时的证据：上一张弃牌已不在桌上（被吃/碰/杠）
    origin_zone: str = ""          # 手来向证据：看谁的手从哪一侧伸进来放的（"" = 没拍到/不确定）
    origin_conf: float = 0.0       # 手来向置信度 0~1
    origin_side: str = ""          # top / left / right / bottom
    origin_samples: int = 0        # 手来向运动样本数（Step5B-R2：强 origin 需 samples>=origin_strong_samples）
    ev_origin: bool = False        # 判定时是否采用了手来向证据
    claimed: bool = False          # 这张弃牌已被吃/碰/杠拿走（不再算牌河里的牌）
    claimed_by: str = ""           # 谁拿走的（手来向/轮转推断）
    meld_id: Optional[int] = None  # 属于哪一组副露（吃/碰/杠）；None = 普通弃牌
    pending_box: Optional[list[float]] = None   # “同一张牌只是换了检测框”的待定位置
    pending_t: Optional[float] = None           # 待定位置第一次被看到的时间
    pending_votes: dict[str, float] = field(default_factory=dict)
    pending_streak: int = 0        # 连续几帧只在待定位置看到
    co_streak: int = 0             # 连续几帧主框和待定框同时被看到
    mark_key: Optional[str] = None  # 对应的用户出牌标记（event_id）：这张牌的归属以标记为准、记牌时不重复计
    predeal: bool = False        # 发牌时就已经在桌上的东西（筹码堆、骰子盘）：不是出牌，一直不算牌
    moved: bool = False          # 发生过身份转移/大位移（被后续的牌推走）
    moved_t: float = 0.0         # 最近一次移动的时间
    shift_t: float = 0.0         # 最近一次“单帧内位置大幅变化”的时间（碰撞判定用）
    collision: bool = False      # 碰撞重组：归属待确认（HUD 标问号、不进牌河、不推进轮转）
    # ---- 物理追踪层：运动状态 / 重出现关联（与牌局事件层分开）----
    moving: bool = False         # 正在移动：暂停牌名锁定/改判
    moving_streak: int = 0       # 移动后连续稳定帧数
    jump_streak: int = 0         # 未落定轨迹连续大位移帧数
    reid_active: bool = False    # 移动后进入“多帧复核”阶段（证据不足/冲突时保留原牌名）
    reid_votes: dict[str, float] = field(default_factory=dict)   # 移动后的牌名证据（不直接覆盖旧牌名）
    reid_hits: int = 0
    reid_stable: int = 0
    # 稳定错名刷新：已锁定且位置不动的轨迹，首帧锁错时后续每帧的正确牌名都被挡在票池外。
    # 连续多帧稳定给出同一个不同于 label 的牌名且证据足够 → 刷新牌名（见 _maybe_refresh_label）。
    refresh_tile: str = ""
    refresh_streak: int = 0
    refresh_weight: float = 0.0
    refresh_t: float = -1e9      # 最近一次累积刷新证据的时间（间隔超过 refresh_window 作废）
    # 质量加权/去相关（quality_weighting）：记录上一帧有效牌名证据，连续帧同牌名打折（相邻帧高度相关）
    last_ev_tile: str = ""
    last_ev_t: float = -1e9
    pending_association: bool = False   # 身份关联有歧义：等确认，不生成牌局事件
    assoc_candidates: list[int] = field(default_factory=list)
    pending_stable: int = 0      # live_tracking：身份待确认后连续稳定匹配的帧数（够了自动解除）
    collision_stable: int = 0    # live_tracking：碰撞标记后连续稳定匹配的帧数（够了自动解除）
    reappeared: bool = False     # 遮挡后重新出现
    vel: tuple[float, float] = (0.0, 0.0)   # 最近稳定速度（张/帧），重出现关联用
    # ---- 牌局事件层：事件一旦绑定不可被自动改写 ----
    event_id: Optional[int] = None
    event_tile: str = ""
    event_zone: str = ""
    event_frozen: bool = False
    # ---- 归属证据状态 ----
    owner_unknown: bool = False
    origin_ambiguous: bool = False   # 多只手同时在动：不能靠轮转硬判是谁打的
    zone_conf: float = 0.0           # 归属置信度（诊断展示用，不参与判定）
    # ---- 识别诊断：最近一帧观测到的检测/分类原始结果（旁路记录，不参与判定）----
    det_id: Optional[int] = None     # 最近匹配到的当前帧检测编号
    det_conf: float = 0.0            # 检测模型置信度
    det_tile: str = ""               # 检测模型给的牌名（分类复核前）
    cls_top3: list[dict] = field(default_factory=list)   # 分类模型 Top3 概率
    cls_conf: float = 0.0            # 分类模型置信度
    cls_box: Optional[list[float]] = None   # 最近一次真实分类复核时的牌框（位置漂移后需要重新复核）
    cls_t: float = 0.0               # 最近一次真实分类复核的时间
    label_conflict: Optional[dict] = None   # R8-P11（阶段A）：已确认牌名被强单帧证据顶撞时的冲突记录（只记不改）
    ghost_stale: bool = False               # ML R11 候选：陈旧错位行已从牌河暂时释放（开关关闭时恒为 False）
    ghost_hits: int = 0                     # ML R11 候选：ghost 后重新连续匹配到的帧数（满 2 帧复活）
    srr_cnt: int = 0                        # ML R11 候选：本轨迹作为陈旧行被处理（释放/重绑）的次数（防级联）
    assoc_score: Optional[float] = None   # 最近一次身份关联/匹配分数
    ambiguity_passed: bool = False   # Step5B：单张歧义已降级传递——本身 owner_unknown，但不打断下游轮转链
    pending_meld: bool = False       # Step5B-R2：副露带两张同牌的 pending 锚点成员（不确认、不进牌河）
    turn_counted: bool = False       # Step5B-R5：已按轮转计数占用过一个出牌槽位（防重推时重复计数）

    @property
    def live(self) -> bool:
        return not self.hidden and not self.removed


class TableMemory:
    """线程安全的牌桌状态：跟踪、锁定、轮转归属、规则纠错、按牌保存用户纠正。

    归属怎么定
    ----------
    “轮到谁”不跟着原始检测走。一张牌要连续被看到 ``min_hits`` 帧、确认是桌上真实的一张牌之后，
    才按麻将轮转规则判定是谁打的：

    - 本家手牌刚好少了一张 → 是我打的（手牌证据最可靠）；
    - 不知道上一张是谁打的（刚开始 / 跳转后）→ 只给一个画面区域的猜测，标“待确认”；
    - 上一张弃牌已经不在桌上（被吃/碰/杠拿走）→ 出牌的是吃碰的人，系统不知道是谁，
      先按“上一位的下家”猜测并标“待确认”；
    - 其余情况严格按逆时针轮转：上一家的下家。

    同一个人不可能连出两张，所以自动判定的结果永远不会和上一张相同。用户确认了某张牌的归属
    （或记了一条“谁打了什么”的标记，见 ``sync_marks``）之后，后面所有自动判定的牌都按新的顺序
    重新推一遍（``_reattribute``），不用逐张纠正；拿不准的牌标“待确认”等用户点一下。

    开局
    ----
    没发牌就不可能有人出牌。识别到本家手牌（= 发牌，或用户记了一条出牌）之前上桌的检测一律
    不算牌；发牌那一刻已经在桌上待了一会儿的东西（筹码堆、骰子盘）固定为“开局就有”
    （``predeal``），整局都不计数、不进牌河顺序——开局几秒的筹码不会再被记成谁的出牌，
    也不会因为“在桌上待久了”就变成牌。
    """

    def __init__(
        self,
        copies: Optional[Mapping[str, int]] = None,
        *,
        turn_order: Sequence[str] = ZONES,
        start_player: Optional[str] = None,
        lock_share: float = 0.70,     # 锁定所需的票数份额
        lock_votes: float = 1.50,     # 锁定所需的累计证据（约两帧 0.75 的置信度）
        lock_fallback_hits: int = 4,  # 连续看到这么多帧仍锁不上时按最高票锁定，避免标签来回跳
        lock_min_hits: int = 2,       # 锁定牌名至少要看这么多帧（跨帧票数）：默认 2 保持旧行为；在线识别线程传 3，避免最早两帧的误判把牌名定死
        min_hits: int = 2,            # 连续看到几帧才算真的牌（也是确认进牌河、判定归属的帧数）
        occlude_after: int = 2,       # 连续漏检几帧算“被遮挡”
        remove_after: int = 20,       # 未锁定的牌连续漏检几帧后移除
        remove_locked_after: int = 45,  # 已锁定的牌更耐漏检（远处牌检测时有时无）
        gate: float = 0.45,           # 同一张牌的匹配门限（单位：一张牌）。相邻两张牌中心只差 0.4~0.5 张牌，
                                       # 门限再宽就会把新落的牌算到旁边那张头上
        fast_weight: float = 0.50,    # 快速模式（只有检测牌名）的证据权重
        hand_window: float = 5.0,     # 本家出牌后几秒内确认的新牌算作这次出牌
        reset_gap: float = 30.0,      # 向前跳超过多少秒视为换了一段画面，整桌重来
        settle_frames: int = 6,       # 连续稳定多少帧后“落定”（冻结位置）
        settle_tol: float = 0.25,     # 帧间位移小于多少张牌算稳定
        unlock_move: float = 0.70,    # 落定后位移超过多少张牌算被推动
        unlock_frames: int = 3,       # 连续几帧都大位移才解锁重识别（防单帧抖动）
        size_ratio: float = 3.0,      # 两个框面积相差超过这么多倍就不可能是同一张牌
        handover_dist: float = 0.90,  # 刚才还在、这一帧没看到的老牌，多大范围内的孤立新框算“同牌换框”嫌疑
        handover_frames: int = 2,     # 连续几帧只在嫌疑位置看到才认定是同一张牌换了框
        split_frames: int = 3,        # 主框与嫌疑框连续几帧同时出现才认定是两张牌
        claim_miss: int = 2,          # 上一张弃牌连续漏检几帧算“被吃/碰/杠拿走”
        claim_grace: int = 2,         # 新牌确认后再等几帧，看上一张弃牌是不是只是被手挡住
        retract_miss: int = 4,        # 刚确认的牌连续漏检几帧算“其实不是牌”
        retract_age: float = 6.0,     # 确认后多少秒内消失才撤回（真牌被吃碰也会很快消失，所以之后下一张标待确认）
        retract_hits: int = 4,        # 已经被看到这么多帧的牌不按误检撤回（几帧都在，多半是真牌被挡了一下）
        mark_window: float = 6.0,     # 用户标记与桌上那张牌首次出现时间相差多少秒以内算同一张
        predeal_sticky: float = 6.0,  # 发牌时已经在桌上至少这么久的东西（筹码堆、骰子盘）从此一直不算牌
        hand_seen_min: int = 6,       # 一帧里识别到这么多张本家手牌 = 已经发牌，之后桌上的新牌才可能是出牌
        hand_seen_frames: int = 3,    # 副露多的手牌只剩几张：连续这么多帧都认到手牌，同样算已经发牌
        hidden_ttl: float = 8.0,      # 被用户忽略的轨迹多久没再看到就过期（过期后不能再吸收新牌）
        hidden_absorb_gap: float = 2.5,  # 被忽略的轨迹连续这么久没看到后，不再吸收新检测
        origin_min_conf: float = 0.60,   # 手来向置信度低于此不采用
        origin_strong_conf: float = 0.72,  # 手来向置信度达到此值才视为确定（否则标待确认）
        use_origin: bool = True,      # 是否使用手来向证据判定归属
        meld_window: float = 3.0,     # 同一组副露牌出现的时间窗口（秒）
        transfer_window: float = 2.0,  # 已确认的牌消失后多少秒内出现的新框可视为“同一张牌被推走”
        transfer_dist: float = 4.0,   # 身份转移允许的最大位移（单位：一张牌）
        transfer_size_ratio: float = 2.0,  # 身份转移时新旧框面积允许相差的倍数
        jump_guard_dist: float = 1.6,  # 超过这么多张牌的“身份转移”必须牌名高置信一致，否则视为串牌（不继承）
        jump_guard_label_conf: float = 0.50,  # 长距离转移时，新检测牌名与旧牌名一致所需的最低置信度
        collision_radius: float = 1.5,  # 碰撞影响半径（单位：一张牌）：落点附近这么多范围内的牌受牵连
        moving_tol: float = 0.30,     # 帧间位移超过多少张牌算“正在移动”
        move_settle_frames: int = 2,  # 移动后连续稳定几帧才恢复锁定/复核牌名
        refresh_frames: int = 2,      # 稳定错名刷新：连续这么多帧给出同一个新牌名才刷新（防单帧抖动）
        refresh_min_conf: float = 0.65,  # 稳定错名刷新：单帧置信度下限（低于此不累积证据）
        refresh_votes: float = 1.00,  # 稳定错名刷新：累计证据达到该值才改判（fast 帧权重 0.25，需完整帧参与）
        refresh_window: float = 4.0,  # 稳定错名刷新：相邻两次证据的最大间隔（秒）；跳过分类的帧不清空已累积证据
        refresh_moved: bool = False,  # 稳定错名刷新：是否也刷新曾经“被推动过”（moved）的轨迹（默认关=旧行为）
        strong_refresh: bool = False,  # R8-P1b：分类强证据（cls_conf>=阈值且检测标签同向）单帧即可刷新锁定牌名
        strong_refresh_conf: float = 0.90,  # 单帧强刷新所需分类置信度
        strong_refresh_any_conf: float = 0.97,  # 不要求检测标签同向时的分类置信度门槛（>=1.0 表示必须检测同向）
        label_lock: bool = True,       # R8-P11（阶段A）：已确认牌名保护——确认且看够 label_lock_hits 帧后，单帧强证据只记 label_conflict 不改写；moved 的旧牌不再 refresh
        label_lock_hits: int = 3,      # 看够多少帧算“已确认的稳定牌名”
        gaze_guard: bool = True,       # R8-P15：眼镜场景守卫——视线离开牌桌时冻结账本（不建轨迹/不老化/不改牌名），回来后先纯几何重配准再关联
        away_min_frames: int = 2,      # 连续多少帧“看不到牌桌”才判定离开（避免单帧误判）
        away_table_rows_max: int = 2,  # 桌面检测行数 ≤ 该值算看不到牌桌（只按数量，不看牌名）
        away_hand_rows_max: int = 2,   # 且本家手牌也看不到，才算视线彻底离开
        away_min_recent_rows: int = 5, # 本会话桌面曾经达到过的行数峰值门槛：开局/牌很少时不做离开判定（避免误冻结）
        realign_max_frames: int = 6,   # 回来后允许处于“待重配准”的帧数；期间新框挂起不建正式账本条目
        realign_min_inliers: int = 4,  # 重配准最少内点数
        realign_keep_ratio: float = 0.5,  # 回来后若 ≥此比例旧轨迹仍能就近对上 → 视为视角未挪：不配准也不挂起新牌
        realign_shift_fallback: bool = True,  # 相似变换门控过严时回退到“一致性纯平移”估计（真实牌桌牌位会动，0.25 张残差门槛常误拒纯平移）
        realign_protect_s: float = 6.0,  # 回来后的标签保护窗口（秒）：冻结前账目的牌名不被标签刷新改写（防 track_id 在但牌名变）
        away_view_match_min: float = 0.3,  # 离开第二判据：旧轨迹位置在当前画面还能对上的比例低于它（且手牌消失）也算离开，兼容离开段有假框
        ledger_keep_on_gap: bool = False,  # 无中间 away 冻结帧的超大时间跳变(>reset_gap)默认视为换段/暂停后重来（全量 reset）；视线离开走 away 冻结保护
        row_box_mode: str = "settled",  # 输出行坐标："settled"=落定时冻结的框（旧行为）；"current"=最近一帧匹配到的检测框
        allow_stable_refresh: bool = False,  # 默认关（静态语义：锁定后不改）；仅在线动态识别链路开启
        quality_weighting: bool = False,     # 默认关；开启后按裁片质量加权、低质量帧不作牌名证据、连续帧去相关
        min_sharpness: float = 40.0,         # 拉普拉斯方差低于此值视为模糊（只追踪不投票）
        min_brightness: float = 35.0,        # 平均亮度低于此值视为欠曝
        max_brightness: float = 230.0,       # 平均亮度高于此值视为过曝
        decorrelate_window: float = 0.35,    # 相邻两帧间隔小于该值（秒）且牌名相同时，第二帧票权重打折
        decorrelate_discount: float = 0.50,  # 连续相关帧的票权重折扣（不把连续重复帧当独立证据）
        live_turn_recovery: bool = False,  # 动态/实时链路专用：不确定轮转链连续若干张干净弃牌后自洽恢复（默认关，零回归）
        live_tracking: bool = False,       # 动态/实时链路专用：抗重复框/自动解除假碰撞/长期副露扫描（默认关，零回归）
        turn_recover_streak: int = 3,      # 连续多少张干净轮转弃牌后恢复确定态
        turn_recover_max_gap: float = 12.0,  # 相邻两张恢复候选的确认时间间隔上限（秒）
        assoc_margin: float = 0.40,   # 身份关联：第一名与第二名分差小于此值算“多个可能匹配”→ 待确认
        assoc_min_vel: float = 0.10,  # 速度超过此值才用运动方向连续性（张/帧）
        rebind_dist: float = 1.0,   # 遮挡重出现重绑：旧轨迹在原位置附近重现允许的最大位移（张牌）
        rebind_window: float = 4.0,  # 遮挡重出现重绑：旧轨迹消失到重现的最大时间间隔（秒）
        revive_gone_dist: float = 0.75,  # R8-P4：已离开画面的已确认牌（_gone）在原位置重现时复活原轨迹的最大位移（张牌）
        revive_gone_window: float = 45.0,  # R8-P4：_gone 轨迹多久以内允许复活（秒）
        revive_gone_move_dist: float = 1.8,  # R8-P11B：被推走后重现——位移上限（张牌）；还要过“本帧局部运动同向”门
        revive_gone_conf: float = 0.70,  # R8-P11B：异牌名复活时检测置信度上限（>=该值一票否决，当新牌）
        ownership: bool = True,             # R8-P8 模块开关：归属（谁打的：轮转判定/重推）单独开关；False=只做动态识别+记牌，不判归属
        hist_dedup: Optional[bool] = None,  # 弃牌历史去重（碰撞/分裂导致同一物理牌出现两条轨迹记录时只留一条）；默认动态开、静态关（零回归）
        hist_dup_dist: float = 0.72,        # 同名记录视为同一张牌的最大中心距（按平均框宽归一，1.0≈相邻紧挨的两张牌）
        hist_dup_iou: float = 0.35,         # 或框 IoU ≥ 该值也视为同一张牌
        live_meld_turn: bool = False,      # Step5B：副露确认后“下一张由副露者打”的 override 不被普通判定/重排清掉（默认关）
        live_ambiguity_pass: bool = False, # Step5B：单张歧义降级传递，不永久打断轮转链（默认关）
        live_flag_release_hits: int = 0,   # Step5B：>0 时高置信稳定帧可单帧解除假 collision/pending（0=保持旧 2 帧）
        origin_weak_mode: bool = False,    # Step5B-R2：弱 origin 冲突保留轮转 zone 待确认，不洪水留空（默认关）
        origin_strong_samples: int = 3,    # Step5B-R2：强 origin 需 samples>=该值（缺 samples 按 0 视为弱证据）
        meld_recall_v2: Optional[bool] = None,      # Step5B-R2：副露多候选取最高分候选 + 分差 margin（live 默认开，None=live 门控）
        meld_pending_pairs: Optional[bool] = None,  # Step5B-R2：副露带两张同牌记 pending 锚点（live 默认开，None=live 门控）
        meld_candidate_margin: float = 0.5,  # Step5B-R2：副露候选最高分与次高分的最小分差
        live_recovery_require_anchor: bool = False,  # Step5B-R4：轮转链自洽恢复需先有强锚点（默认关=P1 冷启动纯轮转也能恢复；开=防错相位 confidently wrong）
        live_rotation_counting: Optional[bool] = None,  # Step5B-R5：轮转计数归属——每张新入河牌消耗一个轮次槽位（含碰撞/待确认牌），防相位跳变；live 默认开
        dealer_anchor: bool = False,  # Step5B-R5：发牌且桌面尚无牌河时以庄家为首个轮转锚点——只适用于“从待开局盯整局”；中途接入会锚错相位（p6_r5b 实测），默认关
        memory_lookup: Optional[Callable[..., Optional[Mapping[str, Any]]]] = None,
        meld_zone_lookup: Optional[Callable[[Sequence[float]], str]] = None,
        on_user_fix: Optional[Callable[[TileTrack, str, Any], Optional[int]]] = None,
    ) -> None:
        self._copies = dict(copies or {})
        order = tuple(str(p) for p in (turn_order or ZONES) if str(p) in ZONES) or tuple(ZONES)
        self.turn_order = order
        self.start_player = str(start_player) if str(start_player) in order else order[0]
        self.lock_share = float(lock_share)
        self.lock_votes = float(lock_votes)
        self.lock_fallback_hits = int(lock_fallback_hits)
        self.lock_min_hits = int(lock_min_hits)
        self.min_hits = int(min_hits)
        self.occlude_after = int(occlude_after)
        self.remove_after = int(remove_after)
        self.remove_locked_after = int(remove_locked_after)
        self.gate = float(gate)
        self.fast_weight = float(fast_weight)
        self.hand_window = float(hand_window)
        self.reset_gap = float(reset_gap)
        self.settle_frames = int(settle_frames)
        self.settle_tol = float(settle_tol)
        self.unlock_move = float(unlock_move)
        self.unlock_frames = int(unlock_frames)
        self.size_ratio = float(size_ratio)
        self.handover_dist = float(handover_dist)
        self.handover_frames = int(handover_frames)
        self.split_frames = int(split_frames)
        self.claim_miss = int(claim_miss)
        self.claim_grace = int(claim_grace)
        self.retract_miss = int(retract_miss)
        self.retract_age = float(retract_age)
        self.retract_hits = int(retract_hits)
        self.mark_window = float(mark_window)
        self.predeal_sticky = float(predeal_sticky)
        self.hand_seen_min = int(hand_seen_min)
        self.hand_seen_frames = int(hand_seen_frames)
        self.hidden_ttl = float(hidden_ttl)
        self.hidden_absorb_gap = float(hidden_absorb_gap)
        self.origin_min_conf = float(origin_min_conf)
        self.origin_strong_conf = float(origin_strong_conf)
        self.use_origin = bool(use_origin)
        self.meld_window = float(meld_window)
        self.transfer_window = float(transfer_window)
        self.transfer_dist = float(transfer_dist)
        self.transfer_size_ratio = float(transfer_size_ratio)
        self.jump_guard_dist = float(jump_guard_dist)
        self.jump_guard_label_conf = float(jump_guard_label_conf)
        self.jump_guard_skips = 0
        self.collision_radius = float(collision_radius)
        self.moving_tol = float(moving_tol)
        self.move_settle_frames = int(move_settle_frames)
        self.refresh_frames = int(refresh_frames)
        self.refresh_min_conf = float(refresh_min_conf)
        self.refresh_votes = float(refresh_votes)
        self.refresh_window = float(refresh_window)
        self.refresh_moved = bool(refresh_moved)
        self.strong_refresh = bool(strong_refresh)
        self.strong_refresh_conf = float(strong_refresh_conf)
        self.strong_refresh_any_conf = float(strong_refresh_any_conf)
        self.label_lock = bool(label_lock)
        self.label_lock_hits = int(label_lock_hits)
        self.gaze_guard = bool(gaze_guard)
        self.away_min_frames = max(1, int(away_min_frames))
        self.away_table_rows_max = int(away_table_rows_max)
        self.away_hand_rows_max = int(away_hand_rows_max)
        self.away_min_recent_rows = max(3, int(away_min_recent_rows))
        self.realign_max_frames = max(1, int(realign_max_frames))
        self.realign_min_inliers = max(2, int(realign_min_inliers))
        self.realign_keep_ratio = min(1.0, max(0.0, float(realign_keep_ratio)))
        self.realign_shift_fallback = bool(realign_shift_fallback)
        self.realign_protect_s = max(0.0, float(realign_protect_s))
        self.away_view_match_min = min(1.0, max(0.0, float(away_view_match_min)))
        self.ledger_keep_on_gap = bool(ledger_keep_on_gap)
        self.label_conflicts: list[dict] = []   # R8-P11：已确认牌名被强单帧证据顶撞的记录（只记不改，供排查）
        self.row_box_mode = str(row_box_mode or "settled")
        self._recheck_last: dict[int, float] = {}
        self.allow_stable_refresh = bool(allow_stable_refresh)
        self.quality_weighting = bool(quality_weighting)
        self.min_sharpness = float(min_sharpness)
        self.min_brightness = float(min_brightness)
        self.max_brightness = float(max_brightness)
        self.decorrelate_window = float(decorrelate_window)
        self.decorrelate_discount = float(decorrelate_discount)
        self.live_turn_recovery = bool(live_turn_recovery)
        self.live_tracking = bool(live_tracking)
        self.ownership = bool(ownership)
        self.turn_recover_streak = max(1, int(turn_recover_streak))
        self.turn_recover_max_gap = float(turn_recover_max_gap)
        self.turn_recover_conf = 0.75   # 恢复段归属置信度：明显低于强锚点（hand 0.9 / user 1.0 / turn 0.85 确定）
        self.assoc_margin = float(assoc_margin)
        self.assoc_min_vel = float(assoc_min_vel)
        self.rebind_dist = float(rebind_dist)
        self.rebind_window = float(rebind_window)
        self.revive_gone_dist = float(revive_gone_dist)
        self.revive_gone_window = float(revive_gone_window)
        self.revive_gone_move_dist = float(revive_gone_move_dist)
        self.revive_gone_conf = float(revive_gone_conf)
        self.revivals: list[dict] = []   # R8-P11B：复活事件记录（评测 false revival / 新牌召回 用）
        # Step5B/R2 开关：显式参数 OR (live 门控 + 环境变量) 开启，静态链路（live_tracking=False）全关
        _live_gate = bool(live_tracking or live_turn_recovery)

        def _env_on(name: str) -> bool:
            # 阶段 1：与 live_server 共用 capabilities 的同一套环境变量解析（语义与旧实现完全一致）
            return env_flag_truthy(name, default=False)

        self.live_meld_turn = bool(live_meld_turn) or bool(_live_gate and _env_on("MAHJONG_LIVE_MELD_TURN"))
        self.live_ambiguity_pass = bool(live_ambiguity_pass) or bool(_live_gate and _env_on("MAHJONG_LIVE_AMBIGUITY_PASS"))
        _rel_env = env_release_hits(default=None)
        self.live_flag_release_hits = max(0, int(live_flag_release_hits)
                                          or (int(_rel_env) if _rel_env is not None and _live_gate else 0))
        self.origin_weak_mode = bool(origin_weak_mode) or bool(_live_gate and _env_on("MAHJONG_ORIGIN_WEAK_MODE"))
        _hd_default = bool(live_tracking)
        _hd_raw = str(os.environ.get("MAHJONG_HIST_DEDUP", "")).strip().lower()
        self.hist_dedup = (
            _hd_raw not in ("0", "false", "off", "no", "")
        ) if _hd_raw else (bool(hist_dedup) if hist_dedup is not None else _hd_default)
        self.hist_dup_dist = float(hist_dup_dist)
        self.hist_dup_iou = float(hist_dup_iou)
        # 主线 r7：hist_dedup 不合并"两条都在画面且稳定"的同名轨迹（它们更可能是相邻两张真牌，
        # 而非碰撞/遮挡拆出的重复轨迹）；MAHJONG_HIST_DEDUP_LIVE_GUARD=0 回退旧行为。
        _hdlg = str(os.environ.get("MAHJONG_HIST_DEDUP_LIVE_GUARD", "1")).strip().lower()
        self.hist_dedup_live_guard = _hdlg not in ("0", "false", "off", "no", "")
        # ML R8 s2_prod：陈旧错名行「连续高置信分类冲突替换」（默认关，MAHJONG_ML_R8_STALE_REPLACE=1 开启）
        self.ml_r8_stale_replace = _env_on("MAHJONG_ML_R8_STALE_REPLACE")
        self._stale_replace_state = None
        # ML R10：冲突感知复核调度（在原有预算内优先复核冲突/疑似错名轨迹，默认关，MAHJONG_RECHECK_CONFLICT=1 开启）
        self.recheck_conflict = _env_on("MAHJONG_RECHECK_CONFLICT")
        # ML R11 候选：陈旧行释放/重绑（默认关。MAHJONG_STALE_ROW_RELEASE=0 关 / 1|release 释放 / rebind 重绑）
        _srr = str(os.environ.get("MAHJONG_STALE_ROW_RELEASE", "0")).strip().lower()
        self.stale_row_mode = "" if _srr in ("", "0", "false", "off", "no") else ("rebind" if _srr == "rebind" else "release")

        def _srr_num(name: str, default: float, lo: float, hi: float) -> float:
            try:
                v = float(str(os.environ.get(name, "")).strip() or default)
            except ValueError:
                v = float(default)
            return min(hi, max(lo, v))

        self.stale_row_min_misses = max(2, int(_srr_num("MAHJONG_STALE_ROW_MISSES", 3.0, 2.0, 10.0)))
        self.stale_row_dist = _srr_num("MAHJONG_STALE_ROW_DIST", 0.85, 0.4, 2.0)
        self.stale_row_new_hits = max(1, int(_srr_num("MAHJONG_STALE_ROW_NEW_HITS", 2.0, 1.0, 6.0)))
        self.stale_row_max_per_frame = max(1, int(_srr_num("MAHJONG_STALE_ROW_MAX_PER_FRAME", 2.0, 1.0, 5.0)))
        self.stale_row_max_changes = max(1, int(_srr_num("MAHJONG_STALE_ROW_MAX_CHANGES", 1.0, 1.0, 3.0)))
        self._stale_row_events: list[dict[str, Any]] = []
        self.origin_strong_samples = max(1, int(origin_strong_samples))
        self.meld_recall_v2 = _live_gate if meld_recall_v2 is None else bool(meld_recall_v2)
        self.meld_pending_pairs = _live_gate if meld_pending_pairs is None else bool(meld_pending_pairs)
        self.meld_candidate_margin = float(meld_candidate_margin)
        self.live_recovery_require_anchor = bool(live_recovery_require_anchor) or bool(
            _live_gate and _env_on("MAHJONG_LIVE_RECOVERY_REQUIRE_ANCHOR"))
        self.live_rotation_counting = (bool(live_tracking) if live_rotation_counting is None
                                       else bool(live_rotation_counting))
        self.dealer_anchor = bool(dealer_anchor) or bool(live_tracking and _env_on("MAHJONG_LIVE_DEALER_ANCHOR"))
        self._next_turn: Optional[str] = None   # Step5B-R5：下一张新牌应归属的玩家（轮转计数器）
        self._dealer_anchor: Optional[str] = None   # Step5B-R5：开局庄家锚点（重推后恢复计数器）
        self._meld_override: Optional[str] = None   # Step5B：副露确认后的接棒玩家（跨 _decide/_reattribute 保留）
        self._meld_override_t: Optional[float] = None
        self.pending_melds: list[dict[str, Any]] = []   # Step5B-R2：副露带两张同牌的 pending 锚点
        self._hand_seen = False       # 这个片段里是否已经识别到本家手牌（= 已经发牌）
        self._hand_frames = 0         # 连续几帧认到少量手牌（1 张以上、不到 hand_seen_min 张）
        self._deal_t: Optional[float] = None   # 发牌被认出来的时刻（识别到手牌，或用户记了一条出牌）
        self.memory_lookup = memory_lookup
        self.meld_zone_lookup = meld_zone_lookup
        self.on_user_fix = on_user_fix
        self._lock = threading.RLock()
        self._tracks: dict[int, TileTrack] = {}
        self._gone: list[TileTrack] = []   # 已确认后离开桌面的牌（被吃/碰/杠），留着重推归属用
        self._next_id = 1
        self._next_seq = 1
        self._last_t: Optional[float] = None
        self._frames = 0
        self._weight = 1.0
        self._need_reattribute = False
        # 轮转状态：上一张已判定弃牌的人、这条轮转链是否建立在可靠锚点上
        self._last_player: Optional[str] = None
        self._last_discard_id: Optional[int] = None
        self._turn_certain = False
        self._claim = False
        self._next_override: Optional[str] = None   # 吃/碰/杠后：下一张由吃碰的人打（不一定是上家的下家）
        self._hand_hint: Optional[tuple[str, float]] = None   # (本家刚打出的牌, 时间)
        self._chain_broken_t: Optional[float] = None          # 刚撤回过一张误检：下一张的归属标待确认
        # Step5B-R4：链上是否出现过“强锚点”（手牌/副露接棒/用户确认）。冷启动时轮转相位
        # 无法从“连续干净弃牌”自证（任何相位都干净），turn_recovered 必须等锚点出现后才允许
        # 把链升为确定——否则相位一错，后续整串 confidently wrong（p6_r4 实测 wrong_owner 0.36）。
        self._anchored = False
        # live 轮转链自洽恢复（live_turn_recovery=True 才使用）：
        self._recover_run: list[int] = []            # 连续“干净轮转弃牌”候选的 track_id
        self._recover_last_t: Optional[float] = None  # 上一个候选的确认时间
        self._recover_block_frame: Optional[int] = None  # 撤回误检后，第一张新确认的牌不参与恢复计数（用帧号固化）
        self._used_fix_ids: set[int] = set()
        self.fixes: list[dict[str, Any]] = []
        self.auto_ignores: list[dict[str, Any]] = []   # 被负样本自动忽略的检测（给 HUD 看）
        self.melds: list[dict[str, Any]] = []          # 自动识别的吃/碰/杠副露
        self._next_meld_id = 1
        self.transfers: list[dict[str, Any]] = []      # 身份转移记录（给 HUD/验证看）
        self.last_change = False   # 最近一次 update 是否出现“轨迹消失/新框/移动/碰撞”（识别线程据此加密采样）
        # R8-P15：眼镜场景守卫状态（normal / away / realign）
        self.view_state: str = "normal"
        self._away_run = 0
        self._away_since: Optional[float] = None
        self._realign_left = 0
        self._pre_away_boxes: dict[int, list[float]] = {}
        self._rows_peak = 0                       # 本会话桌面检测行数的峰值（离开判定的门槛，避免开局/牌少时误冻结）
        self._freeze_labels = {}                  # 离开前账本条目的牌名（回来后保护窗口内恢复，防标签刷新改写）
        self._protect_until = 0.0                 # 标签保护窗口截止时刻（视频时间）
        self.realign_info: dict[str, Any] = {}   # 最近一次重配准结果（ok/n_inliers/inlier_ratio/mean_resid_tiles）

    @property
    def last_t(self) -> Optional[float]:
        with self._lock:
            return self._last_t

    # ------------------------------------------------------------------ 内部工具
    def copies_of(self, tile: str) -> int:
        return int(self._copies.get(tile, 4))

    @staticmethod
    @staticmethod
    def _top_of(votes: Mapping[str, float]) -> tuple[Optional[str], float, float]:
        """(票数最高的牌名, 它的份额, 总票数)。"""
        total = float(sum(votes.values()))
        if not votes or total <= 0.0:
            return None, 0.0, 0.0
        label = max(votes, key=lambda k: votes[k])
        return label, votes[label] / total, total

    def _top(self, track: TileTrack) -> tuple[Optional[str], float, float]:
        """(票数最高的牌名, 它的份额, 总票数)。"""
        return self._top_of(track.votes)

    def _next_of(self, player: Optional[str]) -> Optional[str]:
        if not player or player not in self.turn_order:
            return None
        return self.turn_order[(self.turn_order.index(player) + 1) % len(self.turn_order)]

    def _match_score(self, box: Sequence[float], ref: Sequence[float],
                     tr: Optional[TileTrack] = None) -> Optional[float]:
        """``box`` 能不能算是位于 ``ref`` 的那张牌；能则给出匹配分（越高越好）。

        性能等价重写：与 ``_area`` / ``tile_distance`` / ``box_iou`` 数学上完全一致，
        只是把每次调用的几何中间量内联并在 ``gate`` 处提前退出（主关联是每帧最热路径）。
        """
        ax1, ay1, ax2, ay2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        bx1, by1, bx2, by2 = float(ref[0]), float(ref[1]), float(ref[2]), float(ref[3])
        aw = max(1.0, ax2 - ax1)
        ah = max(1.0, ay2 - ay1)
        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)
        ratio = (aw * ah) / (bw * bh)
        if ratio > self.size_ratio or ratio < 1.0 / self.size_ratio:
            return None
        # 只看中心距离，不用重叠度放宽：摞在一起的两张牌（上一张压住下一张）重叠度能到 0.4，
        # 按重叠度匹配会把新落的牌算到被压住的那张头上
        dx = abs((ax1 + ax2) * 0.5 - (bx1 + bx2) * 0.5)
        dy = abs((ay1 + ay2) * 0.5 - (by1 + by2) * 0.5)
        mw = aw if aw >= bw else bw
        mh = ah if ah >= bh else bh
        if dx > self.gate * mw or dy > self.gate * mh:
            return None
        dist = dx / mw
        dyn = dy / mh
        if dyn > dist:
            dist = dyn
        # 内联 box_iou（保持原实现对退化框 max(0.0, w) 的定义）
        ix1 = ax1 if ax1 > bx1 else bx1
        iy1 = ay1 if ay1 > by1 else by1
        ix2 = ax2 if ax2 < bx2 else bx2
        iy2 = ay2 if ay2 < by2 else by2
        iw, ih = ix2 - ix1, iy2 - iy1
        if iw > 0.0 and ih > 0.0:
            inter = iw * ih
            area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            union = area_a + area_b - inter
            iou = inter / union if union > 0.0 else 0.0
        else:
            iou = 0.0
        score = iou - dist
        if self.live_tracking:
            # 动态链路：密集牌堆里纯中心距离分不开相邻牌（0.35 张牌位移就断轨/换身份）。
            # 加入框尺寸连续性：同一张牌的框宽高跨帧稳定，相邻牌常因朝向/远近尺寸不同。
            bw0, bh0 = ax2 - ax1, ay2 - ay1
            rw, rh = bx2 - bx1, by2 - by1
            if min(bw0, bh0, rw, rh) > 0.0:
                score += 0.30 * (min(bw0, rw) / max(bw0, rw)) * (min(bh0, rh) / max(bh0, rh))
            # 运动方向连续性：位移明显时，位移方向与轨迹最近速度一致加分。
            # 只加分不否决：陈旧速度不应把真实回位的牌拒之门外。
            if tr is not None and dist > self.settle_tol:
                vx, vy = tr.vel
                speed = math.hypot(vx, vy)
                if speed >= self.assoc_min_vel:
                    ref_w = max(1.0, rw)
                    ddx = ((ax1 + ax2) * 0.5 - (bx1 + bx2) * 0.5) / ref_w
                    ddy = ((ay1 + ay2) * 0.5 - (by1 + by2) * 0.5) / ref_w
                    norm = math.hypot(ddx, ddy)
                    if norm > 1e-6:
                        cos = (ddx * vx + ddy * vy) / (norm * speed)
                        score += 0.25 * max(0.0, cos)
        return score

    def _reset(self) -> None:
        self._tracks.clear()
        self._gone.clear()
        if getattr(self, "_stale_replace_state", None) is not None:
            self._stale_replace_state.tracks.clear()
        self._next_seq = 1
        self._last_player = None
        self._last_discard_id = None
        self._turn_certain = False
        self._claim = False
        self._next_override = None
        self._hand_hint = None
        self._anchored = False
        self._next_turn = None
        self._dealer_anchor = None   # Step5B-R5：开局庄家锚点（_reattribute 重推后用它恢复计数器）
        self._recover_run = []
        self._recover_last_t = None
        self._recover_block_frame = None
        self._hand_seen = False
        self._hand_frames = 0
        self._deal_t = None
        self._used_fix_ids.clear()
        self.fixes.clear()
        self.melds.clear()
        self.pending_melds.clear()
        self._meld_override = None
        self._meld_override_t = None
        self._next_meld_id = 1
        self.transfers.clear()
        self.last_change = False
        self.view_state = "normal"
        self._away_run = 0
        self._away_since = None
        self._realign_left = 0
        self._pre_away_boxes = {}
        self._rows_peak = 0
        self._freeze_labels = {}
        self._protect_until = 0.0

    def _reset_keep_ledger(self, t: Optional[float] = None, dets: Optional[Sequence[Mapping[str, Any]]] = None) -> None:
        """R8-P15：时间大跳（长时间视线离开 / 暂停很久后继续同一局）时**保留账本**：
        活着的轨迹（账面上的条目本体）、已离开的历史条目 `_gone`、`melds`、`_next_seq`、`_deal_t`、
        `fixes` 全部保留，也不调用 `_reset()`（避免外部对 `_reset` 的统计/清库钩子把它当成整桌重来）。
        用户主动往回拖进度条（t < last_t - 0.5）仍走完整 `_reset()`，语义不变。"""
        keep_fixes = list(self.fixes)
        keep_used_fix = set(self._used_fix_ids)
        keep_transfers = list(self.transfers)
        # 内部控制状态复位，但**不碰** `_tracks` / `_gone` / `_next_seq` / `melds` / `_deal_t` / `_next_id`
        self._away_run = 0
        self._away_since = None
        self._realign_left = self.realign_max_frames
        self._hand_frames = 0
        self._recover_run = []
        self._recover_last_t = None
        self._recover_block_frame = None
        self._used_fix_ids = keep_used_fix
        self.fixes = keep_fixes
        self.transfers = keep_transfers
        self.last_change = False
        self._next_meld_id = max([int(m.get("id") or 0) for m in self.melds] + [0]) + 1
        self._pre_away_boxes = {
            tr.track_id: list(tr.box) for tr in self._tracks.values() if tr.live and tr.box
        }
        self.view_state = "normal"
        self._away_run = 0
        self._away_since = None
        self._freeze_ledger_labels()
        if t is not None:
            self._protect_until = float(t) + self.realign_protect_s
        if t is not None and dets is not None and self.realign_shift_fallback:
            # 时间大跳（长时间看别处，中间没喂帧）：回来第一帧同样做一次预对齐（不挂起新牌）
            self._try_realign(t, dets)

    def _freeze_ledger_labels(self) -> None:
        """记下离开前账本条目的牌名，供回来后的保护窗口恢复（防标签刷新把旧条目改成别的牌）。"""
        labels: dict[int, str] = {}
        for tr in self._chain():
            if tr.label and tr.confirmed and not tr.user_fixed:
                labels[tr.track_id] = tr.label
        # 用户手动确认过的也一并保护
        for tr in self._chain():
            if tr.label and tr.user_fixed:
                labels[tr.track_id] = tr.label
        self._freeze_labels = labels

    def _restore_protected_labels(self) -> None:
        if not self._freeze_labels or self.view_state == "away":
            return
        now = self._last_t
        if self._protect_until and now is not None and float(now) > self._protect_until:
            self._freeze_labels = {}
            self._protect_until = 0.0
            return
        for tr in self._tracks.values():
            lb = self._freeze_labels.get(tr.track_id)
            if lb and tr.label != lb and tr.live and not tr.retracted:
                tr.label = lb
                tr.confirmed = True

    def _translation_fallback(self, old: list[list[float]], new: list[list[float]]):
        """一致性纯平移估计（只用框中心，不看牌名）。位移直方图投票 + 一对一内点校验，
        内点数/空间覆盖/残差都达标才返回 3x3 平移矩阵，否则 None。用于相似变换门控过严时的回退。"""
        if len(old) < 2 or len(new) < 2:
            return None
        import numpy as np
        oc = np.array([_center(b) for b in old], dtype=float)
        nc = np.array([_center(b) for b in new], dtype=float)
        ws = sorted(float(b[2]) - float(b[0]) for b in old)
        tw = max(20.0, ws[len(ws) // 2])
        # 候选位移：小规模全枚举 (old_i, new_j) 对位移（确定性排序）；过大时用位移直方图桶中心
        cands: set[tuple[float, float]] = set()
        if len(oc) * len(nc) <= 2500:
            for i in range(len(oc)):
                for j in range(len(nc)):
                    tx, ty = float(nc[j][0] - oc[i][0]), float(nc[j][1] - oc[i][1])
                    if math.hypot(tx, ty) >= 0.5 * tw:
                        cands.add((round(tx, 1), round(ty, 1)))
        else:
            cell = 0.5 * tw
            buckets: dict[tuple[int, int], int] = {}
            for i in range(len(oc)):
                for j in range(len(nc)):
                    k = (int(math.floor((nc[j][0] - oc[i][0]) / cell)),
                         int(math.floor((nc[j][1] - oc[i][1]) / cell)))
                    buckets[k] = buckets.get(k, 0) + 1
            for k in sorted(buckets, key=lambda k: (-buckets[k], k[0], k[1]))[:12]:
                cands.add(((k[0] + 0.5) * cell, (k[1] + 0.5) * cell))
        need = max(int(self.realign_min_inliers), int(math.ceil(0.5 * min(len(oc), len(nc)))))
        best = None
        for tx, ty in sorted(cands):
            shift = np.array([tx, ty])
            pairs: list[tuple[int, int, float]] = []
            for it in range(2):   # 两轮：先按候选位移粗配，再按内点位移中位数精修
                pred = oc + shift
                dist = np.hypot(pred[:, None, 0] - nc[None, :, 0], pred[:, None, 1] - nc[None, :, 1])
                flat = sorted(((float(dist[a, b]), int(a), int(b))
                               for a in range(len(oc)) for b in range(len(nc))), key=lambda x: x[0])
                used_o, used_n, pairs = set(), set(), []
                for d, a, b in flat:
                    if d > 0.5 * tw:
                        break
                    if a in used_o or b in used_n:
                        continue
                    used_o.add(a); used_n.add(b)
                    pairs.append((a, b, d))
                if it == 0 and pairs:
                    shift = np.array([
                        float(np.median([nc[b][0] - oc[a][0] for a, b, _ in pairs])),
                        float(np.median([nc[b][1] - oc[a][1] for a, b, _ in pairs])),
                    ])
            if len(pairs) < need:
                continue
            oin = np.array([oc[a] for a, _, _ in pairs])
            ow, oh = float(np.ptp(oc[:, 0])), float(np.ptp(oc[:, 1]))
            if ow > 1e-6 and float(np.ptp(oin[:, 0])) < 0.3 * ow:
                continue
            if oh > 1e-6 and float(np.ptp(oin[:, 1])) < 0.3 * oh:
                continue
            mres = sum(d for _, _, d in pairs) / len(pairs) / tw
            if mres > 0.2:
                continue
            score = (len(pairs), -mres)
            if best is None or score > (best[0], -best[1]):
                best = (len(pairs), mres, float(shift[0]), float(shift[1]))
        if best is None:
            return None
        _, _, tx, ty = best
        return [[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]]

    def _try_realign(self, t: float, dets: Sequence[Mapping[str, Any]]) -> bool:
        """R8-P15：视野刚回来那一帧，给冻结轨迹做一次“预对齐”（只用框中心，不看牌名）。
        配准（相似变换，失败再用一致性纯平移回退）成功 → 把冻结轨迹框投到当前坐标系，随后立即走
        常规关联；**无论成功与否都立刻恢复 normal，绝不挂起新轨迹**——S4 实测回来后的牌桌本身
        已经变了（可重绑上限只有 ~3 条），挂起只会白白吞掉真新出牌、拉低召回。"""
        old = [b for b in (self._pre_away_boxes or {}).values() if b and len(b) >= 4]
        new = [d["box"] for d in dets if d.get("box") and len(d["box"]) >= 4]
        tried = len(old) >= self.realign_min_inliers and len(new) >= self.realign_min_inliers
        matrix = None
        fit: dict[str, Any] = {}
        if tried:
            try:
                from .realign_matrix import estimate_realign_matrix
                res = estimate_realign_matrix(old, new, min_inliers=self.realign_min_inliers)
                fit = {"n_inliers": res.get("n_inliers"), "inlier_ratio": res.get("inlier_ratio"),
                       "mean_resid_tiles": res.get("mean_resid_tiles")}
                matrix = res.get("matrix") if res.get("ok") else None
            except Exception as exc:   # 配准模块缺失/数值异常：当成“没配上”，走平移回退/常规关联
                fit = {"error": str(exc)}
        if matrix is None and self.realign_shift_fallback and len(old) >= 2 and len(new) >= 2:
            matrix = self._translation_fallback(old, new)
            if matrix is not None:
                fit["via"] = "translation_fallback"
                fit["n_inliers"] = self._count_shift_inliers(old, new, matrix)
        self.realign_info = {
            "t": round(float(t), 3), "ok": matrix is not None,
            "reason": ("ok" if matrix is not None else ("fit_failed" if tried else "too_few_boxes")),
            "n_old": len(old), "n_new": len(new), **fit,
        }
        n_warped = 0
        if matrix is not None:
            byid = self._pre_away_boxes or {}
            for tr in self._tracks.values():
                ref = byid.get(tr.track_id)
                if not ref or len(ref) < 4:
                    continue
                wb = warp_box(ref, matrix)
                if wb and len(wb) >= 4:
                    tr.box = [float(v) for v in wb]
                    tr.settled = False
                    tr.settled_box = None
                    n_warped += 1
        self.realign_info["n_warped"] = n_warped
        self.view_state = "normal"
        self._pre_away_boxes = {}
        self._realign_left = 0
        self._away_since = None
        return matrix is not None

    def _count_shift_inliers(self, old: list[list[float]], new: list[list[float]], matrix) -> int:
        try:
            tx, ty = float(matrix[0][2]), float(matrix[1][2])
        except Exception:
            return 0
        used = set()
        n = 0
        ws = sorted(float(b[2]) - float(b[0]) for b in old)
        tw = max(20.0, ws[len(ws) // 2])
        for b in old:
            cx, cy = (b[0] + b[2]) / 2 + tx, (b[1] + b[3]) / 2 + ty
            best = None
            for j, nb in enumerate(new):
                if j in used:
                    continue
                d = ((nb[0] + nb[2]) / 2 - cx) ** 2 + ((nb[1] + nb[3]) / 2 - cy) ** 2
                if best is None or d < best[0]:
                    best = (d, j)
            if best and best[0] <= (0.5 * tw) ** 2:
                used.add(best[1])
                n += 1
        return n

    def _add_fix(self, t: float, track: TileTrack, old: Optional[str], reason: str) -> None:
        self.fixes.append({
            "t": round(float(t), 3), "track_id": track.track_id, "zone": track.zone,
            "from": old or "", "to": track.label or "", "reason": reason,
        })
        self.fixes = self.fixes[-20:]

    def _note_label_conflict(self, track: TileTrack, t: float, tile: str, conf: float, source: str) -> None:
        """R8-P11（阶段A）：已确认牌名被强单帧证据顶撞——只记冲突，不改写牌名（供排查/后续人工确认）。"""
        rec = {
            "t": round(float(t), 3), "track_id": track.track_id, "zone": track.zone,
            "label": track.label or "", "conflict": str(tile or ""),
            "conf": round(float(conf or 0.0), 3), "source": source,
        }
        track.label_conflict = rec
        self.label_conflicts.append(rec)
        self.label_conflicts = self.label_conflicts[-100:]

    def _maybe_reid(self, track: TileTrack, t: float) -> None:
        """移动/碰撞后的多帧牌名复核：证据一致且足够才改判；冲突时保留原牌名与多个候选。"""
        track.reid_stable = 0
        if track.user_fixed or track.event_frozen:
            track.reid_active = False
            track.reid_votes = {}
            track.reid_hits = 0
            return
        total = float(sum(track.reid_votes.values()))
        if total <= 0.0:
            track.reid_active = False
            return
        label, share, _total = self._top_of(track.reid_votes)
        if label and total >= self.lock_votes and share >= self.lock_share and track.reid_hits >= 2:
            if track.label is not None and label != track.label:
                old = track.label
                track.label = label
                track.label_source = "reid"
                track.votes = dict(track.reid_votes)
                self._add_fix(t, track, old, "位置大幅移动后多帧一致改判")
            track.reid_active = False
            track.reid_votes = {}
            track.reid_hits = 0
        # 证据不足/冲突：保留原牌名与 reid_votes 里的多个候选，不随意选择一个

    def _quality_factor(self, d: Mapping[str, Any]) -> float:
        """画面质量权重：低质量帧（模糊/欠曝/过曝）返回 0，只用于位置追踪、不作牌名证据；
        正常帧按清晰度在 0.5~1.0 之间加权（拉普拉斯方差 40→0.5，≥120→1.0）。"""
        sharp = d.get("sharpness")
        if sharp is None:
            return 1.0
        try:
            sharp = float(sharp)
        except (TypeError, ValueError):
            return 1.0
        if sharp < self.min_sharpness:
            return 0.0
        bright = d.get("brightness")
        if bright is not None:
            try:
                bright = float(bright)
            except (TypeError, ValueError):
                bright = 127.0
            if bright < self.min_brightness or bright > self.max_brightness:
                return 0.0
        return max(0.5, min(1.0, sharp / max(1.0, 3.0 * self.min_sharpness)))

    def _evidence_weight(self, tr: TileTrack, d: Mapping[str, Any], t: float, weight: float) -> float:
        """质量加权 + 连续帧去相关：相邻帧高度相关，不把连续重复帧当独立证据。"""
        q = self._quality_factor(d)
        if q <= 0.0:
            return 0.0
        weight *= q
        tile = str(d.get("tile") or "")
        if (
            tile and tile == tr.last_ev_tile
            and (float(t) - float(tr.last_ev_t)) < self.decorrelate_window
        ):
            weight *= self.decorrelate_discount
        tr.last_ev_tile = tile
        tr.last_ev_t = float(t)
        return weight

    def _maybe_refresh_label(
        self, tr: TileTrack, d: Mapping[str, Any], t: float, delta: float
    ) -> None:
        """稳定错名刷新：修「第一帧锁错、之后每帧都认对却被票池挡住」的锁死问题。

        与 ``_maybe_reid`` 互斥：reid 处理“大幅移动/碰撞后”的改判；这里只处理
        “位置一直没动、非移动非复核”的轨迹。要求连续 ``refresh_frames`` 帧给出同一个
        不同于 ``tr.label`` 的高置信牌名，且累计证据达到 ``refresh_votes`` 才改判——
        动态下 fast 帧权重低（0.25），单靠 fast 帧攒不够票数，天然要求分类复核参与的
        稳定证据；静态抖动/单帧误检不会触发。用户确认过 / 绑定事件 / 用户标记的牌绝不改。
        """
        if not self.allow_stable_refresh:
            tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
            return
        if self.quality_weighting and self._quality_factor(d) <= 0.0:
            tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
            return
        # 动态链路只认分类复核证据（cls_tile/cls_conf）：fast 帧/未复核行只有检测标签（实测 Top1 约 38%），
        # 不能让它们和复核帧拼成“连续两帧”把锁定牌名改错。
        if self.live_tracking and not d.get("cls_tile"):
            if tr.refresh_tile and (float(t) - float(tr.refresh_t)) > self.refresh_window:
                tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
            return
        # 刷新证据优先用分类复核结果（cls_tile/cls_conf）；检测标签未复核或低置信不能改锁定牌名
        tile = str(d.get("cls_tile") or d.get("tile") or "")
        conf = float(d.get("cls_conf") if d.get("cls_conf") is not None else (d.get("conf") or 0.0))
        # R8-P1b 单帧强刷新：分类强置信且检测标签同向（或分类置信接近 1）时不再等第二帧——
        # 动态链路每 ~1s 才出一帧结果，等两帧 = 错名多挂 1~2 秒（R8-P1 离线 42 条“单帧对、记忆错”的主因）。
        # 仅在动态链路（live_tracking）且显式开启 strong_refresh 时生效；用户确认/事件冻结/已认领的牌不动。
        # R8-P11（阶段A）：牌名锁定——已确认且看够 label_lock_hits 帧的牌，牌名已是“牌局事实”：
        #   ① 单帧强证据（strong_refresh）对已确认牌名只在「高质量帧 + 检测分类同向」时才可用；
        #      仅凭单帧 conf>=0.97 或低质量帧（quality_factor<1）一律只记 label_conflict，不改写历史牌名；
        #   ② moved（被推/被撞过的旧牌）不再进 refresh 候选——旧牌换个位置后画面更差，不能拿它覆盖原牌名；
        #   ③ user_fixed / event_frozen 仍最高优先：任何路径都不动。
        locked = bool(self.label_lock and tr.confirmed and tr.hits >= self.label_lock_hits)
        if (
            self.strong_refresh and self.live_tracking
            and tr.label is not None and tile and tile != tr.label
            and conf >= self.strong_refresh_conf
            and not tr.user_fixed and not tr.event_frozen and tr.mark_key is None
            and not tr.claimed and tr.meld_id is None
            and (str(d.get("det_tile") or "") == tile or conf >= self.strong_refresh_any_conf)
        ):
            _strong_ok = True
            if locked:
                _q = self._quality_factor(d) if self.quality_weighting else 1.0
                _det_agree = str(d.get("det_tile") or "") == tile
                if not (_det_agree and _q >= 1.0):
                    self._note_label_conflict(tr, t, tile, conf, "strong_refresh")
                    _strong_ok = False
            if _strong_ok:
                old = tr.label
                tr.label = tile
                tr.label_source = "strong_refresh"
                tr.votes = {tile: max(conf, self.strong_refresh_conf)}
                tr.conflict = False
                self._add_fix(t, tr, old, "强分类证据单帧刷新锁错牌名")
                tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
                return
        eligible = (
            tr.label is not None and tile and tile != tr.label
            and not tr.user_fixed and not tr.event_frozen and tr.mark_key is None
            and not tr.claimed and tr.meld_id is None
            and not tr.moving and not tr.reid_active and (self.refresh_moved or not tr.moved)
            and delta <= self.moving_tol
            and conf >= self.refresh_min_conf
        )
        if not eligible:
            tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
            return
        if tile == tr.refresh_tile and (float(t) - float(tr.refresh_t)) <= self.refresh_window:
            tr.refresh_streak += 1
        else:
            tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = tile, 1, 0.0
        tr.refresh_t = float(t)
        tr.refresh_weight += conf * self._weight * (self._quality_factor(d) if self.quality_weighting else 1.0)
        if tr.refresh_streak >= self.refresh_frames and tr.refresh_weight >= self.refresh_votes:
            old = tr.label
            tr.label = tile
            tr.label_source = "refresh"
            tr.votes = {tile: tr.refresh_weight}
            tr.conflict = False
            self._add_fix(t, tr, old, "稳定画面连续多帧一致刷新锁错牌名")
            tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0

    def _update_settle(
        self, track: TileTrack, prev_box: Sequence[float], box: Sequence[float], t: float
    ) -> None:
        """落定即锁定：连续稳定 ``settle_frames`` 帧后冻结位置，检测抖动不再改写。
        被推走（连续 ``unlock_frames`` 帧位移超过 ``unlock_move`` 张牌）不再立即清空牌名，
        而是进入“移动/复核”状态，等重新稳定后由多帧证据决定是否改判。
        用户确认过 / 已绑定牌局事件的轨迹只更新位置，牌名与归属不变。
        """
        if track.user_fixed or track.event_frozen:
            return
        if track.moving:
            track.settled = False
            track.settled_box = None
            track.stable_streak = 0
            track.move_streak = 0
            return
        if track.label is None:
            return
        if track.settled:
            ref = track.settled_box if track.settled_box else prev_box
            if tile_distance(box, ref) > self.unlock_move:
                track.move_streak += 1
                track.reid_active = True
                if track.move_streak >= self.unlock_frames:
                    # 连续几帧都在别处：认定被推动（不改牌名，进入移动/复核）
                    track.moving = True
                    track.moving_streak = 0
                    track.move_streak = 0
                    track.settled = False
                    track.settled_box = None
                    track.stable_streak = 0
                    track.moved = True
                    track.moved_t = float(t)
                    track.shift_t = float(t)
                    self.last_change = True
                    # 已经在新位置稳定下来（当前帧位移很小）且证据足够 → 允许立即按多帧证据改判
                    if tile_distance(box, prev_box) <= self.settle_tol:
                        self._maybe_reid(track, t)
            else:
                track.move_streak = 0
            return
        if tile_distance(box, prev_box) <= self.settle_tol:
            track.stable_streak += 1
            if track.stable_streak >= self.settle_frames:
                track.settled = True
                track.settled_box = [round(float(v), 1) for v in box]
                track.move_streak = 0
                track.reappeared = False
        else:
            track.stable_streak = 0

    def _unlock(self, track: TileTrack, t: float, reason: str) -> None:
        if track.user_fixed or track.mark_key is not None or track.event_frozen:
            # 保身份优先：用户确认过 / 绑定了标记 / 已写入牌局事件的牌，位置可以更新，牌名与归属绝不被自动改写
            track.moved = True
            track.moved_t = float(t)
            return
        old = track.label
        track.settled = False
        track.settled_box = None
        track.move_streak = 0
        track.stable_streak = 0
        track.label = None
        track.label_source = ""
        track.votes = {}
        track.hits = 1
        self._add_fix(t, track, old, reason)

    def _live(self) -> list[TileTrack]:
        return [tr for tr in self._tracks.values() if tr.live]

    def _history(self) -> list[TileTrack]:
        """已确认的牌（含已离开桌面的），按上桌顺序。身份关联待确认的牌不进牌河顺序。"""
        tracks = [
            tr for tr in self._tracks.values()
            if tr.confirmed and tr.live and not tr.retracted and not tr.pending_association
        ]
        tracks += [
            tr for tr in self._gone
            if tr.confirmed and not tr.hidden and not tr.retracted and not tr.pending_association
        ]
        return sorted(tracks, key=lambda tr: tr.seq)

    def _missing(self, track: TileTrack) -> bool:
        """这张牌是否已经不在画面里（连续漏检或已移除）。"""
        return track.removed or track.misses >= self.claim_miss

    def _is_confirmed_tile(self, box: Sequence[float]) -> bool:
        """这个位置上是不是已经有确认过的真牌（负样本判定推翻不了它）。"""
        return any(
            tr.confirmed and tr.live and not tr.retracted and self._match_score(box, tr.box) is not None
            for tr in self._tracks.values()
        )

    def _is_predeal(self, track: TileTrack) -> bool:
        """这条轨迹是不是“开局就在桌上的东西”（筹码堆、骰子盘）：不是出牌，不计数、不问用户。

        没发牌就不可能有人出牌，所以识别到本家手牌（= 发牌）之前上桌的检测一律先不当牌。
        发牌那一刻已经在桌上待了 ``predeal_sticky`` 秒以上的东西就此固定为“开局就有”：筹码整局都
        在桌上，不会因为多待了几秒就变成牌；发牌前最后几秒才出现的检测不固定（跳转过来的牌河、
        手牌被挡住的那几帧），之后照常按牌处理。用户亲自确认过、或绑定了出牌标记的除外。
        """
        if track.user_fixed or track.mark_key is not None or track.hidden:
            return False
        if self._deal_t is None:
            return True
        return bool(track.predeal)

    def _mark_deal(self, t: float, sticky: bool = True) -> None:
        """发牌了：之后上桌的牌照常算出牌。``sticky`` 时，之前就在桌上的东西固定为“开局就有”。

        用户记出牌触发的（手牌一直识别不到）不固定：这时桌上的东西可能是一整条已有的牌河，
        悄悄把它们全丢掉比多问几句更糟——留给“待确认”让用户点一下是谁打的。
        """
        if self._deal_t is not None:
            return
        self._deal_t = float(t)
        self._hand_seen = True
        if sticky:
            for tr in self._live():
                if tr.user_fixed or tr.mark_key is not None:
                    continue
                if float(t) - float(tr.first_t) < self.predeal_sticky:
                    continue
                tr.predeal = True
                # 它不是出牌：之前顺着它推出来的归属作废
                tr.decided = False
                tr.zone, tr.zone_source = "", "det"
                tr.zone_uncertain = False
                tr.conflict = False
        if self.live_rotation_counting and self.dealer_anchor and self._next_turn is None and self._dealer_anchor is None:
            # Step5B-R5：从“待开局”进入发牌且桌面没有既有牌河 → 庄家就是第一个出牌人，
            # 这是免费的强锚点（HUD 的庄标记/start_player 配置），整局轮转相位从此刻起不再漂。
            # 只挡“发牌前就在桌上的旧牌”（中途接入），同一帧刚出现的牌可能就是庄家首打，不挡。
            with contextlib.suppress(Exception):
                old_river = [x for x in self._live()
                             if float(x.first_t) < t - 0.05 and not x.predeal and x.meld_id is None]
                if not old_river and self.start_player in ZONES:
                    self._dealer_anchor = self.start_player
                    self._next_turn = self.start_player
                    self._anchored = True
                    self._turn_certain = True
        self._need_reattribute = True

    def _meld_zone_of(self, box: Optional[Sequence[float]]) -> str:
        if self.meld_zone_lookup is None or not box or len(box) < 4:
            return ""
        with contextlib.suppress(Exception):
            return str(self.meld_zone_lookup(box) or "")
        return ""

    def _in_live_meld_band(self, tr: "TileTrack") -> bool:
        """live_tracking：这张牌当前是否落在某家副露带（碰/吃/杠明牌位置）里、且还没归入副露。"""
        if not self.live_tracking or tr.meld_id is not None:
            return False
        if tr.box is None or len(tr.box) < 4:
            return False
        # 用落定位置判断更稳（被推牌时 box 抖动；副露一般摆好后不动）
        ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
        return self._meld_zone_of(ref) in ZONES

    def _chain(self) -> list[TileTrack]:
        """进入牌河顺序的牌：已确认、不是“开局就有”的东西、不是副露/副露带待识别牌、不是身份待确认，按上桌顺序。"""
        out = []
        for tr in self._history():
            if getattr(tr, "ghost_stale", False):   # ML R11：已释放的陈旧错位行不再进牌河链（开关关时恒 False）
                continue
            if self._is_predeal(tr) or tr.meld_id is not None or tr.pending_association:
                continue
            if self.live_tracking and tr.zone_source == "meld_zone" and tr.meld_id is None:
                # 副露带里刚出现、暂列副露候补的明牌：先不算弃牌、不进轮转；若 6 秒内没凑成
                # 吃/碰/杠，_decide 会把它当普通牌处理（避免副露带里长期单个牌永远待确认）
                # Step5B：live_ambiguity_pass 时超过 6 秒仍未成组的候补必须回到链里，否则会永久卡住。
                _now = float(self._last_t if self._last_t is not None else 0.0)
                if not (self.live_ambiguity_pass and _now - float(tr.first_t) > 6.0):
                    continue
            out.append(tr)
        return out

    def _call_lookup(
        self, first_t: float, box: Sequence[float], track: Optional[TileTrack] = None, by: str = "box"
    ) -> Optional[Mapping[str, Any]]:
        """调用学习库查询（兼容只接受 (first_t, box) 两个参数的旧回调/测试替身）。"""
        fn = self.memory_lookup
        if fn is None:
            return None
        tile = track.label if track is not None else None
        try:
            size = list(_size(box))
        except Exception:
            size = None
        try:
            return fn(
                first_t, box, tile=tile, size=size, by=by,
                moved=bool(track.moved) if track is not None else False,
            )
        except TypeError:
            try:
                return fn(first_t, box)
            except Exception:
                return None
        except Exception:
            return None

    def _apply_saved(self, track: TileTrack, saved: Mapping[str, Any]) -> bool:
        """把学习库里的纠正记录套到轨迹上。返回是否采用。"""
        fix_id = saved.get("id")
        if saved.get("hide"):
            # “不是牌”的结论按位置长期有效：同一个东西每次被重新检测到都要继续忽略
            track.user_fixed = True
            track.fix_id = fix_id
            track.hidden = True
            track.hidden_by = "memory"   # 按学习库里以前的“忽略”记录恢复的（不是本次点的）
            return True
        if fix_id is not None:
            if int(fix_id) in self._used_fix_ids:
                return False  # 同一条改名/改归属记录只恢复给一张牌，避免套到旁边的新牌上
            self._used_fix_ids.add(int(fix_id))
        track.user_fixed = True
        track.fix_id = fix_id
        tile = str(saved.get("tile") or "")
        if tile:
            track.label = tile
            track.label_source = "memory"
            if track.event_frozen:
                track.event_tile = tile
        zone = str(saved.get("zone") or "")
        if zone in ZONES:
            track.zone = zone
            track.zone_source = "user"
            track.confirmed = True
            track.decided = True
            track.zone_uncertain = False
            track.collision = False
            track.pending_association = False
            track.owner_unknown = False
            if track.event_frozen:
                track.event_zone = zone
            if track.confirm_t is None:
                track.confirm_t = track.first_t
            self._need_reattribute = True
        return True

    def _restore(self, track: TileTrack) -> None:
        """新出现的牌如果以前被用户确认/忽略过（回放、重开视频），直接恢复。

        发生过移动/碰撞的轨迹：先按 bbox 查不到时改按“牌名 + 尺寸 + 首次时间”查（``by="tile"``）；
        还查不到就不套用旧纠正，标问号（归属待确认），宁可问用户也不把旧 bbox 的结论套错牌。
        """
        if self.memory_lookup is None:
            return
        saved = self._call_lookup(track.first_t, track.first_box, track=track, by="box")
        if saved is None and (track.moved or track.collision) and track.label:
            saved = self._call_lookup(track.first_t, track.first_box, track=track, by="tile")
        if saved is None:
            if (track.moved or track.collision) and not track.user_fixed and track.zone_source not in ("user", "mark"):
                track.zone_uncertain = True
            return
        self._apply_saved(track, saved)

    def _restore_by_tile(self, track: TileTrack) -> None:
        """身份转移后：按“牌名 + 尺寸 + 首次时间”把用户以前对这张牌的纠正恢复回来。"""
        if self.memory_lookup is None or track.user_fixed:
            return
        saved = self._call_lookup(track.first_t, track.first_box, track=track, by="tile")
        if saved is not None:
            self._apply_saved(track, saved)

    def _new_track(self, t: float, d: Mapping[str, Any]) -> TileTrack:
        track = TileTrack(
            track_id=self._next_id, seq=self._next_seq, box=list(d["box"]), zone="",
            first_t=t, first_box=list(d["box"]), last_t=t, det_zone=str(d.get("zone") or ""),
            origin_zone=str(d.get("origin_zone") or ""),
            origin_conf=float(d.get("origin_conf") or 0.0),
            origin_side=str(d.get("origin_side") or ""),
            origin_samples=int(d.get("origin_samples") or 0),
            origin_ambiguous=bool(d.get("origin_ambiguous")),
        )
        if track.origin_zone not in ZONES:
            track.origin_zone = ""
            track.origin_conf = 0.0
        track.det_id = d.get("det_id")
        track.det_conf = float(d.get("det_conf") or d.get("conf") or 0.0)
        track.det_tile = str(d.get("det_tile") or d.get("tile") or "")
        track.cls_top3 = [dict(x) for x in (d.get("cls_top3") or []) if isinstance(x, Mapping)][:3]
        track.cls_conf = 0.0 if d.get("cls_skipped") else float(d.get("cls_conf") or d.get("conf") or 0.0)
        if not d.get("cls_skipped"):
            track.cls_box = list(d["box"])
            track.cls_t = float(t)
        if d.get("collision"):
            # 落点周围正在发生碰撞：新牌归属先标问号，等用户点或证据足够
            track.collision = True
            track.zone_uncertain = True
            track.owner_unknown = True
        if self.gaze_guard and self.view_state == "realign":
            # R8-P15：视野刚回来、还没确认可信对齐 → 新框先挂起，不能把旧牌重记成新牌
            # （等重配准成功或挂起窗口结束后再正常建条目）。
            d = dict(d)
            d["pending_association"] = True
            d["collision"] = True
            d["assoc_candidates"] = list(d.get("assoc_candidates") or [])
        if d.get("pending_association"):
            # 身份关联有歧义（多个旧目标都可能匹配 / 无法确认）：先建临时轨迹，
            # 归属标问号、不进牌河、不推进轮转，也不自动生成牌局事件。
            track.pending_association = True
            track.collision = True
            track.zone_uncertain = True
            track.owner_unknown = True
            track.assoc_candidates = [int(x) for x in (d.get("assoc_candidates") or [])]
        if self.live_turn_recovery and (
            track.pending_association or track.collision or track.origin_ambiguous
        ):
            # 真实的关联歧义 / 碰撞 / 手来向歧义：必须保持待确认，并打断轮转链自洽恢复的连续计数
            self._break_turn_recovery()
        self._next_id += 1
        self._next_seq += 1
        track.hits = 1
        if d.get("tile"):
            weight = d.get("conf", 0.0) * self._weight
            if self.quality_weighting:
                weight = self._evidence_weight(track, d, t, weight)
            if weight > 0.0:
                track.votes[d["tile"]] = weight
        self._restore(track)
        self._tracks[track.track_id] = track
        self.last_change = True
        return track

    def _lock_ready(self, track: TileTrack) -> None:
        if track.label is not None or track.state == TENTATIVE or track.hidden:
            return
        if track.moving or track.pending_association:
            return   # 移动中不锁定牌名；身份待确认的牌先不锁定
        label, share, total = self._top(track)
        need_hits = max(self.min_hits, self.lock_min_hits)
        need_votes = self.lock_votes
        if (
            self.live_tracking and self._weight >= 0.99 and track.cls_conf >= 0.80
        ) or (not self.live_tracking):
            # 动态链路：完整帧（带四方向分类复核，_weight=1.0）且分类置信度高时首帧即锁定牌名，
            # 下一帧起就能进 known_boxes 跳过重复分类；低置信/锁错由后续分类复核与稳定错名刷新兜底。
            if self.live_tracking:
                need_hits = max(1, min(need_hits, self.lock_min_hits))
                need_votes = min(need_votes, 0.55)
        if not label or track.hits < need_hits or total < need_votes:
            return
        # 证据一致且看够 lock_min_hits 帧才锁定（跨帧票数，避免最早两帧的误判把牌名定死）；
        # 模型反复改口的牌看到 lock_fallback_hits 帧后按最高票锁定，
        # 之后不再重新识别/不再跳标签（矛盾交给 4 张规则或用户纠正处理）。
        if share >= self.lock_share or track.hits >= self.lock_fallback_hits:
            track.label = label
            track.label_source = "auto"

    def _apply_copies_rule(self, t: float, hand_tiles: Sequence[str]) -> None:
        """同一种牌不可能超过 4 张：超出时把证据最弱的那张改判为还有余量的次选牌名。

        R8-P7：计数与可改判池包含 ``_gone`` 里仍在弃牌历史里的轨迹（``history_rows()`` 会显示它们）。
        旧实现只数 ``_live()``：一张牌离开画面进 ``_gone`` 后就不再计数 → 历史里出现 5 张同牌
        （用户实拍 1:35 未归属栏 5 张西风；离线 40–100s 稠密 93–96.7s 5 张发财）。
        """
        tracks = [tr for tr in self._live() if tr.state != TENTATIVE and not self._is_predeal(tr)]
        gone_hist = [
            tr for tr in self._gone
            if tr.confirmed and not tr.hidden and not tr.claimed and tr.meld_id is None
            and not tr.pending_association and not self._is_predeal(tr)
        ]
        pool = tracks + gone_hist
        seen: Counter[str] = Counter(str(x) for x in (hand_tiles or ()))

        def current_label(tr: TileTrack) -> Optional[str]:
            return tr.label or self._top(tr)[0]

        for tr in pool:
            label = current_label(tr)
            if label:
                seen[label] += 1
        for label, count in list(seen.items()):
            limit = self.copies_of(label)
            while count > limit:
                offenders = sorted(
                    (
                        tr for tr in pool
                        if current_label(tr) == label and not tr.user_fixed and tr.mark_key is None
                        and not tr.event_frozen
                        # R8-P5：副露牌 / 已被吃碰拿走的弃牌不参与改判——它们的牌名已被副露组
                        # （memory.melds 的 tiles / 历史条目）引用，被改判会让副露组和历史对不上。
                        and tr.meld_id is None and not tr.claimed
                    ),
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

    def _is_duplicate_detection(
        self, det: Mapping[str, Any], refs: Sequence[tuple[Sequence[float], str]],
    ) -> bool:
        """live_tracking：当前检测是不是某个已有框（或本帧已匹配框）的重复框/合并大框/碎片框。

        动态视频里同一张牌常被整帧检测与 ROI 放大检测各框一次（大小不同、IoU 不一定高），
        旧逻辑会把它当成“新牌”再建一条轨迹 → 下一帧两条轨迹相互歧义 → pending_association /
        collision。这里在“建新轨迹”之前把这类重复检测吸收掉，只保留已匹配的那条轨迹。
        """
        box = det["box"]
        label = str(det.get("tile") or "")
        b_area = max(1.0, _area(box))
        for ref_box, ref_label in refs:
            if not ref_box or len(ref_box) < 4:
                continue
            ref_box = list(ref_box[:4])
            r_area = max(1.0, _area(ref_box))
            dist = tile_distance(box, ref_box)
            if label and ref_label and label == ref_label and dist <= 0.30:
                return True
            if dist <= 0.18:
                return True
            # 注意：不能用“框中心落在另一个框里”判重复——牌堆密集时两张真实牌（如发财/东风）
            # 的框经常互相套住，按包含关系吞掉会把整张牌从记忆里丢掉（动态回放漏牌主因之一）。
        return False

    def _resolve_live_flags(self, t: float) -> None:
        """live_tracking：自动解除“假歧义/假碰撞”标记，避免轨迹永久卡在待确认。

        - pending_association：身份关联有歧义的新轨迹，如果连续 2 帧都稳定匹配到同一个位置、
          不再移动 → 判定为独立新牌（歧义来自重复框/抖动，已消散），清标记并重推归属；
        - collision：碰撞涉及轨迹在不再有邻居移动/待确认、且自己稳定 2 帧后解除碰撞，重推归属。
          真正持续在动的碰撞区会因 near_busy 保持待确认，不会洗白。
        """
        if not self.live_tracking:
            return
        changed = False
        live_tracks = [o for o in self._tracks.values() if o.live and not o.hidden]
        for tr in live_tracks:
            if tr.user_fixed or tr.mark_key is not None or tr.event_frozen:
                continue
            if tr.pending_association:
                if tr.hits >= 2 and tr.misses == 0 and not tr.moving:
                    tr.pending_stable += 1
                    # Step5B：高置信已确认轨迹可单帧解除（live_flag_release_hits>0）
                    _need = 1 if (self.live_flag_release_hits > 0 and tr.confirmed
                                  and tr.hits >= self.live_flag_release_hits) else 2
                    if tr.pending_stable >= _need:
                        tr.pending_association = False
                        tr.collision = False
                        tr.assoc_candidates = []
                        tr.pending_stable = 0
                        tr.decided = False
                        tr.owner_locked = False
                        tr.zone_uncertain = False
                        tr.owner_unknown = False
                        tr.conflict = False
                        changed = True
                else:
                    tr.pending_stable = 0
                continue
            if tr.collision:
                near_busy = any(
                    o.track_id != tr.track_id and o.live and not o.hidden
                    and (o.moving or o.pending_association)
                    and tile_distance(o.box, tr.box) <= self.collision_radius
                    for o in live_tracks
                )
                if tr.hits >= 2 and tr.misses == 0 and not tr.moving and not near_busy:
                    tr.collision_stable += 1
                    # Step5B：高置信已确认轨迹可单帧解除（live_flag_release_hits>0）
                    _need = 1 if (self.live_flag_release_hits > 0 and tr.confirmed
                                  and tr.hits >= self.live_flag_release_hits) else 2
                    if tr.collision_stable >= _need:
                        tr.collision = False
                        tr.collision_stable = 0
                        tr.decided = False
                        tr.owner_locked = False
                        tr.zone_uncertain = False
                        tr.owner_unknown = False
                        tr.conflict = False
                        changed = True
                else:
                    tr.collision_stable = 0
            else:
                tr.collision_stable = 0
        if changed:
            self._need_reattribute = True
            self._break_turn_recovery()

    def _prune_duplicates(self) -> None:
        """两条轨迹高度重叠说明是同一张牌的重复检测：保留先出现的，合并证据与结论。

        空间预筛（严格等价、不改变任何合并判定）：先缓存每条轨迹的几何量，再用
        无相交（IoU=0）与 ``tile_distance>0.30`` 的必要条件跳过绝大多数远距对，
        避免 O(L^2) 全量调用 ``box_iou`` / ``tile_distance``。
        """
        tracks = sorted(self._live(), key=lambda tr: tr.seq)
        geo: dict[int, tuple[float, float, float, float]] = {}
        for tr in tracks:
            b = tr.box
            geo[tr.track_id] = ((float(b[0]) + float(b[2])) * 0.5,
                                (float(b[1]) + float(b[3])) * 0.5,
                                max(1.0, float(b[2]) - float(b[0])),
                                max(1.0, float(b[3]) - float(b[1])))
        for i, a in enumerate(tracks):
            acx, acy, aw, ah = geo[a.track_id]
            for b in tracks[i + 1:]:
                if b.removed or a.removed:
                    continue
                bcx, bcy, bw, bh = geo[b.track_id]
                mw = aw if aw >= bw else bw
                mh = ah if ah >= bh else bh
                # 相交的必要门：不相交则 IoU=0；与 tile_distance 的 0.30 门一起预筛
                if abs(acx - bcx) >= 0.5 * (aw + bw) or abs(acy - bcy) >= 0.5 * (ah + bh):
                    continue
                dup = box_iou(a.box, b.box) >= 0.60
                if not dup and self.live_tracking:
                    if abs(acx - bcx) > 0.30 * mw or abs(acy - bcy) > 0.30 * mh:
                        continue
                    # 动态视频的合并框/碎框可能 IoU 不高但中心几乎重合：同牌名中心 ≤0.30 张牌，
                    # 或不同牌名中心 ≤0.18 张牌，按同一张牌的重复检测合并（相邻牌中心约 0.6~1.0 张牌）。
                    la = str(a.label or self._top(a)[0] or "")
                    lb = str(b.label or self._top(b)[0] or "")
                    dx = abs(acx - bcx) / mw
                    dy = abs(acy - bcy) / mh
                    d = dx if dx >= dy else dy
                    dup = (bool(la and lb and la == lb) and d <= 0.30) or d <= 0.18
                if not dup:
                    continue
                if self._is_predeal(a) != self._is_predeal(b):
                    continue   # 一个是“开局就有”的东西、一个是牌：不是同一张的重复检测，不合并
                if a.user_fixed or b.user_fixed or a.mark_key is not None or b.mark_key is not None:
                    # 保身份优先：用户确认过 / 绑定了标记的轨迹绝不与别的轨迹合并（牌名/归属不被改写）
                    continue
                if a.event_frozen or b.event_frozen:
                    # 已写入牌局事件的轨迹身份固定，不能与别的轨迹合并
                    continue
                if a.label is None and not a.user_fixed:
                    for tile, v in b.votes.items():
                        a.votes[tile] = a.votes.get(tile, 0.0) + v
                if b.user_fixed and not a.user_fixed:
                    # 用户确认过的是哪一条都一样，把结论搬到保留下来的这条上
                    a.label, a.label_source = b.label, b.label_source
                    a.zone, a.zone_source = b.zone, b.zone_source
                    a.fix_id, a.user_fixed = b.fix_id, True
                if b.confirmed and not a.confirmed:
                    a.confirmed, a.confirm_t, a.confirm_frame = True, b.confirm_t, b.confirm_frame
                if b.decided and not a.decided:
                    (a.zone, a.zone_source, a.zone_uncertain, a.decided,
                     a.ev_hand, a.ev_claim) = (b.zone, b.zone_source, b.zone_uncertain, True, b.ev_hand, b.ev_claim)
                elif b.decided and a.decided:
                    self._need_reattribute = True
                if b.settled and not a.settled:
                    a.settled, a.settled_box = True, b.settled_box
                b.removed = True

    @staticmethod
    def _track_state(track: TileTrack) -> str:
        """显式的物理追踪状态（HUD/事件层判断用）。"""
        if track.hidden or track.removed:
            return "removed"
        if track.state == TENTATIVE:
            return "unknown"
        if track.pending_association:
            return "pending_association"
        if track.collision:
            return "collision"
        if track.moving:
            return "moving"
        if track.state == OCCLUDED:
            return "occluded"
        if track.reappeared:
            return "reappeared"
        if track.confirmed and track.label is not None:
            return "stable" if track.settled else "confirmed"
        return "unknown"

    def _row(self, track: TileTrack) -> dict[str, Any]:
        label, share, total = self._top(track)
        locked = track.label is not None
        cands: list[dict[str, Any]] = []
        if not locked and total > 0.0:
            ranked = sorted(track.votes.items(), key=lambda kv: -kv[1])[:3]
            cands = [{"tile": tile, "share": round(v / total, 3)} for tile, v in ranked]
        # 移动后复核的多帧候选（与当前牌名冲突时保留多个候选，不随意选择）
        reid_cands: list[dict[str, Any]] = []
        r_total = float(sum(track.reid_votes.values()))
        if r_total > 0.0:
            r_ranked = sorted(track.reid_votes.items(), key=lambda kv: -kv[1])[:3]
            reid_cands = [{"tile": tile, "share": round(v / r_total, 3)} for tile, v in r_ranked]
        owner_unknown = bool(
            not track.user_fixed and (track.owner_unknown or track.zone_uncertain or track.zone not in ZONES)
        )
        row: dict[str, Any] = {
            "tile": track.label or label or "?",
            "conf": round(max(share, 0.999) if track.user_fixed else share, 3),
            "share": round(share, 3),
            "uncertain": bool(not track.user_fixed and share < self.lock_share),
            "box": [round(v, 1) for v in (
                track.box if self.row_box_mode == "current"
                else (track.settled_box if (track.settled and track.settled_box) else track.box)
            )],
            "zone": track.zone,
            "zone_source": track.zone_source,
            "zone_uncertain": bool(track.zone_uncertain),
            "owner_unknown": owner_unknown,
            "owner_source": track.zone_source,
            "origin_ambiguous": bool(track.origin_ambiguous),
            "confirmed": bool(track.confirmed),
            "marked": track.mark_key is not None,
            "predeal": not track.hidden and self._is_predeal(track),
            "origin_zone": track.origin_zone,
            "origin_conf": round(float(track.origin_conf), 3),
            "origin_side": track.origin_side,
            "ev_hand": bool(track.ev_hand),
            "ev_origin": bool(track.ev_origin),
            # live_tracking：按轮转规则确定归属（非待确认）的牌也标记为“轮转见证”，
            # 供牌河/对手出牌展示计入；旧静态语义下恒为 False，不改变既有测试与行为。
            "ev_turn": bool(
                self.live_tracking and track.zone in ZONES and not track.zone_uncertain
                and track.zone_source in ("turn", "turn_recovered")
                and not track.user_fixed and not track.ev_hand and not track.ev_origin
            ),
            "claimed": bool(track.claimed),
            "claimed_by": track.claimed_by,
            "moved": bool(track.moved),
            "moving": bool(track.moving),
            "collision": bool(track.collision),
            "pending_association": bool(track.pending_association),
            "assoc_candidates": list(track.assoc_candidates),
            "reappeared": bool(track.reappeared),
            "track_state": self._track_state(track),
            "meld": track.meld_id is not None,
            "meld_id": track.meld_id,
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
            "reid_candidates": reid_cands,
            "event_id": track.event_id,
            "event_frozen": bool(track.event_frozen),
            "event_tile": track.event_tile,
            "event_zone": track.event_zone,
            # ---- 识别诊断字段（旁路记录，不影响判定）----
            "det_id": track.det_id,
            "det_conf": round(float(track.det_conf or 0.0), 3),
            "det_tile": track.det_tile,
            "class_top3": [dict(x) for x in (track.cls_top3 or [])[:3]],
            "class_conf": round(float(track.cls_conf or 0.0), 3),
            "association_score": (
                round(float(track.assoc_score), 3) if track.assoc_score is not None else None
            ),
            "zone_conf": round(float(track.zone_conf or 0.0), 3),
        }
        row["owner_conf"] = owner_confidence(row)
        row["event_status"] = event_status_of(row)
        row["motion_state"] = row["track_state"]
        return row

    # ------------------------------------------------------------------ 归属判定
    def _hint_active(self, t: float) -> bool:
        return bool(self._hand_hint) and (float(t) - self._hand_hint[1]) <= self.hand_window

    def _break_turn_recovery(self) -> None:
        """打断“轮转链自洽恢复”的连续计数：遇到歧义/冲突/锚点/断链/撤回都必须清零。"""
        self._recover_run = []
        self._recover_last_t = None

    def _maybe_recover_turn(
        self, tr: TileTrack, t: float, *, clean: bool,
    ) -> bool:
        """live 轮转链自洽恢复：连续 ``turn_recover_streak`` 张干净弃牌后，把这段轮转链恢复为确定态。

        - 只改这 ``turn_recover_streak`` 张干净轮转牌：``zone_source="turn_recovered"``、``zone_conf=0.75``
          （低于强锚点 hand 0.9 / user 1.0 / 确定轮转 0.85，保留证据分层）；
        - 恢复后 ``_turn_certain=True``，后续牌按正常逆时针轮转推进；
        - 不是干净弃牌（歧义/冲突/碰撞/待确认/断链/间隔过大/同人连打）→ 清零计数，绝不洗白。
        返回当前这张是否属于被恢复的片段。
        """
        if not self.live_turn_recovery:
            return False
        if not clean:
            self._break_turn_recovery()
            return False
        if (
            self._recover_last_t is not None
            and not (0.0 <= float(t) - self._recover_last_t <= self.turn_recover_max_gap)
        ):
            self._break_turn_recovery()
        if self._recover_run:
            last_tr = self._tracks.get(self._recover_run[-1])
            if (
                last_tr is None
                or last_tr.zone not in ZONES
                or last_tr.zone == tr.zone
                or self._next_of(last_tr.zone) != tr.zone
            ):
                self._break_turn_recovery()
        if not self._recover_run or self._recover_run[-1] != tr.track_id:
            self._recover_run.append(tr.track_id)
        self._recover_last_t = float(t)
        if len(self._recover_run) < self.turn_recover_streak:
            return False
        recovered_ids = list(self._recover_run)
        self._recover_run = []
        self._recover_last_t = None
        for tid in recovered_ids:
            item = self._tracks.get(tid)
            if item is None:
                continue
            item.zone_source = "turn_recovered"
            item.zone_uncertain = False
            item.owner_unknown = False
            item.conflict = False
            item.decided = True
            item.zone_conf = self.turn_recover_conf
        self._turn_certain = True
        return tr.track_id in recovered_ids

    def _last_strong_anchor(self) -> bool:
        """上一位弃牌是否是“强锚点”（Step5B：歧义降级传递只允许强锚点传，不洗白）。"""
        if not self._turn_certain or self._last_discard_id is None:
            return False
        p = self._tracks.get(self._last_discard_id)
        if p is None:
            return False
        return (p.owner_locked or p.user_fixed or p.mark_key is not None or p.event_frozen
                or p.zone_source in ("hand", "turn_recovered", "origin"))

    def _rot_advance(self, tr: TileTrack) -> None:
        """Step5B-R5：轮转计数——每张新入河的牌消耗一个轮次槽位（哪怕归属待确认）。

        物理事实：牌河里多一张牌 = 有人打了一张牌，轮转就前进一格。旧实现里碰撞/待确认牌
        会把链打断（_turn_certain=False、相位停住），后续牌要么整体错一格、要么全部待确认——
        正是“出牌顺序不符逆时针轮转”的来源。计数器 _next_turn 只由强证据重锚：
        手牌减少(我)、副露接棒(副露者)、用户确认、claim。
        """
        if not self.live_rotation_counting or tr.turn_counted:
            return
        if tr.meld_id is not None or tr.predeal or str(tr.zone_source or "") == "meld_zone":
            return
        tr.turn_counted = True
        zone = str(tr.zone or "")
        if self._next_turn is None:
            # 尚无锚点：只有强证据确定的牌才初始化计数器，否则维持旧行为
            if zone in ZONES and not tr.zone_uncertain and (
                    tr.ev_hand or tr.user_fixed or tr.mark_key is not None
                    or tr.zone_source in ("hand", "claim", "meld", "turn_recovered", "origin")):
                self._next_turn = self._next_of(zone)
                self._anchored = True
            return
        owner = zone if zone in ZONES else self._next_turn
        # 强证据与计数器冲突（如手牌说“我”但计数器指向下家）：以证据为准重锚
        if zone in ZONES and not tr.zone_uncertain and (
                tr.ev_hand or tr.user_fixed or tr.mark_key is not None or tr.zone_source == "claim"):
            owner = zone
        self._next_turn = self._next_of(owner)

    def _decide(self, tr: TileTrack, prev: Optional[TileTrack], t: float, *, replay: bool) -> None:
        """判定一张已确认的牌是谁打的。

        证据优先级（从强到弱）：
        1. 本家手牌刚好少了一张 → 我打的（最可靠）；
        2. 手来向（看谁的手从哪一侧伸进来放的）→ 对应玩家；与轮转一致或开局第一张时可信，
           与“已确定的轮转”不一致时说明可能有人吃碰漏了、或手来向误判 → 标待确认，不硬判；
        3. 严格按逆时针轮转（同一个人不连出两张）；
        4. 什么证据都没有（开局第一张且没拍到谁的手）→ 只给画面区域猜测并标待确认。
        拿不准的牌 ``zone_uncertain=True``，在 HUD 里列进“待确认（?）”。
        """
        was_decided = tr.decided
        turn_was_certain = self._turn_certain
        # Step5B：副露接棒锚点（上家碰白板后下一张由上家打）。超过 12s 未消费则过期。
        if self.live_meld_turn and self._meld_override in ZONES and self._meld_override_t is not None:
            if t - float(self._meld_override_t) > 12.0:
                self._meld_override = None
                self._meld_override_t = None
        has_meld_anchor = bool(self.live_meld_turn and self._meld_override in ZONES)
        if (
            replay and self.live_tracking and tr.owner_locked and not tr.user_fixed
            and tr.zone in ZONES and not tr.zone_uncertain
        ):
            # 动态链路：自动判定为“确定”的牌归属已锁定，后续自动重排只把它当锚点沿用，
            # 不重新猜（否则每来一张新牌/每次碰撞解除都会把历史牌河整体错位重排）。
            tr.decided, tr.conflict, tr.owner_unknown = True, False, False
            self._last_player = tr.zone
            self._last_discard_id = tr.track_id
            self._turn_certain = True
            self._claim, self._next_override = False, None
            self._chain_broken_t = None
            self._rot_advance(tr)   # Step5B-R5：锁定牌也占一个轮次槽位（重推时按链序计数）
            return
        hand = tr.ev_hand if (replay and was_decided) else self._hint_active(t)
        # “上一张弃牌被吃碰拿走”：漏检达到阈值时先当作这种可能，但归属仍受轮转约束（见下）。
        # live_tracking：视频里牌被手挡一下/被推走很常见，按“上一张消失=被吃碰”会把几乎每张新牌
        # 都带进 claim 待确认、轮转链永远恢复不了；动态链路只在真正识别出吃碰（meld/claimed）时用
        # _next_override，不再用“上一张暂时看不到”作为不确定依据。
        if replay and was_decided:
            claim = tr.ev_claim
        elif self.live_tracking:
            claim = False
        else:
            claim = prev is not None and self._missing(prev) and not prev.claimed
        origin_zone = tr.origin_zone if tr.origin_zone in ZONES else ""
        origin_ok = bool(
            self.use_origin and origin_zone and float(tr.origin_conf) >= self.origin_min_conf
            and not tr.origin_ambiguous
        )
        origin_strong = origin_ok and float(tr.origin_conf) >= self.origin_strong_conf
        used_origin = False
        weak_conflict = False
        weak_agree = False
        if tr.event_frozen:
            # 牌局事件层：已经写入牌局事件的牌，牌名/归属/时间不被自动改写；只作为轮转锚点或不确定断点
            if self.live_turn_recovery:
                self._break_turn_recovery()
            tr.decided = True
            tr.conflict = False
            if tr.zone in ZONES and not tr.zone_uncertain:
                tr.owner_unknown = False
                tr.zone_conf = 1.0
                self._last_player = tr.zone
                self._last_discard_id = tr.track_id
                self._turn_certain = True
            else:
                tr.owner_unknown = True
                tr.zone_conf = 0.0
                self._last_player = tr.zone if tr.zone in ZONES else None
                self._last_discard_id = tr.track_id
                self._turn_certain = False
            self._claim = False
            self._next_override = None
            return
        if self.live_tracking and not hand and self.meld_zone_lookup is not None:
            mz = self._meld_zone_of(tr.settled_box if (tr.settled and tr.settled_box) else tr.box)
            _now = float(self._last_t if self._last_t is not None else t)
            if mz in ZONES and (_now - float(tr.first_t)) <= 6.0:
                # 落在副露带里的明牌：先标为该家副露候补，**不推进轮转、不当弃牌、不打断恢复**；
                # 三张凑成吃/碰/杠后由 _detect_melds 归入 melds；否则留在待确认（不进牌河）。
                tr.zone, tr.zone_source, tr.zone_uncertain = mz, "meld_zone", True
                tr.owner_unknown, tr.decided, tr.conflict = True, True, False
                tr.zone_conf = 0.5
                tr.ev_hand, tr.ev_claim, tr.ev_origin = False, False, False
                return
        if tr.pending_association:
            if hand:
                # Step5B-R3：本家手牌减少是最强锚点，不能被“身份待确认”提前 return 挡掉
                # （否则密集碰撞区里“我打的牌”永远判不出我，链也起不来——R3 追踪实证）。
                if tr.collision:
                    self._need_reattribute = True
                tr.pending_association = False
                tr.collision = False
                tr.assoc_candidates = []
                tr.pending_stable = 0
                tr.collision_stable = 0
            else:
                # 身份关联有歧义：归属不猜、不推进轮转，等用户点待确认
                if self.live_turn_recovery:
                    self._break_turn_recovery()
                tr.zone, tr.zone_source, tr.zone_uncertain = "", "pending_association", True
                tr.owner_unknown, tr.decided, tr.conflict = True, True, False
                tr.zone_conf = 0.1
                tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, False
                if self.live_ambiguity_pass and self._last_strong_anchor():
                    # Step5B：歧义降级传递——保留强锚点上游的轮转链，本身仍待确认
                    tr.ambiguity_passed = True
                    self._last_discard_id = tr.track_id
                    self._claim = False
                else:
                    # 身份待确认：不把上一张“是谁打的”抹掉，否则下一张会重新按第一张牌处理，
                    # 同一个玩家可以再次被判成出牌人（跳过中间那家）。只把轮转标记为不确定。
                    self._last_discard_id = tr.track_id
                    self._turn_certain, self._claim, self._next_override = False, False, None
                self._rot_advance(tr)   # Step5B-R5：待确认牌也消耗轮转槽位（物理上它是一张入河牌）
                return
        if tr.origin_ambiguous and not hand and not tr.collision:
            # 多只手同时在动：手来向不可靠，也不能仅凭轮转硬判 → owner_unknown
            if self.live_turn_recovery:
                self._break_turn_recovery()
            tr.zone, tr.zone_source, tr.zone_uncertain = "", "origin_ambiguous", True
            tr.owner_unknown, tr.decided, tr.conflict = True, True, False
            tr.zone_conf = 0.0
            tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, True
            # 多手同时动作：保留上一家作为轮转锚点，只把“确定”改成“不确定”，
            # 避免下一张从“第一张牌”重新开始，让同一个人连出两张。
            self._last_discard_id = tr.track_id
            self._turn_certain, self._claim, self._next_override = False, False, None
            self._rot_advance(tr)   # Step5B-R5：同样消耗轮转槽位
            return
        if tr.collision:
            # 碰撞重组：落点周围的牌归属拿不准。只有本家手牌减少（我打的，最可靠）才自动解除，
            # 否则一律标问号：不进任何人的牌河，不把后面的牌带成“确定”的轮转。
            if hand:
                if tr.collision:
                    # 碰撞解除：上游重新确定后，下游此前被牵连成待确认的牌要跟着重排回来，
                    # 否则会出现“牌河里确定过的牌弹回 pending 且再也回不来”。
                    self._need_reattribute = True
                tr.collision = False
                if self.live_turn_recovery:
                    self._break_turn_recovery()   # 强锚点（手牌）面前清零恢复计数
            else:
                if self.live_turn_recovery:
                    self._break_turn_recovery()
                if self.live_ambiguity_pass and self._last_strong_anchor():
                    # Step5B：单张歧义降级传递——牌本身 owner_unknown，但强锚点上游的轮转链不被打断
                    tr.zone = origin_zone if origin_ok else tr.det_zone
                    tr.zone_source = "origin" if origin_ok else "collision"
                    tr.zone_uncertain = True
                    tr.owner_unknown = True
                    tr.zone_conf = round(min(0.5, float(tr.origin_conf or 0.0)), 3) if origin_ok else 0.2
                    tr.decided = True
                    tr.conflict = False
                    tr.ambiguity_passed = True
                    tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, origin_ok
                    self._last_discard_id = tr.track_id
                    self._claim = False
                    self._rot_advance(tr)   # Step5B-R5：碰撞牌也消耗轮转槽位（防相位跳变）
                    return   # 保留 _last_player/_turn_certain（强锚点）
                tr.zone = origin_zone if origin_ok else tr.det_zone
                tr.zone_source = "origin" if origin_ok else "collision"
                tr.zone_uncertain = True
                tr.owner_unknown = True
                tr.zone_conf = round(min(0.5, float(tr.origin_conf or 0.0)), 3) if origin_ok else 0.2
                tr.decided = True
                tr.conflict = False
                tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, origin_ok
                self._last_player = tr.zone or None
                self._last_discard_id = tr.track_id
                self._turn_certain = False
                self._claim = False
                self._next_override = None
                self._rot_advance(tr)   # Step5B-R5：碰撞牌也消耗轮转槽位
                return
        chain_uncertain = bool(
            prev is not None and prev.zone_source != "meld_zone"
            and (prev.collision or prev.zone_uncertain)
            and not (self.live_ambiguity_pass and prev.ambiguity_passed)
        )
        if self._last_player is None and not has_meld_anchor and not (
                self.live_rotation_counting and self._next_turn in ZONES):
            # 还不知道上一位是谁：手牌证据最可靠；其次是手来向；都没有才按画面区域猜
            if hand:
                zone, source, uncertain = "我", "hand", False
            elif origin_ok:
                zone, source, uncertain = origin_zone, "origin", not origin_strong
                used_origin = True
            else:
                zone, source, uncertain = tr.det_zone, "det", True
        elif claim:
            # 上一张弃牌被吃/碰/杠拿走了：出牌的是吃碰的人。手来向只有和“上一家的下家”
            # 一致（或明确就是拿走那张牌的人）时才可信；否则仍按轮转猜并标待确认，
            # 不能让手来向把某个玩家连续判两次，跳过中间那家。
            expected_claim = ((self._next_turn
                               if (self.live_rotation_counting and self._next_turn in ZONES) else "")
                              or self._next_of(self._last_player) or "")
            if hand:
                zone, source, uncertain = "我", "hand", False
            elif origin_ok:
                if origin_zone == expected_claim or (prev is not None and prev.claimed_by == origin_zone):
                    zone, source, uncertain = origin_zone, "origin", not origin_strong
                else:
                    zone, source, uncertain = expected_claim, "claim", True
                used_origin = True
            else:
                zone, source, uncertain = expected_claim, "claim", True
        else:
            # Step5B：副露确认后的接棒玩家独立保存，优先级高于纯逆时针猜测。
            # Step5B-R5：开启轮转计数后，_next_turn 计数器是轮转相位的权威来源
            # （每张入河牌都会 _rot_advance 消耗一格，碰撞/待确认牌不再造成相位跳变）。
            expected = (self._next_override
                        or (self._meld_override if has_meld_anchor else "")
                        or (self._next_turn if (self.live_rotation_counting
                                                and self._next_turn in ZONES) else "")
                        or self._next_of(self._last_player) or "")
            if hand:
                if expected != "我":
                    if self._turn_certain:
                        # 轮转本身可靠，手牌却说此刻我在出牌：没人能连出两张，多半是手牌识别抖动的假信号
                        hand = False
                        zone, source, uncertain = expected, "turn", False
                    elif self.live_turn_recovery:
                        # live 恢复模式：不确定轮转链只是猜测，本家手牌减少是直接证据（强锚点最高优先），
                        # 直接判“我打的”并触发 _reattribute() 重排下游。
                        zone, source, uncertain = "我", "hand", False
                    else:
                        # 轮转链本身不确定（上一张在碰撞区/归属未知）：手牌证据虽强，但与逆时针轮转
                        # 冲突时不能直接判“我打的”——留空标待确认，不让不可能的出牌顺序进入牌河。
                        zone, source, uncertain = "", "hand_conflict", True
                else:
                    zone, source, uncertain = "我", "hand", False
            elif origin_ok:
                if origin_zone == expected:
                    if origin_strong:
                        # 强手来向与轮转一致：直接确定
                        zone, source, uncertain = origin_zone, "origin", not (self._turn_certain or origin_strong)
                    else:
                        # Step5B-R3：弱 origin 与轮转**一致**时不改成 origin 来源——
                        # 轮转本来就是猜测，弱证据只是佐证；改成 origin 来源会被
                        # turn_recovered 的“干净轮转弃牌”排除（used_origin），密集牌堆里
                        # 链永远凑不满恢复计数、整桌停在待确认（R3 追踪 8/24 卡在这）。
                        zone, source, uncertain = expected, "turn", not self._turn_certain
                        weak_agree = True
                else:
                    # 手来向与逆时针轮转冲突（典型：下家打完直接认成上家，跳过对家）：
                    # 不再把这个玩家显示出来，否则 HUD 上就会出现“跳过对家”的假顺序。
                    # 留空 = owner_unknown，不进牌河、不推进轮转，等用户点“待确认”。
                    # Step5B-R2：弱 origin（conf<0.72 或 samples<3）冲突不再留空洪水——保留轮转
                    # zone 但标待确认（zone_conf=0.4）；强 origin 冲突仍留空。
                    strong_origin = origin_strong and int(tr.origin_samples) >= self.origin_strong_samples
                    if self.origin_weak_mode and not strong_origin:
                        zone, source, uncertain, weak_conflict = expected, "turn", True, True
                    else:
                        zone, source, uncertain = "", "origin_conflict", True
                used_origin = True
            else:
                zone, source, uncertain = expected, "turn", not (self._turn_certain or has_meld_anchor)
        broken_chain = False
        if not replay and self._chain_broken_t is not None and source != "origin":
            uncertain = True   # 刚撤回过一张“其实不是牌”的东西，这一张该是谁打的拿不准
            broken_chain = True
        if chain_uncertain and source != "origin" and not hand:
            uncertain = True   # 上一张在碰撞区/待确认，这一张也不跟着硬判，等用户确认后重排
        tainted = False
        if (
            self.live_turn_recovery and self._recover_block_frame is not None
            and tr.confirm_frame > self._recover_block_frame
        ):
            # 撤回误检后的第一张新确认的牌：不参与恢复计数（对应 _chain_broken_t 的语义，跨 replay 也成立）
            tainted = True
            self._recover_block_frame = None
        # live 恢复模式：不确定链上的手牌锚点覆盖（prior _last_player 只是猜的，不算“同人连打”）
        hand_anchor_override = bool(
            self.live_turn_recovery and hand and source == "hand" and not turn_was_certain
            and zone in ZONES and not claim
        )
        conflict = bool(zone) and zone == self._last_player and not claim and not hand_anchor_override
        if conflict:
            # 同一个人连出两张，不符合规则：标出来等用户处理，这条不推进轮转
            tr.conflict = True
            uncertain = True
        else:
            tr.conflict = False
        tr.zone, tr.zone_source, tr.zone_uncertain = zone, source, uncertain
        tr.owner_unknown = bool(uncertain) and not tr.user_fixed
        # 归属置信度（诊断展示用）：确定 / 待确认两档，按证据来源给分
        if tr.user_fixed:
            tr.zone_conf = 1.0
        elif not zone:
            tr.zone_conf = 0.0
        elif uncertain:
            tr.zone_conf = {
                "hand": 0.5,
                "origin": round(min(0.5, float(tr.origin_conf or 0.0)), 3),
                "turn": 0.55,
                "claim": 0.35,
                "det": 0.25,
            }.get(source, 0.2)
        else:
            tr.zone_conf = {
                "hand": 0.9,
                "origin": round(float(tr.origin_conf or 0.0), 3),
                "turn": 0.85,
                "claim": 0.45,
                "det": 0.3,
            }.get(source, 0.5)
        if weak_conflict:
            tr.zone_conf = 0.4   # Step5B-R2：弱 origin 冲突保留轮转 zone 但置信度显著低于确定轮转 0.85
        tr.decided = True
        tr.ev_hand, tr.ev_claim, tr.ev_origin = hand, claim, used_origin
        if hand and not replay and self._hand_hint is not None:
            # 手牌认出的牌名比远处的小牌可靠，但只用来补还没认出来的牌，不覆盖已锁定的牌名
            if tr.label is None and not tr.user_fixed and self._hand_hint[0]:
                tr.label, tr.label_source = self._hand_hint[0], "hand"
            self._hand_hint = None
        if conflict:
            if self.live_turn_recovery:
                self._break_turn_recovery()   # 同人连打：保持待确认，打断恢复计数
            self._rot_advance(tr)   # Step5B-R5：冲突牌也已入河，照样消耗槽位（相位不因此停住）
            return
        # ---- live 轮转链自洽恢复（opt-in）：连续 N 张干净轮转弃牌后把这段标为 turn_recovered ----
        recovered_here = False
        if self.live_turn_recovery:
            clean_turn = bool(
                source == "turn" and zone in ZONES and uncertain and not conflict
                and (self._anchored or not self.live_recovery_require_anchor)   # Step5B-R4：需锚点恢复
                and not claim and not hand and (not used_origin or weak_agree) and not broken_chain and not tainted
                and not weak_conflict   # Step5B-R3：弱 origin 冲突降级牌有相反证据，不算“干净”轮转
                and not tr.collision and not tr.pending_association and not tr.origin_ambiguous
                and tr.meld_id is None and not tr.user_fixed and tr.mark_key is None
                and not tr.event_frozen
            )
            recovered_here = self._maybe_recover_turn(tr, t, clean=clean_turn)
            if recovered_here:
                uncertain = False
                tr.zone_source = "turn_recovered"
                tr.zone_uncertain = False
                tr.owner_unknown = False
                tr.zone_conf = self.turn_recover_conf
        # 强锚点（手牌减少）在不确定链上确立了确定态：触发 _reattribute() 重排下游
        if (
            not replay and self.live_turn_recovery and hand and not uncertain and source == "hand"
            and not turn_was_certain
        ):
            self._need_reattribute = True
        # 归属与轮转冲突时留空（owner_unknown）：不把冲突玩家写进牌河，
        # 但保留上一家作为轮转锚点，让“该谁出牌”仍指向正确的下一位（只是不确定）。
        if zone or source not in ("origin_conflict", "hand_conflict"):
            self._last_player = zone or None
        self._last_discard_id = tr.track_id
        self._turn_certain = bool(zone) and not uncertain
        if self.live_tracking and zone in ZONES and not uncertain and not tr.user_fixed:
            tr.owner_locked = True
        # Step5B-R4：手牌证据确定的“我打的”、用户确认/标记、事件冻结都是强锚点，
        # 链上出现过一次即允许后续 turn_recovered 自洽恢复（_anchored 单调，reset 才清）。
        if not uncertain and (
            source in ("hand", "claim") or tr.user_fixed or tr.mark_key is not None
            or tr.event_frozen
        ):
            self._anchored = True
        self._claim = False
        self._next_override = None
        self._chain_broken_t = None
        # Step5B：副露接棒被“下一张弃牌确实由副露者打出”消费后清除（否则 12s 超时自动过期）
        if self.live_meld_turn and self._meld_override in ZONES and zone in ZONES:
            if zone == self._meld_override and not uncertain and tr.meld_id is None:
                self._meld_override = None
                self._meld_override_t = None
        self._rot_advance(tr)   # Step5B-R5：主路径同样消耗轮转槽位

    def _retract_vanished(self, t: float) -> None:
        """牌河最靠后、确认后没几秒就不见了的那张 → 多半根本不是牌（筹码堆、牌背），从牌河里撤回。

        真牌被吃/碰/杠拿走也会很快消失，所以撤回之后的下一张归属标“待确认”，由用户点一下；
        有手牌证据或用户确认过的牌不会撤回。一串连着的误检（开局的几摞筹码）会在这里被整串清掉，
        不会在“轮到谁”的链条里挂几十秒。
        """
        changed = False
        while True:
            history = [tr for tr in self._chain() if tr.decided]   # “开局就有”的东西不是出牌，不在牌河顺序里
            if not history:
                break
            last = history[-1]
            if (
                last.user_fixed or last.mark_key is not None or last.zone_source == "user" or last.ev_hand
                or last.misses < self.retract_miss or last.hits >= self.retract_hits
            ):
                break   # 用户点过/标记过的牌、有手牌证据的牌、已经看了好几帧的牌，都不是误检
            confirm_t = float(last.confirm_t if last.confirm_t is not None else last.first_t)
            if t - confirm_t > self.retract_age:
                break   # 在桌上待够了时间才不见：是被吃碰拿走或被手挡住，不是误检
            if self._vanished_amid_new_tiles(last) and self._has_confirmed_neighbor(last):
                break   # 它不见的那几秒正好有新牌上桌、而且它就在牌堆里：多半是被新牌压住/被手挡住
            last.retracted = True
            self._add_fix(t, last, last.label, "确认后几秒就消失，判为误检并撤回")
            changed = True
        if changed:
            self._chain_broken_t = t
            self._need_reattribute = True
            if self.live_turn_recovery:
                # 刚撤回过一张误检：恢复计数清零，且下一张新确认的牌不参与恢复（对应 _chain_broken_t 语义）
                self._break_turn_recovery()
                self._recover_block_frame = self._frames

    def _vanished_amid_new_tiles(self, track: TileTrack, window: float = 2.5) -> bool:
        """``track`` 最后一次被看到的前后 ``window`` 秒内，有没有更晚上桌、现在还在的牌。

        牌堆被搅动、新牌摞在旧牌上的时候，旧牌会暂时检测不到，这不是误检。
        """
        for tr in self._tracks.values():
            if tr.seq <= track.seq or not tr.live or tr.misses >= self.retract_miss or self._is_predeal(tr):
                continue
            if abs(float(tr.first_t) - float(track.last_t)) <= window:
                return True
        return False

    def _has_confirmed_neighbor(self, track: TileTrack, dist: float = 1.2) -> bool:
        """``track`` 旁边有没有别的已确认的牌（弃牌都堆在一起；孤零零在牌墙边的不算）。"""
        for tr in self._chain():
            if tr.track_id == track.track_id:
                continue
            box = tr.settled_box or tr.box
            if box and tile_distance(box, track.box) <= dist:
                return True
        return False

    @staticmethod
    def _meld_from_labels(labels: Sequence[str]) -> Optional[tuple[str, str, list[str]]]:
        """一组牌名能否组成碰/杠/吃：返回 ``(action, tile, tiles)``；不能返回 None。"""
        from .tiles import normalize_tile_name, tile_rank, tile_suit

        # 占位牌名（'?'）等非标准牌名不参与副露判断：白板防护会把疑似幽灵白板的行改成 '?' 保位置，
        # 若不过滤会让 tile_suit 抛 ValueError。
        counts: Counter[str] = Counter()
        for x in labels:
            if not x:
                continue
            try:
                normalize_tile_name(str(x))
            except ValueError:
                continue
            counts[str(x)] += 1
        for tile, n in counts.items():
            if n >= 4:
                return "gang", tile, [tile] * 4
            if n >= 3:
                return "peng", tile, [tile] * 3
        # 吃：同花色连续三张
        by_suit: dict[str, list[str]] = {}
        for tile in counts:
            suit = tile_suit(tile)
            if suit in ("万", "筒", "条"):
                by_suit.setdefault(suit, []).append(tile)
        for _suit, tiles in by_suit.items():
            ranked = sorted(set(tiles), key=tile_rank)
            if len(ranked) < 3:
                continue
            ranks = {tile_rank(t): t for t in ranked}
            for start in range(1, 8):
                if all(r in ranks for r in (start, start + 1, start + 2)):
                    seq = [ranks[start], ranks[start + 1], ranks[start + 2]]
                    return "chi", seq[0], seq
        return None

    def _set_meld_override(self, player: str) -> None:
        """Step5B：确认副露后记下“下一张由副露者打”的独立锚点（仅 live_meld_turn 开启时）。"""
        if not self.live_meld_turn or player not in ZONES:
            return
        self._meld_override = player
        self._meld_override_t = float(self._last_t if self._last_t is not None else 0.0)
        self._next_override = player
        self._turn_certain = True
        self._anchored = True   # Step5B-R4：副露接棒是强锚点，允许下游链转确定
        if self.live_rotation_counting:
            self._next_turn = player   # Step5B-R5：副露者打下一张，轮转计数器同步重锚

    def _register_pending_meld(self, zone: str, tile: str, track_ids: list[int], t: float) -> None:
        """Step5B-R2：副露带两张同牌 → pending 锚点（不确认、不进牌河），第三张出现转正。"""
        for pm in self.pending_melds:
            if pm.get("player") == zone and pm.get("tile") == tile:
                pm["track_ids"] = list(dict.fromkeys(pm.get("track_ids", []) + track_ids))
                pm["t"] = round(float(t), 3)
                for tid in track_ids:
                    tr = self._tracks.get(tid)
                    if tr is not None:
                        tr.pending_meld = True
                return
        self.pending_melds.append({
            "player": zone, "tile": tile, "t": round(float(t), 3),
            "track_ids": list(track_ids), "source": "meld_zone_pending",
        })
        for tid in track_ids:
            tr = self._tracks.get(tid)
            if tr is not None:
                tr.pending_meld = True

    def _meld_candidate_score(self, prev: Optional[TileTrack], chosen: Sequence[TileTrack]) -> float:
        """Step5B-R2：副露候选评分（越高越可信）——消失弃牌补全 +1.0、同副露带比例 +1.0×比例、
        origin 票一致 +0.5×占比。多候选时取最高分且分差 >= meld_candidate_margin。"""
        score = 1.0 if prev is not None else 0.0
        if self.meld_zone_lookup is not None and chosen:
            zones = []
            for tr in chosen:
                with contextlib.suppress(Exception):
                    zones.append(str(self.meld_zone_lookup(tr.box) or ""))
            if zones and any(z in ZONES for z in zones):
                top_z, top_n = Counter(zones).most_common(1)[0]
                if top_z in ZONES:
                    score += 1.0 * (top_n / len(zones))
        votes: Counter[str] = Counter()
        for tr in chosen:
            if tr.origin_zone in ZONES and tr.origin_conf >= self.origin_min_conf:
                votes[tr.origin_zone] += float(tr.origin_conf)
        if votes:
            top_v = votes.most_common(1)[0][1]
            score += 0.5 * (top_v / float(sum(votes.values())))
        return score

    def _detect_melds(self, t: float) -> None:
        """Infer a claimed meld from the visible tiles plus the missing discard.

        A pong is often only two *newly visible* matching tiles: the third tile is
        the discard that just disappeared from the river. Include that discard as
        the third rule witness instead of requiring three fresh tracks in the same
        frame. A missing discard must match the inferred meld, and ambiguous
        candidates remain pending rather than being forced into a claim.
        """
        def _meld_zone(box: Sequence[float]) -> str:
            if self.meld_zone_lookup is None:
                return ""
            with contextlib.suppress(Exception):
                return str(self.meld_zone_lookup(box) or "")
            return ""

        if self.live_tracking and self.meld_zone_lookup is not None:
            # 动态模式：副露一排常常比 4 秒久得多（一局里一直摆在牌墙前），旧逻辑只看“刚出现 4 秒内”
            # 会永远漏掉已经放了很久的碰/吃/杠。这里改为扫描所有仍在桌上、尚未归入副露的已确认牌，
            # 只取落在各家副露带里的牌（geometry 限定，避免把中央牌河的同名牌误判成副露）。
            recent = [
                tr for tr in self._tracks.values()
                if tr.live and not tr.hidden and tr.meld_id is None
                and not tr.claimed and not tr.event_frozen
                and tr.misses <= 1
                and not self._is_predeal(tr) and tr.zone_source not in ("user", "mark")
                and (tr.label or self._top(tr)[0])
                and _meld_zone(tr.settled_box if (tr.settled and tr.settled_box) else tr.box) in ZONES
            ]
        else:
            recent = [
                tr for tr in self._tracks.values()
                if tr.live and tr.confirmed and not tr.hidden and tr.meld_id is None
                and not tr.claimed and not tr.event_frozen
                # 副露牌常常挤在一起、刚放下时还会被判成“碰撞/移动/身份待确认”：
                # 这些只影响归属，不应阻止“三张一样的牌/三张连续的牌摆在一起”被认成副露；
                # 没有手来向证据时归属仍标“待确认”，不会硬指定玩家。
                and tr.misses == 0
                and not self._is_predeal(tr) and tr.zone_source not in ("user", "mark")
                and (t - float(tr.first_t)) <= max(self.meld_window, 4.0)
                and (tr.label or self._top(tr)[0])
            ]
        if len(recent) < 2:
            return
        recent.sort(key=lambda tr: tr.seq)
        used: set[int] = set()
        history = self._history()
        for i, seed in enumerate(recent):
            if seed.track_id in used:
                continue
            # R8-P5：副露簇按“同一副露带 + 相邻（≤1.35 张牌）”做连通分量扩张（迭代到不再增长）。
            # 旧实现单趟只拿后面的轨迹和“当时已有成员”比：三张牌的副露里，若第 1、2 张在序号上
            # 相邻但位置相隔 >1.35 张牌（实拍 2万碰：974 / 1090 / 1186 px，87↔82 相距 1.38），
            # 第 2 张被判“不相邻”后不会再回头看，等第 3 张把 1、2 串起来时它已经出局 →
            # 簇只有 2 张 → 凑不成碰 → 碰的 3 张 2万 全部漏成弃牌进历史（未归属里 2万×3~4 的根因）。
            cluster = [seed]
            cluster_ids = {seed.track_id}
            grew = True
            while grew:
                grew = False
                for other in recent:
                    if other.track_id in used or other.track_id in cluster_ids:
                        continue
                    if self.live_tracking:
                        # 长期扫描：同一副露带 + 空间上紧挨着即可，不要求首次看到都在同一瞬间
                        if _meld_zone(other.box) != _meld_zone(seed.box):
                            continue
                    elif abs(float(other.first_t) - float(seed.first_t)) > self.meld_window:
                        continue
                    if any(tile_distance(other.box, m.box) <= 1.35 for m in cluster):
                        cluster.append(other)
                        cluster_ids.add(other.track_id)
                        grew = True
            if len(cluster) < 2:
                continue
            labels = [str(tr.label or self._top(tr)[0] or "") for tr in cluster]
            # Step5B-R2：副露带两张同牌 → pending 锚点（不确认、不进牌河），第三张出现转正
            if (self.meld_pending_pairs and len(cluster) == 2
                    and labels[0] == labels[1] and labels[0] and self.live_tracking):
                zone = _meld_zone(cluster[0].box)
                if zone in ZONES:
                    self._register_pending_meld(zone, labels[0], [tr.track_id for tr in cluster], t)
            first_seq = min(tr.seq for tr in cluster)
            prevs = [
                tr for tr in history
                if tr.meld_id is None and not tr.claimed and tr.seq < first_seq
                and self._missing(tr) and abs(float(tr.last_t) - float(t)) <= 6.0
            ]
            prevs.sort(key=lambda tr: tr.seq, reverse=True)

            # 候选：优先“完整可见的 3~4 张副露”（不强制要求刚好有一张消失的弃牌——
            # 吃碰的弃牌可能本来就没被跟踪到/已被拿走，只要三张牌同时出现且紧挨着就够了）；
            # 其次“两张可见 + 一张刚消失的弃牌正好补全”。
            # 完整可见但没有对应弃牌时，要求三张牌是同一时刻一起出现的（<=1.0s），
            # 避免把三家先后打出的 3万/4万/5万 这种相邻弃牌误认成吃。
            candidates: list[tuple[Optional[TileTrack], str, str, list[str], list[TileTrack]]] = []
            visible_kind = self._meld_from_labels(labels)
            if visible_kind is not None:
                action, tile, tiles = visible_kind
                need = Counter(tiles)
                chosen: list[TileTrack] = []
                for tr, label in zip(cluster, labels):
                    if need.get(label, 0) > 0:
                        chosen.append(tr)
                        need[label] -= 1
                if not any(need.values()) and len(chosen) == len(tiles):
                    prev_match = None
                    for prev in prevs:
                        prev_label = str(prev.label or self._top(prev)[0] or "")
                        if prev_label in tiles:
                            prev_match = prev
                            break
                    together = self.live_tracking or (
                        max(float(tr.first_t) for tr in chosen) - min(float(tr.first_t) for tr in chosen)
                    ) <= 1.0
                    if prev_match is not None or together:
                        # 有副露带配置时，完整可见但一张都不在副露带里的牌组不按副露处理：
                        # 中央牌河的三张牌可能被模型都认成同一个牌名（如 3 张都读成北风），
                        # 以前会被误判成“碰”并从 HUD 隐藏，用户看到的就是“牌框没了”。
                        if prev_match is None and self.meld_zone_lookup is not None:
                            zone_hits = 0
                            for tr in chosen:
                                with contextlib.suppress(Exception):
                                    if str(self.meld_zone_lookup(tr.box) or "") in ZONES:
                                        zone_hits += 1
                            if zone_hits == 0:
                                continue
                        candidates.append((prev_match, action, tile, tiles, chosen))
            else:
                # A two-tile pair/sequence plus the matching missing discard is
                # enough evidence. Do not force a claim if multiple old discards
                # could explain the same visible cluster.
                for prev in prevs:
                    prev_label = str(prev.label or self._top(prev)[0] or "")
                    if not prev_label:
                        continue
                    kind = self._meld_from_labels(labels + [prev_label])
                    if kind is None:
                        continue
                    action, tile, tiles = kind
                    need = Counter(tiles)
                    if need.get(prev_label, 0) <= 0:
                        continue
                    need[prev_label] -= 1
                    chosen = []
                    for tr, label in zip(cluster, labels):
                        if need.get(label, 0) > 0:
                            chosen.append(tr)
                            need[label] -= 1
                    if any(need.values()) or len(chosen) != len(tiles) - 1:
                        continue
                    candidates.append((prev, action, tile, tiles, chosen))
            if len(candidates) != 1:
                # Step5B-R2：多候选不再整组跳过——取最高分候选且分差 >= meld_candidate_margin
                if self.meld_recall_v2 and len(candidates) >= 2:
                    scored = sorted(
                        ((self._meld_candidate_score(c[0], c[4]), c) for c in candidates),
                        key=lambda x: -x[0])
                    if scored[0][0] - scored[1][0] >= self.meld_candidate_margin:
                        prev, action, tile, tiles, chosen = scored[0][1]
                    else:
                        continue
                else:
                    continue

            prev, action, tile, tiles, chosen = candidates[0]
            if action == "gang":
                # The missing discard is one of the four tiles, so this is a
                # claimed (exposed) kong, not an unrelated concealed/add-on kong.
                action = "ming_gang"
            # 副露带优先：三张（或吃/杠）明牌都落在某一家牌墙前的副露带里 → 就是该家的副露。
            # 手来向证据在副露时经常把三张牌判给三家（本视频 79.7~82.9s 白板碰被判成 我/下家/对家），
            # 因此副露带命中时直接采用区域归属，不再让手来向票覆盖。
            zone_votes: Counter[str] = Counter()
            if self.meld_zone_lookup is not None:
                for tr in chosen:
                    with contextlib.suppress(Exception):
                        zp = str(self.meld_zone_lookup(tr.box) or "")
                        if zp in ZONES:
                            zone_votes[zp] += 1.0
            zone_player = ""
            if zone_votes:
                zp_top, zp_n = zone_votes.most_common(1)[0]
                if zp_n >= max(2, len(chosen) - 1):
                    zone_player = zp_top
            votes: Counter[str] = Counter()
            for tr in chosen:
                if tr.origin_zone in ZONES and tr.origin_conf >= self.origin_min_conf:
                    votes[tr.origin_zone] += float(tr.origin_conf)
            if zone_player:
                player = zone_player
                uncertain = False
                source = "meld_zone"
            elif votes:
                player = votes.most_common(1)[0][0]
                total_votes = float(sum(votes.values())) or 1.0
                uncertain = (float(votes[player]) / total_votes) < self.origin_strong_conf
                source = "origin"
            elif prev is not None and prev.zone in ZONES:
                player = self._next_of(prev.zone) if prev.zone in ZONES else ""
                uncertain = True
                source = "claim"
            else:
                # 没有手来向/弃牌证据：看这组牌是否都落在同一画面区域（只是猜测，标待确认）
                zones = [tr.det_zone for tr in chosen if tr.det_zone in ZONES]
                player = zones[0] if zones and len(set(zones)) == 1 else ""
                uncertain = True
                source = "meld_visual"
            # 同一组副露的明牌被重新检测成新轨迹后，可能再次凑成一组：按同玩家+同动作+同牌名+位置重合去重，
            # 不重复记两条副露（否则 HUD 会出现两个“下家 碰 南风”）。
            dup_meld = None
            for old_m in self.melds:
                if (old_m.get("player") != player or old_m.get("action") != action
                        or old_m.get("tile") != tile):
                    continue
                old_boxes = list(old_m.get("boxes") or [])
                if not old_boxes:
                    for _tid in (old_m.get("track_ids") or []):
                        _ot = self._tracks.get(int(_tid)) if str(_tid).isdigit() else None
                        if _ot is not None:
                            old_boxes.append(list(_ot.box))
                if old_boxes and all(
                    any(tile_distance(tr.box, ob) <= 1.8 for ob in old_boxes) for tr in chosen
                ):
                    dup_meld = old_m
                    break
            if dup_meld is not None:
                for tr in chosen:
                    tr.meld_id = int(dup_meld["id"])
                    tr.zone = player
                    tr.zone_source = "meld"
                    tr.zone_uncertain = False
                    tr.owner_unknown = False
                    tr.zone_conf = 0.9
                    tr.decided = True
                    tr.confirmed = True
                    tr.conflict = False
                    used.add(tr.track_id)
                if prev is not None:
                    prev.claimed = True
                    prev.claimed_by = player
                if player in ZONES:
                    self._next_override = player
                    self._turn_certain = True
                    self._set_meld_override(player)
                break
            meld_id = self._next_meld_id
            self._next_meld_id += 1
            for tr in chosen:
                tr.meld_id = meld_id
                tr.zone = player
                tr.zone_source = "meld"
                tr.zone_uncertain = uncertain
                tr.owner_unknown = bool(uncertain) or player not in ZONES
                tr.zone_conf = 0.9 if (not uncertain and player in ZONES) else 0.5
                tr.decided = True
                tr.confirmed = True
                tr.conflict = False
                tr.claimed = False
                used.add(tr.track_id)
            from_tile = ""
            if prev is not None:
                prev.claimed = True
                prev.claimed_by = player
                from_tile = str(prev.label or self._top(prev)[0] or "")
            self.melds.append({
                "id": meld_id,
                "t": round(float(chosen[0].first_t), 3),
                "player": player,
                "action": action,
                "tile": tile,
                "tiles": list(tiles),
                "from_player": (prev.zone or "") if prev is not None else "",
                "from_tile": from_tile,
                "source": source,
                "uncertain": bool(uncertain),
                "track_ids": [tr.track_id for tr in chosen],
                "from_track_id": prev.track_id if prev is not None else None,
                "boxes": [[round(float(v), 1) for v in tr.box] for tr in chosen],
            })
            if prev is not None:
                self._add_fix(t, prev, from_tile,
                              f"Previous discard claimed as {player or '?'} {action} {tile}")
            # After a claim the claimant takes the next turn; uncertainty is kept.
            if player in ZONES:
                self._next_override = player
                self._turn_certain = not uncertain
                self._set_meld_override(player)
            else:
                self._next_override = None
                self._turn_certain = False
            # Step5B-R2：pending 锚点转正时清理
            if self.meld_pending_pairs:
                for tr in chosen:
                    tr.pending_meld = False
                self.pending_melds = [pm for pm in self.pending_melds
                                      if not (pm.get("player") == player and pm.get("tile") == tile)]
            break

    def _advance_turn(self) -> None:
        """给已确认但还没判定的牌按顺序判定归属。"""
        if not self.ownership:
            return    # R8-P8：归属模块关闭——只做动态识别+记牌，不推进轮转判定
        history = self._chain()
        for i, tr in enumerate(history):
            if tr.decided:
                continue
            j = i - 1
            while j >= 0 and history[j].zone_source == "meld_zone":
                j -= 1
            prev = history[j] if j >= 0 else None
            if (
                prev is not None and self._missing(prev) and not prev.claimed
                and self._frames - tr.confirm_frame < self.claim_grace
            ):
                break  # 上一张弃牌可能只是被手挡住：再等几帧才决定算不算被吃碰
            self._decide(tr, prev, tr.confirm_t if tr.confirm_t is not None else 0.0, replay=False)

    def _reattribute(self, *, user: bool = True) -> None:
        """用户确认/忽略/撤销之后：从第一条已确认的牌开始，把所有自动判定的归属重推一遍。

        ``user=False``（自动流程内部触发，如碰撞自动解除）：动态链路保持已锁定归属不变，
        只重推未确定/待确认的牌；``user=True``（用户纠正/标记/事件绑定）：解除锁定并整链重排。
        """
        if not self.ownership:
            return    # R8-P8：归属模块关闭——不重推归属
        if self.live_tracking and user:
            for _tr in list(self._tracks.values()) + list(self._gone):
                _tr.owner_locked = False
        self._last_player = None
        self._last_discard_id = None
        self._turn_certain = False
        self._claim = False
        self._next_override = None
        self._break_turn_recovery()   # 重推时恢复计数从头来（replay 会按同样规则重建）
        if self.live_rotation_counting:
            # Step5B-R5：重推前清空轮转计数器与各牌计数标记，由 replay 逐张重建；
            # 开局庄家锚点保留（它是全局相位基准，不依赖链上牌存在）。
            self._next_turn = self._dealer_anchor
            if self._dealer_anchor in ZONES:
                self._anchored = True
                self._turn_certain = True
            for _tr in list(self._tracks.values()) + list(self._gone):
                _tr.turn_counted = False
        history = self._chain()
        for i, tr in enumerate(history):
            if tr.event_frozen:
                # 已写入牌局事件的牌：保持事件里的牌名/归属不变，只按它是否确定继续往下推
                self._break_turn_recovery()
                tr.decided = True
                tr.conflict = False
                if tr.zone in ZONES and not tr.zone_uncertain:
                    tr.owner_unknown = False
                    tr.zone_conf = 1.0
                    self._last_player = tr.zone
                    self._last_discard_id = tr.track_id
                    self._turn_certain = True
                    self._anchored = True   # Step5B-R4：事件冻结牌（用户确认写入）= 强锚点
                else:
                    tr.owner_unknown = True
                    tr.zone_conf = 0.0
                    self._last_player = tr.zone if tr.zone in ZONES else None
                    self._last_discard_id = tr.track_id
                    self._turn_certain = False
                continue
            if tr.zone in ZONES and tr.zone_source in ("user", "mark"):
                # 用户指定过归属的牌、用户标记过的牌是锚点，其余的按顺序往下推
                # （只改了牌名的牌不算锚点：它“是谁打的”仍按规则判）
                tr.decided = True
                tr.zone_uncertain = False
                tr.owner_unknown = False
                tr.conflict = False
                tr.zone_conf = 1.0
                self._last_player = tr.zone
                self._last_discard_id = tr.track_id
                self._turn_certain = True
                self._anchored = True   # Step5B-R4：用户确认/标记 = 强锚点
                if self.live_rotation_counting:
                    self._next_turn = self._next_of(tr.zone)   # Step5B-R5：用户锚点重锚计数器
                self._break_turn_recovery()
                continue
            if (
                tr.decided and not tr.zone_uncertain and tr.zone in ZONES
                and tr.zone_source == "hand" and tr.ev_hand
            ):
                # 已经确定、且有本家手牌减少证据（我打的）的牌是锚点：
                # 归属来自手牌、不依赖上游轮转，上游短暂碰撞/待确认触发的整链重推不该把它拉回 pending
                # （案例：牌河里已 confirmed 的“发财/我”，上游一张牌进碰撞区后被判 hand_conflict 弹回）。
                # 保持结论并继续作为轮转锚点；用户确认/事件冻结的牌已在上面单独处理。
                # 注意：手来向（origin）不算锚点——它与轮转冲突时本就应回待确认（origin_conflict）。
                tr.conflict = False
                tr.zone_conf = 1.0
                self._last_player = tr.zone
                self._last_discard_id = tr.track_id
                self._turn_certain = True
                self._anchored = True   # Step5B-R4：手牌减少证据 = 强锚点
                if self.live_rotation_counting:
                    self._next_turn = self._next_of(tr.zone)   # Step5B-R5：手牌锚点重锚计数器
                self._break_turn_recovery()
                continue
            j = i - 1
            while j >= 0 and history[j].zone_source == "meld_zone":
                j -= 1
            self._decide(tr, history[j] if j >= 0 else None,
                         tr.confirm_t if tr.confirm_t is not None else 0.0, replay=True)
        # 最后一张弃牌被吃/碰/杠拿走：下一张由吃碰的人打
        claimed = [tr for tr in history if tr.claimed and tr.claimed_by in ZONES]
        if claimed and history and claimed[-1].track_id == history[-1].track_id:
            self._next_override = claimed[-1].claimed_by
            self._turn_certain = True
            self._break_turn_recovery()
        elif self.live_meld_turn and self._meld_override in ZONES:
            # Step5B：_reattribute 结束也要从副露接棒锚点恢复 _next_override（原实现只读 claimed，
            # 会丢掉“上家碰白板后继续出牌”的 override → 截图主诉）
            self._next_override = self._meld_override
            self._turn_certain = True
            if self.live_rotation_counting:
                self._next_turn = self._meld_override   # Step5B-R5：重推后轮转计数器同步回副露者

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

        ``rows`` 是 ``GlassesVision.analyze_frame`` 的 ``table`` 行（带 ``non_tile`` 标记的行——像用户
        忽略过的误检——不建轨迹，除非那个位置上已经有确认过的真牌）；``motion`` 是上一帧到本帧的
        运动矩阵（``estimate_motion`` 的结果，None 表示按镜头没动处理）；``hand_discard`` 是本家手牌
        在这一帧确认“少了一张”时的牌名。
        """
        t = float(t)
        cands: list[dict[str, Any]] = []
        for r in rows or ():
            box = as_box(r.get("box"))
            if box is None:
                continue
            zone = str(r.get("zone") or "")
            origin = r.get("origin") if isinstance(r.get("origin"), Mapping) else {}
            origin_zone = str(r.get("origin_zone") or origin.get("player") or "")
            origin_conf = r.get("origin_conf", origin.get("confidence", 0.0))
            try:
                origin_conf = max(0.0, min(1.0, float(origin_conf or 0.0)))
            except (TypeError, ValueError):
                origin_conf = 0.0
            cands.append({
                "box": box,
                "tile": str(r.get("tile") or ""),
                "zone": zone if zone in ZONES else "",
                "conf": max(0.0, min(1.0, float(r.get("conf") or 0.0))),
                "origin_zone": origin_zone if origin_zone in ZONES else "",
                "origin_conf": origin_conf,
                "origin_side": str(r.get("origin_side") or origin.get("side") or ""),
                "origin_samples": int(r.get("origin_samples") or origin.get("samples") or 0),
                "origin_ambiguous": bool(r.get("origin_ambiguous") or origin.get("ambiguous")),
                "non_tile": bool(r.get("non_tile")),
                "non_tile_score": r.get("non_tile_score"),
                "non_tile_from": r.get("non_tile_from"),
                # 诊断用：当前帧检测编号 / 检测原始置信度 / 分类 Top3（缺省不影响判定）
                "det_id": r.get("det_id"),
                "det_conf": float(
                    r.get("det_conf") if r.get("det_conf") is not None else (r.get("conf") or 0.0)
                ),
                "det_tile": str(r.get("det_tile") or ""),
                "cls_skipped": bool(r.get("cls_skipped")),
                "cls_top3": [dict(x) for x in (r.get("class_top3") or []) if isinstance(x, Mapping)][:3],
                "cls_conf": 0.0 if r.get("cls_skipped") else float(
                    r.get("cls_conf") if r.get("cls_conf") is not None
                    else (r.get("class_conf") if r.get("class_conf") is not None else (r.get("conf") or 0.0))
                ),
                "cls_tile": str(r.get("cls_tile") or ""),
                # 画面质量（清晰度/亮度/对比度/综合分）：quality_weighting 开启时决定该帧是否作牌名证据
                "sharpness": r.get("sharpness"),
                "brightness": r.get("brightness"),
                "contrast": r.get("contrast"),
                "quality": r.get("quality"),
                "quad": r.get("quad"),
                "assoc_candidates": [int(x) for x in (r.get("assoc_candidates") or []) if str(x).isdigit()],
            })

        with self._lock:
            self.last_change = False
            dets: list[dict[str, Any]] = []
            ignored: list[dict[str, Any]] = []
            for det in cands:
                if det["non_tile"] and not self._is_confirmed_tile(det["box"]):
                    # 负样本只拦新出现的东西；已经确认是牌的轨迹不受影响（宁可多留一张，也不悄悄丢掉真牌）
                    ignored.append({
                        "t": round(t, 3), "box": [round(v, 1) for v in det["box"]],
                        "tile": det["tile"], "score": det["non_tile_score"],
                        "from_t": det["non_tile_from"],
                    })
                    continue
                dets.append(det)
            dets.sort(key=lambda d: -d["conf"])
            # R8-P15：眼镜场景守卫——视线离开牌桌（桌面牌与本家手牌都看不到）时**冻结账本**：
            # 不建轨迹、不累加 misses（不把旧牌老化成 OCCLUDED/_gone）、不改牌名、不推副露，历史条目原样保留。
            # 回来后先做纯几何重配准（realign_matrix，只用框中心，不看牌名）：配准成功 → 把冻结轨迹位置
            # 投到当前坐标系后继续正常关联（旧牌绑回原 track_id/seq/first_t，不会重记成新牌）；
            # 配准未成功期间新框先挂起（pending_association，不进未归属/不出事件），避免“旧位幽灵 + 新位重复”。
            # 判定只用数量/几何证据，不看牌名，也不按时间戳写死。
            if self.gaze_guard and self._deal_t is not None:
                self._rows_peak = max(self._rows_peak, len(dets))
                hand_n = len(hand_tiles or ())
                away_now = False
                if self._rows_peak >= self.away_min_recent_rows and hand_n <= self.away_hand_rows_max:
                    if len(dets) <= self.away_table_rows_max:
                        away_now = True
                    else:
                        # 视野挪到房间别处时，检测器也会吐一堆假框（S5）：数量判据会失效。
                        # 改看“冻结/在跟轨迹的原位置在当前画面还能对上多少”，对不上且本家手牌也不见 → 离开。
                        olds = [tr.box for tr in self._tracks.values()
                                if tr.live and tr.box and tr.state != TENTATIVE]
                        if olds:
                            hit = sum(
                                1 for ob in olds
                                if any(tile_distance(nb, ob) <= 0.5 for nb in (d["box"] for d in dets if d.get("box")))
                            )
                            if hit / float(len(olds)) < self.away_view_match_min:
                                away_now = True
                if away_now:
                    # 从第一帧候选起就冻结（不建轨迹/不老化/不改名/不推副露）：S5 那种第一帧就是假框的场景，
                    # 若等满 away_min_frames 再冻结，假框已经建进账本了。away_min_frames 仅决定 view_state 标记。
                    self._away_run += 1
                    if self._away_since is None:
                        self._away_since = float(t)
                    if self._away_run >= self.away_min_frames:
                        self.view_state = "away"
                    self._freeze_ledger_labels()
                    self._last_t = float(t)   # 看别处不算“回拖/大跳”，时间照常推进，避免误触发整桌 reset
                    return self._rows_locked()
                if self._away_run and self.view_state != "away":
                    self._away_run = 0
                    self._away_since = None
                    self.view_state = "normal"
                self._away_run = 0
                if self.view_state == "away":
                    self._pre_away_boxes = {
                        tr.track_id: list(tr.box) for tr in self._tracks.values() if tr.live and tr.box
                    }
                    self._protect_until = float(t) + self.realign_protect_s
                    self._try_realign(t, dets)   # 内部无论成败都把 view_state 置回 normal
            # 回拖或大跳：画面换了一段，之前的跟踪位置已无意义，整桌重来
            if self._last_t is not None and (
                t < self._last_t - 0.5 or t - self._last_t > self.reset_gap
            ):
                if self.gaze_guard and self.ledger_keep_on_gap and t > self._last_t:
                    # 长时间看别处 / 暂停很久后继续同一局：只清“当前可见轨迹”，弃牌账本（含 seq/first_t）保留
                    self._reset_keep_ledger(t, dets)
                else:
                    self._reset()
            self._last_t = t
            self._frames += 1
            self._weight = self.fast_weight if fast else 1.0
            if hand_discard:
                self._hand_hint = (str(hand_discard), t)
            if self._deal_t is None:
                n_hand = len(hand_tiles or ())
                if n_hand >= self.hand_seen_min:
                    self._mark_deal(t)   # 识别到本家手牌 = 已经发牌，之后桌上的新牌才可能是出牌
                elif n_hand > 0:
                    # 副露多的手牌只剩四五张：连续几帧都认到手牌，同样说明已经发牌
                    self._hand_frames += 1
                    if self._hand_frames >= self.hand_seen_frames:
                        self._mark_deal(t)
                else:
                    self._hand_frames = 0
            if ignored:
                self.auto_ignores = (self.auto_ignores + ignored)[-12:]

            tracks = list(self._tracks.values())
            orig_boxes: dict[int, list[float]] = {}
            if motion is not None:
                for tr in tracks:
                    orig_boxes[tr.track_id] = list(tr.box)
                    moved = warp_box(tr.box, motion)
                    if moved is not None:
                        tr.box = moved
                    if tr.pending_box is not None:
                        pending = warp_box(tr.pending_box, motion)
                        if pending is not None:
                            tr.pending_box = pending

            # 1) 主框关联：先做几何门控，再检查双向歧义；不能让贪心排序把近似同分的牌
            #    强行接到某条旧轨迹上。歧义检测保留为待确认的新轨迹，不参与转移/换框吸收。
            prim: dict[int, int] = {}   # 检测序号 → 轨迹 id
            pair_scores: dict[tuple[int, int], tuple[float, bool]] = {}
            for i, d in enumerate(dets):
                for tr in tracks:
                    score = self._match_score(d["box"], tr.box, tr)
                    via_orig = False
                    if score is None:
                        orig = orig_boxes.get(tr.track_id)
                        if orig is not None:
                            score = self._match_score(d["box"], orig, tr)
                            via_orig = score is not None
                    if score is not None:
                        key = (i, tr.track_id)
                        old = pair_scores.get(key)
                        if old is None or score > old[0]:
                            pair_scores[key] = (float(score), via_orig)

            ambiguous_dets: set[int] = set()
            ambiguous_tracks: dict[int, set[int]] = {}
            # 一个检测同样像多条旧轨迹，拒绝继承任一旧身份。
            by_det: dict[int, list[tuple[float, int]]] = {}
            by_track: dict[int, list[tuple[float, int]]] = {}
            for (i, tid), (score, _via_orig) in pair_scores.items():
                by_det.setdefault(i, []).append((score, tid))
                by_track.setdefault(tid, []).append((score, i))
            for i, choices in by_det.items():
                choices.sort(reverse=True)
                if len(choices) >= 2 and choices[0][0] - choices[1][0] <= self.assoc_margin:
                    ambiguous_dets.add(i)
                    for score, tid in choices:
                        if choices[0][0] - score <= self.assoc_margin:
                            ambiguous_tracks.setdefault(i, set()).add(tid)
            # 一条旧轨迹也不能在两个近似同分的新检测之间被贪心抢占。
            for tid, choices in by_track.items():
                choices.sort(reverse=True)
                if len(choices) >= 2 and choices[0][0] - choices[1][0] <= self.assoc_margin:
                    near = [i for score, i in choices if choices[0][0] - score <= self.assoc_margin]
                    # 同牌名且高度重叠的重复框是检测器重复输出，不是身份冲突；留给原来的
                    # pending-box / duplicate-prune 逻辑合并，避免把一个实体拆成待确认新轨迹。
                    duplicate_cluster = len(near) >= 2 and all(
                        dets[a].get("tile") and dets[a].get("tile") == dets[b].get("tile")
                        and box_iou(dets[a]["box"], dets[b]["box"]) >= 0.75
                        for pos, a in enumerate(near) for b in near[pos + 1:]
                    )
                    if duplicate_cluster:
                        continue
                    for score, i in choices:
                        if choices[0][0] - score <= self.assoc_margin:
                            ambiguous_dets.add(i)
                            ambiguous_tracks.setdefault(i, set()).add(tid)
            for i in ambiguous_dets:
                dets[i]["pending_association"] = True
                dets[i]["collision"] = True
                dets[i]["assoc_candidates"] = sorted(ambiguous_tracks.get(i, set()))

            pairs = sorted(
                (-score, i, tid, via_orig)
                for (i, tid), (score, via_orig) in pair_scores.items()
                if i not in ambiguous_dets
            )
            used: set[int] = set()
            for neg, i, tid, via_orig in pairs:
                if i in prim or tid in used:
                    continue
                prim[i] = tid
                used.add(tid)
                if via_orig:
                    self._tracks[tid].box = list(orig_boxes[tid])
                with contextlib.suppress(Exception):
                    self._tracks[tid].assoc_score = round(-float(neg), 3)
            # 2) 上一步留下的“同牌换框嫌疑位置”也参与关联（只认这一步没配上的检测）
            pend: dict[int, int] = {}
            for tr in tracks:
                if tr.pending_box is None:
                    continue
                best: Optional[tuple[float, int]] = None
                for i, d in enumerate(dets):
                    if i in prim:
                        continue
                    score = self._match_score(d["box"], tr.pending_box, tr)
                    if score is not None and (best is None or score > best[0]):
                        best = (score, i)
                if best is not None:
                    pend[best[1]] = tr.track_id

            # 3) 剩下的检测：新牌 / 老牌的换框嫌疑 / 被忽略的东西 / 身份转移
            free = [i for i in range(len(dets)) if i not in prim and i not in pend]
            if self.live_tracking and free:
                # 动态模式：先吸收同一张牌的重复框/合并大框/碎片框，避免每帧多造一堆轨迹
                refs: list[tuple[Sequence[float], str]] = [
                    (tr.box, str(tr.label or self._top(tr)[0] or ""))
                    for tr in tracks if tr.live and not tr.hidden
                ]
                for _idx in sorted(set(prim) | set(pend)):
                    _dd = dets[_idx]
                    refs.append((_dd["box"], str(_dd.get("tile") or "")))
                free = [i for i in free if not self._is_duplicate_detection(dets[i], refs)]
            # live_tracking 下 fast 帧也允许建新轨迹（只是票权重低）：否则播放追赶/快速帧里
            # 新打出的牌完全不建轨迹 = 直接漏记（本轮用户反馈“漏检太多”的主因之一）。
            if free and (not fast or self.live_tracking):
                # 歧义关联不能在后续转移/换框逻辑里被“补成”某条旧牌身份。
                transfer_free = [i for i in free if i not in ambiguous_dets]
                # 2.5) 身份转移：已确认的牌刚消失，1~2 秒内附近出现尺寸相近的孤立新框 → 同一张牌被推走
                consumed, moved_map = self._pair_transfers(t, dets, transfer_free, tracks, prim, pend)
                free = [i for i in free if i not in consumed]
                prim.update(moved_map)   # 转移后的轨迹在本帧“匹配上了”，第 4 步照常更新位置/漏检计数
                moved_ids = set(moved_map.values())
                # 2.6) 遮挡重出现重绑：连续漏检 >=2 帧的旧轨迹在原位置附近（<1 张牌）重现
                # → 按位置+尺寸+牌名+方向绑回原 track_id，而不是新建轨迹造成身份切换/牌名互换。
                if self.live_tracking and free:
                    rebound = self._rebind_occluded(t, dets, free, tracks, prim, pend, ambiguous_dets)
                    free = [i for i in free if i not in rebound]
                # 2.7) 已确认后离开画面的牌（_gone）又在原位置被看到：复活原轨迹而不是新建轨迹。
                # 否则同一张牌会以新 track_id/新 seq 再进一次“未归属”历史（用户反馈的“一张牌重复
                # 识别”与“打牌顺序错乱”主因之一：旧条目在旧位置，新条目排到队尾）。
                if self.live_tracking and free and self._gone:
                    revived = self._revive_gone(t, dets, free, tracks, prim, pend, ambiguous_dets)
                    free = [i for i in free if i not in revived]
                taken: set[int] = set()
                # 刚才还在、这一帧没看到的老牌旁边冒出的孤立新框，多半是同一张牌换了个框。
                # 但被用户忽略的轨迹只在“刚还在、就在原地”时才继续吸收（避免很久以前忽略的筹码
                # 跟着镜头漂移，把旁边新打出的真牌当成同一个东西吃掉）。
                lost = [
                    tr for tr in tracks
                    if tr.track_id not in prim.values() and tr.track_id not in pend.values()
                    and tr.track_id not in moved_ids
                    and not tr.predeal
                    and (
                        (tr.hidden and tr.misses <= 1 and (t - tr.last_t) <= self.hidden_absorb_gap)
                        or (not tr.hidden and tr.state != TENTATIVE and tr.misses <= 1 and tr.pending_box is None)
                    )
                ]
                cand: list[tuple[float, int, int, bool]] = []
                for i in free:
                    if i in ambiguous_dets:
                        continue   # 多候选的牌先待确认，不吸收成相邻旧轨迹
                    new_box = dets[i]["box"]
                    for tr in lost:
                        ref_box = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
                        if tr.hidden:
                            # 忽略过的东西：必须是同一个位置（紧贴门限内），不能把旁边的新牌吸走
                            if self._match_score(new_box, ref_box) is None:
                                continue
                        else:
                            if not _adjacent(new_box, tr.box, self.handover_dist, self.size_ratio):
                                continue
                            if tr.settled and tr.settled_box is not None:
                                # 已落定的牌：只有框基本重合（抖动）或被整体推走（位移 > unlock_move）
                                # 才认作同一张；紧挨着出现的新牌不能顶替它的身份
                                iou = box_iou(new_box, tr.settled_box)
                                dist = tile_distance(new_box, tr.settled_box)
                                if iou < 0.5 and dist <= self.unlock_move:
                                    continue
                        cand.append((tile_distance(new_box, ref_box), i, tr.track_id, tr.hidden))
                cand.sort()
                for _dist, i, tid, is_hidden in cand:
                    if i not in free or tid in taken:
                        continue
                    free.remove(i)
                    taken.add(tid)
                    if is_hidden:
                        prim[i] = tid   # 用户忽略过的东西：继续吸收同位置的检测
                    else:
                        pend[i] = tid
                        tr = self._tracks[tid]
                        tr.pending_box = list(dets[i]["box"])
                        tr.pending_t = t
                        tr.pending_votes = {}
                        tr.pending_streak = 0
                # 歧义检测各自保留临时未知轨迹，不和相邻新框合并为“同牌换框”。
                for i in free:
                    if i in ambiguous_dets:
                        self._new_track(t, dets[i])
                rest = [dets[i] for i in free if i not in ambiguous_dets]
                if (not self.live_tracking) and len(rest) == 2 and _adjacent(rest[0]["box"], rest[1]["box"], self.handover_dist, self.size_ratio):
                    # 同一帧冒出两个挨着的框：先按一张牌记（置信度高的那个），另一个当作换框嫌疑位置
                    # （动态链路已在上面对重复框做吸收；两框不相近到“同一张牌重复框”的程度时，
                    #  它们是两张相邻的新牌——比如副露一排，不能合并成一条轨迹只记一张）
                    tr = self._new_track(t, rest[0])
                    tr.pending_box, tr.pending_t = list(rest[1]["box"]), t
                    tr.pending_votes, tr.pending_streak, tr.co_streak = {}, 0, 0
                else:
                    for d in rest:
                        self._new_track(t, d)
                # 落点周围正在碰撞重组：这一帧新出现的牌也标问号（不进牌河、不推进轮转）
                live_now = self._live()
                for tr in live_now:
                    if tr.first_t != t or tr.collision or tr.user_fixed or tr.mark_key is not None or tr.event_frozen:
                        continue
                    if any(
                        o.collision and o.track_id != tr.track_id
                        and tile_distance(o.box, tr.box) <= self.collision_radius
                        for o in live_now
                    ):
                        tr.collision = True
                        tr.zone_uncertain = True
                        if self.live_turn_recovery:
                            self._break_turn_recovery()
                        self.last_change = True

            # 4) 逐轨迹更新（只更新本帧之前就在的轨迹；新建的已经记好第一眼）
            for tr in tracks:
                d = p = None
                for i, tid in prim.items():
                    if tid == tr.track_id:
                        d = dets[i]
                for i, tid in pend.items():
                    if tid == tr.track_id:
                        p = dets[i]
                if tr.hidden:
                    src = d if d is not None else p
                    if src is not None:
                        tr.box = list(src["box"])
                        tr.last_t = t
                        tr.misses = 0
                    else:
                        tr.misses += 1
                        # 忽略过的东西长时间不再出现就过期，不再跟着镜头漂移、也不能再吸收新牌
                        if tr.misses >= self.remove_after or (t - tr.last_t) > self.hidden_ttl:
                            tr.removed = True
                    continue
                if d is None and p is None:
                    if tr.track_id in orig_boxes:
                        tr.box = list(orig_boxes[tr.track_id])   # 没对上任何检测：运动估计在这一块多半是错的，退回原位
                    tr.misses += 1
                    tr.pending_box, tr.pending_streak, tr.co_streak = None, 0, 0
                    if (
                        self._is_predeal(tr) and tr.state != TENTATIVE
                        and (tr.predeal or tr.hits >= self.lock_fallback_hits)
                    ):
                        # “开局就有”的东西（筹码堆）被手挡住、被挪走也不删：留着它继续吸收同一位置的
                        # 检测，免得它再被看到时成了一张“新牌”、被算到某人头上。还没发牌时只保留确实
                        # 在桌上待过的（看过好几帧的），一闪而过的误检照常删掉
                        if tr.misses >= self.occlude_after:
                            tr.state = OCCLUDED
                        continue
                    limit = self.remove_locked_after if tr.label is not None else self.remove_after
                    if tr.state == TENTATIVE or tr.misses >= limit:
                        # 已确认的牌离开桌面（被吃/碰/杠拿走）：留着它重推归属用
                        if tr.confirmed:
                            self._gone.append(tr)
                            self.last_change = True
                        tr.removed = True
                        if tr.state != TENTATIVE:
                            self.last_change = True
                    elif tr.misses >= self.occlude_after:
                        tr.state = OCCLUDED
                    continue
                tr.last_t = t
                tr.hits += 1
                tr.misses = 0
                if getattr(tr, "ghost_stale", False):
                    # ML R11：被释放的旧行若重新连续匹配到检测（2 帧），复活回牌河
                    tr.ghost_hits += 1
                    if tr.ghost_hits >= 2:
                        tr.ghost_stale = False
                        tr.ghost_hits = 0
                if tr.state == OCCLUDED:
                    tr.reappeared = True
                tr.state = ACTIVE
                if d is not None and p is not None:
                    # 主框和嫌疑框同时被看到：可能是两张牌，连续几帧都这样才拆开
                    tr.co_streak += 1
                    tr.pending_streak = 0
                    tr.pending_box = list(p["box"])
                    if p["tile"]:
                        tr.pending_votes[p["tile"]] = tr.pending_votes.get(p["tile"], 0.0) + p["conf"] * self._weight
                    if tr.co_streak >= self.split_frames:
                        self._split(tr, p, t)
                        p = None
                if d is not None:
                    if p is None:
                        tr.co_streak = 0
                        tr.pending_box, tr.pending_streak, tr.pending_votes = None, 0, {}
                    self._observe(tr, d, t)
                else:
                    # 这一帧只在嫌疑位置看到它：连续几帧都这样，就认定是同一张牌换了框
                    tr.co_streak = 0
                    tr.pending_streak += 1
                    tr.pending_box = list(p["box"])
                    if p["tile"]:
                        tr.pending_votes[p["tile"]] = tr.pending_votes.get(p["tile"], 0.0) + p["conf"] * self._weight
                    if tr.pending_streak >= self.handover_frames:
                        self._handover(tr, t, set(prim.values()) | set(pend.values()))
                        self._observe(tr, p, t)

            # 本帧匹配上但位置大幅变化的牌：也可能撞动了旁边的牌（_observe 已记下 shift_t）
            for tr in self._live():
                if tr.shift_t == t and not tr.collision:
                    self._mark_collision(t, tr, tr.box, set(prim.values()) | set(pend.values()))
            for tr in self._live():
                self._lock_ready(tr)
            self._apply_copies_rule(t, hand_tiles)
            self._prune_duplicates()
            for tr in sorted(self._live(), key=lambda x: x.seq):
                # 连续看到几帧、确认是桌上真实的牌，才进入牌河顺序去判定是谁打的
                if not tr.confirmed and tr.state != TENTATIVE and tr.hits >= self.min_hits:
                    tr.confirmed = True
                    tr.confirm_t = t
                    tr.confirm_frame = self._frames
            self._retract_vanished(t)
            self._detect_melds(t)
            self._resolve_live_flags(t)
            self._advance_turn()
            if self._need_reattribute:
                self._need_reattribute = False
                self._reattribute(user=False)
            if getattr(self, "stale_row_mode", ""):
                self._stale_row_scan(t)   # ML R11 候选扫描（开关关闭时绝不执行）

            for tr in list(self._tracks.values()):
                if tr.removed:
                    del self._tracks[tr.track_id]
                    continue
                if len(tr.votes) > 4:
                    keep = sorted(tr.votes.items(), key=lambda kv: -kv[1])[:4]
                    tr.votes = dict(keep)
            return self._rows_locked()

    def _stale_row_scan(self, t: float) -> None:
        """ML R11 候选：陈旧行释放/重绑（仅 MAHJONG_STALE_ROW_RELEASE=1|rebind 时被调用）。

        目标桶：ML_r8 取证「旧行错位」——GT 位置已有正确新检测/新轨迹，但旧错名行仍停在
        牌河里（已确认轨迹连续 miss、未到期删除）。规则（全通用几何/状态量，无写死牌名）：
        - 旧行：已确认、有牌名、连续 miss >= stale_row_min_misses、非保护名单（用户确认/事件
          冻结/用户标记/已认领/副露/待确认关联）、非 hidden/predeal/retracted；
        - 新行：更新（first_t/seq 更大）、已确认且 hits >= stale_row_new_hits、与旧行中心距
          （按平均框宽归一）<= stale_row_dist、框宽比合理，且（牌名不同 或 明显位移）；
        - release：旧行 ghost_stale=True 暂时移出牌河链；若之后连续 2 帧重新匹配到检测会复活；
        - rebind：旧行继承新行牌名与框位（保持牌河序号连续），新行合并消失；rebind 只消耗
          非用户保护的 new 轨迹。
        每帧最多处理 stale_row_max_per_frame 对。
        """
        live = [tr for tr in self._tracks.values() if tr.live]

        def _prot_o(tr: TileTrack) -> bool:
            return (
                tr.label is None or not tr.confirmed or tr.state == TENTATIVE
                or tr.user_fixed or tr.event_frozen or tr.mark_key is not None
                or tr.claimed or tr.meld_id is not None or tr.pending_association
                or tr.hidden or tr.retracted or self._is_predeal(tr)
            )

        handled = 0
        for o in sorted(live, key=lambda x: x.track_id):
            if o.removed or not o.live:
                continue   # 本帧已被前面配对释放/合并掉的行，绝不能再当旧行（防连环改名级联）
            if o.ghost_stale or _prot_o(o) or int(o.misses) < self.stale_row_min_misses:
                continue
            if int(getattr(o, "srr_cnt", 0)) >= self.stale_row_max_changes:
                continue  # 同一条旧行最多处理一次（防“旧行连环改名”级联）
            ox1, oy1, ox2, oy2 = (float(v) for v in o.box[:4])
            aw = max(1.0, ox2 - ox1)
            for n in sorted(live, key=lambda x: x.track_id):
                if n.track_id == o.track_id or n.removed or not n.confirmed or int(n.hits) < self.stale_row_new_hits:
                    continue
                if n.hidden or self._is_predeal(n) or not (n.first_t > o.first_t and n.seq > o.seq):
                    continue
                if self.stale_row_mode == "rebind" and (
                        n.user_fixed or n.event_frozen or n.mark_key is not None
                        or n.claimed or n.meld_id is not None):
                    continue
                nx1, ny1, nx2, ny2 = (float(v) for v in n.box[:4])
                bw = max(1.0, nx2 - nx1)
                if not (0.6 <= aw / bw <= 1.7):
                    continue
                scale = max(40.0, (aw + bw) / 2.0)
                dist = math.hypot((ox1 + ox2 - nx1 - nx2) / 2.0, (oy1 + oy2 - ny1 - ny2) / 2.0) / scale
                if dist > self.stale_row_dist:
                    continue
                olabel = str(o.label or "")
                nlabel = str(n.label or self._top(n)[0] or "")
                if nlabel == olabel and tile_distance(o.box, n.box) <= 0.55:
                    continue  # 同名且未明显错位：交给 hist_dedup 既有合并，不越权
                if self.stale_row_mode == "rebind" and nlabel:
                    old = o.label
                    o.label = nlabel
                    o.label_source = "stale_rebind"
                    o.box = list(n.box)
                    o.ghost_stale = False
                    o.votes = {nlabel: max(float(self._top(n)[1] or 0.0), 0.0)}
                    o.conflict = False
                    o.label_conflict = None
                    n.removed = True
                    self._add_fix(t, o, old, "R11陈旧行重绑（新行接管位置与牌名）")
                else:
                    o.ghost_stale = True
                    o.ghost_hits = 0
                    self._add_fix(t, o, o.label, "R11陈旧行释放（错位幽灵，新行已接管该位置）")
                o.srr_cnt = int(getattr(o, "srr_cnt", 0)) + 1
                self._stale_row_events.append({
                    "t": round(float(t), 3), "old": int(o.track_id), "new": int(n.track_id),
                    "mode": self.stale_row_mode, "from": olabel, "to": nlabel, "dist": round(dist, 3),
                })
                if len(self._stale_row_events) > 400:
                    del self._stale_row_events[:-400]
                self.last_change = True
                handled += 1
                if handled >= self.stale_row_max_per_frame:
                    return
                break

    def _observe(self, tr: TileTrack, d: Mapping[str, Any], t: float) -> None:
        prev_box = list(tr.box)
        tr.box = list(d["box"])
        # 诊断旁路：记录最近一帧匹配到的检测/分类原始结果（不参与任何判定）
        if d.get("det_id") is not None:
            tr.det_id = d.get("det_id")
        if d.get("det_conf") is not None:
            tr.det_conf = float(d.get("det_conf") or 0.0)
        if d.get("det_tile"):
            tr.det_tile = str(d.get("det_tile"))
        skip_label_evidence = bool(d.get("cls_skipped") and tr.label is not None and tr.label_source != "user")
        if not skip_label_evidence:
            if d.get("cls_top3"):
                tr.cls_top3 = [dict(x) for x in (d.get("cls_top3") or []) if isinstance(x, Mapping)][:3]
            if d.get("cls_conf") is not None:
                tr.cls_conf = float(d.get("cls_conf") or 0.0)
            cls_tile = str(d.get("cls_tile") or "")
            disagree = bool(
                cls_tile and tr.label is not None and cls_tile != tr.label
                and tr.cls_conf >= 0.70 and not tr.user_fixed and not tr.event_frozen
            )
            if not disagree:
                # 分类复核与当前牌名一致（或还没锁定）：记录复核位置/时间，之后可继续跳过分类
                tr.cls_box = list(d["box"])
                tr.cls_t = float(t)
            # 若分类复核不同意当前锁定牌名：不更新 cls_box，下一帧继续复核，凑齐稳定刷新所需证据
        delta = tile_distance(prev_box, d["box"])
        # 记录最近稳定速度（张/帧），供“消失-出现”身份关联做方向连续性
        pcx, pcy = (prev_box[0] + prev_box[2]) / 2.0, (prev_box[1] + prev_box[3]) / 2.0
        ncx, ncy = (d["box"][0] + d["box"][2]) / 2.0, (d["box"][1] + d["box"][3]) / 2.0
        width = max(1.0, float(prev_box[2] - prev_box[0]))
        if delta <= self.settle_tol * 2.0:
            vx, vy = (ncx - pcx) / width, (ncy - pcy) / width
            if abs(vx) + abs(vy) > 0.02:
                tr.vel = (vx, vy)
        # 运动状态：未落定的轨迹连续大位移 → moving；已落定的由 _update_settle 按位移计数判断
        if not tr.settled:
            if delta > self.moving_tol:
                tr.shift_t = float(t)
                tr.reid_active = True
                tr.jump_streak += 1
                if tr.jump_streak >= self.move_settle_frames and not tr.moving:
                    tr.moving = True
                    tr.moving_streak = 0
                    tr.settled = False
                    tr.settled_box = None
                    tr.stable_streak = 0
            else:
                tr.jump_streak = 0
        else:
            if tile_distance(d["box"], tr.settled_box or prev_box) > self.unlock_move:
                tr.reid_active = True
        if tr.moving:
            if delta <= self.settle_tol:
                tr.moving_streak += 1
                if tr.reid_active and tr.reid_hits >= 2:
                    # 已经在新位置连续看到两帧且证据足够：可以按多帧一致结果改判（冲突则保留旧牌名）
                    self._maybe_reid(tr, t)
                if tr.moving_streak >= self.move_settle_frames:
                    tr.moving = False
                    tr.moving_streak = 0
                    self._maybe_reid(tr, t)
            else:
                tr.moving_streak = 0
        elif tr.reid_active and not tr.settled:
            if delta <= self.settle_tol:
                tr.reid_stable += 1
                if tr.reid_stable >= self.move_settle_frames:
                    self._maybe_reid(tr, t)
            else:
                tr.reid_stable = 0
        # 手来向证据只在轨迹早期（还没判定归属前）补记；判定后不再改
        if not tr.decided and not tr.origin_zone and d.get("origin_zone"):
            tr.origin_zone = str(d["origin_zone"])
            tr.origin_conf = float(d.get("origin_conf") or 0.0)
            tr.origin_side = str(d.get("origin_side") or "")
            tr.origin_samples = int(d.get("origin_samples") or 0)
        if d.get("origin_ambiguous") and not tr.decided:
            tr.origin_ambiguous = True
            tr.origin_conf = max(float(tr.origin_conf or 0.0), float(d.get("origin_conf") or 0.0))
        # 牌名证据：未锁定 → votes；已锁定但正在移动/复核 → reid_votes（不立即覆盖旧牌名）
        # 已知框跳过分类的行（d.cls_skipped）在牌名已锁定时不再贡献票/改判证据（见上）。
        skip_label_evidence = bool(d.get("cls_skipped") and tr.label is not None and tr.label_source != "user")
        if d["tile"] and not skip_label_evidence:
            weight = d["conf"] * self._weight
            if self.quality_weighting:
                weight = self._evidence_weight(tr, d, t, weight)
            if weight > 0.0:
                if tr.label is None:
                    tr.votes[d["tile"]] = tr.votes.get(d["tile"], 0.0) + weight
                elif (
                    not tr.user_fixed and not tr.event_frozen
                    and (tr.moving or tr.reid_active or tr.moved or delta > self.moving_tol)
                ):
                    tr.reid_votes[d["tile"]] = tr.reid_votes.get(d["tile"], 0.0) + weight
                    tr.reid_hits += 1
        if tr.reid_active and not tr.moving and tr.reid_hits >= 2 and delta <= self.settle_tol:
            self._maybe_reid(tr, t)
        self._update_settle(tr, prev_box, d["box"], t)
        if skip_label_evidence:
            # cls_skipped 帧不贡献证据；已锁定牌的重新分类是间歇性的（见 pick_recheck_ids），
            # 因此不立即清空已累积的刷新证据，只在超过 refresh_window 秒没有新证据时作废。
            if tr.refresh_tile and (float(t) - float(tr.refresh_t)) > self.refresh_window:
                tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
        else:
            self._maybe_refresh_label(tr, d, t, delta)
        # ML R8 接入点：只读生产送入 _observe 的 d（cls_skipped 帧无新分类证据），关闭时不做任何事
        if getattr(self, "ml_r8_stale_replace", False):
            self._ml_r8_stale_replace_check(tr, d, t)

    def _ml_r8_stale_replace_check(self, tr: TileTrack, d: Mapping[str, Any], t: float) -> None:
        """MAHJONG_ML_R8_STALE_REPLACE=1 时调用 ML R8 s2_prod 状态机：连续 2 帧高置信冲突替换陈旧错名。"""
        # 用户确认 / 事件冻结 / 用户标记 / 已认领 / 副露 / pending_association 绝对不动
        if (tr.user_fixed or tr.event_frozen or tr.mark_key is not None or tr.claimed
                or tr.meld_id is not None or tr.pending_association):
            return
        from .ml_r8_stale_label_replace_cand import StaleReplaceState

        if self._stale_replace_state is None:
            self._stale_replace_state = StaleReplaceState()   # DEFAULT_CFG 即 s2_prod（streak=2 / cooldown=1.5s / max=2）
        cls_skipped = bool(d.get("cls_skipped"))
        ev = {
            "cls_tile": "" if cls_skipped else str(d.get("cls_tile") or ""),
            "cls_conf": 0.0 if cls_skipped else float(d.get("cls_conf") or 0.0),
            "det_tile": str(d.get("det_tile") or d.get("tile") or ""),
        }
        dec = self._stale_replace_state.observe(tr, ev, t)
        if dec.replace:
            old = str(tr.label or "")
            tr.label = dec.new_tile
            tr.label_source = "ml_r8_replace"
            tr.votes = {dec.new_tile: dec.conf}
            tr.conflict = False
            tr.label_conflict = None
            self._add_fix(t, tr, old, "R8连续高置信分类冲突替换")

    def _split(self, tr: TileTrack, p: Mapping[str, Any], t: float) -> None:
        """嫌疑位置确实是另一张牌：拆成新轨迹（首次看到的时间按嫌疑位置第一次出现算）。"""
        new = self._new_track(tr.pending_t if tr.pending_t is not None else t, p)
        new.hits = max(2, tr.co_streak)
        new.state = ACTIVE
        new.votes = dict(tr.pending_votes)
        self._add_fix(t, new, None, f"与 #{tr.track_id} 连续 {tr.co_streak} 帧同时出现，判定为另一张牌")
        tr.co_streak = 0
        tr.pending_box, tr.pending_streak, tr.pending_votes = None, 0, {}

    def _landing_occupied(self, box: Sequence[float], subject_id: int) -> bool:
        """长跳落点上是否已经有另一条活轨迹（非本轨迹、非隐藏/开局/已拿走/已移除）。

        落点已有主时，这次“身份转移”会顶掉落点真牌的轨迹、让旧轨迹占用真牌位置（案例24：
        北风从 742 长跳到 1036，落点画面里本就有另一张活的北风）。这种情况宁可不转移，
        把这个检测交回主关联去匹配落点上的真牌。
        """
        for other in self._tracks.values():
            if other.track_id == subject_id or not other.live:
                continue
            if other.hidden or other.predeal or other.claimed or other.removed:
                continue
            ref = other.settled_box if (other.settled and other.settled_box) else other.box
            if tile_distance(box, ref) <= self.gate:
                return True
        return False

    def _pair_transfers(
        self,
        t: float,
        dets: Sequence[Mapping[str, Any]],
        free: Sequence[int],
        tracks: Sequence[TileTrack],
        prim: Mapping[int, int],
        pend: Mapping[int, int],
    ) -> tuple[set[int], dict[int, int]]:
        """身份转移：已确认的牌刚消失，1~2 秒内附近出现尺寸相近的孤立新框，且无相反证据
        → 判定为同一张牌被推走：新框继承旧轨迹的 seq、牌名、归属与用户标记，
        不新增牌河条目，也不触发“被吃碰”。返回 ``(被消耗的检测序号, {检测序号: 轨迹 id})``。

        关联依据：几何距离、尺寸、牌名候选、消失前运动方向连续性、遮挡间隔。
        - 只有一个合理候选 → 继承原轨迹；
        - 多个相似候选 / 多个新框争同一旧轨迹 / 方向相反 → 标 ``pending_association`` 进入待确认，
          创建临时新轨迹但**不自动生成牌局事件**；
        - 没有候选 → 正常新牌（真正的出牌）。
        “孤立新框”= 同一帧剩下的自由检测里没有别的框挨着它（挨着出现 2 张以上多半是吃/碰/杠
        那组牌，不是被推走的单张牌）；已被吃碰拿走/隐藏/开局就有的东西不参与转移。
        """
        used_tracks = set(prim.values()) | set(pend.values())
        olds = [
            tr for tr in tracks
            if tr.track_id not in used_tracks and tr.live and tr.confirmed
            and not tr.hidden and not tr.predeal and not tr.claimed and tr.meld_id is None
            and tr.state != TENTATIVE
            and 0.0 <= (t - float(tr.last_t)) <= self.transfer_window
        ]
        if not olds or not free:
            return set(), {}

        def _isolated(i: int) -> bool:
            box = dets[i]["box"]
            for j in free:
                if j != i and _adjacent(box, dets[j]["box"], 1.0, self.size_ratio):
                    return False
            return True

        cand: list[tuple[float, int, int]] = []
        release_map: dict[tuple[int, int], str] = {}   # (检测序号, 轨迹 id) → 近距异牌名释放时采纳的新牌名
        for i in free:
            if not _isolated(i):
                continue
            box = dets[i]["box"]
            d_tile = str(dets[i].get("tile") or "")
            d_conf = float(dets[i].get("conf") or 0.0)
            for tr in olds:
                ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
                if not _adjacent(box, ref, self.transfer_dist, self.transfer_size_ratio):
                    continue
                dist = tile_distance(box, ref)
                if dist <= max(self.gate, self.handover_dist):
                    continue   # 门限内由主关联匹配；0.45~0.9 张牌的小幅换框交给 handover 逻辑
                # 串牌守卫：非保护轨迹（非用户确认/非标记绑定/未写事件）的距离转移分两类处理。
                # 推牌的真实位移通常 ≤1.5 张牌；本视频 5 起串牌里 3 起位移 1.8~2.6 张牌。
                protected = bool(tr.user_fixed or tr.mark_key is not None or tr.event_frozen)
                if dist > self.jump_guard_dist and not protected:
                    # 类(a) 长跳：原来只要求同牌名高置信一致就放行，导致旧轨迹占用落点真牌的位置
                    # （案例24：北风 2.6 张牌跳到另一张活北风上，把真牌轨迹顶掉）。现在即便同牌名高置信，
                    # 也要检查落点是否已有别的活轨迹；有主则不转移，把这个检测交回主关联去匹配真牌。
                    same_label = bool(
                        d_tile and tr.label and d_tile == tr.label
                        and d_conf >= self.jump_guard_label_conf
                    )
                    if not same_label or self._landing_occupied(box, tr.track_id):
                        self.jump_guard_skips += 1
                        continue
                elif dist > max(self.gate, self.handover_dist) and not protected:
                    # 类(b) 近距（0.9~1.6 张牌）异牌名高置信：旧牌名应尽快释放、按新证据重识别
                    # （案例12：北风 1.33 张牌到发财牌位，检测标签=发财高置信，却一直继承“北风”到 69.268）。
                    # 位置照常跟过去，但不再继承旧牌名：进 reid 复核、首票新牌名、归属先不推进轮转。
                    if (
                        d_tile and tr.label and d_tile != tr.label
                        and d_conf >= self.jump_guard_label_conf
                    ):
                        release_map[(i, tr.track_id)] = d_tile
                # 运动方向连续性：旧轨迹消失前有速度时，位移方向应大体一致；明显相反视为相反证据
                vx, vy = getattr(tr, "vel", (0.0, 0.0))
                speed = math.hypot(vx, vy)
                dir_bonus = 0.0
                if speed >= self.assoc_min_vel:
                    ref_w = max(1.0, float(ref[2] - ref[0]))
                    dx = ((box[0] + box[2]) / 2.0 - (ref[0] + ref[2]) / 2.0) / ref_w
                    dy = ((box[1] + box[3]) / 2.0 - (ref[1] + ref[3]) / 2.0) / ref_w
                    norm = math.hypot(dx, dy)
                    if norm > 1e-6:
                        cos = (dx * vx + dy * vy) / (norm * speed)
                        if cos < -0.5:
                            continue   # 运动方向相反：相反证据，不认领
                        dir_bonus = 0.8 * max(0.0, cos)
                # 牌名一致的旧轨迹优先；牌名不一致不算“相反证据”（斜着的牌常被认错），只是不加分
                bonus = 1.5 if (d_tile and tr.label and d_tile == tr.label and d_conf >= 0.5) else 0.0
                gap = max(0.0, float(t) - float(tr.last_t))
                # 分数越高越好：距离越近、牌名一致、方向连续、间隔越短越可信
                cand.append((-dist + bonus + dir_bonus - 0.15 * gap, i, tr.track_id))

        # 没有任何旧轨迹候选的孤立新框：若附近还有刚消失的旧轨迹（只是不满足条件/被方向否决），
        # 也不能当成“新出牌”自动写事件，先标待确认。
        for i in free:
            if not _isolated(i):
                continue
            if any(c[1] == i for c in cand):
                continue
            box = dets[i]["box"]
            near_old = [
                tr.track_id for tr in olds
                if _adjacent(box, (tr.settled_box if (tr.settled and tr.settled_box) else tr.box),
                             self.transfer_dist, self.transfer_size_ratio)
            ]
            if near_old:
                dets[i]["pending_association"] = True
                dets[i]["assoc_candidates"] = near_old[:4]
                dets[i]["collision"] = True

        if not cand:
            return set(), {}
        # 每个新框的候选按分数从高到低；多个相似候选 / 多个新框争同一旧轨迹 → 歧义 → 待确认
        by_det: dict[int, list[tuple[float, int]]] = {}
        for score, i, tid in cand:
            by_det.setdefault(i, []).append((score, tid))
        best_for_track: dict[int, list[int]] = {}
        for i, items in by_det.items():
            items.sort(reverse=True)
            best_for_track.setdefault(items[0][1], []).append(i)
        consumed: set[int] = set()
        moved_map: dict[int, int] = {}
        matched = set(used_tracks)
        for i, items in by_det.items():
            items.sort(reverse=True)
            ambiguous = False
            if len(items) >= 2 and (items[0][0] - items[1][0]) < self.assoc_margin:
                ambiguous = True
            if len(best_for_track.get(items[0][1], [])) > 1:
                ambiguous = True
            if ambiguous:
                dets[i]["pending_association"] = True
                dets[i]["assoc_candidates"] = [tid for _s, tid in items[:4]]
                dets[i]["collision"] = True
                continue
            tid = items[0][1]
            tr = self._tracks.get(tid)
            if tr is None or not tr.live or tid in moved_map.values():
                continue
            matched.add(tid)
            with contextlib.suppress(Exception):
                dets[i]["assoc_score"] = round(-float(items[0][0]), 3)   # 诊断：关联分（越大越可信）
            # 类(b) 近距异牌名：位置照常转移，但旧牌名不继承，进 reid 复核（首票为新牌名）
            self._transfer(tr, dets[i], t, matched, release_label=release_map.get((i, tid)))
            consumed.add(i)
            moved_map[i] = tid
        return consumed, moved_map

    def _rebind_occluded(
        self,
        t: float,
        dets: Sequence[Mapping[str, Any]],
        free: Sequence[int],
        tracks: Sequence[TileTrack],
        prim: dict[int, int],
        pend: Mapping[int, int],
        ambiguous_dets: set[int],
    ) -> set[int]:
        """遮挡/短暂消失的旧轨迹在原位置附近重现：绑回原 track_id（仅动态链路）。

        主关联 gate=0.45 张牌、handover 只看 misses<=1、身份转移只看 >0.9 张牌：
        连续漏检 >=2 帧的轨迹在 0.45~1.0 张牌范围内重现时三条路都接不住，只能新建轨迹
        → 密集牌堆里身份一断、牌名就换到相邻牌上（Step 4 回放 280–320s 23 次切换全部牌名变化）。
        这里按 位置+尺寸+牌名+方向 综合评分重绑：
        - 唯一合理候选 → 继承原 track_id（第 4 步照常 _observe，OCCLUDED 会标 reappeared）；
        - 多个相似候选 / 多个新框争同一旧轨迹 → 标 pending_association 待确认，不强行重绑；
        - 高置信异牌名（>=0.70）是“原牌重现”的强相反证据 → 不重绑，交给新建轨迹。
        返回被消耗（已重绑）的检测序号集合。
        """
        used = set(prim.values()) | set(pend.values())
        olds = [
            tr for tr in tracks
            if tr.track_id not in used and tr.live and not tr.hidden
            and not tr.predeal and not tr.claimed and tr.state != TENTATIVE
            and tr.misses >= 2
            and 0.0 <= (t - float(tr.last_t)) <= self.rebind_window
        ]
        if not olds or not free:
            return set()
        cand: list[tuple[float, int, int]] = []
        for i in free:
            if i in ambiguous_dets:
                continue   # 主关联双向歧义：保持待确认，不强行重绑
            box = dets[i]["box"]
            d_tile = str(dets[i].get("tile") or "")
            d_conf = float(dets[i].get("conf") or 0.0)
            for tr in olds:
                ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
                if not _adjacent(box, ref, self.rebind_dist, self.size_ratio):
                    continue
                if d_tile and tr.label and d_tile != tr.label and d_conf >= 0.70:
                    continue   # 高置信异牌名：多半是落在这附近的另一张新牌
                dist = tile_distance(box, ref)
                bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
                rw, rh = float(ref[2] - ref[0]), float(ref[3] - ref[1])
                size_term = 0.0
                if min(bw, bh, rw, rh) > 0.0:
                    size_term = 0.30 * (min(bw, rw) / max(bw, rw)) * (min(bh, rh) / max(bh, rh))
                bonus = 0.8 if (d_tile and tr.label and d_tile == tr.label and d_conf >= 0.5) else 0.0
                vx, vy = tr.vel
                speed = math.hypot(vx, vy)
                dir_bonus = 0.0
                if speed >= self.assoc_min_vel:
                    ref_w = max(1.0, rw)
                    dx = ((box[0] + box[2]) / 2.0 - (ref[0] + ref[2]) / 2.0) / ref_w
                    dy = ((box[1] + box[3]) / 2.0 - (ref[1] + ref[3]) / 2.0) / ref_w
                    norm = math.hypot(dx, dy)
                    if norm > 1e-6:
                        cos = (dx * vx + dy * vy) / (norm * speed)
                        dir_bonus = 0.30 * max(0.0, cos)
                gap = max(0.0, float(t) - float(tr.last_t))
                cand.append((-dist + size_term + bonus + dir_bonus - 0.15 * gap, i, tr.track_id))
        if not cand:
            return set()
        by_det: dict[int, list[tuple[float, int]]] = {}
        for score, i, tid in cand:
            by_det.setdefault(i, []).append((score, tid))
        best_for_track: dict[int, list[int]] = {}
        for i, items in by_det.items():
            items.sort(reverse=True)
            best_for_track.setdefault(items[0][1], []).append(i)
        consumed: set[int] = set()
        for i, items in by_det.items():
            ambiguous = (
                (len(items) >= 2 and (items[0][0] - items[1][0]) < self.assoc_margin)
                or len(best_for_track.get(items[0][1], [])) > 1
            )
            if ambiguous:
                dets[i]["pending_association"] = True
                dets[i]["assoc_candidates"] = [tid for _s, tid in items[:4]]
                dets[i]["collision"] = True
                continue
            tid = items[0][1]
            prim[i] = tid
            consumed.add(i)
            # 唯一候选重绑成功：解除“附近有刚消失旧轨迹”的保守待确认标记
            dets[i]["pending_association"] = False
            dets[i]["collision"] = False
            dets[i]["assoc_candidates"] = []
            with contextlib.suppress(Exception):
                dets[i]["assoc_score"] = round(float(items[0][0]), 3)
        return consumed

    def _revive_gone(
        self,
        t: float,
        dets: Sequence[Mapping[str, Any]],
        free: Sequence[int],
        tracks: list[TileTrack],
        prim: dict[int, int],
        pend: Mapping[int, int],
        ambiguous_dets: set[int],
    ) -> set[int]:
        """已确认后离开画面（长时间漏检进 ``_gone``）的牌重现：复活原轨迹，不新建。

        背景：已确认的牌被手挡住/被推走一段时间后（misses >= remove_locked_after）会进 ``_gone``
        并从 ``_tracks`` 删除。之后它再被检测到时，主关联/遮挡重绑/身份转移都看不到它，只能新建
        一条轨迹 → 同一张牌在 ``history_rows()``（“未归属”栏）里出现两次，且新条目排在队尾导致
        顺序错乱。这里在“建新轨迹”之前，把与 ``_gone`` 轨迹对得上的检测绑回原 track_id：保留原
        track_id / seq / first_t / 牌名 / 归属 / 用户标记，历史里只有一条。

        R8-P11B（阶段 B）放宽为两条路径，都必须过“一对一 + 无歧义”：
        1) **原位重现**：位移 ≤ revive_gone_dist（0.75 张牌）、尺寸相近；异名且 conf≥0.50 视为新牌；
        2) **被推动后重现**：位移 (revive_gone_dist, revive_gone_move_dist=1.8] 张牌，且
           - 尺寸相近（_adjacent / size_ratio）；
           - 位移方向与本帧其它已确认轨迹的位移同向（cos≥0.8、幅度差≤0.6 张牌）——即“本帧确实有
             一排牌被推走”的局部运动证据；没有局部运动证据的位移不复活；
           - 异名时：conf ≥ revive_gone_conf（0.70）一票否决（当新牌）；conf < 0.70 的异名不能单独作为
              resurrection 依据——本路径本身就以位移 + 局部运动 + 尺寸 + 时间窗为复合证据；
            没有牌名时只认几乎重合的原位（≤0.40 张牌）。
        3) 一对一：按得分（-位移 + 同名加分）贪心，一个旧 track_id 只能复活一个检测；一个检测对多条旧
           轨迹 / 多条检测争同一条旧轨迹 / 分差 < assoc_margin → 该检测标 ``pending_association`` +
           ``collision`` + ``assoc_candidates``（建临时待确认轨迹，不强制选一个）。
        返回被消耗（已复活）的检测序号集合。
        """
        used = set(prim.values()) | set(pend.values())
        olds = [
            tr for tr in self._gone
            if tr.confirmed and not tr.hidden and not tr.claimed and not tr.retracted
            and tr.meld_id is None and not tr.pending_association
            and not self._is_predeal(tr) and tr.track_id not in used
            and 0.0 <= (t - float(tr.last_t)) <= self.revive_gone_window
        ]
        if not olds or not free:
            return set()

        # 本帧局部运动：已被匹配上的已确认轨迹的位移向量（按框宽归一，单位=张牌）。
        # 新弃牌落在牌河边上会把整排旧牌同向推走——待复活旧牌的位移要能被这组向量解释。
        motion: list[tuple[float, float]] = []
        for di, tid in list(prim.items()) + list(pend.items()):
            trk = self._tracks.get(int(tid))
            if trk is None or trk.state == TENTATIVE:
                continue
            ref = trk.settled_box if (trk.settled and trk.settled_box) else trk.box
            w = max(1.0, float(ref[2]) - float(ref[0]))
            db = dets[di]["box"]
            mv = (((db[0] + db[2]) - (ref[0] + ref[2])) / 2.0 / w,
                  ((db[1] + db[3]) - (ref[1] + ref[3])) / 2.0 / w)
            if (mv[0] ** 2 + mv[1] ** 2) ** 0.5 >= 0.35:
                motion.append(mv)

        def _dir_ok(vec: tuple[float, float]) -> bool:
            mag = (vec[0] ** 2 + vec[1] ** 2) ** 0.5
            if mag < 0.35:
                return False
            for mv in motion:
                mm = (mv[0] ** 2 + mv[1] ** 2) ** 0.5
                if mm < 1e-6:
                    continue
                if (vec[0] * mv[0] + vec[1] * mv[1]) / (mag * mm) >= 0.8 and abs(mag - mm) <= 0.6:
                    return True
            return False

        cand: list[tuple[float, int, int]] = []
        for i in free:
            if i in ambiguous_dets:
                continue
            box = dets[i]["box"]
            d_tile = str(dets[i].get("tile") or "")
            d_conf = float(dets[i].get("conf") or 0.0)
            for tr in olds:
                ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
                dist = tile_distance(box, ref)
                if dist > self.revive_gone_move_dist:
                    continue
                if not _adjacent(box, ref, self.revive_gone_move_dist, self.size_ratio):
                    continue
                w = max(1.0, float(ref[2]) - float(ref[0]))
                vec = (((box[0] + box[2]) - (ref[0] + ref[2])) / 2.0 / w,
                       ((box[1] + box[3]) - (ref[1] + ref[3])) / 2.0 / w)
                in_place = dist <= self.revive_gone_dist
                displaced = (not in_place) and _dir_ok(vec)
                if not (in_place or displaced):
                    continue    # 原位不够近，或位移没有本帧局部运动同向证据 → 不复活
                label_same = bool(d_tile and tr.label and d_tile == tr.label)
                # 阶段 A：用户手动纠错 / 事件冻结 / 绑定标记的旧轨迹身份最高优先级——
                # 重现时即使检测模型给出的牌名与用户结论不同，也不能因“异名高置信”被一票否决掉，
                # 否则会把用户改过的牌误当新牌重建（丢掉 user_fixed / mark_key / seq / first_t）。
                protected = bool(tr.user_fixed or tr.event_frozen or tr.mark_key is not None)
                if not protected:
                    if d_tile and tr.label and not label_same:
                        if d_conf >= self.revive_gone_conf:
                            continue    # 异名且置信度不低（>=0.70）：一票否决，当另一张新牌
                        if in_place and d_conf >= 0.50:
                            continue    # 原位 + 中置信异名：证据不足
                    if not d_tile:
                        if not in_place or dist > 0.40:
                            continue    # 没有牌名：只认几乎重合的原位
                score = -dist + (0.5 if (label_same or protected) else 0.0)
                cand.append((score, i, tr.track_id))
        if not cand:
            return set()

        by_det: dict[int, list[tuple[float, int]]] = {}
        for score, i, tid in cand:
            by_det.setdefault(i, []).append((score, tid))
        best_for_track: dict[int, list[int]] = {}
        for i, items in by_det.items():
            items.sort(reverse=True)
            best_for_track.setdefault(items[0][1], []).append(i)
        consumed: set[int] = set()
        revived_tracks: set[int] = set()
        for i, items in by_det.items():
            items.sort(reverse=True)
            tid = items[0][1]
            ambiguous = (
                (len(items) >= 2 and (items[0][0] - items[1][0]) < self.assoc_margin)
                or len(best_for_track.get(tid, [])) > 1
                or tid in revived_tracks
            )
            if ambiguous:
                # 歧义：不强制选一个。该检测标待确认（后续 _new_track 会建临时待确认轨迹，不进牌河/不出事件）
                dets[i]["pending_association"] = True
                dets[i]["collision"] = True
                dets[i]["assoc_candidates"] = [t_id for _s, t_id in items[:4]]
                continue
            tr = next((x for x in olds if x.track_id == tid), None)
            if tr is None or tr.track_id in used:
                continue
            d_tile = str(dets[i].get("tile") or "")
            _rev_dist = tile_distance(dets[i]["box"], tr.box)
            with contextlib.suppress(ValueError):
                self._gone.remove(tr)
            tr.removed = False
            tr.misses = 0
            tr.state = ACTIVE
            tr.last_t = float(t)
            tr.reappeared = True
            tr.settled = False
            tr.settled_box = None
            tr.reid_active = False
            tr.reid_votes = {}
            tr.reid_hits = 0
            tr.moving = False
            self._tracks[tr.track_id] = tr
            tracks.append(tr)   # 第 4 步照常 _observe 更新位置/牌名证据
            prim[i] = tr.track_id
            dets[i]["pending_association"] = False
            dets[i]["collision"] = False
            dets[i]["assoc_candidates"] = []
            used.add(tr.track_id)
            revived_tracks.add(tr.track_id)
            consumed.add(i)
            self.last_change = True
            self.revivals.append({
                "t": round(float(t), 3), "track_id": tr.track_id, "label": tr.label or "",
                "det_tile": d_tile, "det_conf": round(float(dets[i].get("conf") or 0.0), 3),
                "dist": round(float(_rev_dist), 3),
                "same_label": bool(d_tile and tr.label and d_tile == tr.label),
                "box": [round(float(v), 1) for v in dets[i]["box"]],
            })
            self.revivals = self.revivals[-200:]
        return consumed

    def _transfer(
        self, tr: TileTrack, det: Mapping[str, Any], t: float, matched_ids: Optional[set[int]] = None,
        release_label: Optional[str] = None,
    ) -> None:
        """同一张牌被推走：位置由第 4 步的 ``_observe`` 跟到新框；seq / 牌名 / 归属 / 用户标记全部保留，
        不新增牌河条目（本帧这个检测会作为该轨迹的匹配，不再新建轨迹）。

        ``release_label`` 非空时（类(b) 近距异牌名高置信）：旧牌名立即释放进 reid 复核，
        归属暂不推进轮转（``zone_uncertain=True``），由后续帧一致证据按 ``_maybe_reid`` 采纳新牌名。
        用户确认 / 标记绑定 / 事件冻结的轨迹不会走到这里（调用方已排除）。
        """
        ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
        dist = tile_distance(det["box"], ref)
        tr.moved = True
        tr.moved_t = float(t)
        tr.shift_t = float(t)
        if det.get("assoc_score") is not None:
            with contextlib.suppress(Exception):
                tr.assoc_score = round(float(det.get("assoc_score")), 3)
        tr.moving = True
        tr.moving_streak = 0
        tr.jump_streak = 0
        tr.reid_active = False
        tr.reid_votes = {}
        tr.reid_hits = 0
        tr.reid_stable = 0
        if release_label:
            # 旧牌名不当场改写（保证据门槛），但启动复核：新牌名第一票，归属先挂起
            tr.reid_active = True
            tr.reid_votes = {release_label: float(det.get("conf") or 0.0) * self._weight}
            tr.reid_hits = 1
            tr.zone_uncertain = True
            tr.owner_unknown = True
            self.last_change = True
        tr.settled = False
        tr.settled_box = None
        tr.move_streak = 0
        tr.stable_streak = 0
        tr.pending_box, tr.pending_streak, tr.pending_votes, tr.co_streak = None, 0, {}, 0
        self.last_change = True
        self.transfers.append({
            "t": round(float(t), 3), "track_id": tr.track_id, "tile": tr.label or "",
            "zone": tr.zone, "dist": round(dist, 2),
            "from": [round(float(v), 1) for v in ref],
            "to": [round(float(v), 1) for v in det["box"]],
        })
        self.transfers = self.transfers[-30:]
        # 回放/跳转后：按“牌名 + 尺寸 + 首次时间”把用户以前对这张牌的纠正恢复回来
        self._restore_by_tile(tr)
        self._mark_collision(t, tr, det["box"], matched_ids)

    def _mark_collision(
        self, t: float, subject: TileTrack, box: Sequence[float],
        matched_ids: Optional[set[int]] = None,
    ) -> list[TileTrack]:
        """碰撞隔离：落点周围（≤ ``collision_radius`` 张牌）还有别的旧轨迹同时位移、消失或新出现
        → 这一片进入“碰撞重组”：涉及的牌全部 ``zone_uncertain=True``（HUD 问号、不进牌河、
        不推进轮转），等用户点待确认或手来向证据足够再判定。用户确认过 / 绑定了标记的牌
        保持自己的牌名与归属不变（保身份优先）。返回受影响的轨迹列表。
        """
        if subject.event_frozen:
            # 已写入牌局事件的牌：画面位置可以变，牌名/归属/事件不变，也不牵连别人进碰撞重组
            return []
        if self.live_tracking:
            # 动态链路：牌被推走是每张弃牌都会发生的常态，不能再把周围一圈静止的牌都牵连进碰撞区
            # （否则每来一张新牌，牌河里一大片牌就翻成待确认、轮转链反复断）。这里只给“本帧大幅移动
            # 且归属尚未锁定”的牌自己一个短暂的待确认，稳定 2 帧后由 _resolve_live_flags 自动解除重判。
            if subject.user_fixed or subject.mark_key is not None or subject.owner_locked:
                return []
            subject.collision = True
            subject.collision_stable = 0
            self.last_change = True
            return [subject]
        matched = set(matched_ids or ())
        matched.add(subject.track_id)
        involved: list[TileTrack] = [subject]
        for tr in self._tracks.values():
            if tr.track_id == subject.track_id or not tr.live or tr.predeal or tr.hidden:
                continue
            if tr.event_frozen:
                continue
            ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
            if tile_distance(ref, box) > self.collision_radius:
                continue
            moved_now = bool(tr.moved) and (t - float(tr.moved_t)) <= self.transfer_window
            unmatched = tr.track_id not in matched
            # 同时消失：这一帧没匹配上（转移/大位移发生时旁边本来在的牌不见了，多半是被撞走/压住）
            # 动态模式下单帧漏检很常见（被手挡一下/检测抖动），只把“上一帧就已经没看到”的算消失，
            # 避免一帧漏检把旁边静止的牌全标成碰撞区（随后可由 _resolve_live_flags 自动解除）。
            disappeared = unmatched and (t - float(tr.last_t)) <= self.transfer_window
            if self.live_tracking:
                # 动态模式：牌被推走是常态（每张弃牌都会推进牌堆），只有“本帧真的在动”的牌才进碰撞区；
                # 单帧漏检/本帧新出现的牌不牵连（否则整桌每几秒就全标碰撞，轮转链永久待确认）。
                disappeared = False
                moved_now = bool(tr.moved) and abs(float(tr.moved_t) - float(t)) < 1e-6
                just_new = False
                shifted = tr.shift_t > 0.0 and abs(float(tr.shift_t) - float(t)) < 1e-6
            else:
                just_new = abs(float(tr.first_t) - float(t)) < 1e-6
                shifted = tr.shift_t > 0.0 and (t - float(tr.shift_t)) <= self.transfer_window
            if moved_now or disappeared or just_new or shifted:
                involved.append(tr)
        if len(involved) < 2:
            return []
        marked = 0
        for tr in involved:
            if tr.user_fixed or tr.mark_key is not None or tr.event_frozen:
                continue   # 保身份优先：用户确认过/标记过/已写入牌局事件的牌不被标问号、不被改写
            if self.live_tracking and tr.owner_locked:
                continue   # 动态链路：已经确定归属的牌不因旁边牌被推走而翻成待确认（避免历史牌河反复重排）
            tr.collision = True
            tr.zone_uncertain = True
            tr.owner_unknown = True
            marked += 1
        if marked:
            self.last_change = True
            self._need_reattribute = True
            if self.live_turn_recovery:
                self._break_turn_recovery()
        return involved

    def _handover(self, tr: TileTrack, t: float, matched_ids: Optional[set[int]] = None) -> None:
        """认定是同一张牌换了检测框：轨迹不动，位置跟到新的框上。
        大幅移动不再立即清空牌名：用户确认过 / 绑定标记 / 已写入牌局事件的牌只更新位置；
        其余进入“移动 + 多帧复核”，证据足够且一致才改判，冲突时保留原牌名与多个候选。"""
        old_box, new_box = list(tr.box), list(tr.pending_box or [])
        tr.pending_box, tr.pending_streak, tr.pending_votes = None, 0, {}
        if not new_box:
            return
        moved_far = tile_distance(new_box, old_box) > self.unlock_move
        tr.box = new_box
        if moved_far:
            tr.moved = True
            tr.moved_t = float(t)
            tr.shift_t = float(t)
            tr.moving = True
            tr.moving_streak = 0
            tr.settled = False
            tr.settled_box = None
            tr.move_streak = 0
            tr.stable_streak = 0
            self.last_change = True
            if not (tr.user_fixed or tr.mark_key is not None or tr.event_frozen):
                tr.reid_active = True
                tr.reid_votes = {}
                tr.reid_hits = 0
                tr.reid_stable = 0
            self._restore_by_tile(tr)
            self._mark_collision(t, tr, new_box, matched_ids)

    def _rows_locked(self) -> list[dict[str, Any]]:
        self._restore_protected_labels()
        return [
            self._row(tr) for tr in sorted(self._live(), key=lambda tr: tr.seq)
            if tr.state in (ACTIVE, TENTATIVE)
        ]

    def rows(self) -> list[dict[str, Any]]:
        """当前画面里可见的牌（含只看到一帧的 tentative），按上桌顺序。"""
        with self._lock:
            return self._rows_locked()

    def history_rows(self) -> list[dict[str, Any]]:
        """已经上桌确认过的弃牌历史（含当前被手挡住/已移出画面的轨迹），按上桌顺序。

        供 HUD 牌河/记牌使用：牌被打出后即使后来被手挡住、被推走或离开画面，也仍应留在牌河里，
        不能因为“这一帧看不到”就从各家的已出牌里消失。

        R8-P7：同一种牌最多 ``copies_of`` 张（麻将规则硬约束）。副本规则（``_apply_copies_rule``）
        没来得及改判掉的多余条目（证据最弱、非用户确认的）在这里不再显示——HUD 不会出现“5 张西风”。
        """
        with self._lock:
            self._restore_protected_labels()
            chain = [tr for tr in self._chain() if not tr.hidden and not tr.claimed]
            by_tile: dict[str, list[TileTrack]] = {}
            for tr in chain:
                tile = str(tr.label or "")
                if tile:
                    by_tile.setdefault(tile, []).append(tr)
            drop: set[int] = set()
            for tile, group in by_tile.items():
                limit = self.copies_of(tile)
                if len(group) <= limit:
                    continue
                ranked = sorted(
                    group,
                    key=lambda tr: (bool(tr.user_fixed or tr.mark_key is not None),
                                    round(float(self._top(tr)[1]), 4), -int(tr.seq)),
                    reverse=True,
                )
                for tr in ranked[limit:]:
                    drop.add(tr.track_id)
            kept = [tr for tr in chain if tr.track_id not in drop]
            if self.hist_dedup:
                kept = self._dedup_history_positions(kept)
            return [self._row(tr) for tr in kept]

    def _dedup_history_positions(self, items: list[TileTrack]) -> list[TileTrack]:
        """去掉"同一物理牌被记成两条轨迹"的历史项（只影响 ``history_rows`` 输出，不动轨迹本体）。

        碰撞/遮挡/推牌时同一张物理牌常被拆成多条轨迹：旧轨迹（可能已 OCCLUDED、连续漏检多帧）停在
        旧位置继续留在牌河历史里，随后在原位置附近又新建一条已确认轨迹（牌名可能还被改成别的）。
        结果牌河/记牌器把一张牌算成 2~3 张。这里按几何重合度合并：
          - 同名记录，欧氏中心距（按平均框宽归一）<= ``hist_dup_dist``（0.72，小于相邻牌间距 ~1.0）或 IoU >= ``hist_dup_iou``；
          - 若两条里有一条已很久不在画面（OCCLUDED / misses>0），且另一方在其位置附近 → 也合并；
        保留优先级：用户确认/标记 > 当前仍在画面 > 非碰撞 > ACTIVE（非 OCCLUDED） > 置信份额高 > 上桌早（seq 小，保持牌河顺序）。
        正常相邻两张同名出牌中心距约 ≥1 张牌宽、且都在画面，不会被合并。
        """
        if len(items) < 2:
            return items

        def _rank(tr: TileTrack) -> tuple:
            return (
                1 if (tr.user_fixed or tr.mark_key is not None or tr.event_frozen) else 0,
                1 if (tr.misses == 0 and tr.state != OCCLUDED) else 0,
                1 if not tr.collision else 0,
                1 if (not tr.moving and tr.state == ACTIVE) else 0,
                round(float(self._top(tr)[1]), 4),
                -int(tr.seq),
            )

        ordered = sorted(items, key=_rank, reverse=True)
        kept: list[TileTrack] = []
        dropped: set[int] = set()
        for tr in ordered:
            label = str(tr.label or self._top(tr)[0] or "")
            drop_it = False
            for k in kept:
                klabel = str(k.label or self._top(k)[0] or "")
                if label and klabel and label != klabel:
                    continue
                # 两条都"当前在画面且稳定"（无漏检、非遮挡、非碰撞、非移动）→ 视为两张不同的真牌，不合并。
                # 只有碰撞/遮挡/移动等不稳定态参与合并，避免把相邻两张同名牌（如两张西风/多张北风）误并成一条
                # 导致牌河行随帧忽隐忽现。
                if getattr(self, "hist_dedup_live_guard", True):
                    live_a = (tr.misses == 0 and tr.state != OCCLUDED and not tr.collision and not tr.moving)
                    live_b = (k.misses == 0 and k.state != OCCLUDED and not k.collision and not k.moving)
                    if live_a and live_b:
                        continue
                ax1, ay1, ax2, ay2 = (float(v) for v in tr.box[:4])
                bx1, by1, bx2, by2 = (float(v) for v in k.box[:4])
                aw, bw = max(1.0, ax2 - ax1), max(1.0, bx2 - bx1)
                scale = max(40.0, (aw + bw) / 2.0)
                dist = math.hypot(((ax1 + ax2) - (bx1 + bx2)) / 2.0, ((ay1 + ay2) - (by1 + by2)) / 2.0) / scale
                iou = box_iou(tr.box, k.box)
                if dist <= self.hist_dup_dist or iou >= self.hist_dup_iou:
                    drop_it = True
                    break
                # 一方已经长时间不在画面（遮挡/离场）而另一方出现在其附近：视为同一物理牌的后继记录
                stale = (tr.misses >= self.occlude_after or tr.state == OCCLUDED
                         or k.misses >= self.occlude_after or k.state == OCCLUDED)
                if stale and dist <= 1.05:
                    drop_it = True
                    break
            if drop_it:
                dropped.add(tr.track_id)
            else:
                kept.append(tr)
        if not dropped:
            return items
        return [tr for tr in items if tr.track_id not in dropped]

    def counted_tiles(self) -> list[str]:
        """参与记牌的牌：已认出、仍在桌上的（含被手暂时挡住的），不含开局旧东西、已被吃碰拿走和副露牌。"""
        with self._lock:
            return [
                tr.label for tr in sorted(self._live(), key=lambda tr: tr.seq)
                if tr.label and tr.state != TENTATIVE and not self._is_predeal(tr)
                and not tr.claimed and tr.meld_id is None
            ]

    def locked_boxes(
        self, motion: Any = None, exclude_ids: Optional[Sequence[int]] = None,
    ) -> list[list[float]]:
        """已确认且**上一帧还看得见**的牌在（按 ``motion`` 推算后的）当前帧里的框，供识别线程跳过分类复核。

        只返回 ``misses == 0`` 且非遮挡的轨迹：被挡住/离开桌面的旧牌框如果继续算“已知框”，
        会把落在同一位置的新牌吞掉（新牌不再送分类复核，直接沿用检测模型的错牌名——
        动态回放实测 西风 被检测成 南风 后锁死）。

        ``exclude_ids``：本帧要做分类复核（``pick_recheck_ids``）的轨迹 id，它们的框不算“已知框”，
        让识别引擎照常分类，给稳定错名刷新提供证据。
        """
        exclude = {int(x) for x in (exclude_ids or ())}
        with self._lock:
            boxes: list[list[float]] = []
            max_miss = 2 if self.live_tracking else 0
            now_t = self._last_t or 0.0
            for tr in self._tracks.values():
                if tr.label is None or tr.removed or tr.misses > max_miss or tr.moving:
                    continue
                if tr.track_id in exclude:
                    continue
                if tr.state == OCCLUDED and not self.live_tracking:
                    continue
                # 跳过复核的行在 analyze_frame 里会标 cls_skipped：只更新位置/状态，
                # 不拿“只有检测模型标签”的结果去刷新锁定牌名（牌名准确性由分类首帧锁定 + 高置信分类刷新保证）。
                box = warp_box(tr.box, motion) if motion is not None else list(tr.box)
                if box is not None:
                    boxes.append(box)
            return boxes

    def pick_recheck_ids(self, t: float, budget: int = 0) -> list[int]:
        """动态链路：挑本帧要做分类复核的已锁定轨迹（间歇复核，给稳定错名刷新提供证据）。

        已锁定牌默认每帧跳过分类（省耗时），导致“首帧锁错”后再也拿不到分类证据、刷新通道永远不触发。
        每帧按预算挑少量轨迹重新分类：检测标签与锁定牌名不一致的优先，其次按上次复核时间轮转。
        """
        if budget <= 0:
            return []
        with self._lock:
            if getattr(self, "recheck_conflict", False):
                return self._pick_recheck_ids_conflict(t, int(budget))
            cands: list[tuple[int, float, int]] = []
            for tr in self._tracks.values():
                if tr.label is None or tr.removed or tr.moving:
                    continue
                if tr.user_fixed or tr.event_frozen or tr.mark_key is not None:
                    continue
                if tr.claimed or tr.meld_id is not None:
                    continue
                if tr.state != ACTIVE or tr.misses > 1:
                    continue
                last = float(self._recheck_last.get(tr.track_id, -1e9))
                prio = 0 if (tr.det_tile and tr.det_tile != tr.label) else 1
                cands.append((prio, last, tr.track_id))
            cands.sort()
            picked = [tid for _, _, tid in cands[:int(budget)]]
            for tid in picked:
                self._recheck_last[tid] = float(t)
            return picked

    def _pick_recheck_ids_conflict(self, t: float, budget: int) -> list[int]:
        """MAHJONG_RECHECK_CONFLICT=1：原预算、原资格过滤不变，只改候选排序优先级。

        优先级从高到低：
          rank 0 — ML R8 状态机里已有 1 帧高置信冲突证据、正在等下一帧凑满 streak 的轨迹
                   （且未超 max_changes / 不在 cooldown 内）——下一轮优先让它拿到连续第 2 次分类；
          rank 1 — 已有 `label_conflict` 记录、或正处于 `refresh_streak` 稳定刷新连续证据中的轨迹；
          rank 2 — `conflict` 标记或检测标签与锁定牌名不一致（原 prio=0）的疑似错名轨迹；
          rank 3 — 其余普通轨迹按上次复核时间轮转。
        同级内仍按 `_recheck_last` 最久未复核优先（公平轮转），返回数量永不超过 `budget`。
        """
        st = self._stale_replace_state
        window_s, cooldown_s, max_changes = 3.0, 1.5, 2
        if st is not None:
            window_s = float(st.cfg.get("window_s", 3.0))
            cooldown_s = float(st.cfg.get("cooldown_s", 1.5))
            max_changes = int(st.cfg.get("max_changes", 2))
        now = float(t)
        cands: list[tuple[int, float, int]] = []
        for tr in self._tracks.values():
            if tr.label is None or tr.removed or tr.moving:
                continue
            if tr.user_fixed or tr.event_frozen or tr.mark_key is not None:
                continue
            if tr.claimed or tr.meld_id is not None:
                continue
            if tr.state != ACTIVE or tr.misses > 1:
                continue
            rank = 3
            ev = st.tracks.get(tr.track_id) if (st is not None and tr.track_id in st.tracks) else None
            if (
                ev is not None and ev.tile and ev.streak > 0
                and (now - float(ev.last_t)) <= window_s
                and int(ev.changes) < max_changes
                and (now - float(ev.last_replace_t)) >= cooldown_s
            ):
                rank = 0
            elif tr.label_conflict is not None or (tr.refresh_tile and tr.refresh_streak > 0):
                rank = 1
            elif tr.conflict or (tr.det_tile and tr.det_tile != tr.label):
                rank = 2
            last = float(self._recheck_last.get(tr.track_id, -1e9))
            cands.append((rank, last, tr.track_id))
        cands.sort()
        picked = [tid for _, _, tid in cands[:int(budget)]]
        for tid in picked:
            self._recheck_last[tid] = now
        return picked

    def bind_event(
        self, track_id: int, event_id: int, tile: str, player: str = "", t: float = 0.0
    ) -> None:
        """把牌局事件（recognition_events.id）绑定到物理轨迹上：此后位置变化不再改牌名/归属/时间。"""
        with self._lock:
            tr = self._tracks.get(int(track_id))
            if tr is None:
                return
            tr.event_id = int(event_id)
            tr.event_tile = str(tile or tr.label or "")
            tr.event_zone = str(player or "?")
            tr.event_frozen = True
            tr.pending_association = False
            tr.moving = False
            tr.moving_streak = 0
            tr.reid_active = False
            tr.reid_votes = {}
            tr.reid_hits = 0
            if tr.event_tile and not tr.user_fixed:
                tr.label = tr.event_tile
                if not tr.label_source:
                    tr.label_source = "event"
            if tr.event_zone in ZONES and not tr.user_fixed:
                tr.zone = tr.event_zone
                if tr.zone_source not in ("user", "mark"):
                    tr.zone_source = tr.zone_source or "event"
                tr.zone_uncertain = False
                tr.owner_unknown = False
                tr.zone_conf = 1.0
                tr.decided = True
            else:
                # 用户已确认归属的牌：事件里的玩家仍按传入值记录（诊断/回放要能看到），
                # 但绝不覆盖用户确认过的 zone。
                if not (tr.user_fixed and tr.zone in ZONES):
                    tr.event_zone = "?"
                tr.zone_conf = 0.0 if not tr.user_fixed else tr.zone_conf

    def set_event_zone(self, track_id: int, player: str) -> None:
        """牌局事件归属从“未知”补成已知玩家（只补未知，不改已确认的归属）。"""
        with self._lock:
            tr = self._tracks.get(int(track_id))
            if tr is None or player not in ZONES:
                return
            tr.event_zone = player
            if not tr.user_fixed and (not tr.zone or tr.zone_uncertain):
                tr.zone = player
                tr.zone_uncertain = False
                tr.owner_unknown = False
                tr.zone_conf = 1.0
                tr.decided = True
                if tr.zone_source not in ("user", "mark"):
                    tr.zone_source = tr.zone_source or "event"

    def confirm(
        self, track_id: int, tile: Optional[str] = None, zone: Optional[str] = None,
        hide: bool = False, frame: Any = None,
    ) -> Optional[dict[str, Any]]:
        """用户确认一张牌（改牌名/归属）或标记“不是牌”。返回保存信息；track 不存在返回 None。

        被忽略的牌不再显示、不计数，但会继续吸收同一个位置的检测，所以同一个误检不需要反复忽略。
        改了归属之后，后面所有自动判定的牌都会按新的轮转顺序重推。
        """
        with self._lock:
            track = self._tracks.get(int(track_id))
            if track is None or track.removed:
                return None
            old = track.label or self._top(track)[0] or ""
            kind = "track_hide"
            if hide:
                track.hidden = True
                track.hidden_by = "user"
                track.pending_box = None
                track.collision = False
                track.pending_association = False
            else:
                if tile:
                    track.label = str(tile)
                    track.label_source = "user"
                    if track.event_frozen:
                        track.event_tile = str(tile)
                if zone in ZONES:
                    if track.mark_key is not None and str(zone) != track.zone:
                        track.mark_key = None   # 改了归属：和原来绑定的那条标记说法不一样了，解开（标记本身还在，可在列表里删）
                    track.zone = str(zone)
                    track.zone_source = "user"
                    track.zone_conf = 1.0
                    track.decided = True
                    track.zone_uncertain = False
                    track.collision = False
                    track.pending_association = False
                    track.owner_unknown = False
                    if track.event_frozen:
                        track.event_zone = str(zone)
                # 只改牌名、没选归属：是谁打的仍按规则判（可能还是“待确认”），不能因为改了牌名就变成确认
                track.confirmed = True
                track.origin_ambiguous = False
                if track.confirm_t is None:
                    track.confirm_t = track.first_t
                kind = "track"
            track.user_fixed = True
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
            self._reattribute()
            return info

    def annotate_tile(
        self, t: float, box: Any, tile: Optional[str] = None, zone: Optional[str] = None,
        hidden: bool = False, fix_id: Optional[int] = None, force_new: bool = False,
    ) -> Optional[dict[str, Any]]:
        """用户在画面上手动框选一张牌（模型漏掉/框错的牌）：落到对应轨迹，没有就新建。

        - 位置 + 尺寸匹配已有轨迹：直接采用用户的牌名/归属（或忽略）；
        - ``force_new=True``：这是**新打的牌**，即使框和旧牌重叠也新建轨迹，绝不覆盖旧牌；
        - 没有对应轨迹：新建一条轨迹（模型漏掉的牌），当场出现在牌桌记忆里；
        - 没指定归属时标“待确认”（``zone_uncertain=True`` / ``collision=True``，不进牌河）；
        - ``hidden=True`` 表示“不是牌”：新建/复用轨迹并隐藏，继续吸收同位置的检测。
        返回该轨迹的行（字典）；框无效返回 None。
        """
        with self._lock:
            b = as_box(box)
            if b is None:
                return None
            target: Optional[TileTrack] = None
            best = 1e9
            if not force_new:
                for tr in self._live():
                    if tr.hidden and not hidden:
                        continue   # 之前被忽略的东西：手动标成牌时新建一条，不去复活旧的隐藏轨迹
                    score = self._match_score(b, tr.box)
                    if score is not None:
                        d = -score
                    elif _adjacent(b, tr.box, 1.2, self.size_ratio):
                        d = tile_distance(b, tr.box)
                    else:
                        continue
                    if d < best:
                        best, target = d, tr
            if target is None:
                target = TileTrack(
                    track_id=self._next_id, seq=self._next_seq, box=list(b), zone="",
                    first_t=float(t), first_box=list(b), last_t=float(t), det_zone="",
                )
                self._next_id += 1
                self._next_seq += 1
                target.hits = self.min_hits
                target.state = ACTIVE
                self._tracks[target.track_id] = target
                self.last_change = True
            else:
                target.box = list(b)
                target.last_t = float(t)
                target.settled = False
                target.settled_box = None
                target.misses = 0
                target.state = ACTIVE
            target.user_fixed = True
            target.conflict = False
            target.pending_association = False
            target.origin_ambiguous = False
            if fix_id is not None:
                target.fix_id = int(fix_id)
            if hidden:
                target.hidden = True
                target.hidden_by = "user"
                target.pending_box = None
                target.collision = False
            else:
                target.hidden = False
                target.hidden_by = ""
                if tile:
                    target.label = str(tile)
                    target.label_source = "user"
                    if target.event_frozen:
                        target.event_tile = str(tile)
                if zone in ZONES:
                    target.zone = str(zone)
                    target.zone_source = "user"
                    target.zone_conf = 1.0
                    target.decided = True
                    target.zone_uncertain = False
                    target.collision = False
                    target.owner_unknown = False
                    if target.event_frozen:
                        target.event_zone = str(zone)
                else:
                    # 归属问号：不指定是谁打的 → 待确认，不进牌河、不推进轮转
                    target.zone = ""
                    target.zone_source = "collision"
                    target.zone_conf = 0.2
                    target.decided = True
                    target.zone_uncertain = True
                    target.collision = True
                    target.owner_unknown = True
                target.confirmed = True
                if target.confirm_t is None:
                    target.confirm_t = float(t)
                    target.confirm_frame = self._frames
                target.hits = max(target.hits, self.min_hits)
            self._reattribute()
            return self._row(target)

    def anchor_latest(self, player: str, tile: Optional[str] = None, t: Optional[float] = None,
                      window: float = 6.0, track_id: Optional[int] = None) -> bool:
        """用户记了“``player`` 打 ``tile``”：把对应的那张牌（``track_id``，或最近一张还没人认领的）
        归到他名下，后面的轮转跟着对齐。"""
        with self._lock:
            if player not in self.turn_order:
                return False
            now = self._last_t if t is None else float(t)
            if track_id is not None:
                target = self._tracks.get(int(track_id))
                cands = [target] if target is not None and target.live else []
            else:
                cands = [
                    tr for tr in self._live()
                    if tr.confirmed and not tr.user_fixed and abs(float(tr.first_t) - now) <= window
                    and (tile is None or tr.label is None or tr.label == tile)
                ]
            if not cands:
                return False
            track = max(cands, key=lambda tr: tr.seq)
            track.zone, track.zone_source = player, "user"
            track.zone_conf = 1.0
            track.user_fixed = True
            track.decided = True
            track.zone_uncertain = False
            track.conflict = False
            self._reattribute()
            return True

    def user_marked_discard(self, t: float) -> bool:
        """用户记了一条出牌：说明已经发牌了（手牌可能一直识别不到，不能因此永远不记牌）。

        之前就在桌上的东西**不**固定为“开局就有”：手牌识别不到时，桌上的可能是跳转过来的一整条
        牌河，悄悄丢掉比多问几句更糟。它们照常进“待确认”，用户点一下是谁打的（筹码点 ✗）。
        返回是否有变化。
        """
        with self._lock:
            if self._deal_t is not None:
                return False
            self._mark_deal(t, sticky=False)
            self._need_reattribute = False
            self._reattribute()
            return True

    def sync_marks(self, marks: Sequence[Sequence[Any]]) -> bool:
        """把用户标记的出牌绑到桌上对应的牌：``marks`` 每项是 ``(标记 id, 玩家, 牌名, 时间)``。

        标记是轮转的锚点：一张牌一旦绑定了标记，它“是谁打的”以标记为准，后面的牌按轮转重推；
        同一张牌记牌时只算一次（标记和自动识别不重复计）。标记被删除后自动解绑、恢复自动判定，
        不需要用户再纠正一遍。每条标记认领“牌名相同、上桌时间离标记时间最近”的那张还没被认领的牌。
        返回是否有变化。
        """
        with self._lock:
            rows = [
                (str(m[0]), str(m[1]), str(m[2] or ""), float(m[3]))
                for m in (marks or ())
                if m and str(m[1]) in self.turn_order and str(m[2] or "")
            ]
            keys = {r[0] for r in rows}
            history = self._chain()   # “开局就有”的东西（筹码堆）不会被标记认领成一张出牌
            changed = False
            for tr in history:
                if tr.zone_source == "mark" and tr.mark_key not in keys:
                    tr.mark_key, tr.zone_source, tr.decided = None, "det", False
                    tr.conflict = False
                    if tr.label_source == "mark":
                        tr.label, tr.label_source = None, ""
                    changed = True
            taken = {tr.mark_key for tr in history if tr.zone_source == "mark"}
            for key, player, tile, t in sorted(rows, key=lambda r: r[3]):
                if key in taken:
                    continue
                cands = [
                    tr for tr in history
                    if tr.confirmed and tr.zone_source != "mark"
                    and (not tr.user_fixed or tr.zone == player)
                    and (
                        (tr.label == tile and abs(float(tr.first_t) - t) <= self.mark_window)
                        or (tr.label is None and not tr.user_fixed and abs(float(tr.first_t) - t) <= 3.0)
                    )
                ]
                if not cands:
                    continue
                tr = min(cands, key=lambda x: (abs(float(x.first_t) - t), x.seq))
                tr.zone, tr.zone_source, tr.mark_key = player, "mark", key
                tr.zone_conf = 1.0
                if tr.label is None:
                    tr.label, tr.label_source = tile, "mark"
                tr.decided, tr.zone_uncertain, tr.conflict, tr.collision = True, False, False, False
                taken.add(key)
                changed = True
            if changed:
                self._reattribute()
            return changed

    def revert(self, fix_id: Optional[int] = None) -> int:
        """撤销用户确认（按学习库记录 id；None 表示全部），这些牌恢复为自动识别。返回条数。"""
        with self._lock:
            n = 0
            for tr in self._tracks.values():
                if not tr.user_fixed or (fix_id is not None and tr.fix_id != int(fix_id)):
                    continue
                tr.user_fixed = False
                tr.fix_id = None
                if tr.hidden:
                    tr.hidden = False
                    tr.hidden_by = ""
                if tr.label_source in ("user", "memory"):
                    tr.label = None
                    tr.label_source = ""
                if tr.zone_source == "user":
                    tr.zone = ""
                    tr.zone_source = "det"
                    tr.decided = False
                n += 1
            if fix_id is not None:
                self._used_fix_ids.discard(int(fix_id))
            if n:
                self._reattribute()
            return n

    def reset(self) -> None:
        with self._lock:
            self._reset()
            self._last_t = None

    def get(self, track_id: int) -> Optional[TileTrack]:
        with self._lock:
            return self._tracks.get(int(track_id))

    def summary(self) -> dict[str, Any]:
        """给 HUD 的概览：各状态的张数、轮转进度、最近的自动纠正。"""
        with self._lock:
            rows = [self._row(tr) for tr in sorted(self._live(), key=lambda tr: tr.seq)]
            placed = [r for r in rows if r["confirmed"] and not r["tentative"] and not r["occluded"]]
            last = None
            if self._last_discard_id is not None:
                tr = self._tracks.get(self._last_discard_id)
                if tr is not None:
                    last = {
                        "player": tr.zone, "tile": tr.label or self._top(tr)[0] or "?",
                        "t": tr.first_t, "source": tr.zone_source, "certain": not tr.zone_uncertain,
                    }
            return {
                "tracks": sum(1 for r in rows if not r["tentative"]),
                "locked": sum(1 for r in rows if r["locked"] and not r["tentative"]),
                "uncertain": sum(1 for r in rows if not r["locked"] and not r["tentative"] and not r["occluded"]),
                "tentative": sum(1 for r in rows if r["tentative"]),
                "occluded": sum(1 for r in rows if r["occluded"]),
                "conflict": sum(1 for r in rows if r["conflict"]),
                "fix_seq": len(self.fixes),
                "fixes": [dict(f) for f in self.fixes[-4:]],
                # 吃/碰/杠后下一张由吃碰的人出（_next_override）；否则按逆时针轮到上一位的下家
                "next_player": self._next_override or self._next_of(self._last_player),
                "last_player": self._last_player,
                "turn_certain": bool(self._turn_certain),
                "pending_claim": bool(self._claim),
                "pending_decision": sum(1 for tr in self._chain() if not tr.decided),
                "chain_broken": self._chain_broken_t is not None,
                "last_placed": last,
                "hand_seen": bool(self._hand_seen),
                "deal_seen": self._deal_t is not None,
                "deal_t": self._deal_t,
                "predeal_sticky": self.predeal_sticky,
                "predeal": sum(1 for r in rows if r["predeal"] and not r["tentative"]),
                "hidden_restored": sum(1 for tr in self._tracks.values() if tr.hidden and tr.hidden_by == "memory"),
                "auto_ignored": len(self.auto_ignores),
                "auto_ignores": [dict(x) for x in self.auto_ignores[-4:]],
                "melds": [dict(m) for m in self.melds[-6:]],
                "meld_count": len(self.melds),
                "moved": sum(1 for r in rows if r.get("moved") and not r["tentative"]),
                "collision": sum(1 for r in rows if r.get("collision") and not r["tentative"]),
                "moving": sum(1 for r in rows if r.get("moving") and not r["tentative"]),
                "pending_association": sum(1 for r in rows if r.get("pending_association")),
                "owner_unknown": sum(1 for r in rows if r.get("owner_unknown") and not r["tentative"]),
                "events_bound": sum(1 for tr in self._tracks.values() if tr.event_frozen),
                "transfers": [dict(x) for x in self.transfers[-4:]],
            }


# ---------------------------------------------------------------------------
# 本家手牌稳定器
# ---------------------------------------------------------------------------

class HandStabilizer:
    """让本家手牌不闪烁，并从手牌增减得出“我打了什么”。

    - 变长（摸牌）立即采用：多看到一张牌只可能是遮挡解除；
    - 变短或换牌需要连续两帧一致才采用：单帧的少牌/换牌多半是手指遮挡或一帧误识别；
    - “打出一张 + 摸进一张”夹在一帧里时（14→13→14），按链式变化一次确认，算作打出了一张；
    - 只有在手牌已经稳定过之后出现的 **净少 1 张** 或 **1 换 1** 才算一次出牌（``discard``）：
      拿牌、理牌、手牌识别抖动时手牌每帧都在变，那些变化不是出牌。
    """

    def __init__(self, empty_after: int = 8, stable_min: int = 2, min_hand: int = 10) -> None:
        self.empty_after = int(empty_after)
        self.stable_min = int(stable_min)     # 变化之前手牌至少要连续稳定几帧
        self.min_hand = int(min_hand)         # 手牌至少要有这么多张才相信“少了一张”是出牌
        self._lock = threading.RLock()
        self.current: list[str] = []
        self._pending: Optional[list[str]] = None
        self._empty = 0
        self._stable = 0

    def reset(self, tiles: Optional[Sequence[str]] = None) -> None:
        """清空或以一组牌为起点（用户手动纠正手牌后从这里继续跟）。"""
        with self._lock:
            self.current = [str(x) for x in (tiles or [])]
            self._pending = None
            self._empty = 0
            self._stable = 0

    def _result(
        self, held: bool, removed: Sequence[str] = (), added: Sequence[str] = (), discard: Optional[str] = None,
    ) -> dict[str, Any]:
        return {
            "tiles": list(self.current), "held": bool(held),
            "removed": list(removed), "added": list(added),
            "discard": discard,
            "changed": bool(removed or added),
        }

    def _accept(self, tiles: Sequence[str], stable_before: int) -> dict[str, Any]:
        old = Counter(self.current)
        new = Counter(tiles)
        removed = sorted((old - new).elements())
        added = sorted((new - old).elements())
        size_before = len(self.current)
        self.current = [str(x) for x in tiles]
        self._pending = None
        self._stable = 0
        discard = None
        net = len(tiles) - size_before
        one_swap = net == 0 and len(removed) == 1 and len(added) == 1      # 打出一张 + 摸进一张
        one_less = net == -1 and len(removed) == 1 and not added           # 打出一张，还没摸
        if (one_swap or one_less) and stable_before >= self.stable_min and size_before >= self.min_hand:
            discard = removed[0]
        return self._result(False, removed, added, discard)

    def update(self, t: float, tiles: Sequence[str], *, observe: bool = True) -> dict[str, Any]:
        """喂入一帧识别出的手牌，返回稳定后的手牌与相对上一稳定状态的变化。

        ``discard``：这一帧确认“我打出了一张牌”时是那张牌的牌名；其它变化为 None。
        ``observe=False``：手牌已锁定、这一帧跳过手牌识别（skip_hand），回填的是锁定手牌而不是
        新观测——只维持“稳定”计数，绝不能清掉已观测到的待确认变化（否则下一次复核永远凑不齐
        “连续两帧一致”，``discard`` 永远不触发）。
        """
        tiles = [str(x) for x in (tiles or [])]
        with self._lock:
            if not observe:
                if self.current:
                    self._stable += 1
                return self._result(bool(self.current))
            if not tiles:
                self._empty += 1
                self._stable = 0
                if self.current and self._empty >= self.empty_after:
                    removed = list(self.current)
                    self.current = []
                    self._pending = None
                    return self._result(False, removed, [])
                return self._result(bool(self.current))
            self._empty = 0
            stable_before = self._stable
            if not self.current:
                return self._accept(tiles, stable_before=0)
            if tiles == self.current:
                self._pending = None
                self._stable += 1
                return self._result(False)
            if len(tiles) > len(self.current):
                return self._accept(tiles, stable_before)
            if self._pending == tiles:
                return self._accept(tiles, stable_before)
            pending = self._pending
            if pending is not None and len(tiles) == len(pending) + 1 and not (Counter(pending) - Counter(tiles)):
                return self._accept(tiles, stable_before)
            self._pending = tiles
            return self._result(True)


# ---------------------------------------------------------------------------
# 本家手牌锁定（认准一次就锁定，之后按事件更新）
# ---------------------------------------------------------------------------

class HandLock:
    """本家手牌“认一次就锁定”，不再逐帧重新识别。

    用户要求：自己的牌不用实时识别，无大范围遮挡、清晰的时候识别一次即可；之后按事件更新：
    出一张减一张、摸一张加一张（不知道摸到什么先记 ``?``）、吃/碰/杠把相应牌移到副露。

    锁定条件（避免把遮挡/抖动时的残缺手牌锁死）：
    - 一帧里至少认到 ``min_tiles`` 张（默认 10 张；副露后手牌变少时可调用 ``reset`` 直接锁定）；
    - 平均置信度 ≥ ``min_conf``（默认 0.55），且单张置信度不能太低（≥0.20）；
    - 连续 ``lock_frames`` 帧（默认 2 帧）识别结果完全一致（忽略顺序）。
    """

    def __init__(
        self, lock_frames: int = 2, min_tiles: int = 10, min_conf: float = 0.55,
        recheck_frames: int = 3, recheck_conf: float = 0.60, recheck_min_conf: float = 0.18,
    ) -> None:
        self.lock_frames = int(lock_frames)
        self.min_tiles = int(min_tiles)
        self.min_conf = float(min_conf)
        # 锁定后不是永远不看手牌：如果连续几帧都清晰稳定地看到“另一组”手牌（张数不同，
        # 或至少两张牌不同），允许重新锁定——否则一旦在残缺帧（如只认出 10 张）上锁死，
        # 后面再清晰也不会恢复。
        self.recheck_frames = max(1, int(recheck_frames))
        self.recheck_conf = float(recheck_conf)
        self.recheck_min_conf = float(recheck_min_conf)
        self._lock = threading.RLock()
        self.locked = False
        self.tiles: list[str] = []
        self.locked_t: Optional[float] = None
        self.lock_conf = 0.0
        self.melds: list[dict[str, Any]] = []
        self.warnings: list[str] = []
        self._pending: Optional[list[str]] = None
        self._streak = 0
        self._ignored_frames = 0
        self._recheck_key: Optional[tuple[str, ...]] = None
        self._recheck_streak = 0

    def reset(
        self, tiles: Optional[Sequence[str]] = None, *, locked: Optional[bool] = None,
        locked_t: Optional[float] = None,
    ) -> None:
        """清空；或直接以一组牌为起点（用户手动纠正 / 回放保存的手牌）。"""
        with self._lock:
            clean = [str(x) for x in (tiles or []) if str(x or "").strip()]
            if clean:
                self.tiles = clean
                self.locked = True if locked is None else bool(locked)
                self.lock_conf = 1.0
                self.locked_t = None if locked_t is None else float(locked_t)
            else:
                self.tiles = []
                self.locked = False
                self.lock_conf = 0.0
                self.locked_t = None
                self.melds = []
            self.warnings = []
            self._pending = None
            self._streak = 0
            self._ignored_frames = 0
            self._recheck_key = None
            self._recheck_streak = 0

    def _locked_result(self, just_locked: bool = False, relocked: bool = False) -> dict[str, Any]:
        return {
            "locked": True, "just_locked": bool(just_locked), "relocked": bool(relocked),
            "tiles": list(self.tiles), "conf": self.lock_conf, "locked_t": self.locked_t,
            "warnings": list(self.warnings),
        }

    @staticmethod
    def _contradicts(locked: Sequence[str], observed: Sequence[str]) -> bool:
        """新手牌是否足以推翻锁定手牌：张数不同，或至少一张牌不同。

        Step 5B-R4：原来是“至少两张不同”（怕单帧认错），但“锁定牌里 1 张错、观测里换成
        1 张对”的 1换1 差异集合差恰好=1，永远触发不了重锁——实拍 7筒 被跨牌框错认成
        发财后，连续 4 帧正确观测也救不回锁定。单帧误翻的保护交给 recheck_frames
        （连续 3 帧同一组新牌才重锁），不在这里加门槛。"""
        if len(locked) != len(observed):
            return True
        diff = Counter(locked) - Counter(observed)
        return sum(diff.values()) >= 1

    def update(
        self, t: float, rows: Optional[Sequence[Mapping[str, Any]]], *, allow_relock: bool = True,
    ) -> dict[str, Any]:
        """喂入一帧手牌识别行；未锁定时尝试锁定，锁定后忽略逐帧噪声（连续稳定矛盾时重锁）。

        ``rows=None``：本帧没有新手牌观测（例如实时链路跳过手牌识别的 ``skip_hand`` 帧）——
        直接保持当前锁定/待确认状态返回，不改动 ``_streak``/``_recheck_streak``。
        （注：锁定态下传空列表 ``[]`` 原本就不清重锁计数；``None`` 的额外作用是未锁定态也不清
        ``_pending/_streak``，同时让调用方"无观测"的意图更明确。）
        """
        with self._lock:
            if rows is None:
                return self._locked_result() if self.locked else {
                    "locked": False, "just_locked": False, "tiles": list(self.tiles), "conf": 0.0,
                    "locked_t": self.locked_t, "warnings": list(self.warnings),
                }
            clean_rows = [
                r for r in (rows or ())
                if isinstance(r, Mapping) and str(r.get("tile") or "").strip()
                and str(r.get("tile")) != "?"
            ]
            tiles = [str(r["tile"]) for r in clean_rows]
            confs = [float(r.get("conf") or 0.0) for r in clean_rows]
            avg = sum(confs) / len(confs) if confs else 0.0
            if self.locked:
                self._ignored_frames += 1
                if allow_relock and clean_rows:
                    # 重锁的张数门槛随锁定张数自适应：副露后手牌只有 7~10 张时，若仍要求 >=10 张
                    # 就永远不可能重锁。取 min(min_tiles, 锁定张数的60%)，下限 6 张。
                    min_n = max(6, min(self.min_tiles, int(round(len(self.tiles) * 0.6))))
                    clear = (
                        len(tiles) >= min_n
                        and avg >= max(self.min_conf, self.recheck_conf)
                        and min(confs) >= self.recheck_min_conf
                    )
                    if clear and self._contradicts(self.tiles, tiles):
                        key = tuple(sorted(tiles))
                        if self._recheck_key == key:
                            self._recheck_streak += 1
                        else:
                            self._recheck_key, self._recheck_streak = key, 1
                        if self._recheck_streak >= self.recheck_frames:
                            self.tiles = tiles
                            self.locked_t = float(t)
                            self.lock_conf = round(avg, 3)
                            self._recheck_key = None
                            self._recheck_streak = 0
                            self._pending, self._streak = None, 0
                            return self._locked_result(just_locked=True, relocked=True)
                    else:
                        self._recheck_key = None
                        self._recheck_streak = 0
                return self._locked_result()
            if not clean_rows:
                self._pending, self._streak = None, 0
                return {"locked": False, "just_locked": False, "tiles": [], "conf": 0.0,
                        "locked_t": None, "warnings": list(self.warnings)}
            clear = (
                len(tiles) >= self.min_tiles and avg >= self.min_conf and min(confs) >= 0.20
            )
            if not clear:
                self._pending, self._streak = None, 0
                return {"locked": False, "just_locked": False, "tiles": [], "conf": round(avg, 3),
                        "locked_t": None, "warnings": list(self.warnings)}
            key = sorted(tiles)
            if self._pending == key:
                self._streak += 1
            else:
                self._pending, self._streak = key, 1
            if self._streak >= self.lock_frames:
                self.locked = True
                self.tiles = tiles
                self.locked_t = float(t)
                self.lock_conf = round(avg, 3)
                self._pending, self._streak = None, 0
                self._ignored_frames = 0
                self._recheck_key, self._recheck_streak = None, 0
                return self._locked_result(just_locked=True)
            return {"locked": False, "just_locked": False, "tiles": [], "conf": round(avg, 3),
                    "locked_t": None, "warnings": list(self.warnings)}

    def apply_discard(self, t: float, tile: Optional[str]) -> bool:
        """本家打出一张：从锁定手牌里减掉一张（找不到时记一条提醒，不乱删）。"""
        with self._lock:
            if not self.locked or not tile:
                return False
            if tile in self.tiles:
                self.tiles.remove(tile)
                return True
            self.warnings.append(f"t={float(t):.1f}s 记我打出 {tile}，但锁定手牌里没有这张（可能手牌识别有误）")
            self.warnings = self.warnings[-10:]
            return False

    def apply_draw(self, t: float, tile: str = "?") -> bool:
        """本家摸牌：手牌加一张；不知道摸到什么时先记 ``?``。"""
        with self._lock:
            if not self.locked:
                return False
            self.tiles.append(str(tile or "?"))
            return True

    def apply_meld(
        self, t: float, action: str, tiles: Sequence[str], from_player: str = "",
    ) -> dict[str, Any]:
        """本家吃/碰/杠：把相应数量的牌从锁定手牌移到副露。返回 ``{"removed": [...], "missing": [...]}``。"""
        with self._lock:
            result: dict[str, Any] = {"removed": [], "missing": []}
            if not self.locked:
                return result
            need = {
                "chi": 2, "peng": 2, "ming_gang": 3, "an_gang": 4, "bu_gang": 1, "gang": 4,
            }.get(str(action), 2)
            counts = Counter(str(x) for x in (tiles or []) if str(x or "").strip())
            removed: list[str] = []
            missing: list[str] = []
            for tile, count in counts.items():
                take = min(count, need - len(removed))
                for _ in range(take):
                    if tile in self.tiles:
                        self.tiles.remove(tile)
                        removed.append(tile)
                    else:
                        missing.append(tile)
                if len(removed) >= need:
                    break
            self.melds.append({
                "t": round(float(t), 3), "action": str(action), "tiles": [str(x) for x in (tiles or [])],
                "from_player": str(from_player or ""),
            })
            result["removed"], result["missing"] = removed, missing
            if missing:
                self.warnings.append(
                    f"t={float(t):.1f}s 记本家{action}，但锁定手牌里缺少：{' '.join(missing)}"
                )
                self.warnings = self.warnings[-10:]
            return result

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "locked": self.locked, "tiles": list(self.tiles), "locked_t": self.locked_t,
                "conf": self.lock_conf, "melds": [dict(m) for m in self.melds],
                "warnings": list(self.warnings[-4:]),
            }
