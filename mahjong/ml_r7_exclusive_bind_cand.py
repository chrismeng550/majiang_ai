# -*- coding: utf-8 -*-
"""ML R7 候选：关联层「一框一轨迹独占 + 双身份抑制」（纯函数/默认不接入生产）。

设计要点（针对 R5 取证）：
- 相邻真牌框天然重叠（IoU 0.3~0.6，中心距约 1.0 张牌），因此**绝不以重叠度单独判同一物理牌**；
  只以「按牌宽归一的中心距」+「证据强度」组合判定。
- 弱方被置 pending_association 后，只有其框被强方当前位置/短时轨迹覆盖才允许抑制；
  强方移开且弱方仍有独立观测时必须释放（不能永久吃掉相邻真牌）。
- 本模块无副作用、不依赖 ONNX/生产全局状态；不修改任何已跟踪文件。
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

DEFAULT_CFG: dict[str, float] = {
    "cover_tiles": 0.35,          # 弱方中心到强方当前/短时轨迹的最大归一距离（判同一物理牌）
    "cover_current_tiles": 0.55,  # 弱方中心到强方当前位置的最大归一距离（防吃掉刚移开的牌）
    "release_tiles": 0.55,        # 强方离弱方超过该距离即可开始释放判断
    "weak_obs_tiles": 0.45,       # 弱方独立观测的邻域半径
    "min_margin": 0.08,           # 强/弱证据分最小差
    "label_conf": 0.70,           # 高置信异名证据阈值（异名不并）
    "release_min_hits": 1,        # 释放所需独立观测条数
}

# 原因码
REASON_NO_BOX = "NO_BOX"
REASON_ADJACENT_TILE_KEEP = "ADJACENT_TILE_KEEP"
REASON_WEAK_NOT_COVERED = "WEAK_NOT_COVERED"
REASON_DIFFERENT_LABEL_NO_BIND = "DIFFERENT_LABEL_NO_BIND"
REASON_INSUFFICIENT_MARGIN = "INSUFFICIENT_EVIDENCE_MARGIN"
REASON_SUPPRESS_COVERED_WEAK = "SUPPRESS_COVERED_WEAK"
RELEASE_STRONG_GONE = "STRONG_GONE"
RELEASE_STRONG_MOVED_AWAY_WITH_WEAK_OBS = "STRONG_MOVED_AWAY_WITH_WEAK_OBS"
RELEASE_WEAK_STILL_COVERED = "WEAK_STILL_COVERED"
RELEASE_WEAK_NO_INDEPENDENT_OBS = "WEAK_NO_INDEPENDENT_OBS"


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def box_center(box: Any) -> Optional[tuple[float, float]]:
    if not box or len(box) < 4:
        return None
    try:
        x0, y0, x1, y1 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    if x1 < x0 or y1 < y0:
        return None
    return ((x0 + x1) * 0.5, (y0 + y1) * 0.5)


def box_width(box: Any) -> float:
    if not box or len(box) < 4:
        return 0.0
    try:
        return max(1.0, abs(float(box[2]) - float(box[0])))
    except (TypeError, ValueError):
        return 0.0


def norm_center_dist(box_a: Any, box_b: Any, tile_width: float) -> float:
    """按牌宽归一的中心距；无效框或非法牌宽返回 +inf。"""
    ca, cb = box_center(box_a), box_center(box_b)
    tw = float(tile_width or 0.0)
    if ca is None or cb is None or tw <= 0.0:
        return float("inf")
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / tw


def box_iou(a: Any, b: Any) -> float:
    ca, cb = box_center(a), box_center(b)
    if ca is None or cb is None:
        return 0.0
    try:
        ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
        bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    except (TypeError, ValueError):
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def snapshot(obj: Any) -> dict[str, Any]:
    """把 TileTrack（或 dict）转成纯可观测字段字典，不携带状态机引用。"""
    votes = _get(obj, "votes", None) or {}
    if isinstance(votes, Mapping):
        v_items = [(str(k), float(v)) for k, v in votes.items() if v is not None]
    else:
        v_items = []
    v_items.sort(key=lambda kv: -kv[1])
    recent = _get(obj, "recent_boxes", None) or []
    return {
        "track_id": _get(obj, "track_id", None),
        "seq": _get(obj, "seq", None),
        "box": list(_get(obj, "box", None)) if _get(obj, "box", None) is not None else None,
        "recent_boxes": [list(b) for b in recent if b and len(b) >= 4],
        "tile": str(_get(obj, "tile", None) or _get(obj, "label", None) or ""),
        "det_tile": str(_get(obj, "det_tile", None) or ""),
        "cls_tile": str(_get(obj, "cls_tile", None) or ""),
        "cls_conf": float(_get(obj, "cls_conf", None) or 0.0),
        "det_conf": float(_get(obj, "det_conf", None) or _get(obj, "conf", None) or 0.0),
        "hits": int(_get(obj, "hits", None) or 0),
        "misses": int(_get(obj, "misses", None) or 0),
        "settled": bool(_get(obj, "settled", False)),
        "collision": bool(_get(obj, "collision", False)),
        "confirmed": bool(_get(obj, "confirmed", False)),
        "user_fixed": bool(_get(obj, "user_fixed", False)),
        "event_frozen": bool(_get(obj, "event_frozen", False)),
        "mark_key": _get(obj, "mark_key", None),
        "pending_association": bool(_get(obj, "pending_association", False)),
        "removed": bool(_get(obj, "removed", False)),
        "live": bool(_get(obj, "live", True)),
        "first_t": float(_get(obj, "first_t", None) or 0.0),
        "last_t": float(_get(obj, "last_t", None) or 0.0),
        "votes": v_items,
    }


def evidence_strength(st: Mapping[str, Any]) -> float:
    """证据强度：用户/事件保护 > 已确认+多帧稳定 > 分类置信；碰撞/未关联/漏检扣分。"""
    score = 0.0
    if st.get("user_fixed") or st.get("mark_key") is not None:
        score += 5.0
    if st.get("event_frozen"):
        score += 3.0
    if st.get("confirmed"):
        score += 1.5
    score += min(int(st.get("hits") or 0), 12) * 0.08
    score -= min(int(st.get("misses") or 0), 8) * 0.06
    if st.get("settled"):
        score += 0.35
    if st.get("collision"):
        score -= 0.25
    if st.get("pending_association"):
        score -= 0.40
    score += min(float(st.get("cls_conf") or 0.0), 1.0) * 0.80
    score += min(float(st.get("det_conf") or 0.0), 1.0) * 0.40
    votes = st.get("votes") or []
    margin = (votes[0][1] - (votes[1][1] if len(votes) > 1 else 0.0)) if votes else 0.0
    score += min(max(margin, 0.0), 1.0) * 0.20
    return round(score, 4)


def _tie_key(st: Mapping[str, Any]) -> tuple[float, float]:
    seq = st.get("seq")
    tid = st.get("track_id")
    return (float(seq) if seq is not None else 1e9, float(tid) if tid is not None else 1e9)


def _stronger(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any], float, float]:
    sa, sb = evidence_strength(a), evidence_strength(b)
    if sa > sb or (sa == sb and _tie_key(a) <= _tie_key(b)):
        return a, b, sa, sb
    return b, a, sb, sa


def _label_of(st: Mapping[str, Any]) -> str:
    return str(st.get("cls_tile") or st.get("tile") or st.get("det_tile") or "")


def _label_conf_of(st: Mapping[str, Any]) -> float:
    return max(float(st.get("cls_conf") or 0.0), float(st.get("det_conf") or 0.0))


@dataclass(frozen=True)
class ExclusiveDecision:
    keep_track_id: Any
    weak_track_id: Any
    suppress_weak: bool
    reason: str
    dist_tiles: float
    strong_score: float
    weak_score: float
    covered: bool


def exclusive_bind_decision(
    a: Any,
    b: Any,
    det: Any = None,
    tile_width: float = 113.0,
    cfg: Optional[Mapping[str, float]] = None,
) -> ExclusiveDecision:
    """判断两条轨迹是否同一物理牌的双身份：是则保留强方、弱方置 pending_association。

    判据 = 归一中距 + 证据强度 + 覆盖条件；相邻真牌（中心距 ≥0.55 张牌）不抑制。
    """
    c = dict(DEFAULT_CFG)
    if cfg:
        c.update(cfg)
    sa, sb = snapshot(a), snapshot(b)
    strong, weak, ss, ws = _stronger(sa, sb)
    d = norm_center_dist(sa["box"], sb["box"], tile_width)
    base = ExclusiveDecision(
        keep_track_id=strong["track_id"], weak_track_id=weak["track_id"],
        suppress_weak=False, reason=REASON_NO_BOX,
        dist_tiles=round(d, 4), strong_score=ss, weak_score=ws, covered=False,
    )
    if sa["box"] is None or sb["box"] is None or not math.isfinite(d):
        return base
    # 相邻真牌：中心距超过覆盖门限，无论 IoU 多大都不并（IoU 0.3~0.6 是相邻牌常态）
    if d > float(c["cover_current_tiles"]):
        return ExclusiveDecision(**{**base.__dict__, "reason": REASON_ADJACENT_TILE_KEEP})
    # 双方都有高置信且不同的牌名 → 两张不同的牌，禁止并掉
    la, lb = _label_of(strong), _label_of(weak)
    if (la and lb and la != lb
            and _label_conf_of(strong) >= float(c["label_conf"])
            and _label_conf_of(weak) >= float(c["label_conf"])):
        return ExclusiveDecision(**{**base.__dict__, "reason": REASON_DIFFERENT_LABEL_NO_BIND})
    if ss - ws < float(c["min_margin"]):
        return ExclusiveDecision(**{**base.__dict__, "reason": REASON_INSUFFICIENT_MARGIN})
    # 覆盖条件：弱方中心必须落在强方当前位置或短时轨迹的 cover_tiles 内，
    # 且离强方当前位置不超过 cover_current_tiles（弱方没被强方甩开）。
    strong_path = [strong["box"]] + list(strong["recent_boxes"])
    min_path_d = min(norm_center_dist(weak["box"], b, tile_width) for b in strong_path)
    cur_d = norm_center_dist(weak["box"], strong["box"], tile_width)
    covered = min_path_d <= float(c["cover_tiles"]) and cur_d <= float(c["cover_current_tiles"])
    if not covered:
        return ExclusiveDecision(**{**base.__dict__, "reason": REASON_WEAK_NOT_COVERED})
    # 若给了候选检测：它必须同样落在强方当前位置附近，避免把独立新牌当成重复框抑制掉
    if det is not None:
        det_box = det.get("box") if isinstance(det, Mapping) else _get(det, "box", None)
        if det_box is not None and norm_center_dist(det_box, strong["box"], tile_width) > float(c["cover_current_tiles"]):
            return ExclusiveDecision(**{**base.__dict__, "reason": REASON_WEAK_NOT_COVERED})
    return ExclusiveDecision(**{**base.__dict__, "suppress_weak": True,
                                "covered": True, "reason": REASON_SUPPRESS_COVERED_WEAK})


@dataclass(frozen=True)
class DetGateDecision:
    suppress_det: bool
    reason: str
    dist_tiles: float
    strong_score: float
    det_conf: float


def pre_det_decision(
    strong: Any,
    det: Any,
    tile_width: float = 113.0,
    cfg: Optional[Mapping[str, float]] = None,
) -> DetGateDecision:
    """关联前门控：候选检测被强轨迹当前位置覆盖时，判为重复框并置 pending_association。

    与 `exclusive_bind_decision` 共用「归一中距 + 证据强度」，但只作用于「已有强轨迹 + 新检测」，
    用于阻止被强轨迹覆盖的重复检测被别的轨迹认领或另建新轨迹（spawned_new_track / taken_by_other_track）。
    """
    c = dict(DEFAULT_CFG)
    if cfg:
        c.update(cfg)
    st = snapshot(strong)
    dbox = det.get("box") if isinstance(det, Mapping) else _get(det, "box", None)
    d = norm_center_dist(st["box"], dbox, tile_width)
    dd = DetGateDecision(False, REASON_NO_BOX, round(d, 4), evidence_strength(st),
                         float(det.get("conf") or 0.0) if isinstance(det, Mapping) else float(_get(det, "conf", None) or 0.0))
    if st["box"] is None or dbox is None or not math.isfinite(d):
        return dd
    if d > float(c["cover_tiles"]):
        return DetGateDecision(**{**dd.__dict__, "reason": REASON_ADJACENT_TILE_KEEP})
    # 强轨迹必须本身有足够证据（已确认/用户保护/高置信），否则不抑制新检测
    if evidence_strength(st) < 1.0:
        return DetGateDecision(**{**dd.__dict__, "reason": REASON_INSUFFICIENT_MARGIN})
    d_tile = str(det.get("tile") or det.get("cls_tile") or "") if isinstance(det, Mapping) else str(_get(det, "tile", None) or "")
    d_conf = float(det.get("cls_conf") or det.get("conf") or 0.0) if isinstance(det, Mapping) else float(_get(det, "cls_conf", None) or _get(det, "conf", None) or 0.0)
    st_label = _label_of(st)
    if d_tile and st_label and d_tile != st_label and d_conf >= float(c["label_conf"]) and _label_conf_of(st) >= float(c["label_conf"]):
        return DetGateDecision(**{**dd.__dict__, "reason": REASON_DIFFERENT_LABEL_NO_BIND})
    return DetGateDecision(**{**dd.__dict__, "suppress_det": True, "reason": REASON_SUPPRESS_COVERED_WEAK})


@dataclass(frozen=True)
class ReleaseDecision:
    release: bool
    reason: str
    dist_tiles: float
    independent_obs: int


def should_release(
    weak: Any,
    strong: Any,
    dets: Sequence[Any],
    tile_width: float = 113.0,
    cfg: Optional[Mapping[str, float]] = None,
) -> ReleaseDecision:
    """被抑制弱方是否满足释放条件：强方移开/消失 + 弱方仍有独立观测。"""
    c = dict(DEFAULT_CFG)
    if cfg:
        c.update(cfg)
    ws = snapshot(weak)
    if strong is None:
        return ReleaseDecision(True, RELEASE_STRONG_GONE, float("inf"), 0)
    ss = snapshot(strong)
    d = norm_center_dist(ws["box"], ss["box"], tile_width)
    indep = 0
    if ws["box"] is not None:
        for det in dets or ():
            db = det.get("box") if isinstance(det, Mapping) else _get(det, "box", None)
            if db is None:
                continue
            dw = norm_center_dist(db, ws["box"], tile_width)
            ds = norm_center_dist(db, ss["box"], tile_width)
            if dw <= float(c["weak_obs_tiles"]) and ds > float(c["cover_tiles"]):
                indep += 1
    if d > float(c["release_tiles"]):
        if indep >= int(c["release_min_hits"]):
            return ReleaseDecision(True, RELEASE_STRONG_MOVED_AWAY_WITH_WEAK_OBS, round(d, 4), indep)
        return ReleaseDecision(False, RELEASE_WEAK_NO_INDEPENDENT_OBS, round(d, 4), indep)
    return ReleaseDecision(False, RELEASE_WEAK_STILL_COVERED, round(d, 4), indep)


@dataclass
class FrameAction:
    track_id: Any
    action: str          # "suppress" / "release"
    reason: str
    strong_track_id: Any = None
    dist_tiles: float = float("inf")


@dataclass
class ExclusiveBindState:
    """逐帧状态机（仅存抑制关系与统计，不持有生产对象）。"""
    cfg: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CFG))

    def __post_init__(self) -> None:
        merged = dict(DEFAULT_CFG)
        merged.update(self.cfg or {})
        self.cfg = merged
    suppressed: dict[Any, dict[str, Any]] = field(default_factory=dict)
    reason_counts: Counter = field(default_factory=Counter)
    suppress_events: int = 0
    release_events: int = 0

    def release_frame(
        self,
        tracks: Sequence[Any],
        dets: Sequence[Any] = (),
        tile_width: float = 113.0,
    ) -> list[FrameAction]:
        """只做释放阶段：强方移开/消失且弱方仍有独立观测时释放弱方。"""
        by_id: dict[Any, dict[str, Any]] = {}
        for tr in tracks:
            st = snapshot(tr)
            if st["box"] is not None:
                by_id[st["track_id"]] = st
        actions: list[FrameAction] = []
        for tid in list(self.suppressed.keys()):
            info = self.suppressed[tid]
            weak = by_id.get(tid)
            if weak is None:
                del self.suppressed[tid]
                continue
            strong = by_id.get(info["strong_tid"])
            rd = should_release(weak, strong, dets, tile_width, self.cfg)
            if rd.release:
                del self.suppressed[tid]
                self.release_events += 1
                self.reason_counts[rd.reason] += 1
                actions.append(FrameAction(tid, "release", rd.reason, info["strong_tid"], rd.dist_tiles))
        return actions

    def suppress_frame(
        self,
        tracks: Sequence[Any],
        dets: Sequence[Any] = (),
        tile_width: float = 113.0,
    ) -> list[FrameAction]:
        """只做抑制阶段：在同一物理位置的双身份中保留强方、弱方置 pending_association。"""
        states = [snapshot(tr) for tr in tracks if snapshot(tr)["box"] is not None]
        actions: list[FrameAction] = []
        n = len(states)
        for i in range(n):
            a = states[i]
            for j in range(i + 1, n):
                b = states[j]
                if a["removed"] or b["removed"]:
                    continue
                d = norm_center_dist(a["box"], b["box"], tile_width)
                if d > float(self.cfg["cover_current_tiles"]):
                    continue
                dec = exclusive_bind_decision(a, b, None, tile_width, self.cfg)
                self.reason_counts[dec.reason] += 1
                if dec.suppress_weak and dec.weak_track_id not in self.suppressed:
                    self.suppressed[dec.weak_track_id] = {
                        "strong_tid": dec.keep_track_id,
                        "weak_box": b["box"] if dec.weak_track_id == b["track_id"] else a["box"],
                        "reason": dec.reason,
                    }
                    self.suppress_events += 1
                    actions.append(FrameAction(dec.weak_track_id, "suppress", dec.reason,
                                               dec.keep_track_id, dec.dist_tiles))
        return actions

    def apply_frame(
        self,
        tracks: Sequence[Any],
        dets: Sequence[Any] = (),
        tile_width: float = 113.0,
    ) -> list[FrameAction]:
        """返回本帧要执行的 suppress/release 动作；调用方负责设置 pending_association。"""
        return self.release_frame(tracks, dets, tile_width) + self.suppress_frame(tracks, dets, tile_width)
