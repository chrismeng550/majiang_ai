"""DD 候选（P1.1）：弃牌历史同名去重的「合并资格」策略——纯函数、无副作用、默认不接入生产。

现状（``mahjong/table_memory.py`` 约 4121 行 ``_dedup_history_positions``）：只要两条轨迹**牌名相同**，
中心距 <= ``hist_dup_dist``（0.72 张牌）或 IoU >= ``hist_dup_iou``（0.35）就合并；若其中一条 stale
（``misses >= occlude_after`` 或 ``OCCLUDED``），距离放宽到 1.05 张牌也合并。

问题：牌堆里**两张同时长期活跃、都在画面（misses==0）、hits 很高的同名真牌**（第二张西风/北风）
也会被当成重复轨迹合并掉，位置一抖动又拆开重现 → 漏召回 + 「条目消失又出现」。

本模块把默认规则改成「**时间接续关系才允许合并**」：

1. ``ok_double_box``：极近保护——两条几乎同一框（距离 <= ``double_max_dist_tiles`` 张牌 且 IoU >= ``double_min_iou``），
   并且**几乎同时首次出现**（``|first_t`` 差 <= ``double_first_gap_s`` 秒）→ 判为同一物理牌的同帧/瞬时双框，允许合并；
2. ``ok_successor``：接续合并——一方确实已经不在画面（``OCCLUDED`` / ``misses >= successor_min_misses`` / 已进入 ``_gone``），
   另一方是**更晚**建立且当前仍活跃的轨迹，且距离在放宽窗（``stale_dist``）内 → 允许合并；
3. 其它情况一律不合并，尤其 ``reject_both_active``：**两条都是当前活跃、低漏检的独立轨迹时，
   仅仅靠近不构成合并理由**（这是与生产现状的关键差异）。
   但「都活跃」里要再分一类：若其中一方 ``hits`` 或置信份额低于 ``active_min_hits`` / ``active_min_share``，
   它更像同一物理牌的重复/幽灵轨迹而非第二张真牌 → 仍然合并，原因码 ``ok_low_evidence``。

输入只接受可观测字段的映射（dict），因此可直接单测；判定只依赖几何、时间、计数、置信份额等通用参数，
不依赖任何「时间戳/帧号/坐标 → 牌名」的写死映射。
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

# 与生产一致的默认值（放宽窗 1.05 来自 table_memory.py 里 stale 分支的硬编码）
HIST_DUP_DIST = 0.72
HIST_DUP_IOU = 0.35
STALE_DIST = 1.05
MIN_SCALE_PX = 40.0          # 归一化用的最小框宽，防止退化框把距离放大

STALE_STATES = ("OCCLUDED",)

# 原因码
R_DOUBLE = "ok_double_box"           # 同帧/瞬时双框，极近保护
R_SUCCESSOR = "ok_successor"         # 一方已离场、另一方是后继轨迹
R_LOOSE = "ok_loose_same_box"        # 两条框几乎重合（IoU 极高）
R_LABEL_DIFF = "reject_label_diff"   # 牌名不同
R_BOTH_ACTIVE = "reject_both_active"  # 两条都活跃且证据都强 → 视为两张真牌
R_LOWEVID = "ok_low_evidence"        # 两条都活跃但有一方证据弱 → 仍按重复/幽灵合并
R_FAR = "reject_far"                 # 距离超出任何合并窗
R_NOT_STALE = "reject_not_successor"  # 距离在放宽窗内但双方都不算离场
R_DISABLED = "reject_disabled"       # 关闭去重（对照组）


def _tile_label(c: Mapping[str, Any]) -> str:
    return str(c.get("label") or c.get("tile") or "")


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a[:4])
    bx1, by1, bx2, by2 = (float(v) for v in b[:4])
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area = max(0.0, (ax2 - ax1) * (ay2 - ay1)) + max(0.0, (bx2 - bx1) * (by2 - by1)) - inter
    return inter / area if area > 0 else 0.0


def pair_geometry(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[float, float]:
    """返回 (归一化中心距[张牌], IoU)。归一化方式与生产一致：除以两框平均宽（下限 40px）。"""
    ab, bb = a["box"], b["box"]
    aw = max(1.0, float(ab[2]) - float(ab[0]))
    bw = max(1.0, float(bb[2]) - float(bb[0]))
    scale = max(MIN_SCALE_PX, (aw + bw) / 2.0)
    ac, bc = _center(ab), _center(bb)
    dist = math.hypot(ac[0] - bc[0], ac[1] - bc[1]) / scale
    return dist, box_iou(ab, bb)


def _hits(c: Mapping[str, Any]) -> int:
    try:
        return int(c.get("hits") or 0)
    except (TypeError, ValueError):
        return 0


def _misses(c: Mapping[str, Any]) -> int:
    try:
        return int(c.get("misses") or 0)
    except (TypeError, ValueError):
        return 0


def _is_stale(c: Mapping[str, Any], *, min_misses: int, states: Sequence[str]) -> bool:
    return bool(c.get("gone")) or str(c.get("state") or "") in states or _misses(c) >= min_misses


def merge_allowed(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    *,
    enabled: bool = True,
    hist_dup_dist: float = HIST_DUP_DIST,
    hist_dup_iou: float = HIST_DUP_IOU,
    stale_dist: float = STALE_DIST,
    successor_min_misses: int = 3,
    stale_states: Sequence[str] = STALE_STATES,
    double_max_dist_tiles: float = 0.35,
    double_min_iou: float = 0.60,
    double_first_gap_s: float = 0.6,
    successor_min_gap_s: float = 0.8,
    require_successor_order: bool = True,
    active_min_hits: int = 0,
    active_min_share: float = 0.0,
) -> tuple[bool, str]:
    """两条轨迹是否允许被「同名去重」合并。返回 (是否允许, 原因码)。"""
    if not enabled:
        return False, R_DISABLED

    la, lb = _tile_label(a), _tile_label(b)
    if la and lb and la != lb:
        return False, R_LABEL_DIFF

    dist, iou = pair_geometry(a, b)
    stale_a = _is_stale(a, min_misses=successor_min_misses, states=stale_states)
    stale_b = _is_stale(b, min_misses=successor_min_misses, states=stale_states)

    # 1) 同帧/瞬时双框：几乎同一个框 + 几乎同时首次出现 → 同一物理牌被拆成两条
    first_gap = abs(float(a.get("first_t") or 0.0) - float(b.get("first_t") or 0.0))
    if dist <= double_max_dist_tiles and (iou >= double_min_iou or first_gap <= double_first_gap_s):
        return True, R_DOUBLE
    if iou >= max(0.85, double_min_iou) and dist <= double_max_dist_tiles * 2.0:
        return True, R_LOOSE

    # 2) 接续合并：恰好一方已离场、另一方活跃且更晚建立，才算「后继记录」
    if stale_a != stale_b:
        gone_tr = a if stale_a else b
        live_tr = b if stale_a else a
        try:
            gap = float(live_tr.get("first_t") or 0.0) - float(gone_tr.get("first_t") or 0.0)
        except (TypeError, ValueError):
            gap = float("inf")
        ordered_ok = (not require_successor_order) or gap >= successor_min_gap_s
        if ordered_ok and dist <= stale_dist:
            return True, R_SUCCESSOR
        if dist > stale_dist and iou < hist_dup_iou:
            return False, R_FAR
        return False, R_NOT_STALE

    if stale_a and stale_b:
        # 两条都已离场：只在常规窗内合并（历史牌河里的同位置重复）
        if dist <= hist_dup_dist or iou >= hist_dup_iou:
            return True, R_SUCCESSOR
        return False, R_FAR

    # 3) 两条都活跃：不因靠近就合并
    # 3) 两条都活跃：只有「两条都长期稳定」才当成两张真牌；一方证据弱则仍按重复/幽灵合并
    if dist <= hist_dup_dist or iou >= hist_dup_iou:
        if (min(_hits(a), _hits(b)) >= active_min_hits
                and min(float(a.get("share") or 0.0), float(b.get("share") or 0.0)) >= active_min_share):
            return False, R_BOTH_ACTIVE
        return True, R_LOWEVID
    return False, R_FAR


def rank_key(
    c: Mapping[str, Any],
    *,
    stale_states: Sequence[str] = STALE_STATES,
) -> tuple:
    """保留优先级，复刻生产 ``_rank``：用户确认 > 在画面 > 非碰撞 > ACTIVE > 置信份额 > 上桌早。"""
    protected = bool(c.get("user_fixed") or c.get("mark_key") is not None or c.get("event_frozen"))
    visible = _misses(c) == 0 and str(c.get("state") or "") not in stale_states
    active = str(c.get("state") or "") == "ACTIVE" and not c.get("moving")
    return (
        1 if protected else 0,
        1 if visible else 0,
        0 if c.get("collision") else 1,
        1 if active else 0,
        round(float(c.get("share") or 0.0), 4),
        -int(c.get("seq") or 0),
    )


def dedup_by_policy(
    items: Sequence[Mapping[str, Any]],
    *,
    enabled: bool = True,
    **params: Any,
) -> tuple[list[Mapping[str, Any]], list[dict[str, Any]]]:
    """按新资格做同名去重。返回 (保留项, 被合并掉的记录[{track_id, kept_by, dist, iou, reason}])。

    ``enabled=False`` 时行为等价于关掉 ``hist_dedup``（全保留），供直通对照使用。
    """
    if len(items) < 2:
        return list(items), []
    ordered = sorted(items, key=lambda c: rank_key(c), reverse=True)
    kept: list[Mapping[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for tr in ordered:
        hit = None
        for k in kept:
            ok, reason = merge_allowed(tr, k, enabled=enabled, **params)
            if ok:
                dist, iou = pair_geometry(tr, k)
                hit = {"track_id": tr.get("track_id"), "kept_by": k.get("track_id"),
                       "label": _tile_label(tr), "reason": reason,
                       "dist_tiles": round(dist, 3), "iou": round(iou, 3),
                       "misses": _misses(tr), "kept_misses": _misses(k),
                       "first_t": round(float(tr.get("first_t") or 0.0), 3),
                       "kept_first_t": round(float(k.get("first_t") or 0.0), 3)}
                break
        if hit is None:
            kept.append(tr)
        else:
            dropped.append(hit)
    kept_ids = {id(x) for x in kept}
    return [x for x in items if id(x) in kept_ids], dropped
