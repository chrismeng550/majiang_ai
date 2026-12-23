# -*- coding: utf-8 -*-
"""多帧 Top3 软投票纠错（纯函数，离线可测；不改生产）。

背景（第三轮第 3 步实测）：40–100s 单帧增强后残余 8 条错判中，仅 1 条 Top3 含 GT；
但同一桌面位置前后 ±0.9s 的 Top3 概率序列里，GT 往往占多数（单帧抖动/遮挡导致某一帧
读错）。对当前帧每行按「同位置邻近帧的 Top3 概率 × 时间衰减」累积软票，仅当软 Top1
与当前牌名不同且占绝对多数（share、margin 双门限）时改判。

红线：只用 ``class_top3 / det_conf / cls_conf / 多帧序列 + 相对几何（中心距）``；
不读时间戳查表、不写死坐标→牌名、不依赖素材。

建议接入点（本任务不改生产）：主线 L2 的 ``TileTrack.cls_soft`` 时间软投票已覆盖同一思想，
本模块可作为一个**确定性离线基线/门限标定参考**；如需在感知层用，应接在 ``_refine_table_rows``
之后，传入最近若干帧的 ``(t, rows)`` 序列，且默认门限保守（0 破坏正确行）。
"""
from __future__ import annotations

import copy
from collections import Counter
from typing import Any, Sequence

DEFAULT_WINDOW_S = 0.9
DEFAULT_RADIUS_PX = 45.0
DEFAULT_MIN_SHARE = 0.70
DEFAULT_MIN_MARGIN = 0.50


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def soft_vote_row(
    row: dict[str, Any],
    neighbors: Sequence[tuple[float, Sequence[dict[str, Any]]]],
    *,
    min_share: float = DEFAULT_MIN_SHARE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> tuple[dict[str, Any], str]:
    """按 ``neighbors = [(weight, class_top3), ...]`` 累积软票，返回 ``(新行, 规则名或空)``。

    - ``weight`` 由调用方按时间衰减给出（如 ``1/(1+|dt|)``），须 >=0；
    - 只改 ``tile``，不改框；不修改入参；
    - 门控：软 Top1 与当前牌名不同、``share >= min_share``、``margin >= min_margin``。
    """
    out = copy.deepcopy(row)
    cur = str(row.get("tile") or "")
    votes: Counter = Counter()
    for weight, top3 in neighbors or ():
        w = float(weight or 0.0)
        if w <= 0 or not top3:
            continue
        for x in top3:
            if not isinstance(x, dict):
                continue
            tile = str(x.get("tile") or "")
            p = float(x.get("p") or 0.0)
            if tile and p > 0:
                votes[tile] += p * w
    total = sum(votes.values())
    if total <= 0 or not votes:
        return out, ""
    ranked = votes.most_common(2)
    t1, v1 = ranked[0]
    v2 = ranked[1][1] if len(ranked) > 1 else 0.0
    share = v1 / total
    margin = (v1 - v2) / total
    if t1 == cur or share < min_share or margin < min_margin:
        return out, ""
    out["tile"] = t1
    out["conf"] = round(share, 3)
    out["cls_source"] = "cls_soft_vote_v3"
    return out, "cls_soft_vote_v3"


def soft_vote_frame(
    rows: Sequence[dict[str, Any]],
    frames: Sequence[dict[str, Any]],
    t: float,
    *,
    window_s: float = DEFAULT_WINDOW_S,
    radius_px: float = DEFAULT_RADIUS_PX,
    min_share: float = DEFAULT_MIN_SHARE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """对当前帧 ``rows`` 做多帧软投票，返回 ``(新行列表, 变更记录)``。

    ``frames`` 为缓存帧列表（每项 ``{'t': float, 'rows': [...]}``）；只取 ``|s.t - t| <= window_s``
    的帧，对当前行中心 ``radius_px`` 内最近的一行取 Top3，权重 ``1/(1+|dt|)``。
    """
    t = float(t)
    near_frames = [s for s in frames or () if abs(float(s.get("t", 1e9)) - t) <= window_s]
    out = [copy.deepcopy(r) for r in (rows or [])]
    changes: list[dict[str, Any]] = []
    for i, r in enumerate(out):
        if not r.get("box") or len(r["box"]) < 4:
            continue
        cx, cy = _center(r["box"])
        neighbors: list[tuple[float, Sequence[dict[str, Any]]]] = []
        for s in near_frames:
            w = 1.0 / (1.0 + abs(float(s["t"]) - t))
            best, bd = None, radius_px
            for q in s.get("rows") or ():
                if not q.get("box") or len(q["box"]) < 4:
                    continue
                qx, qy = _center(q["box"])
                d = ((qx - cx) ** 2 + (qy - cy) ** 2) ** 0.5
                if d <= bd:
                    best, bd = q, d
            if best is not None:
                neighbors.append((w, best.get("class_top3") or []))
        nr, rule = soft_vote_row(r, neighbors, min_share=min_share, min_margin=min_margin)
        if rule:
            changes.append({"row_idx": i, "old_tile": str(r.get("tile") or ""),
                            "new_tile": str(nr.get("tile") or ""),
                            "neighbors": len(neighbors), "box": [round(float(v), 1) for v in r["box"]]})
            out[i] = nr
    return out, changes
