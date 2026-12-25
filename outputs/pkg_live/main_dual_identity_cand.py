# -*- coding: utf-8 -*-
"""主线 R5 候选：双身份抑制（视图层，条件式，默认不接入生产）。

依据（ML-R5 取证 + RT-R5 取证）：
  - ML 证明 `no_det` / `wrong_det_gt_nearby` 两个错名桶**不是框陈旧、也不是框重复**：
    GT 位置上都有牌名正确的检测，只是被**另一条轨迹认领**（稠密 3/4）或**另建了新轨迹**（稀疏 8/9），
    同一张物理牌出现双身份，旧身份仍以旧牌名挂在视图里（misses 1~6、框并不陈旧）。
  - ML 已证伪两个**无条件**视图候选：回退 `settled_box`（逆序 34→76~89）与按 `misses>=N` 隐藏
    （只是 P–R 交换、removed 70→76）。本候选与它们的区别是**条件式**：只有当"陈旧行"与
    另一条**本帧有检测**的行落在同一物理位置（中心距 ≤ 若干张牌宽）时才抑制陈旧行——
    该物理牌仍由活行代表，因此理论上不应掉召回。

判定只用通用物理量（牌宽倍数、连续漏检帧数），不写死像素/时间戳/坐标。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


def _center(b: Sequence[float]) -> Tuple[float, float]:
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def _width(b: Sequence[float]) -> float:
    return max(1.0, float(b[2]) - float(b[0]))


def suppress_dual_identity_rows(
    rows: Sequence[Mapping[str, Any]],
    track_info: Mapping[Any, Mapping[str, Any]],
    *,
    enabled: bool = True,
    max_center_tiles: float = 0.35,
    min_misses: int = 1,
    keep_protected: bool = True,
) -> Tuple[List[dict], Dict[str, int]]:
    """抑制"与活行同物理位置的陈旧行"。

    ``rows`` 是视图链输出的行（含 ``box`` / ``track_id``）；``track_info`` 是
    ``track_id -> {"misses": int, "protected": bool}``。

    规则：
      - 陈旧行 = 其轨迹 ``misses >= min_misses``（本帧没匹配到检测）；
      - 活行 = 其轨迹 ``misses < min_misses``；
      - 若存在活行与该陈旧行中心距 ≤ ``max_center_tiles`` × 两者较大框宽 → 抑制陈旧行；
      - 受保护轨迹（用户确认 / 标记绑定 / 事件冻结）不抑制。
    返回 ``(保留的行, 统计)``。
    """
    kept: List[dict] = []
    stats = {"n_rows": len(rows or ()), "n_suppressed": 0, "n_ghost": 0, "n_live": 0}
    if not enabled or not rows:
        return [dict(r) for r in (rows or ())], stats

    live: List[Tuple[float, float, float, Any]] = []
    ghosts: List[Tuple[int, Mapping[str, Any], float, float, float]] = []
    for idx, r in enumerate(rows):
        box = r.get("box") or []
        if len(box) < 4:
            kept.append(dict(r))
            continue
        info = track_info.get(r.get("track_id")) or {}
        misses = int(info.get("misses", 0) or 0)
        protected = bool(info.get("protected", False))
        cx, cy = _center(box)
        w = _width(box)
        if misses >= int(min_misses):
            stats["n_ghost"] += 1
            if keep_protected and protected:
                kept.append(dict(r))
                continue
            ghosts.append((idx, r, cx, cy, w))
        else:
            stats["n_live"] += 1
            live.append((cx, cy, w, r.get("track_id")))

    drop: set[int] = set()
    for idx, _r, gx, gy, gw in ghosts:
        for lx, ly, lw, _tid in live:
            ref_w = gw if gw >= lw else lw
            if ref_w <= 0.0:
                continue
            dist = ((gx - lx) ** 2 + (gy - ly) ** 2) ** 0.5 / ref_w
            if dist <= float(max_center_tiles):
                drop.add(idx)
                break

    for idx, r in enumerate(rows):
        if idx in drop:
            stats["n_suppressed"] += 1
            continue
        kept.append(dict(r))
    return kept, stats
