# -*- coding: utf-8 -*-
"""视线离开-回来后的全局重配准（纯几何，不看牌名）。

只吃「离开前」与「回来后」两帧的框中心点集，估计一个把旧坐标映射到新坐标的
2D 相似变换（平移 + 旋转 + 均匀缩放，4 个自由度，抗过拟合），并做严格门控：
  - 基于位移直方图投票找主平移初值（O(N^2)，N<=60）；
  - 在初值邻域内做确定性 2 点相似变换 RANSAC（覆盖旋转/缩放），
    再用内点最小二乘（Umeyama）精化并二次筛选；
  - 门控：内点数、内点率、内点空间覆盖、变换幅度、平均残差。
绝不强行返回 ok=True。

坐标约定：matrix 为 3x3 齐次矩阵 [[a,b,tx],[c,d,ty],[0,0,1]]，
作用为 ``[x', y', 1]^T = matrix @ [x, y, 1]^T``（旧 -> 新）。
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

__all__ = ["estimate_realign_matrix", "warp_points", "warp_box"]


def _centers(boxes: Sequence[Sequence[float]]) -> np.ndarray:
    pts = []
    for b in boxes or ():
        if b is None or len(b) < 4:
            continue
        try:
            x1, y1, x2, y2 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        pts.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
    return np.asarray(pts, dtype=np.float64).reshape(-1, 2)


def _median_tile_width(boxes: Sequence[Sequence[float]]) -> float:
    ws = []
    for b in boxes or ():
        if b is None or len(b) < 4:
            continue
        try:
            w = float(b[2]) - float(b[0])
        except (TypeError, ValueError):
            continue
        if math.isfinite(w) and w > 0:
            ws.append(w)
    if not ws:
        return 100.0
    return max(20.0, float(np.median(ws)))


def _fit_similarity(src: np.ndarray, dst: np.ndarray) -> Optional[tuple[float, float, float, float]]:
    """最小二乘 2D 相似变换 (a, b, tx, ty) -> x'=a*x-b*y+tx, y'=b*x+a*y+ty。"""
    n = len(src)
    if n < 2:
        return None
    sc = src.mean(axis=0)
    dc = dst.mean(axis=0)
    s0 = src - sc
    d0 = dst - dc
    denom = float(np.sum(s0[:, 0] ** 2 + s0[:, 1] ** 2))
    if denom <= 1e-9:
        return None
    # 复数最小二乘：w = sum(conj(s) * d) / sum(|s|^2), w = a + i*b
    w = complex(float(np.sum(s0[:, 0] * d0[:, 0] + s0[:, 1] * d0[:, 1])),
                float(np.sum(s0[:, 0] * d0[:, 1] - s0[:, 1] * d0[:, 0]))) / denom
    a, b = w.real, w.imag
    tx = float(dc[0] - (a * sc[0] - b * sc[1]))
    ty = float(dc[1] - (b * sc[0] + a * sc[1]))
    return (a, b, tx, ty)


def _similarity_from_two(o1, o2, n1, n2) -> Optional[tuple[float, float, float, float]]:
    zo = complex(float(o2[0] - o1[0]), float(o2[1] - o1[1]))
    if abs(zo) < 1e-6:
        return None
    zn = complex(float(n2[0] - n1[0]), float(n2[1] - n1[1]))
    w = zn / zo
    a, b = w.real, w.imag
    tx = float(n1[0] - (a * o1[0] - b * o1[1]))
    ty = float(n1[1] - (b * o1[0] + a * o1[1]))
    return (a, b, tx, ty)


def _apply_sim(pts: np.ndarray, p: tuple[float, float, float, float]) -> np.ndarray:
    a, b, tx, ty = p
    x, y = pts[:, 0], pts[:, 1]
    return np.stack([a * x - b * y + tx, b * x + a * y + ty], axis=1)


def _greedy_inliers(
    old: np.ndarray, new: np.ndarray, p: tuple[float, float, float, float], thresh: float
) -> list[tuple[int, int, float]]:
    """一对一贪心：按残差升序配对，同一 old / new 只用一次。"""
    pred = _apply_sim(old, p)
    diff = pred[:, None, :] - new[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    flat = np.argsort(dist, axis=None, kind="stable")
    ni, nj = dist.shape
    used_o: set[int] = set()
    used_n: set[int] = set()
    out: list[tuple[int, int, float]] = []
    for flat_idx in flat:
        i = int(flat_idx) // nj
        j = int(flat_idx) % nj
        d = float(dist[i, j])
        if d > thresh:
            break
        if i in used_o or j in used_n:
            continue
        used_o.add(i)
        used_n.add(j)
        out.append((i, j, d))
    return out


def _bbox_span(pts: np.ndarray) -> tuple[float, float]:
    if len(pts) == 0:
        return (0.0, 0.0)
    return (float(pts[:, 0].max() - pts[:, 0].min()), float(pts[:, 1].max() - pts[:, 1].min()))


def estimate_realign_matrix(
    old_boxes: list[list[float]],
    new_boxes: list[list[float]],
    *,
    old_scores: Optional[Sequence[float]] = None,
    min_inliers: int = 4,
    max_shift_ratio: float = 0.6,
) -> dict[str, Any]:
    """估计「离开前 -> 回来后」的全局相似变换；只基于框中心点集，不看牌名。

    ``old_scores`` 保留为接口兼容（当前不参与几何配准，未来可用于加权投票）。
    门控失败返回 ``{"ok": False, "matrix": None, ...}``，绝不硬凑 ok=True。
    """
    fail = {
        "ok": False, "matrix": None, "n_inliers": 0, "inlier_old_idx": [],
        "inlier_new_idx": [], "inlier_ratio": 0.0, "mean_resid_tiles": float("inf"),
    }
    old = _centers(old_boxes)
    new = _centers(new_boxes)
    no, nn = len(old), len(new)
    if min(no, nn) < max(2, int(min_inliers)):
        return fail
    tile_w = 0.5 * (_median_tile_width(old_boxes) + _median_tile_width(new_boxes))
    tile_w = max(20.0, tile_w)
    inlier_thresh = 0.25 * tile_w
    loose_thresh = 0.90 * tile_w

    # 允许的最大平移：相对两集合并包围盒跨度，防止把完全无关的两堆配起来
    all_pts = np.vstack([old, new])
    union_w, union_h = _bbox_span(all_pts)
    ref_span = max(union_w, union_h, 4.0 * tile_w)
    max_shift = max_shift_ratio * ref_span * 1.5

    # 1) 位移直方图投票（3x3 邻域平滑）取主平移簇
    disp = (new[None, :, :] - old[:, None, :]).reshape(-1, 2)
    mag = np.hypot(disp[:, 0], disp[:, 1])
    disp = disp[mag <= max_shift]
    if len(disp) == 0:
        return fail
    cell = 0.5 * tile_w
    bins = np.floor(disp / cell).astype(np.int64)
    counts: dict[tuple[int, int], list[int]] = {}
    for idx, (bx, by) in enumerate(bins):
        counts.setdefault((int(bx), int(by)), []).append(idx)
    scores: dict[tuple[int, int], float] = {}
    for bx, by in counts:
        s = sum(len(counts.get((bx + dx, by + dy), []))
                for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        scores[(bx, by)] = float(s)
    top_bins = sorted(scores, key=lambda k: (-scores[k], k[0], k[1]))[:8]
    shift_cands: list[tuple[float, float, float, float]] = []
    for cell_key in top_bins:
        bx, by = cell_key
        neigh = [disp[i] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                 for i in counts.get((bx + dx, by + dy), [])]
        if not neigh:
            continue
        med = np.median(np.asarray(neigh), axis=0)
        shift_cands.append((1.0, 0.0, float(med[0]), float(med[1])))
    shift_cands.append((1.0, 0.0, 0.0, 0.0))  # 也允许零平移（回来正好对回原位）

    # 2) 对每个平移初值，用宽松内点内的 2 点相似变换 RANSAC + 最小二乘精化
    best: Optional[tuple[int, float, list[tuple[int, int, float]], tuple[float, float, float, float]]] = None
    seen_seeds: set[tuple[float, float, float, float]] = set()

    def consider(p: tuple[float, float, float, float]) -> None:
        nonlocal best
        key = tuple(round(v, 4) for v in p)
        if key in seen_seeds:
            return
        seen_seeds.add(key)
        scale = math.hypot(p[0], p[1])
        if not (0.60 <= scale <= 1.55):
            return
        if abs(p[2]) > max_shift or abs(p[3]) > max_shift:
            return
        rot = abs(math.degrees(math.atan2(p[1], p[0])))
        if rot > 22.0:
            return
        inl = _greedy_inliers(old, new, p, inlier_thresh)
        if len(inl) < 2:
            return
        # 最小二乘精化 + 二次内点筛选（迭代 2 次）
        for _ in range(2):
            oi = np.asarray([old[i] for i, _, _ in inl])
            ni = np.asarray([new[j] for _, j, _ in inl])
            fit = _fit_similarity(oi, ni)
            if fit is None:
                break
            p = fit
            inl = _greedy_inliers(old, new, p, inlier_thresh)
        if len(inl) < 2:
            return
        mean_res = sum(d for _, _, d in inl) / len(inl) / tile_w
        score = (len(inl), -mean_res)
        if best is None or score > (best[0], -best[1]):
            best = (len(inl), mean_res, inl, p)

    for c in shift_cands:
        loose = _greedy_inliers(old, new, c, loose_thresh)
        if len(loose) < 2:
            consider(c)
            continue
        # 确定性 2 点种子（优先取旧点间距最远的对，数值更稳定）
        pairs = []
        for k, (i, j, _) in enumerate(loose):
            for m in range(k + 1, len(loose)):
                i2, j2, _ = loose[m]
                if i != i2 and j != j2:
                    sep = float(np.hypot(*(old[i] - old[i2])))
                    pairs.append((-sep, i, j, i2, j2))
        pairs.sort()
        for _sep, i, j, i2, j2 in pairs[:60]:
            p = _similarity_from_two(old[i], old[i2], new[j], new[j2])
            if p is not None:
                consider(p)
        consider(c)

    if best is None:
        return fail
    n_inl, mean_res, inl, p = best
    a, b, tx, ty = p
    ratio = n_inl / float(min(no, nn))
    # 门控：内点数 / 内点率
    if n_inl < max(2, int(min_inliers)) or ratio < 0.4:
        return fail
    # 门控：内点空间覆盖（旧框集包围盒宽/高至少覆盖 0.3）
    ow, oh = _bbox_span(old)
    in_old = np.asarray([old[i] for i, _, _ in inl])
    iw, ih = _bbox_span(in_old)
    if ow > 1e-6 and iw < 0.3 * ow:
        return fail
    if oh > 1e-6 and ih < 0.3 * oh:
        return fail
    if mean_res > 0.25:
        return fail

    inlier_old_idx = sorted({i for i, _, _ in inl})
    inlier_new_idx = sorted({j for _, j, _ in inl})
    matrix = [[a, -b, tx], [b, a, ty], [0.0, 0.0, 1.0]]
    return {
        "ok": True,
        "matrix": matrix,
        "n_inliers": n_inl,
        "inlier_old_idx": inlier_old_idx,
        "inlier_new_idx": inlier_new_idx,
        "inlier_ratio": round(ratio, 4),
        "mean_resid_tiles": round(mean_res, 4),
    }


def warp_points(points: Sequence[Sequence[float]], matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """把点集按 3x3（或 2x3）仿射矩阵从旧坐标映射到新坐标。"""
    if matrix is None or len(matrix) < 2:
        return [list(p) for p in points]
    a, b, tx = (float(matrix[0][0]), float(matrix[0][1]), float(matrix[0][2]))
    c, d, ty = (float(matrix[1][0]), float(matrix[1][1]), float(matrix[1][2]))
    out = []
    for p in points or ():
        x, y = float(p[0]), float(p[1])
        out.append([a * x + b * y + tx, c * x + d * y + ty])
    return out


def warp_box(box: Sequence[float], matrix: Sequence[Sequence[float]]) -> list[float]:
    """把一个框（四角）按仿射矩阵变换后取外接矩形 [x1, y1, x2, y2]。"""
    if box is None or len(box) < 4 or matrix is None or len(matrix) < 2:
        return list(box) if box is not None else []
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    warped = warp_points(corners, matrix)
    xs = [p[0] for p in warped]
    ys = [p[1] for p in warped]
    return [min(xs), min(ys), max(xs), max(ys)]
