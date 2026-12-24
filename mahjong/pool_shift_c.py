# -*- coding: utf-8 -*-
"""阶段 C 纯函数：牌群共同位移估计（只作历史轨迹关联证据，不改生产）。

阶段 C 约束（用户定）：
  ① 牌群共同位移只作**历史轨迹关联证据**，不直接抑制区域的新牌检测；
  ② 必须能处理“旧牌移动和真新牌同时出现”；
  ③ 排除**摄像头整体运动**（全局平移先扣掉，只对局部残余位移聚类）；
  ④ 不改历史牌名/归属（与阶段 A 锁定、阶段 B 复活兼容）。

只基于框几何/相对位移，不读时间戳、不按帧号/坐标查牌名，换素材同样成立。
所有位移先以“张牌”为单位（除以 prev_boxes 框宽中位数 w_ref），输出坐标再换回像素。
"""
from __future__ import annotations

from typing import Any, Sequence


def _center(box: Sequence[float]) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0


def _med(vals: Sequence[float]) -> float:
    v = sorted(float(x) for x in vals)
    if not v:
        return 0.0
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def _shift_box(box: Sequence[float], dx: float, dy: float) -> list[float]:
    return [round(float(box[0]) + dx, 1), round(float(box[1]) + dy, 1),
            round(float(box[2]) + dx, 1), round(float(box[3]) + dy, 1)]


def _empty(w_ref: float) -> dict[str, Any]:
    return {"global_shift": (0.0, 0.0), "global_shift_tiles": (0.0, 0.0),
            "pred_pos": {}, "group_moves": [], "matched_dets": {},
            "unmatched_dets": [], "pending_tids": [], "w_ref": round(float(w_ref), 2)}


def estimate_pool_shift(
    prev_boxes: dict[int, list[float]],
    curr_boxes: list[list[float]],
    *,
    min_group: int = 3,
    global_tol_tiles: float = 0.25,
    shift_tol_tiles: float = 0.30,
    min_shift_tiles: float = 0.4,
    max_shift_tiles: float = 2.0,
    assoc_margin: float = 0.15,
) -> dict[str, Any]:
    """估计牌群共同位移，返回位置先验（只含历史 tid，绝不抑制新牌）。

    参数（位移单位均为“张牌”，用 ``w_ref = prev_boxes 框宽中位数`` 归一）：
      - ``min_group``：局部牌群最少轨迹数；
      - ``global_tol_tiles``：全局平移内点容差（抗少数被推动的牌）；
      - ``shift_tol_tiles``：残余位移聚类的向量距离阈值；
      - ``min_shift_tiles`` / ``max_shift_tiles``：局部牌群位移幅度下限/上限；
      - ``assoc_margin``：两历史轨迹预测位置的最小间隔，小于此值进 pending_tids。

    返回 dict：
      ``global_shift`` (dx_px, dy_px)、``global_shift_tiles`` (dx, dy)、
      ``pred_pos`` {tid: [x1,y1,x2,y2]}（只来自 prev_boxes 的 tid）、
      ``group_moves`` [...]、``matched_dets`` {tid: det_idx}、
      ``unmatched_dets`` [int]（含真新牌，原样给主流程）、``pending_tids`` [int]。
    """
    prev = {int(k): list(v) for k, v in (prev_boxes or {}).items()
            if isinstance(v, (list, tuple)) and len(v) >= 4}
    curr = [list(b) for b in (curr_boxes or []) if isinstance(b, (list, tuple)) and len(b) >= 4]
    if not prev or not curr:
        return _empty(0.0)
    ws = [float(b[2]) - float(b[0]) for b in prev.values()]
    w_ref = _med([w for w in ws if w > 0])
    if w_ref <= 0:
        return _empty(0.0)

    pcent = {tid: _center(b) for tid, b in prev.items()}
    ccent = [_center(b) for b in curr]

    # 1) 一一最近邻贪心配对（距离上限 max_shift_tiles 张牌）
    pairs: list[tuple[float, int, int, float, float]] = []
    for tid, (px, py) in pcent.items():
        for j, (cx, cy) in enumerate(ccent):
            d = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 / w_ref
            if d <= max_shift_tiles:
                pairs.append((d, tid, j, (cx - px) / w_ref, (cy - py) / w_ref))
    pairs.sort(key=lambda x: (x[0], x[1], x[2]))
    used_t, used_d = set(), set()
    matched: list[tuple[int, int, float, float]] = []
    for d, tid, j, dx, dy in pairs:
        if tid in used_t or j in used_d:
            continue
        used_t.add(tid)
        used_d.add(j)
        matched.append((tid, j, dx, dy))

    # 2) 全局平移 = 配对位移分量的中位数（<3 对则 0）；用 global_tol_tiles 取内点抗干扰
    if len(matched) >= 3:
        gx0, gy0 = _med([m[2] for m in matched]), _med([m[3] for m in matched])
        inliers = [m for m in matched
                   if ((m[2] - gx0) ** 2 + (m[3] - gy0) ** 2) ** 0.5 <= global_tol_tiles]
        gx, gy = (_med([m[2] for m in inliers]), _med([m[3] for m in inliers])) if inliers else (gx0, gy0)
    else:
        gx, gy = 0.0, 0.0

    # 3) 局部牌群：残余位移（减全局）做单链接聚类
    resid = {tid: (dx - gx, dy - gy) for tid, _j, dx, dy in matched}
    tids = list(resid)
    parent = {t: t for t in tids}
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for i, a in enumerate(tids):
        for b in tids[i + 1:]:
            va, vb = resid[a], resid[b]
            if ((va[0] - vb[0]) ** 2 + (va[1] - vb[1]) ** 2) ** 0.5 <= shift_tol_tiles:
                union(a, b)
    clusters: dict[int, list[int]] = {}
    for t in tids:
        clusters.setdefault(find(t), []).append(t)

    pred_pos: dict[int, list[float]] = {}
    group_moves: list[dict[str, Any]] = []
    matched_dets: dict[int, int] = {}
    det_by_tid = {tid: j for tid, j, _dx, _dy in matched}
    for members in clusters.values():
        if len(members) < min_group:
            continue
        rmx = _med([resid[t][0] for t in members])
        rmy = _med([resid[t][1] for t in members])
        amp = (rmx ** 2 + rmy ** 2) ** 0.5
        # 局部位移幅度（相对原轨迹，已扣摄像头整体平移）必须在 [min, max] 张牌之间
        if not (min_shift_tiles <= amp <= max_shift_tiles):
            continue
        # 簇内中位总位移（含全局平移）= 预测位置用的位移（像素）
        tmx = _med([mx + gx for mx, _my in (resid[t] for t in members)])
        tmy = _med([my + gy for _mx, my in (resid[t] for t in members)])
        dx_px, dy_px = tmx * w_ref, tmy * w_ref
        for tid in members:
            pred_pos[tid] = _shift_box(prev[tid], dx_px, dy_px)
        group_moves.append({
            "tids": sorted(members),
            "shift_tiles": (round(tmx, 3), round(tmy, 3)),
            "shift_px": (round(dx_px, 1), round(dy_px, 1)),
            "residual_tiles": (round(rmx, 3), round(rmy, 3)),
        })

    # 4) 匹配唯一性：预测位置撞车（< assoc_margin 张牌）的轨迹进 pending_tids、不进 pred_pos
    pc = {tid: _center(b) for tid, b in pred_pos.items()}
    pending: set[int] = set()
    plist = sorted(pred_pos)
    for i, a in enumerate(plist):
        for b in plist[i + 1:]:
            ax, ay = pc[a]
            bx, by = pc[b]
            if ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 < assoc_margin * w_ref:
                pending.add(a)
                pending.add(b)
    for tid in pending:
        pred_pos.pop(tid, None)
    # 同步剔除撞车簇里残留的 group_moves（只保留仍有 pred_pos 的 tid）
    group_moves = [g for g in group_moves if any(t in pred_pos for t in g["tids"])]

    # 5) matched_dets：只给 pred_pos 里的 tid 关联一个最近且未被占用的当前检测
    used_det: set[int] = set()
    for tid in sorted(pred_pos, key=lambda t: min(
            (((ccent[j][0] - pc[t][0]) ** 2 + (ccent[j][1] - pc[t][1]) ** 2) ** 0.5, j)
            for j in range(len(curr)))[0]):
        px, py = pc[tid]
        best_j, best_d = None, max_shift_tiles * w_ref
        for j, (cx, cy) in enumerate(ccent):
            if j in used_det:
                continue
            d = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
            if d <= best_d:
                best_j, best_d = j, d
        if best_j is not None:
            matched_dets[tid] = best_j
            used_det.add(best_j)

    # 6) unmatched_dets = 未被任何历史 tid 的初始一一配对命中的当前检测（含真新牌；绝不抑制）
    #    注意：全局平移下所有 curr 都已被历史轨迹配对，不应算新牌。
    paired_dets = {j for _tid, j, _dx, _dy in matched}
    unmatched_dets = [j for j in range(len(curr)) if j not in paired_dets]

    return {
        "global_shift": (round(gx * w_ref, 2), round(gy * w_ref, 2)),
        "global_shift_tiles": (round(gx, 3), round(gy, 3)),
        "pred_pos": pred_pos,
        "group_moves": group_moves,
        "matched_dets": matched_dets,
        "unmatched_dets": unmatched_dets,
        "pending_tids": sorted(pending),
        "w_ref": round(float(w_ref), 2),
    }
