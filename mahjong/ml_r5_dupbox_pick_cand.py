# -*- coding: utf-8 -*-
"""同位置多框 / 碎片框的「进关联前择一」候选（ML R5 任务 B，2026-12-25）。

**默认不接入生产**：纯函数候选，供主线决定是否接线。

## 要解决的问题（主线 R4 拆桶 + 本模型取证）
`wrong_det_gt_nearby`（稠密 3 / 稀疏 11）：GT 位置 45px 内同时存在多个**牌名互相不一致**的检测框，
轨迹跟了其中说错名字的那个（或根本没跟，`owner=None`）。这里要先分清楚两种成因：
  - **同一张物理牌的重复/碎片框**（IoU 高、中心距 <0.5 张牌）：检测器对一张牌吐了两个框，
    两个框的分类结果可能不一致 → 择一即可消除；
  - **相邻真牌互相侵入 45px 判定圈**（中心距 ≥0.6 张牌）：那是两张牌，**绝不能合并**，
    合并会直接吃掉一张真牌。

## 与生产已有逻辑的关系（重要，别重复实现）
`TableMemory._is_duplicate_detection`（`mahjong/table_memory.py:138`，在 `_observe` 第 3 步调用）
只在「一个检测已经被某条轨迹认领之后」吸收与它重叠的其它检测，属于**关联后的吸收**。
本模块发生在**进关联之前**（对 `mem.update` 的输入行做聚类择一），目的是让竞争同一张牌的重复框
不要同时进入关联打分，从而不出现「轨迹抢到碎片框 / 另一条轨迹抢到同一张牌的另一个框」。
两者互补：本模块不做「吸收已匹配项」，只做「同簇择一」，并且**中心距超过 `merge_max_center_tiles`
就判定为两张牌、不合并**。

## 输出契约
`pick_representative_dets(rows, ...) -> (kept, merged_away)`：
  - `kept`：新列表（浅拷贝），每簇保留一个代表框，几何用代表框，牌名证据用簇内**最强分类证据**回填
    （`cls_tile/cls_conf`，`prefer` 决定），并把整簇证据挂在 `merged_tiles` 供后续复用/审计；
  - `merged_away`：被并掉的那些框（原样拷贝，便于统计与取证）。
不改变 `rows` 传入对象；`enabled=False` 时返回 `(浅拷贝, [])`。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

__all__ = ["pick_representative_dets", "cluster_stats"]


def _box(b: Any) -> list[float] | None:
    try:
        if b is None or len(b) < 4:
            return None
        return [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
    except (TypeError, ValueError):
        return None


def _center(b: Sequence[float]) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, (ax2 - ax1) * (ay2 - ay1)) + max(0.0, (bx2 - bx1) * (by2 - by1)) - inter
    return inter / ua if ua > 0 else 0.0


def _score(d: Mapping[str, Any], prefer: Sequence[str]) -> float:
    for k in prefer:
        try:
            v = float(d.get(k) or 0.0)
        except (TypeError, ValueError, KeyError):
            continue
        if v > 0.0:
            return v
    return 0.0


def _same_tile(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    ta = str(a.get("cls_tile") or a.get("tile") or "")
    tb = str(b.get("cls_tile") or b.get("tile") or "")
    return bool(ta) and ta == tb


def _clusters(rows: list[dict], *, iou_thresh: float, merge_max_center_tiles: float,
              tile_w: float, same_tile_only: bool) -> list[list[int]]:
    """贪心聚簇：IoU ≥ 阈值 或 中心距 ≤ 阈值张牌 且（可选）牌名一致，才视为同一张物理牌。"""
    boxes = [_box(r.get("box")) for r in rows]
    n = len(rows)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        bi = boxes[i]
        if bi is None:
            continue
        for j in range(i + 1, n):
            bj = boxes[j]
            if bj is None:
                continue
            if same_tile_only and not _same_tile(rows[i], rows[j]):
                continue
            ov = iou(bi, bj)
            cd = (( _center(bi)[0] - _center(bj)[0]) ** 2 + (_center(bi)[1] - _center(bj)[1]) ** 2) ** 0.5
            near = cd <= merge_max_center_tiles * max(1.0, tile_w)
            if ov >= iou_thresh or (near and ov >= max(0.05, iou_thresh * 0.35)):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def pick_representative_dets(
    rows: Sequence[Mapping[str, Any]],
    *,
    enabled: bool = True,
    iou_thresh: float = 0.45,
    merge_max_center_tiles: float = 0.5,
    tile_w: float = 88.0,
    prefer: Sequence[str] = ("cls_conf", "conf"),
    same_tile_only: bool = False,
) -> tuple[list[dict], list[dict]]:
    """把同一张物理牌的重复/碎片框合成一个代表框（异名证据取簇内最强），相邻牌不合并。"""
    src = [dict(r) for r in (rows or ())]
    if not enabled or len(src) < 2:
        return src, []
    groups = _clusters(src, iou_thresh=iou_thresh, merge_max_center_tiles=merge_max_center_tiles,
                       tile_w=tile_w, same_tile_only=same_tile_only)
    ordered: list[tuple[int, dict]] = []
    merged_away: list[dict] = []
    for g in groups:
        items = [src[i] for i in g]
        first_idx = min(g)                       # 用簇在输入中的首个位置保持原有相对顺序
        best = max(items, key=lambda d: (_score(d, prefer), float(d.get("conf") or 0.0)))
        rep = dict(best)
        if len(items) > 1:
            # 同一张物理牌的证据合并：簇内最强分类证据回填到代表框（不跨牌名乱改）
            strong = max(items, key=lambda d: float(d.get("cls_conf") or 0.0))
            if float(strong.get("cls_conf") or 0.0) > float(rep.get("cls_conf") or 0.0):
                rep["cls_tile"] = str(strong.get("cls_tile") or "")
                rep["cls_conf"] = float(strong.get("cls_conf") or 0.0)
            rep["merged_tiles"] = [
                {"tile": str(d.get("tile") or ""), "cls_tile": str(d.get("cls_tile") or ""),
                 "cls_conf": round(float(d.get("cls_conf") or 0.0), 3),
                 "conf": round(float(d.get("conf") or 0.0), 3)}
                for d in items
            ]
            rep["merged_n"] = len(items)
            merged_away.extend([d for d in items if d is not best])
        ordered.append((first_idx, rep))
    ordered.sort(key=lambda x: x[0])
    return [r for _, r in ordered], merged_away


def cluster_stats(rows: Sequence[Mapping[str, Any]], *, iou_thresh: float = 0.45,
                  merge_max_center_tiles: float = 0.5, tile_w: float = 88.0,
                  same_tile_only: bool = False) -> dict[str, Any]:
    """诊断用：这组框里有多少簇是多框簇、跨簇中心距分布（按牌宽归一）。"""
    src = [dict(r) for r in (rows or ())]
    gs = _clusters(src, iou_thresh=iou_thresh, merge_max_center_tiles=merge_max_center_tiles,
                   tile_w=tile_w, same_tile_only=same_tile_only)
    multi = [g for g in gs if len(g) > 1]
    dists = []
    ious = []
    for g in multi:
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                ba, bb = _box(src[g[a]].get("box")), _box(src[g[b]].get("box"))
                if ba and bb:
                    dists.append(round((( _center(ba)[0] - _center(bb)[0]) ** 2 + (_center(ba)[1] - _center(bb)[1]) ** 2) ** 0.5 / max(1.0, tile_w), 3))
                    ious.append(round(iou(ba, bb), 3))
    return {"n_rows": len(src), "n_clusters": len(gs), "n_multi_clusters": len(multi),
            "n_merged_away": sum(len(g) - 1 for g in multi),
            "cluster_dist_tiles": dists[:20], "cluster_iou": ious[:20]}
