# -*- coding: utf-8 -*-
"""track-guided 补检 / 重分类（纯函数，离线可测；不改任何现有生产流程）。

思路（来自第三轮第 1 步漏检归因）：
  上一帧已锁定的轨迹框（``prev_boxes``）在当前帧若没有主检测框匹配（完全无框 / 被 NMS 吞 /
  低 det_conf 过滤），说明牌可能仍留在原位只是主检测漏了。此时拿该历史框做局部裁切
  （可多尺度）单独跑分类/检测，若给出足够置信的牌名、且不与当前任何框重复，则补回。

本模块**只读几何 + 概率 + 调用方注入的 crop/classify 回调**：
  - 不读时间戳、不按帧号/坐标查牌名、不依赖素材；
  - 不改入参，返回 ``(新行列表, 补检事件列表)``。

签名：
  ``guide_dets(prev_boxes, current_dets, classify_fn, *, match_dist, min_conf, ...)``
  - ``prev_boxes``: ``[{'box': [x1,y1,x2,y2], 'tile': '...', ...}]``
  - ``current_dets``: ``[{'box': [...], 'tile': '...', 'conf': ...}, ...]``
  - ``classify_fn(frame_or_none, box) -> (tile, conf)``（调用方注入，可多尺度裁切/分类器投票）

建议接入点（本任务不改生产）：
  ``mahjong/live_server.py::_auto_worker`` 在 ``analyze_frame`` 后，拿 ``memory`` 已锁定轨迹框
  作为 ``prev_boxes``、``row['table']`` 作为 ``current_dets`` 调 ``guide_dets``；
  离线评估见 ``outputs/pkg_live/eval_model_b3.py``。
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Optional, Sequence

ClassifyFn = Callable[[Any, Sequence[float]], tuple[str, float]]


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def _wh(box: Sequence[float]) -> tuple[float, float]:
    return max(0.0, float(box[2]) - float(box[0])), max(0.0, float(box[3]) - float(box[1]))


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    wa, ha = _wh(a)
    wb, hb = _wh(b)
    return inter / max(1e-6, wa * ha + wb * hb - inter)


def median_tile_size(rows: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """同帧中位牌宽/高；无有效框返回 (0, 0)。"""
    ws, hs = [], []
    for r in rows or ():
        b = r.get("box") if isinstance(r, dict) else r
        if not b or len(b) < 4:
            continue
        w, h = _wh(b)
        if w > 0 and h > 0:
            ws.append(w)
            hs.append(h)
    def _med(v: list[float]) -> float:
        s = sorted(v)
        return s[len(s) // 2] if s else 0.0
    return _med(ws), _med(hs)


def scale_box(box: Sequence[float], scale: float) -> list[float]:
    """以框中心为中心按 ``scale`` 缩放（多尺度裁切用，保持长宽比）。"""
    cx, cy = _center(box)
    w, h = _wh(box)
    return [cx - 0.5 * w * scale, cy - 0.5 * h * scale,
            cx + 0.5 * w * scale, cy + 0.5 * h * scale]


def guide_dets(
    prev_boxes: Sequence[dict[str, Any]],
    current_dets: Sequence[dict[str, Any]],
    classify_fn: Optional[ClassifyFn] = None,
    *,
    match_dist: float = 0.55,
    match_iou: float = 0.20,
    min_conf: float = 0.55,
    scales: Sequence[float] = (1.0, 0.85, 1.15),
    dup_dist: float = 0.45,
    frame: Any = None,
    max_add: int = 4,
    require_agree: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """用上一帧轨迹框补回当前主检测漏掉的牌。

    对每条 ``prev_box``：
      1) 若当前 ``current_dets`` 中有框与之 IoU >= ``match_iou`` 或中心距 <=
         ``match_dist × 中位牌宽`` → 视为已匹配，绝不重复补；
      2) 否则用 ``scales`` 多尺度裁切调 ``classify_fn``，统计各尺度 Top1 票数与置信度；
         仅当至少 ``require_agree`` 个尺度给出同一牌名且最高置信度 >= ``min_conf`` 时接受；
      3) 补回框与任何当前框/已补框中心距 > ``dup_dist × 中位牌宽`` 才真正加入。

    返回 ``(当前行 + 补回行, 补检事件)``；不修改入参。
    """
    out = [copy.deepcopy(r) for r in (current_dets or [])]
    events: list[dict[str, Any]] = []
    if not prev_boxes or classify_fn is None:
        return out, events
    all_boxes = [r.get("box") for r in out if r.get("box") and len(r.get("box")) >= 4]
    mw, mh = median_tile_size(all_boxes + [p.get("box") for p in prev_boxes if p.get("box")])
    if mw <= 0 or mh <= 0:
        return out, events

    added = 0
    for p in prev_boxes:
        if added >= max_add:
            break
        pb = p.get("box")
        if not pb or len(pb) < 4:
            continue
        pcx, pcy = _center(pb)
        # 1) 与当前框匹配则不补
        matched = False
        for r in out:
            b = r.get("box")
            if not b or len(b) < 4:
                continue
            cx, cy = _center(b)
            d = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
            if _iou(pb, b) >= match_iou or d <= match_dist * mw:
                matched = True
                break
        if matched:
            continue
        # 2) 多尺度分类
        votes: dict[str, list[float]] = {}
        for sc in scales:
            sb = scale_box(pb, sc)
            try:
                tile, conf = classify_fn(frame, sb)
            except Exception:
                continue
            tile = str(tile or "")
            conf = float(conf or 0.0)
            if tile and tile != "?" and conf > 0:
                votes.setdefault(tile, []).append(conf)
        if not votes:
            continue
        best_tile, confs = max(votes.items(), key=lambda kv: (len(kv[1]), max(kv[1])))
        best_conf = max(confs)
        if len(confs) < require_agree or best_conf < min_conf:
            continue
        # 3) 不与当前框/已补框重复
        dup = False
        for r in out:
            b = r.get("box")
            if not b or len(b) < 4:
                continue
            cx, cy = _center(b)
            if ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5 <= dup_dist * mw:
                dup = True
                break
        if dup:
            continue
        rec = copy.deepcopy(p)
        rec["box"] = [round(float(v), 1) for v in pb[:4]]
        rec["tile"] = best_tile
        rec["conf"] = round(best_conf, 3)
        rec["cls_source"] = "track_guided_v3"
        rec["guided_scales"] = len(confs)
        out.append(rec)
        events.append({"box": rec["box"], "tile": best_tile, "conf": round(best_conf, 3),
                       "scales_agree": len(confs), "prev_tile": str(p.get("tile") or "")})
        added += 1
    return out, events


def roi_multiscale(roi: Sequence[float], scales: Sequence[float] = (0.8, 1.0, 1.2)) -> list[list[float]]:
    """给定 ROI ``(x1,y1,x2,y2)`` 输出多尺度放大/缩小后的滑窗 ROI（纯几何）。"""
    x1, y1, x2, y2 = (float(v) for v in roi[:4])
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = x2 - x1, y2 - y1
    return [[cx - 0.5 * w * s, cy - 0.5 * h * s, cx + 0.5 * w * s, cy + 0.5 * h * s] for s in scales]
