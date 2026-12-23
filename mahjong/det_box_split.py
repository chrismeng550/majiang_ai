# -*- coding: utf-8 -*-
"""检测框合并拆分（纯函数，离线可测；不改任何现有生产流程）。

背景与实测修正（见 outputs/pkg_live/report_model_b.md）：
  HY4 报告把真实漏检里的 14 条归为 ``merged_or_nms``，建议按 ``w/h>=1.5 或 w>=130``
  拆分。但在 40–100s 缓存上实测：桌面**平放的单张牌本身就是 ~2:1 宽扁**（中位 113×54，
  80.6% 的行都满足 ``w/h>=1.5 或 w>=130``），这条阈值只能当"候选入口"，不能作为拆分依据；
  真正需要拆的是"一个框覆盖两张牌"（宽/高达到同帧中位牌尺寸的 1.7 倍以上）。

因此本模块的拆分必须同时满足：
  1) 候选：框宽 >= width_ratio × 同帧中位牌宽（并排两张），或框高 >= height_ratio ×
     同帧中位牌高（叠放两张），且达到绝对像素下限；
  2) 像素证据：框内沿拆分轴存在**贯穿式暗缝**（牌与牌之间的桌布/阴影），
     且暗缝位于框中间区域；没有原图（frame=None）时不拆（安全默认）；
  3) 子框尺寸合理：子框宽/高落在同帧中位牌尺寸的 ``sub_*_range`` 内，否则回退不拆；
  4) 子框不与其它已有行重复（中心距 >= dup_center_ratio × 中位牌宽）；
  5) 子框牌名由调用方注入的 ``classify(frame, box) -> (tile, conf)`` 给出（可用生产
     分类器，也可在单测里用假分类器）；分类置信度低于 ``min_child_conf`` 或分类失败
     时整框回退不拆；未注入分类器时沿用父框牌名并标记 ``split_inferred=True``。

模块不读时间戳、不依赖帧序号、不修改入参（返回新行），便于离线评估与单测。

建议接入点（本任务不改生产）：
  ``mahjong/vision_auto.py::GlassesVision.analyze_frame`` 在 ``_dedupe_rows`` 之后、
  ``_refine_table_rows`` 之前对 ``table_rows`` 调 ``split_rows(rows, frame, classify=...)``，
  再把新增子框一并送分类复核；或作为后处理在 ``analyze_frame`` 返回前对 ``res["table"]``
  调用（需要 frame 与一个分类器闭包）。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

Classifier = Callable[[Any, Sequence[float]], tuple[str, float]]


@dataclass(frozen=True)
class SplitConfig:
    """拆分阈值（默认值来自 40–100s 缓存与实拍统计）。"""

    width_ratio: float = 1.70        # 候选：宽 >= 1.70 × 同帧中位牌宽（并排两张）
    height_ratio: float = 1.70       # 候选：高 >= 1.70 × 同帧中位牌高（叠放两张）
    min_abs_width: float = 150.0     # 并排拆分的绝对宽度下限（1920×1080 基准）
    min_abs_height: float = 90.0     # 叠放拆分的绝对高度下限
    dark_rel: float = 0.62           # 暗像素阈值 = 牌面亮度中位数 × dark_rel
    seam_dark_frac: float = 0.55     # 缝列/缝行：暗像素占比下限
    seam_min_run: int = 2            # 暗缝至少连续列/行数
    seam_center_band: tuple[float, float] = (0.22, 0.78)  # 暗缝中心允许在框内的相对位置
    seam_max_width_frac: float = 0.40  # 暗缝宽度不超过框宽/高的比例
    sub_w_range: tuple[float, float] = (0.45, 1.45)   # 子框宽 / 中位牌宽
    sub_h_range: tuple[float, float] = (0.45, 1.45)   # 子框高 / 中位牌高
    min_child_conf: float = 0.30     # 子框分类置信度下限（低于则整框回退）
    dup_center_ratio: float = 0.45   # 子框中心与其它行中心最小距离（× 中位牌宽）
    max_center_y_frac: float = 0.62  # 只处理桌面区（避开 y>0.62H 的本家手牌/副露行）


def _median(vals: Sequence[float]) -> float:
    v = sorted(float(x) for x in vals if x is not None)
    if not v:
        return 0.0
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def _box_wh(box: Sequence[float]) -> tuple[float, float]:
    return max(0.0, float(box[2]) - float(box[0])), max(0.0, float(box[3]) - float(box[1]))


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def frame_medians(rows: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """同帧桌面行的中位牌宽/牌高；无有效框时返回 (0, 0)。"""
    ws, hs = [], []
    for r in rows or ():
        b = r.get("box") if isinstance(r, dict) else None
        if not b or len(b) < 4:
            continue
        w, h = _box_wh(b)
        if w > 0 and h > 0:
            ws.append(w)
            hs.append(h)
    return _median(ws), _median(hs)


def split_axis(row: dict[str, Any], median_w: float, median_h: float,
               cfg: Optional[SplitConfig] = None) -> str:
    """返回候选拆分轴：'x'（左右并排，竖切）、'y'（上下叠放，横切）或 ''（不是候选）。"""
    cfg = cfg or SplitConfig()
    b = row.get("box") if isinstance(row, dict) else None
    if not b or len(b) < 4 or median_w <= 0 or median_h <= 0:
        return ""
    w, h = _box_wh(b)
    if w <= 0 or h <= 0:
        return ""
    wr, hr = w / median_w, h / median_h
    if w >= cfg.min_abs_width and wr >= cfg.width_ratio and wr >= hr:
        return "x"
    if h >= cfg.min_abs_height and hr >= cfg.height_ratio and hr > wr:
        return "y"
    return ""


def _gray_crop(frame: Any, box: Sequence[float]) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(frame)
    except Exception:
        return None
    if arr.size == 0 or arr.ndim < 2:
        return None
    fh, fw = arr.shape[:2]
    x1 = max(0, min(fw - 1, int(round(float(box[0])))))
    y1 = max(0, min(fh - 1, int(round(float(box[1])))))
    x2 = max(x1 + 1, min(fw, int(round(float(box[2])))))
    y2 = max(y1 + 1, min(fh, int(round(float(box[3])))))
    crop = arr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    if crop.ndim == 3:
        return crop.astype(np.float32).mean(axis=2)
    return crop.astype(np.float32)


def find_seam(frame: Any, box: Sequence[float], axis: str,
              cfg: Optional[SplitConfig] = None) -> Optional[tuple[int, int]]:
    """在框内沿 ``axis`` 找贯穿式暗缝（牌间缝）。

    返回暗缝在框内坐标的 ``(start, end)``（沿 axis 方向的局部索引，闭开区间），找不到返回 None。
    axis='x'：逐列统计中间 80% 高度内暗像素占比；axis='y'：逐行统计中间 80% 宽度。
    """
    cfg = cfg or SplitConfig()
    gray = _gray_crop(frame, box)
    if gray is None:
        return None
    h, w = gray.shape[:2]
    if axis == "x":
        prof = gray
    elif axis == "y":
        prof = gray.T
    else:
        return None
    n_long, n_short = prof.shape[1], prof.shape[0]
    if n_long < 8 or n_short < 6:
        return None
    band = prof[int(n_short * 0.10): max(int(n_short * 0.10) + 1, int(n_short * 0.90)), :]
    face = float(np.median(prof))
    if face <= 0:
        return None
    thr = max(12.0, cfg.dark_rel * face)
    dark_frac = (band < thr).mean(axis=0)
    is_seam = dark_frac >= cfg.seam_dark_frac
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n_long:
        if not is_seam[i]:
            i += 1
            continue
        j = i
        while j < n_long and is_seam[j]:
            j += 1
        runs.append((i, j))
        i = j
    best = None
    for s, e in runs:
        if e - s < cfg.seam_min_run:
            continue
        if (e - s) > cfg.seam_max_width_frac * n_long:
            continue
        mid = (s + e) / 2.0
        rel = mid / float(n_long)
        if not (cfg.seam_center_band[0] <= rel <= cfg.seam_center_band[1]):
            continue
        score = abs(rel - 0.5)
        if best is None or score < best[0]:
            best = (score, s, e)
    if best is None:
        return None
    return best[1], best[2]


def _sub_boxes(box: Sequence[float], axis: str, seam: tuple[int, int]) -> list[list[float]]:
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    s, e = seam
    if axis == "x":
        cut = x1 + (s + e) / 2.0
        return [[x1, y1, cut, y2], [cut, y1, x2, y2]]
    cut = y1 + (s + e) / 2.0
    return [[x1, y1, x2, cut], [x1, cut, x2, y2]]


def _sizes_ok(boxes: Sequence[Sequence[float]], median_w: float, median_h: float,
              cfg: SplitConfig) -> bool:
    for b in boxes:
        w, h = _box_wh(b)
        if not (cfg.sub_w_range[0] * median_w <= w <= cfg.sub_w_range[1] * median_w):
            return False
        if not (cfg.sub_h_range[0] * median_h <= h <= cfg.sub_h_range[1] * median_h):
            return False
    return True


def split_rows(
    rows: Sequence[dict[str, Any]],
    frame: Any = None,
    classify: Optional[Classifier] = None,
    cfg: Optional[SplitConfig] = None,
    median_w: Optional[float] = None,
    median_h: Optional[float] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """对一帧桌面行做合并框拆分，返回 ``(新行列表, 事件列表)``；不修改入参。

    - ``frame=None`` 或没有任何候选框时直接返回入参的浅拷贝（零改动）；
    - 每个候选框需同时通过暗缝证据、子框尺寸、与其它行不重复、子框分类置信度四道门，
      任一不满足就保留原行不拆（宁缺毋滥）；
    - 事件记录 ``parent_box / parent_tile / axis / seam / children / child_tiles / source``。
    """
    cfg = cfg or SplitConfig()
    out: list[dict[str, Any]] = [copy.deepcopy(r) for r in (rows or ())]
    if not out or frame is None:
        return out, []
    if median_w is None or median_h is None:
        mw, mh = frame_medians(out)
        median_w = mw if median_w is None else median_w
        median_h = mh if median_h is None else median_h
    if not median_w or not median_h or median_w <= 0 or median_h <= 0:
        return out, []

    events: list[dict[str, Any]] = []
    new_rows: list[dict[str, Any]] = []
    try:
        frame_h = float(np.asarray(frame).shape[0])
    except Exception:
        frame_h = 0.0
    for i, row in enumerate(out):
        if frame_h > 0 and row.get("box") and len(row["box"]) >= 4:
            if _center(row["box"])[1] > cfg.max_center_y_frac * frame_h:
                new_rows.append(row)
                continue
        axis = split_axis(row, median_w, median_h, cfg)
        if not axis:
            new_rows.append(row)
            continue
        box = row["box"]
        seam = find_seam(frame, box, axis, cfg)
        if seam is None:
            new_rows.append(row)
            continue
        subs = _sub_boxes(box, axis, seam)
        if not _sizes_ok(subs, median_w, median_h, cfg):
            new_rows.append(row)
            continue
        # 子框不能与其它已有行重复（排除父框自身）
        others = [_center(r["box"]) for j, r in enumerate(out) if j != i and r.get("box") and len(r["box"]) >= 4]
        dup = False
        for sb in subs:
            cx, cy = _center(sb)
            for ox, oy in others:
                if ((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5 < cfg.dup_center_ratio * median_w:
                    dup = True
                    break
            if dup:
                break
        if dup:
            new_rows.append(row)
            continue
        children: list[dict[str, Any]] = []
        ok = True
        for sb in subs:
            child = copy.deepcopy(row)
            child["box"] = [round(float(v), 1) for v in sb]
            child["split_from"] = [round(float(v), 1) for v in box[:4]]
            child["split_axis"] = axis
            child["split_parent_tile"] = str(row.get("tile") or "")
            if classify is not None:
                try:
                    tile, conf = classify(frame, child["box"])
                except Exception:
                    ok = False
                    break
                tile = str(tile or "")
                conf = float(conf or 0.0)
                if not tile or tile in ("?", "未知") or conf < cfg.min_child_conf:
                    ok = False
                    break
                child["tile"] = tile
                child["conf"] = round(conf, 3)
                child["cls_conf"] = round(conf, 3)
                child["cls_source"] = "det_box_split"
                if "class_top3" in child:
                    child["class_top3"] = []
            else:
                child["conf"] = round(float(row.get("conf") or 0.0) * 0.5, 3)
                child["cls_source"] = "det_box_split_inferred"
                child["split_inferred"] = True
            children.append(child)
        if not ok or len(children) != 2:
            new_rows.append(row)
            continue
        new_rows.extend(children)
        events.append({
            "parent_box": [round(float(v), 1) for v in box[:4]],
            "parent_tile": str(row.get("tile") or ""),
            "axis": axis,
            "seam": [int(seam[0]), int(seam[1])],
            "children": [c["box"] for c in children],
            "child_tiles": [c["tile"] for c in children],
            "source": "pixel" if classify is not None else "pixel_inferred",
        })
    return new_rows, events
