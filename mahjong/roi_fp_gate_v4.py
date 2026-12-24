# -*- coding: utf-8 -*-
"""多尺度 ROI 误检门控（纯函数，离线可测；不改生产）。

背景（R8-P10 实验三 + B4 离线测量）：把 0.8×/1.2× 缩放 ROI 直接接进 ``analyze_frame``
会让 280–320s 行 806→944、all 0.8557→0.7835（误检/冲突变多）。B4 对新框的测量显示：
新增框 conf 中位仅 0.18，绝大多数是低置信误检；只有极少数 conf>=0.45 且牌面清晰的框
落在 GT 附近。因此**多尺度 ROI 的增量框必须过严格门控**才允许进入，否则宁可不补。

门控（全部基于几何 + 概率 + 牌面质量，不读时间戳/帧号、不写死坐标→牌名）：
  G1 置信度：``conf >= min_conf``（默认 0.45，过滤低置信检测噪声）；
  G2 牌面质量：``face >= min_face``（米白牌面占比，过滤桌布/手/骰子盘）；
  G3 尺寸：宽/高落在同帧中位牌尺寸的 ``[size_lo, size_hi]`` 内；
  G4 位置去重：与任一已有框（base）或已接受新框中心距 > ``min_center_ratio × 中位牌宽``
     且 ``IoU <= max_iou``，避免同牌重复与冲突；
  G5 多尺度一致（可选，``require_multiscale=True``）：同一位置在 0.8× 与 1.2× 两个尺度
     都检出且牌名一致，才接受（进一步压误检，代价是漏掉只在一个尺度出现的真牌）。

建议接入点（本任务不改生产）：``vision_auto.analyze_frame`` 的 ROI 分支里，对每个缩放 ROI
的新增检测，先过 ``gate_extra_boxes(...)`` 再并入 ``table_rows`` 送分类复核；
或者只在召回优先模式（如主检测 0 框）下启用。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class RoiGateConfig:
    min_conf: float = 0.45
    min_face: float = 0.25
    size_lo: float = 0.60
    size_hi: float = 1.50
    min_center_ratio: float = 0.55   # 与已有框的最小中心距（× 中位牌宽）
    max_iou: float = 0.45            # 与已有框的最大 IoU
    require_multiscale: bool = False  # 是否要求 0.8×/1.2× 同牌名一致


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


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = _center(a)
    bx, by = _center(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def gate_extra_boxes(
    base_rows: Sequence[dict[str, Any]],
    extra_by_scale: dict[float, Sequence[dict[str, Any]]],
    *,
    median_w: float,
    median_h: float,
    cfg: RoiGateConfig | None = None,
    face_fn=None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """对多尺度 ROI 的新增框做门控，返回 ``(接受的新行, 拒绝记录)``。

    - ``base_rows``：当前帧已有生产行；
    - ``extra_by_scale``：``{scale: [{'box','tile','conf','face'?}, ...]}``；
    - ``face_fn(frame, box) -> float``：可选的牌面质量回调（缺省时若行里没有 ``face`` 字段则不检查 G2）；
    - 不修改入参；新行带 ``roi_gate='multiscale_v4'`` 标记。
    """
    cfg = cfg or RoiGateConfig()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    if median_w <= 0 or median_h <= 0:
        return accepted, rejected
    base_boxes = [r["box"] for r in base_rows if r.get("box") and len(r["box"]) >= 4]
    all_boxes = list(base_boxes)

    # 汇总所有尺度候选，按置信度降序处理（与 _dedupe_rows 一致的贪心顺序）
    cands: list[tuple[float, float, dict[str, Any]]] = []
    extra = {float(sc): lst for sc, lst in (extra_by_scale or {}).items()}
    for sc, lst in extra.items():
        for r in lst or ():
            if not r.get("box") or len(r["box"]) < 4:
                continue
            cands.append((float(r.get("conf") or 0.0), float(sc), r))
    cands.sort(key=lambda x: -x[0])

    for conf, sc, r in cands:
        box = r["box"]
        w, h = _wh(box)
        face = r.get("face")
        if face is None and face_fn is not None:
            try:
                face = float(face_fn(r.get("frame"), box))
            except Exception:
                face = None

        def _rej(reason: str) -> None:
            rejected.append({"box": [round(float(v), 1) for v in box[:4]],
                             "tile": str(r.get("tile") or ""), "conf": round(conf, 3),
                             "scale": sc, "reason": reason})

        if conf < cfg.min_conf:
            _rej("low_conf")
            continue
        if face is not None and float(face) < cfg.min_face:
            _rej("low_face")
            continue
        if not (cfg.size_lo * median_w <= w <= cfg.size_hi * median_w
                and cfg.size_lo * median_h <= h <= cfg.size_hi * median_h):
            _rej("bad_size")
            continue
        if any(_iou(box, b) > cfg.max_iou or _dist(box, b) <= cfg.min_center_ratio * median_w
               for b in all_boxes):
            _rej("near_existing")
            continue
        if cfg.require_multiscale:
            # 另一尺度是否也在同位置给出同名牌
            other = [q for s2, lst in extra.items() if abs(s2 - sc) > 1e-6
                     for q in (lst or ()) if q.get("box") and len(q["box"]) >= 4
                     and str(q.get("tile") or "") == str(r.get("tile") or "")
                     and _dist(box, q["box"]) <= cfg.min_center_ratio * median_w]
            if not other:
                _rej("no_multiscale_agree")
                continue
        nr = copy.deepcopy(r)
        nr["conf"] = round(conf, 3)
        nr["roi_gate"] = "multiscale_v4"
        nr["roi_scale"] = sc
        accepted.append(nr)
        all_boxes.append(box)
    return accepted, rejected
