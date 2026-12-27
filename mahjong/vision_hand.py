"""感知层手牌候选与修复 Mixin（PERC_arch 第五步）。

从 mahjong/vision_auto.GlassesVision 逐字搬入手牌候选、聚类、裁剪与oversize/缺口修复方法；
共享 self 状态与 _detect_hand_yolo / _classify_boxes_single 由宿主 GlassesVision 经 MRO 提供。
共享常量与纯函数辅助在 Mixin 定义之后从 vision_auto 单一来源导入，避免循环导入。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import cv2
import numpy as np


class GlassesVisionHandMixin:
    """手牌候选与修复方法集合；不定义 __init__，共享宿主实例状态。"""


    def _hand_candidates(
        self, frame: np.ndarray, dets: Sequence[Mapping[str, Any]], allowed: set[str]
    ) -> list[dict[str, Any]]:
        """汇总 D-FINE 与 YOLO 的手牌候选框（已剔除合并框与越界框）。"""
        h, w = frame.shape[:2]
        cands: list[dict[str, Any]] = []
        for d in dets:
            if d["tile"] not in allowed:
                continue
            x1, y1, x2, y2 = (float(v) for v in d["box"])
            bw, bh = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if cy < HAND_ZONE_Y * h:
                continue
            if bw < 0.025 * w or bw > 0.18 * w or bh < 0.10 * h or bh > 0.25 * h:
                continue
            if not (HAND_RATIO[0] <= bw / max(1.0, bh) <= HAND_RATIO[1]):
                continue
            if float(d.get("conf") or 0.0) < HAND_MIN_CONF:
                continue
            cands.append({**d, "src": "det"})
        if len(cands) >= HAND_YOLO_SKIP_MIN:
            # D-FINE 已经覆盖整排手牌（实测多数帧识别结果与叠加 YOLO 完全一致）：不再跑 YOLO（~170ms）。
            # 只有 D-FINE 手牌候选不足（被手挡/只认出几张）时才用 YOLO 补充检测兜底。
            return cands
        for d in self._detect_hand_yolo(frame):
            if d["tile"] in allowed:
                cands.append(d)
        return cands

    @staticmethod
    def _cluster_candidates(cands: Sequence[Mapping[str, Any]]) -> list[list[dict[str, Any]]]:
        """把指向同一张牌的多个候选框（不同模型/锚点）聚成一簇。"""
        clusters: list[list[dict[str, Any]]] = []
        for c in sorted(cands, key=lambda r: -float(r.get("conf") or 0.0)):
            for cl in clusters:
                if _same_tile(c["box"], cl[0]["box"]):
                    cl.append(dict(c))
                    break
            else:
                clusters.append([dict(c)])
        return clusters

    @staticmethod
    def _hand_stage1_tensors(frame: np.ndarray, cluster: Sequence[Mapping[str, Any]]) -> list[np.ndarray]:
        """手牌首轮：簇内每个候选框裁 1 张（等比补边、上下扩 4%）。"""
        tensors: list[np.ndarray] = []
        for cand in cluster:
            crop = _crop_region(frame, cand["box"], trim_x=0.0, pad_y=0.04)
            if crop is not None:
                tensors.append(_to_cls_tensor(crop, mode="letter"))
        return tensors

    @staticmethod
    def _hand_tta_tensors(frame: np.ndarray, cluster: Sequence[Mapping[str, Any]]) -> list[np.ndarray]:
        """手牌复核：最高置信度候选框 × 多种裁剪（含水平翻转），用于首轮置信度低的牌。"""
        best = max(cluster, key=lambda c: float(c.get("conf") or 0.0))
        tensors: list[np.ndarray] = []
        for trim_x, pad_y in HAND_CROP_VARIANTS:
            base = _crop_region(frame, best["box"], trim_x=trim_x, pad_y=pad_y)
            if base is None:
                continue
            tensors.append(_to_cls_tensor(base, mode="letter"))
            tensors.append(_to_cls_tensor(cv2.flip(base, 1), mode="letter"))
        return tensors

    def _rescue_hand_oversize(
        self, frame: np.ndarray, dets: Sequence[Mapping[str, Any]],
        hand_rows: Sequence[Mapping[str, Any]], allowed: set[str],
    ) -> tuple[list[dict[str, Any]], set[int]]:
        """把紧贴手牌带、被桌面牌 oversize 规则拒掉的检测框按手牌回收。

        条件：面积超过 ``TABLE_MAX_AREA_FRAC``（本来会被桌面牌拒掉）、框底进入手牌带或中心距
        ``HAND_ZONE_Y`` 不超过 ``HAND_OVERSIZE_SLACK``、高度在手牌范围内、宽度不超过
        ``HAND_OVERSIZE_MAX_W`` 张手牌、检测置信度 >= ``HAND_MIN_CONF``。
        宽度超过 ``HAND_SPLIT_RATIO`` 张手牌时按等宽拆成 2 张分别分类；任一子框置信度低于
        ``HAND_SPLIT_MIN`` 就整框不回收（宁缺毋滥）。已被手牌候选收进去的框（中心落在某张已识别
        手牌框内或与之高度重合）跳过，避免同一张牌在手牌结果里出现两次。
        返回 ``(新行, 被回收的检测下标集合)``。
        """
        h, w = frame.shape[:2]
        zone_y = HAND_ZONE_Y * h
        widths = sorted(float(r["box"][2]) - float(r["box"][0]) for r in hand_rows if r.get("box"))
        med_w = widths[len(widths) // 2] if widths else 0.075 * w
        if med_w <= 1.0:
            return [], set()
        rows: list[dict[str, Any]] = []
        ids: set[int] = set()
        known_boxes = [r["box"] for r in hand_rows if r.get("box") and len(r["box"]) >= 4]
        for i, d in enumerate(dets):
            if d.get("tile") not in allowed:
                continue
            x1, y1, x2, y2 = (float(v) for v in d["box"])
            bw, bh = x2 - x1, y2 - y1
            if bw * bh <= TABLE_MAX_AREA_FRAC * w * h:
                continue
            # 已在手牌候选里（中心落在某张已识别手牌框内 / 与手牌框 IoU 高）的框不再回收，避免重复输出
            if _box_in_known(d["box"], known_boxes) or any(
                _iou(d["box"], kb) >= 0.5 for kb in known_boxes
            ):
                continue
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            if y2 < zone_y or cy < zone_y - HAND_OVERSIZE_SLACK * h:
                continue
            if bh < 0.10 * h or bh > 0.25 * h:
                continue
            if bw > 2.0 * bh:
                continue                      # 扁平宽框是横放的副露/桌面牌，不是立着的手牌
            if bw > HAND_OVERSIZE_MAX_W * med_w:
                continue
            if float(d.get("conf") or 0.0) < HAND_MIN_CONF:
                continue
            k = 2 if bw > HAND_SPLIT_RATIO * med_w else 1
            step = bw / k
            sub_boxes = [[x1 + step * j, y1, x1 + step * (j + 1), y2] for j in range(k)]
            preds = self._classify_boxes_single(frame, sub_boxes, allowed)
            if any(p is None or p[1] < HAND_SPLIT_MIN for p in preds):
                continue
            for box, pred in zip(sub_boxes, preds):
                tile, conf = pred
                rows.append({
                    "tile": tile, "conf": round(float(conf), 3),
                    "box": [round(float(v), 1) for v in box],
                    "repaired": "oversize", "model_tile": str(d.get("tile") or ""),
                })
            ids.add(i)
        return rows, ids

    def _repair_hand_rows(
        self, frame: np.ndarray, rows: Sequence[Mapping[str, Any]], allowed: set[str]
    ) -> tuple[list[dict[str, Any]], int]:
        """按相邻牌等宽间距修手牌检测：拆开“两张挤成一个宽框”、补上相邻牌之间的缺口漏检。

        - 合并框：宽度 > 1.55 × 中位牌宽 → 按等宽切成 2~3 个子框分别分类，全部子框置信度
          ≥ ``HAND_SPLIT_MIN`` 才替换（否则保持原框，避免把倾斜的大牌拆坏）；
        - 缺口：相邻两框中心距在 1.6~2.6 倍中位间距之间（正好少一张牌的位置）→ 裁中间那块
          分类，置信度 ≥ ``HAND_GAP_MIN`` 才补上（带 ``repaired="gap"`` 标记）。
        返回 ``(新的行列表, 修复数量)``。
        """
        items = [dict(r) for r in rows if isinstance(r, Mapping) and r.get("box")]
        if len(items) < HAND_REPAIR_MIN_ROWS:
            return items, 0
        widths = sorted(float(r["box"][2]) - float(r["box"][0]) for r in items)
        heights = sorted(float(r["box"][3]) - float(r["box"][1]) for r in items)
        med_w = widths[len(widths) // 2]
        med_h = heights[len(heights) // 2]
        if med_w <= 1.0 or med_h <= 1.0:
            return items, 0
        repaired = 0

        # 1) 拆合并框
        split_items: list[dict[str, Any]] = []
        for r in items:
            x1, y1, x2, y2 = (float(v) for v in r["box"])
            bw = x2 - x1
            if bw > HAND_SPLIT_RATIO * med_w:
                k = int(round(bw / med_w))
                k = max(2, min(3, k))
                sub_boxes = []
                step = bw / k
                for j in range(k):
                    sub_boxes.append([x1 + step * j, y1, x1 + step * (j + 1), y2])
                preds = self._classify_boxes_single(frame, sub_boxes, allowed)
                if all(p is not None and p[1] >= HAND_SPLIT_MIN for p in preds):
                    for box, (tile, conf) in zip(sub_boxes, preds):
                        split_items.append({
                            "tile": tile, "conf": round(float(conf), 3),
                            "box": [round(float(v), 1) for v in box],
                            "repaired": "split", "model_tile": str(r.get("tile") or ""),
                        })
                    repaired += 1
                    continue
            split_items.append(r)
        items = sorted(split_items, key=lambda r: float(r["box"][0]))

        # 2) 检查缺口：相邻中心距明显大于正常间距 → 中间缺了一张
        if len(items) < 2:
            return items, repaired
        centers = [(float(r["box"][0]) + float(r["box"][2])) / 2.0 for r in items]
        gaps = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
        pos_gaps = sorted(g for g in gaps if g > 0.5 * med_w)
        if not pos_gaps:
            return items, repaired
        med_gap = pos_gaps[len(pos_gaps) // 2]
        if med_gap <= 1.0:
            return items, repaired
        gap_boxes: list[tuple[int, list[float]]] = []
        for i, gap in enumerate(gaps):
            if len(gap_boxes) >= 2:
                break
            if HAND_GAP_MIN_RATIO * med_gap <= gap <= HAND_GAP_MAX_RATIO * med_gap:
                mid = (centers[i] + centers[i + 1]) / 2.0
                x1 = mid - med_w / 2.0
                x2 = mid + med_w / 2.0
                y1 = min(float(items[i]["box"][1]), float(items[i + 1]["box"][1]))
                y2 = y1 + med_h
                gap_boxes.append((i, [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]))
        if not gap_boxes:
            return items, repaired
        preds = self._classify_boxes_single(frame, [b for _, b in gap_boxes], allowed)
        additions: dict[int, list[dict[str, Any]]] = {}
        for (idx, box), pred in zip(gap_boxes, preds):
            if pred is None or pred[1] < HAND_GAP_MIN:
                continue
            tile, conf = pred
            additions.setdefault(idx, []).append({
                "tile": tile, "conf": round(float(conf), 3), "box": box,
                "repaired": "gap",
            })
            repaired += 1
        if additions:
            merged: list[dict[str, Any]] = []
            for i, r in enumerate(items):
                merged.append(r)
                merged.extend(additions.get(i, []))
            items = merged
        return items, repaired


# 共享常量/纯函数辅助由 vision_auto 单一来源提供；放在 Mixin 之后导入，两种导入顺序均无循环。
from mahjong.vision_auto import (  # noqa: E402
    HAND_CROP_VARIANTS,
    HAND_GAP_MAX_RATIO,
    HAND_GAP_MIN,
    HAND_GAP_MIN_RATIO,
    HAND_MIN_CONF,
    HAND_OVERSIZE_MAX_W,
    HAND_OVERSIZE_SLACK,
    HAND_REPAIR_MIN_ROWS,
    HAND_RATIO,
    HAND_SPLIT_MIN,
    HAND_SPLIT_RATIO,
    HAND_YOLO_SKIP_MIN,
    HAND_ZONE_Y,
    TABLE_MAX_AREA_FRAC,
    _box_in_known,
    _crop_region,
    _iou,
    _same_tile,
    _to_cls_tensor,
)
