# -*- coding: utf-8 -*-
"""RT 1500 轮候选：known 匹配探针（MAHJONG_KNOWN_MATCH_PROBE，默认 0）。

归因前提（RT 1400 已核对）：known_boxes 命中率行均 68-73%，与遥测 misses==0 行占比
（89%）差 ~20pp；差额卡在两处之一——
  (a) locked_boxes 资格过滤：misses>2 / moving / OCCLUDED 轨迹不进 known 供给；
  (b) _box_in_known 匹配容差：IoU>=0.30 或 中心距<=0.25 且面积比 0.55-1.8 才算命中。
本探针只观测不改判定：在 _stage_table_refine 层（与 1390 refine_all_rows/known_hit
口径一致）对「未命中 known 的行」逐个计算与全部已知框的最大 IoU 与归一化中心距，
按宽于生产阈值的"容差带"分类：
  - tolerance_miss：未命中生产阈值，但 IoU>=0.15 或中心距<=0.45（提高容差就能命中——
    K1 应改匹配容差这头）；
  - truly_new：连放宽容差都够不着（资格过滤把牌踢出供给，或真是新牌——
    K1 应改 locked_boxes 资格过滤这头）。
纯实例级包装（analyze_frame 的 _stage_table_refine 方法），默认关时空操作；
探针数据写 stats 计数器 + 每帧明细环形缓冲（最近 64 帧），零判定交互。
"""
from __future__ import annotations

import os
from collections import deque
from typing import Any, Mapping, Optional, Sequence

# 生产阈值（与 vision_features._box_in_known 一致，只读参照）
PROD_IOU = 0.30
PROD_CENTER = 0.25
PROD_RATIO_LO, PROD_RATIO_HI = 0.55, 1.8
# 容差带阈值（探针口径：介于生产阈值与"相邻牌间距"之间）
LOOSE_IOU = 0.15
LOOSE_CENTER = 0.45


def probe_enabled(env: Mapping[str, str] | None = None) -> bool:
    e = env if env is not None else os.environ
    return str(e.get("MAHJONG_KNOWN_MATCH_PROBE", "0")).strip().lower() not in (
        "0", "false", "off", "no", "")


def _norm_center_dist(box: Sequence[float], kb: Sequence[float]) -> tuple[float, float]:
    """中心距按 max(bw,kw)/max(bh,kh) 归一（与 _box_in_known 同款分母）。返回 (dx, dy)。"""
    bcx = (float(box[0]) + float(box[2])) / 2.0
    bcy = (float(box[1]) + float(box[3])) / 2.0
    bw = max(1.0, float(box[2]) - float(box[0]))
    bh = max(1.0, float(box[3]) - float(box[1]))
    kw = max(1.0, float(kb[2]) - float(kb[0]))
    kh = max(1.0, float(kb[3]) - float(kb[1]))
    kcx = (float(kb[0]) + float(kb[2])) / 2.0
    kcy = (float(kb[1]) + float(kb[3])) / 2.0
    return abs(bcx - kcx) / max(bw, kw), abs(bcy - kcy) / max(bh, kh)


def probe_known_match(box: Sequence[float], known: Sequence[Sequence[float]]) -> dict:
    """单行 vs 已知框集的匹配画像纯函数。

    返回 {"best_iou": float, "best_center": float, "best_ratio": float, "verdict": str}：
    - verdict="tolerance_miss"：未达生产阈值（IoU>=0.30 或 中心<=0.25 且 ratio 0.55-1.8），
      但达到放宽阈值（IoU>=0.15 或 中心<=0.45 且 ratio 0.30-2.5）——容差带内差一点；
    - verdict="truly_new"：放宽阈值也够不着；
    - 无已知框 → "no_known"。
    best_* 取「最接近生产阈值的那张已知框」上的值（中心距取 dx/dy 的最大值，与生产同口径）。
    """
    out = {"best_iou": 0.0, "best_center": 1e9, "best_ratio": 0.0, "verdict": "no_known"}
    if not known:
        return out
    bw = max(1.0, float(box[2]) - float(box[0]))
    bh = max(1.0, float(box[3]) - float(box[1]))
    b_area = bw * bh
    best_score = -1e9  # 越接近 0 越接近生产命中
    for kb in known:
        if kb is None or len(kb) < 4:
            continue
        from .tm_geometry import box_iou
        iou = float(box_iou(box, kb))
        dx, dy = _norm_center_dist(box, kb)
        center = max(dx, dy)
        kw = max(1.0, float(kb[2]) - float(kb[0]))
        kh = max(1.0, float(kb[3]) - float(kb[1]))
        ratio = b_area / max(1.0, kw * kh)
        # 生产命中距离：IoU 差、中心差（ratio 不满足时加罚）
        prod_hit = iou >= PROD_IOU or (center <= PROD_CENTER and PROD_RATIO_LO <= ratio <= PROD_RATIO_HI)
        if prod_hit:
            return {"best_iou": iou, "best_center": center, "best_ratio": ratio,
                    "verdict": "prod_hit"}
        # 距生产的接近度（负值，越大越近）：IoU 主导，其次中心
        score = max(iou - PROD_IOU, -(center - PROD_CENTER)) - (
            0.0 if PROD_RATIO_LO <= ratio <= PROD_RATIO_HI else 0.5)
        if score > best_score:
            best_score = score
            out["best_iou"], out["best_center"], out["best_ratio"] = iou, center, ratio
    if best_score < -1e8:
        return out
    loose_hit = (out["best_iou"] >= LOOSE_IOU
                 or (out["best_center"] <= LOOSE_CENTER and 0.30 <= out["best_ratio"] <= 2.5))
    out["verdict"] = "tolerance_miss" if loose_hit else "truly_new"
    return out


def install_known_match_probe(engine: Any, *, enabled: bool = False,
                              keep_frames: int = 64) -> dict:
    """实例级包装 GlassesVision._stage_table_refine：观测未命中行的匹配画像（默认关，幂等）。

    只记数据不改判定：todo 行集合、cls_skipped 标记、_refine_table_rows 调用全部原样透传。
    stats 计数器 + 最近 keep_frames 帧明细（per_frame deque，含每未命中行的 verdict）。
    """
    stats = {"enabled": bool(enabled), "installed": False, "frames": 0,
             "rows_all": 0, "rows_hit": 0, "tolerance_miss": 0, "truly_new": 0}
    if not enabled:
        return stats
    if getattr(engine, "_known_match_probe_installed", False):
        return engine._known_match_probe_stats
    orig_refine = engine._stage_table_refine
    per_frame: deque = deque(maxlen=max(1, int(keep_frames)))
    stats["_per_frame"] = per_frame

    def wrapped_refine(frame, table_rows, allowed, known_boxes, *a, **kw):
        # 实例属性赋值不自动绑定 self：orig_refine 已是绑定方法，包装签名无 self
        try:
            rows_all = len(table_rows or ())
            known = [list(b[:4]) for b in (known_boxes or ()) if b is not None and len(b) >= 4]
            detail = {"rows_all": rows_all, "known_n": len(known), "rows": []}
            if rows_all:
                stats["frames"] += 1
                stats["rows_all"] += rows_all
                n_hit = 0
                for r in (table_rows or ()):
                    box = r.get("box")
                    if not box or len(box) < 4:
                        continue
                    prof = probe_known_match(box, known)
                    if prof["verdict"] == "prod_hit":
                        n_hit += 1
                    else:
                        stats[prof["verdict"]] = stats.get(prof["verdict"], 0) + 1
                        detail["rows"].append({
                            "tile": str(r.get("det_tile") or r.get("tile") or ""),
                            "verdict": prof["verdict"],
                            "iou": round(prof["best_iou"], 3),
                            "center": round(prof["best_center"], 3),
                            "ratio": round(prof["best_ratio"], 3),
                        })
                stats["rows_hit"] += n_hit
                detail["rows_hit"] = n_hit
                per_frame.append(detail)
        except Exception:
            pass  # 探针绝不影响判定链
        return orig_refine(frame, table_rows, allowed, known_boxes, *a, **kw)

    engine._stage_table_refine = wrapped_refine
    engine._known_match_probe_installed = True
    engine._known_match_probe_stats = stats
    stats["installed"] = True
    return stats
