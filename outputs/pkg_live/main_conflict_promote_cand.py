# -*- coding: utf-8 -*-
"""主线 P1.2 候选：已锁牌名的多帧强证据一致改判（conflict promote）。

背景（2026-12-25 稠密/稀疏取证）：约 1/3 的"位置对但牌名错"行属于 label_lag——
轨迹本帧匹配到的检测/分类已经给出正确牌名（cls_conf 0.98~0.999、清晰度 366~1038），
但改判被三条规则挡住：
  ① label_lock（默认 True, label_lock_hits=3）+ 检测不同向/质量<1 → 只记 label_conflict 不改写；
  ② moving / reid_active 态下 stable refresh 的 eligible 不成立（每帧清空 refresh 证据）；
  ③ live_tracking 下无 cls_tile（已知框跳过分类）→ 完全不给牌名证据。
结果：牌名长期卡在错值上，用户看到的就是"记录变来变去/一直不对"。

本模块只给纯函数判定：单帧强证据仍然不改已锁牌名（不回到每帧刷新），
只有"窗口内多帧、同一牌名、分类强置信且检测同向"才允许改判。
默认不接入生产；参数全部是通用物理/统计量（帧数、秒、置信度）。
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

Evidence = Tuple[float, str]   # (t, tile)


def conflict_promote_decision(
    *,
    label: str,
    cls_tile: str,
    cls_conf: float,
    det_tile: str,
    quality: float,
    history: Sequence[Evidence],
    now_t: float,
    min_conf: float = 0.95,
    min_frames: int = 3,
    window_s: float = 6.0,
    require_det_agree: bool = True,
    min_quality: float = 1.0,
) -> Tuple[bool, List[Evidence]]:
    """返回 ``(是否允许改判, 更新后的证据历史)``。

    规则：
      - 没有分类证据 / 与当前牌名相同 / 分类置信不足 / 画质不足 / 检测不同向 → 本帧不计入，
        也不清空历史（避免单帧抖动把已累积的一致证据抹掉）；历史按 ``window_s`` 过期。
      - 计入的帧必须与历史里已有牌名一致；出现不同牌名则历史重置为新牌名。
      - 窗口内同一牌名累计达到 ``min_frames`` 帧 → 允许改判。
    """
    hist: List[Evidence] = [(float(t), str(tile)) for t, tile in history
                            if (float(now_t) - float(t)) <= window_s]
    tile = str(cls_tile or "")
    if not tile or tile == str(label or ""):
        return False, hist
    if float(cls_conf) < float(min_conf):
        return False, hist
    if float(quality) < float(min_quality):
        return False, hist
    if require_det_agree and str(det_tile or "") != tile:
        return False, hist
    if hist and any(t2 != tile for _t, t2 in hist):
        hist = []
    hist.append((float(now_t), tile))
    if len(hist) >= int(min_frames):
        return True, hist
    return False, hist
