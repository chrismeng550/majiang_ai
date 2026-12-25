# -*- coding: utf-8 -*-
"""残余位置 FP 的「行内证据维准入门」（D1-R2，接在 apply_fp_filter 之后）。

与上一轮 dead_dup_merge 的区别：本模块不做同名几何身份合并，也不硬砍
``track_state`` / ``misses``，而是组合行内证据字段（``class_conf`` / ``det_conf`` /
``share`` / ``association_score`` / ``assoc_candidates`` / ``candidates`` /
``uncertain`` / ``collision`` / ``reappeared`` / ``hits`` / ``locked``）做证据维准入，
以及「45px 内抢同一物理位置时只留证据更强的那条」的证据竞争择优。

设计约束：
- 纯函数：不修改输入列表与任何行 dict，返回新列表（保留行浅拷贝 ``dict(r)``），保留行相对顺序；
- 用户人工行（``user`` / ``user_fixed`` / ``source`` 或 ``label_source=='user'``）永不隐藏；
- ``enabled=False`` 原样返回全部行的浅拷贝（一键完全回退）；
- 只用通用证据统计特征，不写死时间戳 / 帧号 / 像素坐标 → 牌名规则；
- 默认参数即离线稠密+稀疏网格选出的推荐配置（见 report_d1_evidence_gate.md）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

_NO_NAME = ("", "?", None, "未知")


def _num(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _len(v: Any) -> int:
    try:
        return len(v)
    except (TypeError, ValueError):
        return 0


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5)


def _is_user_row(r: Mapping[str, Any]) -> bool:
    src = str(r.get("label_source") or r.get("source") or "")
    return bool(r.get("user") or r.get("user_fixed") or src == "user")


def evidence_score(r: Mapping[str, Any]) -> float:
    """行内证据强度（越高越可信），仅用于同位置竞争择优，不写死牌名/坐标。"""
    share = _num(r.get("share"), _num(r.get("conf")))
    cc = _num(r.get("class_conf"), 0.5)
    dc = _num(r.get("det_conf"), 0.5)
    ascore = min(1.5, _num(r.get("association_score"), 0.5))
    hits = min(12.0, _num(r.get("hits")))
    s = (
        1.0 * share
        + 0.35 * cc
        + 0.20 * dc
        + 0.15 * (ascore / 1.5)
        + 0.05 * (hits / 12.0)
    )
    if r.get("collision"):
        s -= 0.12
    if r.get("reappeared"):
        s -= 0.08
    if r.get("conflict"):
        s -= 0.10
    if r.get("uncertain"):
        s -= 0.10
    if r.get("moving"):
        s -= 0.05
    if r.get("locked"):
        s += 0.10
    if r.get("settled"):
        s += 0.05
    s -= 0.04 * max(0, _len(r.get("candidates")) - 1)
    return s


def apply_evidence_gate(
    rows: Sequence[Mapping[str, Any]],
    *,
    enabled: bool = True,
    now_t: float | None = None,
    tracks: Any = None,
    # 证据维准入交叉门（默认即推荐配置）
    class_conf_min: float = 0.50,
    det_conf_min: float = 0.0,
    low_det_class_pair: tuple[float, float] | None = (0.40, 0.80),
    low_share_class_pair: tuple[float, float] | None = (0.90, 0.80),
    reappeared_class_max: float = 0.80,
    uncertain_hits_max: int = 6,
    min_candidates_hide: int = 3,
    assoc_score_min: float = 0.0,
    score_min: float = 0.95,
    # 同位置证据竞争（>0 时启用：45px 内只留证据更强的一条）
    compete_px: float = 0.0,
    compete_min_gap: float = 0.15,
) -> list[dict]:
    """基于行内证据字段过滤残余 FP，并可选做「同位置证据竞争择优」。

    准入隐藏规则（仅对非用户行生效；满足任一即隐藏）：
      - ``class_conf < class_conf_min``：分类置信过低；
      - ``det_conf < low_det_class_pair[0] and class_conf < low_det_class_pair[1]``：检测+分类双低；
      - ``share < low_share_class_pair[0] and class_conf < low_share_class_pair[1]``：票分散+分类低；
      - ``reappeared and class_conf < reappeared_class_max``：重现轨迹叠加分类低；
      - ``uncertain and hits < uncertain_hits_max``：票不确定且命中少；
      - ``len(candidates) >= min_candidates_hide``：多候选投票分散（身份歧义）；
      - ``association_score < assoc_score_min``（默认 0 关闭）：关联分过低；
      - ``evidence_score(r) < score_min``：综合证据分过低（默认 0.95，推荐主门）。

    证据竞争（``compete_px > 0``）：中心距 <= ``compete_px`` 的两条中，若证据分差 >=
    ``compete_min_gap``，隐藏弱的一条（保留顺序以证据分优先，同分保原顺序）。
    """
    base = [dict(r) for r in (rows or ()) if isinstance(r, Mapping)]
    if not enabled:
        return base

    def _hide(r: Mapping[str, Any]) -> bool:
        if _is_user_row(r):
            return False
        cc = _num(r.get("class_conf"), 1.0)
        dc = _num(r.get("det_conf"), 1.0)
        share = _num(r.get("share"), 1.0)
        if class_conf_min > 0.0 and cc < class_conf_min:
            return True
        if det_conf_min > 0.0 and dc < det_conf_min:
            return True
        if low_det_class_pair is not None and dc < low_det_class_pair[0] and cc < low_det_class_pair[1]:
            return True
        if low_share_class_pair is not None and share < low_share_class_pair[0] and cc < low_share_class_pair[1]:
            return True
        if r.get("reappeared") and cc < reappeared_class_max:
            return True
        if r.get("uncertain") and _num(r.get("hits"), 999) < uncertain_hits_max:
            return True
        if min_candidates_hide > 0 and _len(r.get("candidates")) >= min_candidates_hide:
            return True
        if assoc_score_min > 0.0 and _num(r.get("association_score"), 9.0) < assoc_score_min:
            return True
        if score_min > 0.0 and evidence_score(r) < score_min:
            return True
        return False

    kept = [r for r in base if not _hide(r)]

    if compete_px and compete_px > 0.0 and len(kept) >= 2:
        scores = [evidence_score(r) for r in kept]
        order = sorted(range(len(kept)), key=lambda i: (-scores[i], i))
        dropped: set[int] = set()
        chosen: list[int] = []
        for i in order:
            b = kept[i].get("box")
            if not b or len(b) < 4:
                chosen.append(i)
                continue
            cx, cy = _center(b)
            dup = False
            for j in chosen:
                rb = kept[j].get("box")
                if not rb or len(rb) < 4:
                    continue
                jx, jy = _center(rb)
                if math.hypot(cx - jx, cy - jy) <= compete_px and (scores[i] - scores[j]) >= compete_min_gap:
                    dup = True
                    break
            if dup:
                dropped.add(i)
            else:
                chosen.append(i)
        kept = [kept[i] for i in range(len(kept)) if i not in dropped]

    return kept
