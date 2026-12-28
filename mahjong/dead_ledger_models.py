# -*- coding: utf-8 -*-
"""死牌账本领域模型与几何/投票权重纯函数（DEAD_arch 等价拆分）。"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


_NO_NAME = ("", "?", None)


@dataclass
class DeadLedgerConfig:
    # ---- 契约固定字段（签名与默认值一字不差） ----
    match_px: float = 45.0
    cand_match_px: float = 50.0
    window_s: float = 3.0
    min_hits: int = 3
    min_vote_share: float = 0.7
    settle_dist_px: float = 25.0
    hand_band_y_ratio: float = 0.64
    cand_ttl_s: float = 4.0
    copies_limit: int = 4
    claim_policy: str = "keep"          # "keep" | "hide_river_keep_pool"
    enable_claim: bool = True           # 评测时对比 enable_claim True/False
    # ---- 可调物理/概率参数（非写死坐标/时间→牌名） ----
    min_sharpness_vote: float = 40.0    # 模糊帧不给牌名票
    min_quality_vote: float = 0.0       # 低于此质量不给牌名票
    min_top_score: float = 0.0          # 入帐时 top 牌名平均票权重下限
    min_age_s: float = 0.0              # 候选首见到入帐的最小持续时间
    min_settle_obs: int = 2             # 静止判定所需的最近观测数
    ema_alpha: float = 0.25             # 死牌锚点平滑系数
    ema_max_shift_tiles: float = 0.25   # 单帧锚点平滑最大偏移（牌宽倍数）
    vote_sharpness_cap: float = 600.0   # 清晰度权重归一化上限
    vote_det_base: float = 0.5          # 检测置信度权重基线
    claim_min_age_s: float = 3.0        # 死牌入帐多久后才允许判副露认领
    claim_move_dist_px: float = 180.0   # 附近出现副露组合的搜索半径
    claim_min_meld_rows: int = 2        # 认定副露形成所需的最少邻域副露带行
    min_dead_spacing_tiles: float = 0.0 # 新死牌与已有死牌的最小中心距（牌宽倍数）；0=不额外阻止
    min_det_agree: float = 0.0          # 入帐时「检测名 == 分类名」的观测占比下限（通用一致性门）
    repeat_obs_discount: float = 1.0    # 连续同特征重复观测的证据折扣（1=不折扣；<1 抑制重复框刷票）


@dataclass
class _Candidate:
    cid: int
    box: list[float]
    anchor: list[float]
    first_t: float
    last_t: float
    hits: int = 0
    votes: dict[str, float] = field(default_factory=dict)
    obs: deque = field(default_factory=deque)   # (t, tile, weight, box, det_tile, sharpness, quality)
    overflow: bool = False
    overflow_counted: bool = False
    last_pos_only_t: float = -1.0


@dataclass
class _DeadRow:
    row: dict[str, Any]
    last_seen_t: float
    observations: deque = field(default_factory=deque)  # 仅诊断用，不参与改名


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = _center(a)
    bx, by = _center(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _box_w(box: Sequence[float]) -> float:
    return max(20.0, float(box[2]) - float(box[0]))


def _row_vote_weight(r: Mapping[str, Any], cfg: DeadLedgerConfig) -> float:
    """通用质量权重：置信度 + 清晰度 + 质量综合，模糊帧不给牌名票。"""
    try:
        sharp = float(r.get("sharpness") or 0.0)
    except (TypeError, ValueError):
        sharp = 0.0
    try:
        qual = float(r.get("quality") or 0.0)
    except (TypeError, ValueError):
        qual = 0.0
    if sharp < cfg.min_sharpness_vote or qual < cfg.min_quality_vote:
        return 0.0
    try:
        det = float(r.get("det_conf") or r.get("conf") or 0.0)
    except (TypeError, ValueError):
        det = 0.0
    try:
        cls_c = float(r.get("cls_conf") or 0.0)
    except (TypeError, ValueError):
        cls_c = 0.0
    conf = 0.5 * det + 0.5 * max(det, cls_c)
    sharp_w = min(1.0, max(0.25, sharp / max(1.0, cfg.vote_sharpness_cap)))
    qual_w = min(1.0, max(0.25, qual)) if qual > 0.0 else 1.0
    return max(0.05, cfg.vote_det_base + conf) * sharp_w * qual_w
