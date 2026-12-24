# -*- coding: utf-8 -*-
"""模型 B5（离线候选）：早期轨迹保守锁牌门。

只新增文件，不接入 ``table_memory.py`` / ``vision_auto.py`` / ``live_server.py``。

问题背景（B5 实测，见 ``outputs/pkg_live/report_model_b5.md``）：
  1. 会话早期（first_t - deal_t <= 4s）的轨迹在首帧就锁牌名，首帧 det/cls 置信度偏低时
     容易被锁错，且后续 refresh 才慢慢纠正；这些错牌长期留在“未归属/记牌历史”里。
  2. 位于本家手牌带的检测（tid8，y≈700/1080）会被当桌面出牌锁成 ``5筒`` 并进入
     ``history_rows()``，而 74.2s 单帧桌面 ROI 里根本没有 5筒 → 用户看到“下面没有 5筒却识别 5筒”。

设计原则（红线：不写死时间戳/帧号/坐标→牌名）：
  - 全部规则只基于几何（手牌带 / 与本家手牌框重合）、概率（cls 置信度、Top3 领先差、
    det 置信度）和时间一致性（首次出现距发牌多久、多帧复核次数）。
  - 纯函数：输入只读 dict，返回新的 dict（行与历史均为浅拷贝后的新 dict，绝不改动输入）。
  - 只做“锁牌/是否进入未归属栏的保守门”，不碰轨迹关联、身份重绑、归属轮转。

用法::

    from mahjong.early_lock_v5 import apply_early_lock_v5, EarlyLockConfig
    out = apply_early_lock_v5({
        "t": 74.2, "deal_t": 42.1, "rows": tracked_rows, "history": history_rows,
        "seen": {tid: n_frames}, "frame_w": 1920, "frame_h": 1080,
    }, cfg=EarlyLockConfig(), mode="full")
    visible = out["rows"]      # 可展示的桌面行
    history = out["history"]   # 可进入未归属/牌河的历史行
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class EarlyLockConfig:
    """早期保守锁牌门参数（全部为几何/概率/时间阈值，无牌名或帧号）。"""

    early_window_s: float = 4.0        # 距发牌 <= 该秒数算“早期轨迹”
    min_cls_conf: float = 0.70         # 分类复核置信度低于此值视为弱证据
    min_top3_margin: float = 0.30      # Top1 - Top2 低于此值视为分类摇摆
    min_det_conf: float = 0.35         # 检测置信度低于此值视为弱证据
    min_hits: int = 2                  # 命中帧数少于此值视为未稳定
    min_observations: int = 3          # 弱证据早期轨迹须复核达到该帧数才放行
    hand_band_y: float = 0.64          # 中心 y / h >= 该比例视为本家手牌带（生产 HAND_ZONE_Y=0.67）
    hand_box_margin_px: float = 20.0   # 与本家手牌框重合的判定外扩像素
    drop_deferred_from_visible: bool = True  # 未复核通过的早期行是否不进可见牌


DEFAULT_EARLY_LOCK = EarlyLockConfig()


def _center(row: Mapping[str, Any]) -> tuple[float, float] | None:
    box = row.get("box")
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        cx, cy = row.get("cx"), row.get("cy")
        if cx is None or cy is None:
            return None
        return float(cx), float(cy)
    return (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0


def _top3(row: Mapping[str, Any]) -> tuple[float, float]:
    """返回 (top1 概率, top1-top2 领先差)；无 Top3 时返回 (0, 0)。"""
    top3 = row.get("class_top3") or []
    if not isinstance(top3, (list, tuple)) or not top3:
        return 0.0, 0.0
    try:
        ps = sorted((float(x.get("p") or 0.0) for x in top3[:3] if isinstance(x, Mapping)), reverse=True)
    except (TypeError, ValueError):
        return 0.0, 0.0
    if not ps:
        return 0.0, 0.0
    return ps[0], (ps[0] - ps[1] if len(ps) > 1 else ps[0])


def _in_hand_band(row: Mapping[str, Any], w: float, h: float,
                  hand_boxes: Sequence[Sequence[float]], cfg: EarlyLockConfig) -> bool:
    """中心落在手牌带，或框与本家手牌框（允许外扩）重合。"""
    c = _center(row)
    if c is None or h <= 0:
        return False
    cx, cy = c
    if cy / h >= cfg.hand_band_y:
        return True
    box = row.get("box")
    if box is None or len(box) < 4:
        return False
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    m = cfg.hand_box_margin_px
    for hb in hand_boxes or ():
        if hb is None or len(hb) < 4:
            continue
        if x1 <= float(hb[2]) + m and x2 >= float(hb[0]) - m and y1 <= float(hb[3]) + m and y2 >= float(hb[1]) - m:
            return True
    return False


def _weak_evidence(row: Mapping[str, Any], cfg: EarlyLockConfig) -> list[str]:
    """早期行证据不足的原因列表（空列表 = 证据足够）。"""
    reasons: list[str] = []
    if row.get("cls_skipped"):
        reasons.append("cls_skipped")
    cls_conf = row.get("cls_conf")
    if cls_conf is None:
        cls_conf = row.get("conf")
    try:
        cls_conf = float(cls_conf or 0.0)
    except (TypeError, ValueError):
        cls_conf = 0.0
    top1, margin = _top3(row)
    if top1 > 0 and cls_conf < cfg.min_cls_conf:
        reasons.append(f"cls_conf={cls_conf:.3f}<{cfg.min_cls_conf}")
    if top1 > 0 and margin < cfg.min_top3_margin:
        reasons.append(f"top3_margin={margin:.3f}<{cfg.min_top3_margin}")
    det_conf = row.get("det_conf")
    try:
        det_conf = float(det_conf or 0.0)
    except (TypeError, ValueError):
        det_conf = 0.0
    if row.get("det_conf") is not None and det_conf < cfg.min_det_conf:
        reasons.append(f"det_conf={det_conf:.3f}<{cfg.min_det_conf}")
    hits = row.get("hits")
    if hits is not None and int(hits or 0) < cfg.min_hits:
        reasons.append(f"hits={int(hits or 0)}<{cfg.min_hits}")
    return reasons


def _tid(row: Mapping[str, Any]) -> Any:
    return row.get("track_id") if row.get("track_id") is not None else row.get("tid")


def _is_early(row: Mapping[str, Any], t: float, deal_t: float | None, cfg: EarlyLockConfig) -> bool:
    if deal_t is None:
        return False
    ft = row.get("first_t")
    if ft is None:
        ft = t
    try:
        return float(ft) - float(deal_t) <= cfg.early_window_s
    except (TypeError, ValueError):
        return False


def apply_early_lock_v5(
    state: Mapping[str, Any],
    cfg: EarlyLockConfig = DEFAULT_EARLY_LOCK,
    *,
    mode: str = "full",
) -> dict[str, Any]:
    """早期轨迹保守锁牌门（纯函数）。

    Args:
        state: 只读输入，可含 ``t / deal_t / rows / history / hand_boxes / seen /
            frame_w / frame_h``。``seen`` 为 ``track_id -> 已复核帧数`` 的映射（由调用方
            跨帧累积；缺省 0）。所有字段均可选，缺失时安全降级。
        cfg: 阈值配置。
        mode: ``full``（手牌带 + 早期弱证据）、``hand_only``、``early_only``。

    Returns:
        ``{"rows", "history", "decisions", "defer_ids", "hand_ids", "stats"}``；
        ``rows``/``history`` 中每条 dict 都是原行的拷贝，可能附加 ``early_lock_v5``
        与 ``weak_early`` / ``tentative`` / ``excluded`` 标记。
    """
    if mode not in ("full", "hand_only", "early_only"):
        raise ValueError(f"unknown mode: {mode}")
    cfg = cfg or DEFAULT_EARLY_LOCK
    use_hand = mode in ("full", "hand_only")
    use_early = mode in ("full", "early_only")

    t = float(state.get("t") or 0.0)
    deal_t = state.get("deal_t")
    deal_t = float(deal_t) if deal_t is not None else None
    w = float(state.get("frame_w") or 1920.0)
    h = float(state.get("frame_h") or 1080.0)
    hand_boxes = state.get("hand_boxes") or ()
    seen = state.get("seen") or {}
    in_rows = state.get("rows") or ()
    in_hist = state.get("history") or ()

    decisions: dict[Any, dict[str, Any]] = {}
    out_rows: list[dict[str, Any]] = []
    out_hist: list[dict[str, Any]] = []
    stats = {"in_rows": len(in_rows), "in_history": len(in_hist),
             "hand_excluded": 0, "early_deferred": 0, "early_passed": 0,
             "history_dropped": 0}

    def _decide_one(row: Mapping[str, Any], *, is_history: bool) -> tuple[str, str, dict[str, Any]]:
        """返回 (action, reason, 附加标记)。"""
        tid = _tid(row)
        if use_hand and _in_hand_band(row, w, h, hand_boxes, cfg):
            return "exclude_hand", "hand_band", {"tentative": True, "excluded": True, "weak_early": False}
        if use_early and _is_early(row, t, deal_t, cfg):
            weak = _weak_evidence(row, cfg)
            if weak:
                n = int(seen.get(tid, 0) or 0) if tid is not None else 0
                if n < cfg.min_observations:
                    return "defer_weak", ";".join(weak) + f";seen={n}<{cfg.min_observations}", {
                        "tentative": True, "weak_early": True,
                        "excluded": bool(is_history or cfg.drop_deferred_from_visible),
                    }
                return "pass_early", "reviewed:" + ";".join(weak), {"weak_early": True}
            return "pass_early", "strong_early", {"weak_early": False}
        return "pass", "", {}

    def _note(action: str, reason: str, row: Mapping[str, Any]) -> None:
        tid = _tid(row)
        if tid is None:
            return
        prev = decisions.get(tid)
        if prev is None or (prev["action"] in ("pass", "pass_early") and action != prev["action"]):
            decisions[tid] = {"track_id": tid, "action": action, "reason": reason,
                              "tile": str(row.get("tile") or ""), "t": t}

    for row in in_rows:
        action, reason, flags = _decide_one(row, is_history=False)
        _note(action, reason, row)
        new = dict(row)
        new.update(flags)
        new["early_lock_v5"] = action
        if action == "exclude_hand":
            stats["hand_excluded"] += 1
            continue
        if action == "defer_weak":
            stats["early_deferred"] += 1
            if cfg.drop_deferred_from_visible:
                continue
        elif action == "pass_early":
            stats["early_passed"] += 1
        out_rows.append(new)

    for row in in_hist:
        action, reason, flags = _decide_one(row, is_history=True)
        _note(action, reason, row)
        if action in ("exclude_hand", "defer_weak"):
            stats["history_dropped"] += 1
            continue
        new = dict(row)
        new["early_lock_v5"] = action
        out_hist.append(new)

    return {
        "rows": out_rows,
        "history": out_hist,
        "decisions": [decisions[k] for k in sorted(decisions, key=lambda x: str(x))],
        "defer_ids": sorted(k for k, v in decisions.items() if v["action"] == "defer_weak"),
        "hand_ids": sorted(k for k, v in decisions.items() if v["action"] == "exclude_hand"),
        "stats": stats,
    }
