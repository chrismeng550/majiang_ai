# -*- coding: utf-8 -*-
"""眼镜视图常量与纯格式化/装配辅助（从 glasses.py 逐字外提）。

包含阶段/区域常量、``visible_events_up_to``、``_hidden_inference_block``、
``assemble_own_hand_source``；由 ``mahjong.glasses`` re-export，对象身份不变。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .events import Event


WAITING = "waiting"
PLAYING = "playing"
FINISHED = "finished"

PHASE_LABELS = {
    WAITING: "等待开局",
    PLAYING: "行牌中",
    FINISHED: "牌局结束",
}

UNKNOWN_ZONE = "待确认"   # 桌面牌还没判定是谁打的时，HUD 里显示的归属
UNOWNED_ZONE = "未归属"   # 归属功能关闭时，所有自动识别的桌面牌统一放在这一栏


def visible_events_up_to(doc: Any, t: float) -> list[Event]:
    """返回时间点 t 之前（含）已确认的事件，按时间/序号排序。"""
    limit = float(t) + 1e-9
    events = [
        e for e in doc.events
        if e.confirmed and float(e.timestamp) <= limit
    ]
    return sorted(events, key=lambda e: (float(e.timestamp), e.seq or 0))


def _hidden_inference_block(
    remaining: Mapping[str, int],
    players: Sequence[str] = ("下家", "对家", "上家"),
) -> dict[str, Any]:
    from .hand_analysis import infer_hidden_tiles

    by_player = {}
    for name in players:
        by_player[name] = infer_hidden_tiles(remaining, hand_size=13, top_n=6)
    sample = by_player[players[0]] if players else infer_hidden_tiles(remaining, hand_size=13, top_n=6)
    return {
        "method": sample.get("method"),
        "note": sample.get("note"),
        "unseen_total": sample.get("unseen_total", 0),
        "hand_size": 13,
        "by_player": by_player,
    }


def assemble_own_hand_source(
    auto_hand: Sequence[str], own_hand: Sequence[str],
) -> tuple[list[str], Sequence[str], str]:
    """手牌来源与展示顺序选择（从 build_glasses_view 内联块逐字抽离）。"""
    manual_hand = list(own_hand or [])
    if auto_hand:
        effective_own = auto_hand
        hand_source = "auto"
    else:
        effective_own = manual_hand
        hand_source = "manual" if manual_hand else "none"
    return manual_hand, effective_own, hand_source

