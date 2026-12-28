# -*- coding: utf-8 -*-
"""实时分析核心（模拟推演）：模拟事件生成与牌局文档构造。

从 ``mahjong/live.py`` 等价拆分，函数体与常量逐字保持原样。
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Mapping, Optional, Sequence

from .events import PLAYERS, Event
from .game_io import GameDocument
from .rules import _as_config, get_initial_hand_size, get_tile_spec, get_turn_order
from .tiles import SUITS, tile_rank, tile_sort_key

SIM_EVENT_NOTE = "模拟推演事件（演示数据，非真实识牌）"
SIM_DOC_NOTE = "模拟推演牌局：由程序按真实牌池与轮转规则生成，用于演示实时分析链路，不是真实视频识牌结果。"
SIM_MODE = "simulated"
DOC_MODE = "document"
SYNC_MODE = "sync"  # 智能眼镜模拟：只用真实录入/标注事件，不生成任何模拟牌面
MAX_SIM_TURNS = 84
# 出牌记录默认包含的公开动作（摸牌不进入公开记录）
PUBLIC_RECORD_ACTIONS = (
    "discard", "chi", "peng", "ming_gang", "an_gang", "bu_gang", "gang",
    "flower", "hu", "zimo", "dianpao",
)

# ---------------------------------------------------------------------------
# 模拟推演牌局
# ---------------------------------------------------------------------------

def _shape_score(hand: Sequence[str]) -> float:
    """粗略评估手牌结构（对子/刻子/搭子/顺子越多分越高），仅用于模拟合理出牌。"""
    counts = Counter(hand)
    score = 0.0
    for count in counts.values():
        if count >= 4:
            score += 14.0
        elif count == 3:
            score += 7.0
        elif count == 2:
            score += 3.0
    for suit in SUITS:
        for rank in range(1, 10):
            tile = f"{rank}{suit}"
            if not counts.get(tile):
                continue
            has_next = bool(counts.get(f"{rank + 1}{suit}"))
            has_next2 = bool(counts.get(f"{rank + 2}{suit}"))
            if has_next:
                score += 1.6
            if has_next2:
                score += 0.6
            if has_next and has_next2:
                score += 4.0
    return score


def _discard_bias(tile: str) -> float:
    """模拟玩家偏好：优先打孤张字牌/幺九，保留中张与搭子。"""
    rank = tile_rank(tile)
    if rank is None:
        return 0.55
    if rank in (1, 9):
        return 0.35
    if rank in (2, 8):
        return 0.12
    return 0.0


def _choose_discard(hand: Sequence[str], rng: random.Random) -> str:
    if not hand:
        raise ValueError("手牌为空，无法选择出牌")
    candidates = sorted(set(hand), key=tile_sort_key)
    best_tile = candidates[0]
    best_score = -1e18
    for tile in candidates:
        rest = list(hand)
        rest.remove(tile)
        score = _shape_score(rest) + _discard_bias(tile) + rng.uniform(0.0, 0.06)
        if score > best_score:
            best_score = score
            best_tile = tile
    return best_tile


def _base_tiles(rules: Any) -> tuple[list[str], Any]:
    spec = get_tile_spec(rules)
    tiles = [tile for tile in spec.tiles if tile not in spec.flowers]
    return tiles, spec


def generate_simulated_events(
    rules: Any,
    start_time: float = 0.0,
    end_time: float = 180.0,
    seed: int = 20261217,
) -> list[Event]:
    """生成铺满 ``[start_time, end_time]`` 的模拟四家牌局事件（摸/打/碰/暗杠）。

    事件时间严格递增且都落在片段范围内；所有事件 ``confirmed=True``、
    ``source="imported"``，备注统一标注为模拟推演数据。
    """
    cfg = _as_config(rules)
    try:
        start = float(start_time)
        end = float(end_time)
    except (TypeError, ValueError) as exc:
        raise ValueError("start_time / end_time 必须是数字") from exc
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        raise ValueError("模拟推演需要满足 0 <= start_time < end_time")

    tiles, spec = _base_tiles(cfg)
    players = tuple(cfg.get("seats") or PLAYERS)
    turn_order = tuple(get_turn_order(cfg))
    dealer = players[0] if players[0] in turn_order else turn_order[0]
    hand_size = get_initial_hand_size(cfg)
    rng = random.Random(int(seed))

    wall = [tile for tile in tiles for _ in range(int(spec.copies.get(tile, 4)))]
    rng.shuffle(wall)
    hands: dict[str, list[str]] = {player: [] for player in players}
    for _ in range(hand_size):
        for player in players:
            if wall:
                hands[player].append(wall.pop())

    duration = end - start
    max_turns = min(MAX_SIM_TURNS, max(1, len(wall) - 4))
    interval = min(4.0, max(1.1, duration / max_turns))
    events: list[Event] = []
    seq = 0

    def add_event(
        ts: float,
        player: str,
        action: str,
        tile: str,
        tiles_list: Optional[list[str]] = None,
        from_player: Optional[str] = None,
    ) -> Optional[Event]:
        nonlocal seq
        if ts > end + 1e-9:
            return None
        seq += 1
        event = Event(
            timestamp=round(float(ts), 3),
            player=player,
            action=action,
            tile=tile,
            tiles=list(tiles_list) if tiles_list else None,
            from_player=from_player,
            confidence=0.99,
            note=SIM_EVENT_NOTE,
            seq=seq,
            source="imported",
            confirmed=True,
        )
        events.append(event)
        return event

    def next_of(player: str) -> str:
        return turn_order[(turn_order.index(player) + 1) % len(turn_order)]

    current = dealer
    last_discard: Optional[dict[str, Any]] = None
    t = start + min(0.8, interval * 0.4)
    turns = 0

    while turns < max_turns and len(wall) >= 2 and t <= end:
        # 1) 尝试对上一张弃牌“碰”
        if last_discard is not None:
            d_player = last_discard["player"]
            d_tile = last_discard["tile"]
            if (
                d_player != current
                and hands[current].count(d_tile) >= 2
                and rng.random() < 0.55
            ):
                peng_time = max(t, last_discard["time"] + 0.35 * interval)
                if peng_time <= end:
                    hands[current].remove(d_tile)
                    hands[current].remove(d_tile)
                    event = add_event(peng_time, current, "peng", d_tile, [d_tile] * 3, d_player)
                    if event is not None:
                        last_discard = None
                        discard_tile = _choose_discard(hands[current], rng)
                        hands[current].remove(discard_tile)
                        discard_time = peng_time + 0.5 * interval
                        if add_event(discard_time, current, "discard", discard_tile) is not None:
                            last_discard = {
                                "player": current,
                                "tile": discard_tile,
                                "time": discard_time,
                            }
                        current = next_of(current)
                        t = peng_time + interval
                        turns += 1
                        continue

        # 2) 正常摸牌
        drawn = wall.pop()
        hands[current].append(drawn)
        add_event(t, current, "draw", drawn)
        action_time = t

        # 3) 摸到第 4 张时偶尔暗杠并补摸
        if hands[current].count(drawn) == 4 and len(wall) >= 2 and rng.random() < 0.5:
            gang_time = t + 0.18 * interval
            if gang_time <= end:
                for _ in range(4):
                    hands[current].remove(drawn)
                add_event(gang_time, current, "an_gang", drawn, [drawn] * 4)
                replacement = wall.pop()
                hands[current].append(replacement)
                draw2_time = gang_time + 0.18 * interval
                add_event(draw2_time, current, "draw", replacement)
                action_time = draw2_time

        # 4) 出牌
        discard_tile = _choose_discard(hands[current], rng)
        hands[current].remove(discard_tile)
        discard_time = action_time + 0.5 * interval
        if add_event(discard_time, current, "discard", discard_tile) is not None:
            last_discard = {"player": current, "tile": discard_tile, "time": discard_time}
        current = next_of(current)
        t = action_time + interval
        turns += 1

    events.sort(key=lambda e: (e.timestamp, e.seq or 0))
    return events


def build_simulated_document(
    rules: Any,
    start_time: float = 0.0,
    end_time: float = 180.0,
    seed: int = 20261217,
    game_id: Optional[str] = None,
    video: Optional[Mapping[str, Any]] = None,
) -> GameDocument:
    """构造一份用于实时分析大屏的模拟推演牌局文档。"""
    cfg = _as_config(rules)
    events = generate_simulated_events(cfg, start_time=start_time, end_time=end_time, seed=seed)
    doc = GameDocument.create_new(
        cfg,
        video=dict(video) if video else None,
        game_id=game_id or f"sim_{int(start_time)}_{int(end_time)}_{int(seed) % 100000}",
        notes=SIM_DOC_NOTE,
    )
    doc.metadata = {
        "synthetic": True,
        "purpose": "实时分析大屏模拟推演（演示数据）",
        "mode": SIM_MODE,
        "seed": int(seed),
        "start_time": float(start_time),
        "end_time": float(end_time),
    }
    for event in events:
        doc.add_event(event)
    return doc


def build_replay_document(
    doc: GameDocument,
    start_time: float,
    end_time: float,
    mode: str = SIM_MODE,
    seed: int = 20261217,
    video_name: str = "",
) -> tuple[GameDocument, str]:
    """根据模式返回实际用于实时分析的文档（模拟推演或当前牌局事件）。"""
    if mode == SIM_MODE:
        rules = doc.effective_rules()
        video = dict(doc.video or {})
        if video_name:
            video.setdefault("path", video_name)
        sim_doc = build_simulated_document(
            rules, start_time=start_time, end_time=end_time, seed=seed, video=video,
        )
        return sim_doc, SIM_MODE
    if mode == DOC_MODE:
        return doc, DOC_MODE
    if mode == SYNC_MODE:
        rules = doc.effective_rules()
        video = dict(doc.video or {})
        if video_name:
            video.setdefault("path", video_name)
        sync_doc = GameDocument.create_new(
            rules,
            video=video,
            game_id=f"sync_{int(start_time)}_{int(end_time)}",
            notes="真实事件同步：只使用人工录入/已标注事件，不生成任何模拟牌面。",
        )
        sync_doc.metadata = {
            "synthetic": False,
            "mode": SYNC_MODE,
            "start_time": float(start_time),
            "end_time": float(end_time),
        }
        return sync_doc, SYNC_MODE
    raise ValueError("mode 只能是 'simulated'、'document' 或 'sync'")
