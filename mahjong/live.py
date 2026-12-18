# -*- coding: utf-8 -*-
"""实时分析核心：模拟推演牌局 + 四家出牌记录 + 实时启发式分析。

背景
----
当前版本还没有训练好的自动识牌模型，视频本身无法直接“看懂”牌面。
为了让上传视频后立刻能看到“边播边分析”的完整体验，本模块提供两种数据源：

1. ``mode="simulated"``：按真实牌池（136 张）与轮转规则自动模拟一局四家牌局，
   时间轴铺满所选视频片段；播放到任意时刻，只使用该时刻之前的出牌/副露。
   所有数据都会明确标注为“模拟推演（演示）”，不是真实识牌结果。
2. ``mode="document"``：直接使用当前牌局文档里人工录入/载入的事件。

分析部分只做**公开信息 + 启发式规则**：
- 每家牌河、最近出牌、副露、暗手张数、当前行动方；
- 牌河分布、字牌/幺九比例、缺门花色等标签；
- 听牌风险提示与危险牌提示（明确标注为启发式，不是校准概率）。

本模块不依赖 OpenCV 与 Streamlit，可单独测试。
"""
from __future__ import annotations

import csv
import io
import json
import math
import random
from collections import Counter
from typing import Any, Iterable, Mapping, Optional, Sequence

from .events import ACTION_LABELS, MELD_ACTIONS, PLAYERS, Event
from .game_io import GameDocument
from .replay import ReplaySession
from .rules import _as_config, get_initial_hand_size, get_tile_spec, get_turn_order
from .tiles import (
    HONOR_TILES,
    SUITS,
    format_tiles,
    tile_rank,
    tile_sort_key,
)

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


# ---------------------------------------------------------------------------
# 公开出牌记录与导出
# ---------------------------------------------------------------------------

def _is_simulated_event(event: Event) -> bool:
    return bool(event.note and event.note.startswith("模拟推演")) or event.source == "imported" and "模拟" in (event.note or "")


def build_discard_records(
    doc: GameDocument,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    include_draws: bool = False,
) -> list[dict[str, Any]]:
    """把牌局事件整理成“每家出牌记录”行（默认只保留公开动作）。"""
    rows: list[dict[str, Any]] = []
    for event in sorted(doc.events, key=lambda e: (e.timestamp, e.seq or 0)):
        if start_time is not None and event.timestamp < float(start_time) - 1e-9:
            continue
        if end_time is not None and event.timestamp > float(end_time) + 1e-9:
            continue
        if not include_draws and event.action not in PUBLIC_RECORD_ACTIONS:
            continue
        rows.append({
            "timestamp": round(float(event.timestamp), 3),
            "player": event.player,
            "action": event.action,
            "action_label": event.action_label,
            "tile": event.tile or "",
            "tiles": format_tiles(event.tiles) if event.tiles else "",
            "from_player": event.from_player or "",
            "confirmed": bool(event.confirmed),
            "source": event.source,
            "is_simulated": _is_simulated_event(event),
            "note": event.note,
        })
    return rows


CSV_HEADERS = ["时间(s)", "玩家", "动作", "关键牌", "完整牌张", "来源玩家", "是否模拟", "备注"]


def discard_records_csv_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    """导出出牌记录 CSV（UTF-8 BOM，Excel 可直接打开）。"""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(CSV_HEADERS)
    for row in rows:
        writer.writerow([
            f"{float(row.get('timestamp', 0.0)):.3f}",
            row.get("player", ""),
            row.get("action_label") or ACTION_LABELS.get(str(row.get("action", "")), row.get("action", "")),
            row.get("tile", ""),
            row.get("tiles", ""),
            row.get("from_player", ""),
            "是" if row.get("is_simulated") else "否",
            row.get("note", ""),
        ])
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


def discard_records_json_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return (json.dumps(list(rows), ensure_ascii=False, indent=2) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# 实时启发式分析
# ---------------------------------------------------------------------------

def _tile_group(tile: str) -> str:
    if tile in HONOR_TILES:
        return "字"
    return tile[-1] if tile and tile[-1] in SUITS else "字"


def _is_terminal_or_honor(tile: str) -> bool:
    rank = tile_rank(tile)
    return rank is None or rank in (1, 9)


def _tenpai_hint(discard_count: int, meld_count: int) -> str:
    """非常粗略的听牌风险提示（启发式，不是校准概率）。"""
    pressure = int(discard_count) + 2 * int(meld_count)
    if pressure >= 11:
        return "高"
    if pressure >= 6:
        return "中"
    return "低"


def _player_tags(river_tiles: Sequence[str], melds: Sequence[Mapping[str, Any]]) -> list[str]:
    tags: list[str] = []
    if not melds:
        tags.append("门前清（未副露）")
    else:
        kinds = "、".join(
            f"{ACTION_LABELS.get(str(m.get('type')), str(m.get('type')))}"
            for m in melds
        )
        tags.append(f"已副露 {len(melds)} 组（{kinds}）")

    total = len(river_tiles)
    if total:
        groups = Counter(_tile_group(t) for t in river_tiles)
        tags.append(
            "牌河分布：万{} 筒{} 条{} 字{}".format(
                groups.get("万", 0), groups.get("筒", 0), groups.get("条", 0), groups.get("字", 0),
            )
        )
        honor_terminal = sum(1 for t in river_tiles if _is_terminal_or_honor(t))
        if total >= 4 and honor_terminal / total >= 0.55:
            tags.append("牌河以字牌/幺九为主，中张保留较多")
        if total >= 5:
            missing = [s for s in SUITS if groups.get(s, 0) == 0]
            if missing:
                tags.append(f"尚未打过{missing[0]}牌，注意{missing[0]}相关中张")
        if total >= 3:
            last3 = [_tile_group(t) for t in river_tiles[-3:]]
            if last3[0] == last3[1] == last3[2] and last3[0] in SUITS:
                tags.append(f"近期连续打出{last3[0]}，可能在拆{last3[0]}或整理其他花色")

    meld_tiles = [t for m in melds for t in (m.get("tiles") or [])]
    if meld_tiles:
        meld_groups = Counter(_tile_group(t) for t in meld_tiles)
        top_group, top_count = meld_groups.most_common(1)[0]
        if top_group in SUITS and top_count >= len(meld_tiles) * 0.6:
            tags.append(f"副露集中在{top_group}，警惕{top_group}一色（启发式）")
    return tags[:4]


def _danger_tiles(
    player: str,
    river_tiles: Sequence[str],
    melds: Sequence[Mapping[str, Any]],
    state: Any,
    rules: Any,
) -> list[str]:
    """按“现物安全、缺门/副露花色中张更危险”的启发式给出 3 张危险牌。"""
    spec = get_tile_spec(rules)
    river_set = set(river_tiles)
    public_counts = Counter(state.public_tiles)
    suit_discards = Counter(_tile_group(t) for t in river_tiles)
    meld_tiles = [t for m in melds for t in (m.get("tiles") or [])]
    meld_suits = Counter(_tile_group(t) for t in meld_tiles)

    scored: list[tuple[float, str]] = []
    for tile in spec.tiles:
        if tile in spec.flowers:
            continue
        if public_counts.get(tile, 0) >= int(spec.copies.get(tile, 4)):
            continue
        group = _tile_group(tile)
        rank = tile_rank(tile)
        if tile in river_set:
            score = -3.0
        elif rank is None:
            score = 0.7
            if suit_discards.get("字", 0) >= 2:
                score -= 0.6
        else:
            score = 2.0 if 4 <= rank <= 6 else (1.5 if rank in (3, 7) else 0.9)
            if suit_discards.get(group, 0) == 0 and len(river_tiles) >= 3:
                score += 1.4
            else:
                # 牌河已打出较多该花色，对手继续需要该花色的概率按启发式下调
                score -= min(1.2, suit_discards.get(group, 0) * 0.22)
            if meld_suits.get(group, 0) > 0:
                score += 1.0
            for meld_tile in meld_tiles:
                meld_rank = tile_rank(meld_tile)
                if (
                    _tile_group(meld_tile) == group
                    and meld_rank is not None
                    and abs(meld_rank - rank) <= 2
                ):
                    score += 1.6
                    break
        if tile in meld_tiles:
            score -= 0.8
        scored.append((round(score, 4), tile))
    scored.sort(key=lambda item: (-item[0], tile_sort_key(item[1])))
    return [tile for _, tile in scored[:3]]


def _rebuild_rivers(state: Any, visible_events: Sequence[Event]) -> dict[str, list[dict[str, Any]]]:
    """按时间顺序重建每家牌河（含出牌时间戳），被鸣走的弃牌会移除。"""
    players = list(state.players)
    rivers: dict[str, list[dict[str, Any]]] = {p: [] for p in players}
    for event in visible_events:
        if not event.confirmed:
            continue
        if event.action == "discard" and event.player in rivers:
            rivers[event.player].append({
                "tile": event.tile,
                "timestamp": round(float(event.timestamp), 3),
                "seq": event.seq,
                "event_id": event.event_id,
            })
        elif event.action in ("chi", "peng", "ming_gang"):
            candidates: list[str] = []
            if event.from_player in rivers:
                candidates.append(event.from_player)
            for p in players:
                if p != event.player and p not in candidates:
                    candidates.append(p)
            for p in candidates:
                target = None
                for item in reversed(rivers[p]):
                    if item["tile"] == event.tile:
                        target = item
                        break
                if target is not None:
                    rivers[p].remove(target)
                    break
        elif event.action in ("dianpao", "hu") and event.from_player in rivers:
            for item in reversed(rivers[event.from_player]):
                if item["tile"] == event.tile:
                    rivers[event.from_player].remove(item)
                    break
    # 与状态机牌河交叉校验；不一致时退回状态机结果（时间戳置空）
    for p in players:
        if [item["tile"] for item in rivers[p]] != list(state.discards[p]):
            rivers[p] = [
                {"tile": tile, "timestamp": None, "seq": None, "event_id": None}
                for tile in state.discards[p]
            ]
    return rivers


def _meld_dict(meld: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(meld.get("type", ""))
    return {
        "type": kind,
        "label": ACTION_LABELS.get(kind, kind),
        "tiles": list(meld.get("tiles") or []),
        "from_player": meld.get("from_player"),
        "concealed": bool(meld.get("concealed", False)),
        "timestamp": meld.get("timestamp"),
    }


def analyze_state(
    state: Any,
    visible_events: Sequence[Event],
    rules: Any,
    current_time: float,
    is_simulated: bool = False,
    future_hidden: int = 0,
) -> dict[str, Any]:
    """根据当前时点的公开状态生成实时分析数据（JSON 可序列化）。"""
    visible = list(visible_events)
    rivers = _rebuild_rivers(state, visible)
    records = [
        {
            "timestamp": round(float(e.timestamp), 3),
            "player": e.player,
            "action": e.action,
            "action_label": e.action_label,
            "tile": e.tile or "",
            "tiles": format_tiles(e.tiles) if e.tiles else "",
            "from_player": e.from_player or "",
            "is_simulated": is_simulated,
        }
        for e in visible
        if e.confirmed and e.action in PUBLIC_RECORD_ACTIONS
    ]

    player_infos: list[dict[str, Any]] = []
    danger_map: dict[str, list[str]] = {}
    for player in state.players:
        river_items = rivers.get(player, [])
        river_tiles = [item["tile"] for item in river_items]
        melds = list(state.melds.get(player, []))
        tags = _player_tags(river_tiles, melds)
        is_observer = player == state.observer
        danger = [] if is_observer else _danger_tiles(player, river_tiles, melds, state, rules)
        danger_map[player] = danger
        hint = _tenpai_hint(len(river_tiles), len(melds))
        player_infos.append({
            "name": player,
            "is_observer": is_observer,
            "is_current": player == state.current_player and state.status != "finished",
            "hand_count": int(state.hand_counts.get(player, 0)),
            "discard_count": len(river_tiles),
            "river_text": " ".join(river_tiles),
            "discards": river_items,
            "last_discard": river_items[-1] if river_items else None,
            "melds": [_meld_dict(m) for m in melds],
            "meld_count": len(melds),
            "tags": tags,
            "tenpai_hint": hint,
            "danger_tiles": danger,
        })

    latest_event = None
    public_visible = [e for e in visible if e.confirmed and e.action in PUBLIC_RECORD_ACTIONS]
    last = public_visible[-1] if public_visible else (visible[-1] if visible else None)
    if last is not None:
        text = f"{last.timestamp:.2f}s {last.player} {last.action_label}"
        if last.tiles and len(last.tiles) > 1:
            text += f" {format_tiles(last.tiles)}"
        elif last.tile:
            text += f" {last.tile}"
        if last.from_player:
            text += f"（来自{last.from_player}）"
        latest_event = {
            "timestamp": round(float(last.timestamp), 3),
            "player": last.player,
            "action": last.action,
            "action_label": last.action_label,
            "tile": last.tile or "",
            "tiles": list(last.tiles),
            "from_player": last.from_player,
            "text": text,
        }

    notes: list[str] = []
    if is_simulated:
        notes.append("演示模式：以下出牌记录与分析为程序模拟推演数据，用于展示实时分析效果，不是真实视频识牌结果。")
    if latest_event is not None:
        notes.append(f"最新动作：{latest_event['text']}")
    else:
        notes.append("等待第一条动作…点击播放后会自动记录并分析。")
    notes.append(
        f"牌墙剩余 {state.wall_remaining} 张；当前轮到 {state.current_player}；"
        f"已记录公开动作 {len(records)} 条。"
    )
    for info in player_infos:
        if info["is_observer"]:
            continue
        name = info["name"]
        tag_text = info["tags"][0] if info["tags"] else "暂无出牌"
        danger_text = "、".join(danger_map.get(name, [])[:2]) or "暂无"
        notes.append(
            f"{name}：已出 {info['discard_count']} 张；{tag_text}；"
            f"听牌风险提示 {info['tenpai_hint']}；危险牌提示 {danger_text}。"
        )
    if state.status == "finished" and state.result:
        result = state.result
        notes.append(
            f"牌局结束：{result.get('winner')} 以 "
            f"{ACTION_LABELS.get(result.get('type'), result.get('type'))} 胡 {result.get('tile')}。"
        )
    notes.append(
        "出牌建议（启发式）：优先打对手牌河中的现物或已大量出现的字牌；"
        "对已副露的对手，谨慎打出其副露花色的相邻中张。"
    )

    report = state.conservation_report()
    return {
        "time": round(float(current_time), 3),
        "is_simulated": bool(is_simulated),
        "state": {
            "status": state.status,
            "current_player": state.current_player,
            "observer": state.observer,
            "wall_remaining": int(state.wall_remaining),
            "conservation_ok": bool(report.get("ok")),
            "discard_count": int(state.discard_count),
            "applied_events": len(state.applied_event_ids),
            "result": state.result,
            "players": player_infos,
        },
        "latest_event": latest_event,
        "analysis_notes": notes,
        "records": records,
        "events_visible": len(visible),
        "future_hidden": int(future_hidden),
    }


# ---------------------------------------------------------------------------
# 实时分析会话（按时间切片，带缓存）
# ---------------------------------------------------------------------------

class LiveAnalysisSession:
    """实时分析大屏的数据会话：任意时刻 t 只使用 t 之前的事件（防未来泄漏）。"""

    def __init__(
        self,
        doc: GameDocument,
        start_time: float = 0.0,
        end_time: float = 300.0,
        mode: str = SIM_MODE,
        video_name: str = "",
    ) -> None:
        self.doc = doc
        self.start_time = float(start_time)
        self.end_time = float(end_time)
        if not math.isfinite(self.start_time) or not math.isfinite(self.end_time) or self.end_time <= self.start_time:
            raise ValueError("LiveAnalysisSession 需要满足 start_time < end_time")
        self.mode = mode
        self.video_name = video_name or ""
        self._cache: dict[int, dict[str, Any]] = {}
        self._stamp: tuple[int, int] = (-1, -1)

    def _clamp(self, timestamp: float) -> float:
        try:
            value = float(timestamp)
        except (TypeError, ValueError) as exc:
            raise ValueError("timestamp 必须是数字") from exc
        if not math.isfinite(value):
            raise ValueError("timestamp 必须是有限数字")
        return min(max(value, self.start_time), self.end_time)

    def _doc_stamp(self) -> tuple[int, int]:
        return (len(self.doc.events), len(self.doc.corrections))

    def _sync_cache(self) -> None:
        stamp = self._doc_stamp()
        if stamp != self._stamp:
            self._cache.clear()
            self._stamp = stamp

    def state_at(self, timestamp: float) -> Any:
        session = ReplaySession(
            self.doc,
            start_time=self.start_time,
            end_time=self.end_time,
            current_time=self._clamp(timestamp),
        )
        return session.state_at_current()

    def analysis_at(self, timestamp: float) -> dict[str, Any]:
        current = self._clamp(timestamp)
        self._sync_cache()
        key = int(round(current * 5))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        session = ReplaySession(
            self.doc,
            start_time=self.start_time,
            end_time=self.end_time,
            current_time=current,
        )
        visible = session.events_up_to()
        state = session.state_at_current()
        data = analyze_state(
            state,
            visible,
            self.doc.effective_rules(),
            current,
            is_simulated=(self.mode == SIM_MODE),
            future_hidden=session.future_events_count(),
        )
        data["mode"] = self.mode
        data["video_name"] = self.video_name
        data["start_time"] = self.start_time
        data["end_time"] = self.end_time
        if len(self._cache) > 400:
            self._cache.clear()
        self._cache[key] = data
        return data

    def full_records(self) -> list[dict[str, Any]]:
        rows = build_discard_records(self.doc, self.start_time, self.end_time)
        for row in rows:
            row["is_simulated"] = (self.mode == SIM_MODE) or bool(row.get("is_simulated"))
        return rows
