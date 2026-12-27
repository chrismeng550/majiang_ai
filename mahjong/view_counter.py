# -*- coding: utf-8 -*-
"""记牌器 / 手牌静态检查 / 标记问题统计纯函数（从 glasses.py 逐字搬出）。

包含 ``compute_tile_counter``、``group_tile_counter``、``_suit_group``、``_hand_counts``、
``hainan_hand_facts``、``qiqihar_ting_checks``、``find_mark_issues``、``marks_before_deal`` 
及最小依赖常量 ``GROUP_ORDER`` / ``VISIBLE_ACTIONS`` / ``MELD_ACTIONS``。
由 ``mahjong.glasses`` re-export，既有导入路径与对象身份不变。
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Optional, Sequence

from .events import Event
from .rules import get_tile_spec
from .tiles import tile_rank, tile_suit


GROUP_ORDER = ("万", "筒", "条", "字", "花")

VISIBLE_ACTIONS = (
    "discard", "chi", "peng", "ming_gang", "an_gang", "bu_gang", "gang",
    "flower", "hu", "zimo", "dianpao",
)
MELD_ACTIONS = ("chi", "peng", "ming_gang", "an_gang", "bu_gang", "gang")


def _suit_group(tile: str) -> str:
    suit = tile_suit(tile)
    if suit in ("万", "筒", "条"):
        return suit
    if suit == "花":
        return "花"
    return "字"


def compute_tile_counter(
    rules: Mapping[str, Any],
    events: Sequence[Event],
    own_hand: Sequence[str] = (),
    extra_visible: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """按规则牌池计算每张牌的已见张数与剩余张数（记牌器）。

    已见牌 = 本家手牌 + 额外可见牌（自动识别的桌面牌）+ 已确认的公开事件
    （出牌 1 张、副露/杠取完整 tiles、花牌 1 张）。摸牌、胡牌事件不计入已见，
    避免与本家手牌/弃牌重复计数。
    """
    spec = get_tile_spec(rules)
    seen: Counter[str] = Counter()
    for tile in list(own_hand or ()) + list(extra_visible or ()):
        if tile not in spec.copies:
            raise ValueError(f"牌 {tile} 不在当前玩法牌池 {spec.set_id} 中")
        seen[tile] += 1
    for event in events:
        if not event.confirmed:
            continue
        action = event.action
        if action in ("draw", "zimo", "hu", "dianpao", "pass", "unknown"):
            continue
        if action == "discard" or action == "flower":
            if event.tile:
                seen[event.tile] += 1
            continue
        if action in ("chi", "peng", "ming_gang", "an_gang", "bu_gang", "gang"):
            for tile in event.tiles:
                seen[tile] += 1
    rows: list[dict[str, Any]] = []
    for tile in spec.tiles:
        total = int(spec.copies[tile])
        used = min(int(seen.get(tile, 0)), total)
        rows.append({
            "tile": tile,
            "group": _suit_group(tile),
            "total": total,
            "seen": used,
            "remaining": total - used,
            "is_flower": tile in spec.flowers,
        })
    return rows


def group_tile_counter(counter: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """把记牌器按 万/筒/条/字/花 分组，保持牌序。"""
    grouped: dict[str, list[Mapping[str, Any]]] = {key: [] for key in GROUP_ORDER}
    for row in counter:
        grouped.setdefault(str(row["group"]), []).append(row)
    return [
        {"group": key, "tiles": list(grouped.get(key, []))}
        for key in GROUP_ORDER
        if grouped.get(key)
    ]


def _hand_counts(tiles: Sequence[str]) -> Counter[str]:
    return Counter(tiles)


def hainan_hand_facts(hand: Sequence[str]) -> list[dict[str, Any]]:
    """海南麻将：只给出可从手牌直接确定的事实（不做听牌/番种结论）。"""
    if not hand:
        return []
    counts = _hand_counts(hand)
    pairs = sum(1 for c in counts.values() if c == 2)
    triplets = sum(1 for c in counts.values() if c == 3)
    quads = sum(1 for c in counts.values() if c >= 4)
    honors = sum(1 for t in hand if tile_suit(t) in ("风", "箭"))
    yaojiu = sum(1 for t in hand if tile_rank(t) in (1, 9))
    return [
        {"name": "手牌张数", "ok": None, "detail": f"{len(hand)} 张"},
        {"name": "对子 / 刻子 / 四张", "ok": None,
         "detail": f"对子 {pairs} 组、刻子 {triplets} 组、四张 {quads} 组"},
        {"name": "字牌 / 幺九", "ok": None, "detail": f"字牌 {honors} 张、幺九 {yaojiu} 张"},
        {"name": "胡牌前提", "ok": None,
         "detail": "有番才能胡；番种判定与听牌枚举尚未接入，当前只显示牌张事实。"},
    ]


def qiqihar_ting_checks(
    hand: Sequence[str],
    melds: Sequence[Mapping[str, Any]] = (),
    rules: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """齐齐哈尔麻将：按规则库默认口径检查听牌准入条件（静态检查）。

    检查项：开门、带幺九（红中可代）、有刻牌（一对红中可代）、不能手把一、
    花色（清一色限制，默认按“允许清一色 +2 番”仅作提示）。
    """
    if not hand:
        return []
    meld_list = [m for m in melds if isinstance(m, Mapping)]
    meld_types = [str(m.get("type") or "") for m in meld_list]
    meld_tiles = [str(t) for m in meld_list for t in (m.get("tiles") or [])]
    all_tiles = list(hand) + meld_tiles
    counts = _hand_counts(all_tiles)

    open_door = any(t in ("chi", "peng", "ming_gang") for t in meld_types)
    has_yaojiu = any(tile_rank(t) in (1, 9) for t in all_tiles) or "红中" in all_tiles
    has_ke = (
        any(c >= 3 for c in counts.values())
        or counts.get("红中", 0) >= 2
        or any(t in ("peng", "ming_gang", "an_gang", "bu_gang") for t in meld_types)
    )
    not_shoubayi = len(hand) >= 4
    number_suits = sorted({tile_suit(t) for t in all_tiles if tile_suit(t) in ("万", "筒", "条")})

    checks = [
        {
            "name": "开门（吃 / 碰 / 明杠）",
            "ok": bool(open_door),
            "detail": "已开门" if open_door else "未开门：暗杠不算开门；七小对 / 天胡例外",
        },
        {
            "name": "带幺九（红中可代）",
            "ok": bool(has_yaojiu),
            "detail": "手牌/副露含幺九或红中" if has_yaojiu else "缺少幺九与红中；飘胡 / 七小对例外",
        },
        {
            "name": "有刻牌（一对红中可代）",
            "ok": bool(has_ke),
            "detail": "满足刻牌条件" if has_ke else "没有刻子且红中不足一对；一条龙可免刻",
        },
        {
            "name": "不能手把一",
            "ok": bool(not_shoubayi),
            "detail": f"本家手牌 {len(hand)} 张" + ("（≥4 张）" if not_shoubayi else "（少于 4 张；飘胡除外）"),
        },
        {
            "name": "花色（清一色限制存在规则差异）",
            "ok": None,
            "detail": (
                "涉及花色：" + "、".join(number_suits)
                + "；默认允许清一色 +2 番，经典规则要求两门以上"
            ) if number_suits else "暂无花色信息",
        },
    ]
    return checks


def find_mark_issues(events: Sequence[Event]) -> list[dict[str, Any]]:
    """已标记的出牌里不符合麻将规则的地方（给 HUD 提醒；“删除重复标记”也用它）。

    - ``duplicate``：同一个人 1 秒内记了同一张牌两次（重复点击、采纳后又手记）——``event_id`` 是
      该删的那条（保留先记的，``prev_event_id``）；
    - ``turn``：同一个人连着出了两张，中间没有别人出牌、也没有吃/碰/杠——麻将里不存在，
      多半是其中一条记错了（``event_id`` 是后一条，``prev_event_id`` 是前一条）。
    """
    ordered = sorted(
        (e for e in events if e.confirmed and e.action in VISIBLE_ACTIONS),
        key=lambda e: (float(e.timestamp), int(getattr(e, "seq", 0) or 0)),
    )
    issues: list[dict[str, Any]] = []
    discards: list[Event] = []
    last: Optional[Event] = None
    for e in ordered:
        if e.action in ("hu", "zimo", "dianpao"):
            last = None   # 一局结束：后面的出牌属于新一局
            continue
        if e.action in MELD_ACTIONS:
            last = None   # 上一张弃牌被吃/碰/杠拿走：吃碰的人接着出牌，可以是任何人
            continue
        if e.action != "discard":
            continue
        tile = str(e.tile or "")
        dup = next(
            (p for p in discards
             if p.player == e.player and str(p.tile or "") == tile
             and float(e.timestamp) - float(p.timestamp) < 1.0),
            None,
        )
        if dup is not None:
            issues.append({
                "type": "duplicate", "event_id": e.event_id, "prev_event_id": dup.event_id,
                "t": round(float(e.timestamp), 3), "player": e.player, "tile": tile,
                "text": f"{e.player} 打 {tile} 在 {float(e.timestamp):.1f}s 重复记了两次",
            })
        elif last is not None and last.player == e.player:
            issues.append({
                "type": "turn", "event_id": e.event_id, "prev_event_id": last.event_id,
                "t": round(float(e.timestamp), 3), "player": e.player, "tile": tile,
                "prev_tile": str(last.tile or ""), "prev_t": round(float(last.timestamp), 3),
                "text": f"{e.player} 连着出了 {last.tile or ''} → {tile}：同一个人不能连出两张",
            })
        discards.append(e)
        last = e
    return issues


def marks_before_deal(
    events: Sequence[Event], turn: Optional[Mapping[str, Any]], start: float = 0.0,
) -> list[Event]:
    """记在发牌之前的出牌标记：发牌前不可能有人出牌，多半是旧版本自动归属出错时记下的。

    只在牌桌记忆认出发牌之后才下这个结论（``turn.deal_t`` 是它认出手牌的时刻）；片段开始之前
    留下的标记（从中间开始看）不在此列。
    """
    deal_t = (turn or {}).get("deal_t")
    if deal_t is None:
        return []
    sticky = float((turn or {}).get("predeal_sticky") or 6.0)
    return sorted(
        (
            e for e in events
            if e.action == "discard" and float(start) <= float(e.timestamp) < float(deal_t) - sticky
        ),
        key=lambda e: float(e.timestamp),
    )
