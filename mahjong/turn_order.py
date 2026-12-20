# -*- coding: utf-8 -*-
"""逆时针轮转顺序校验（出牌顺序必须符合麻将规则）。

规则（海南麻将/常规四人麻将）：

- 庄家先打一张；没人吃/碰/杠时，按逆时针依次由下家 → 对家 → 上家 → 庄家出牌；
- 同一个人不可能连出两张（中间必须有人出牌，或有人吃/碰/杠后由那个人出牌）；
- 因此如果只看“谁打了第几张”，正常牌局里任意两家已出牌张数最多相差 1 张（没有吃碰杠时）。

用途：

- 给 HUD / 视图提供 ``order_check``：把牌河（用户标记 + 自动识别归属）按时间排成序列，
  检查是否出现“同一个人连出两张”“跳过了某家”“各家张数相差超过 1 张”；
- 只做校验与提示，不改写已确认记录（确认牌锁定、事件层不可改写机制保持不变）。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

PLAYERS = ("我", "下家", "对家", "上家")


def next_player(player: str, turn_order: Sequence[str] = PLAYERS) -> str:
    order = [str(x) for x in (turn_order or PLAYERS)]
    if player not in order:
        return ""
    return order[(order.index(player) + 1) % len(order)]


def validate_discard_order(
    items: Sequence[Mapping[str, Any]],
    *,
    turn_order: Sequence[str] = PLAYERS,
    dealer: str = "",
    check_imbalance: bool = True,
) -> dict[str, Any]:
    """校验一串按时间排序的出牌记录是否符合逆时针轮转。

    ``items``：每项至少含 ``player``（我/下家/对家/上家，或 "?"/"" 表示归属未知），可含
    ``t``（秒）、``tile``、``source``（mark/turn/hand/origin/user/...）。
    归属未知的条目视为“链条断点”：不参与相邻比较，但计入 ``unknown``。

    返回 ``{"ok", "checked", "counts", "unknown", "violations", "summary"}``。
    """
    order = [str(x) for x in (turn_order or PLAYERS)]
    counts: dict[str, int] = {p: 0 for p in order}
    violations: list[dict[str, Any]] = []
    seq: list[tuple[str, str, float]] = []   # (player, tile, t) 已知归属的出牌
    unknown = 0
    prev_player = ""
    prev_tile = ""
    prev_t = 0.0
    chain_broken = False
    for raw in items or ():
        if not isinstance(raw, Mapping):
            continue
        player = str(raw.get("player") or "")
        tile = str(raw.get("tile") or "")
        try:
            t = float(raw.get("t") or 0.0)
        except (TypeError, ValueError):
            t = 0.0
        if player not in counts:
            unknown += 1
            chain_broken = True
            prev_player, prev_tile = "", ""
            continue
        counts[player] += 1
        seq.append((player, tile, t))
        if chain_broken:
            # 中间有归属未知的牌：无法确定它属于谁，从这里重新开始比较
            chain_broken = False
            prev_player, prev_tile, prev_t = player, tile, t
            continue
        if prev_player:
            if player == prev_player:
                violations.append({
                    "type": "same_player_twice",
                    "t": round(t, 3),
                    "player": player,
                    "tile": tile,
                    "prev_tile": prev_tile,
                    "prev_t": round(prev_t, 3),
                    "expected": next_player(prev_player, order),
                    "text": f"{player} 连出两张（{prev_tile or '?'} → {tile or '?'}），中间没人出牌",
                })
            else:
                expected = next_player(prev_player, order)
                if player != expected:
                    # 跳过了 expected（可能中间有人吃/碰/杠，或某张牌归属记错了）
                    skipped = []
                    cur = expected
                    for _ in range(len(order)):
                        if cur == player or not cur:
                            break
                        skipped.append(cur)
                        cur = next_player(cur, order)
                    violations.append({
                        "type": "skipped_player",
                        "t": round(t, 3),
                        "player": player,
                        "tile": tile,
                        "prev_player": prev_player,
                        "expected": expected,
                        "skipped": skipped,
                        "text": f"{player} 出牌，但按逆时针应轮到 {expected}（跳过了 {'、'.join(skipped) or expected}）",
                    })
        prev_player, prev_tile, prev_t = player, tile, t

    if check_imbalance and seq:
        known_counts = {p: counts[p] for p in order}
        hi = max(known_counts.values())
        lo = min(known_counts.values())
        if hi - lo > 1:
            parts = "、".join(f"{p} {counts[p]} 张" for p in order)
            violations.append({
                "type": "count_imbalance",
                "t": round(seq[-1][2], 3),
                "counts": dict(known_counts),
                "spread": hi - lo,
                "text": (
                    f"各家已出张数相差 {hi - lo} 张（{parts}）：没人吃碰杠时按逆时针轮转最多相差 1 张，"
                    "其中至少一条归属记错了"
                ),
            })

    checked = len(seq)
    if not checked:
        summary = "还没有可校验的出牌记录"
    elif not violations:
        parts = "、".join(f"{p} {counts[p]}" for p in order if counts[p])
        summary = f"出牌顺序符合逆时针轮转（{parts or '无'}）"
    else:
        summary = "；".join(v["text"] for v in violations[:3])
    return {
        "ok": not violations,
        "checked": checked,
        "counts": counts,
        "unknown": unknown,
        "violations": violations,
        "summary": summary,
        "turn_order": order,
        "dealer": str(dealer or ""),
    }


def order_check_from_view(
    events: Sequence[Any],
    auto_rows: Sequence[Mapping[str, Any]],
    *,
    turn_order: Sequence[str] = PLAYERS,
    dealer: str = "",
) -> dict[str, Any]:
    """从“用户标记的牌局事件 + 自动识别桌面牌行”拼出按时间排序的出牌序列并校验。"""
    seq: list[dict[str, Any]] = []
    for e in events or ():
        if getattr(e, "action", "") != "discard":
            continue
        tile = str(getattr(e, "tile", "") or "")
        if not tile:
            continue
        seq.append({
            "t": float(getattr(e, "timestamp", 0.0) or 0.0),
            "player": str(getattr(e, "player", "") or ""),
            "tile": tile,
            "source": "mark",
            "order_key": (0, int(getattr(e, "seq", 0) or 0)),
        })
    for r in auto_rows or ():
        if not isinstance(r, Mapping):
            continue
        if r.get("predeal") or r.get("claimed") or r.get("meld") or r.get("tentative"):
            continue
        tile = str(r.get("tile") or "")
        if not tile or tile == "?":
            continue
        zone = str(r.get("zone") or "")
        known = bool(zone in turn_order and not r.get("zone_uncertain") and not r.get("owner_unknown"))
        seq.append({
            "t": float(r.get("first_t") or 0.0),
            "player": zone if known else "?",
            "tile": tile,
            "source": str(r.get("zone_source") or "auto"),
            "order_key": (1, int(r.get("seq") or 0)),
        })
    seq.sort(key=lambda x: (float(x["t"]), x["order_key"]))
    return validate_discard_order(seq, turn_order=turn_order, dealer=dealer)
