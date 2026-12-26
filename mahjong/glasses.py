# -*- coding: utf-8 -*-
"""智能眼镜模拟的核心逻辑：玩法选择、真实事件同步、记牌器与规则校验。

设计原则
--------
1. **先选玩法，再做分析**：玩法信息、牌池、规则校验全部来自规则数据库
   ``data/rules/mahjong_rules.db``（海南麻将 136 张 / 齐齐哈尔麻将 112 张等）。
2. **不编造牌面**：智能眼镜模拟使用 ``SYNC_MODE``，只展示人工录入或已标注的真实
   事件；没有事件时显示“等待开局 / 未识别到牌面”，绝不生成模拟手牌与出牌。
3. **记牌器是确定性的**：按当前玩法的牌池（每种牌的张数）减去已见牌
   （本家手牌 + 已记录的弃牌/副露/花牌），得到每张牌的剩余张数。
4. 规则校验目前只做静态检查（如齐齐哈尔麻将的听牌准入条件），完整的胡牌/番种/
   听牌判定仍待独立规则引擎实现，界面会明确标注“未接入自动识牌 / 未接入规则引擎”。
"""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from . import rule_db
from .events import PLAYERS, Event
from .rules import get_tile_spec
from .tiles import parse_tiles, tile_rank, tile_suit
from .turn_order import order_check_from_view

WAITING = "waiting"
PLAYING = "playing"
FINISHED = "finished"

PHASE_LABELS = {
    WAITING: "等待开局",
    PLAYING: "行牌中",
    FINISHED: "牌局结束",
}

GROUP_ORDER = ("万", "筒", "条", "字", "花")

VISIBLE_ACTIONS = (
    "discard", "chi", "peng", "ming_gang", "an_gang", "bu_gang", "gang",
    "flower", "hu", "zimo", "dianpao",
)
MELD_ACTIONS = ("chi", "peng", "ming_gang", "an_gang", "bu_gang", "gang")
UNKNOWN_ZONE = "待确认"   # 桌面牌还没判定是谁打的时，HUD 里显示的归属
UNOWNED_ZONE = "未归属"   # 归属功能关闭时，所有自动识别的桌面牌统一放在这一栏


# ---------------------------------------------------------------------------
# 玩法（规则集）
# ---------------------------------------------------------------------------

def list_ruleset_options(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """返回规则库中全部可选玩法（用于首页卡片），按规则集 id 排序。"""
    db = Path(db_path) if db_path else rule_db.DEFAULT_DB_PATH
    if not db.exists():
        return []
    options: list[dict[str, Any]] = []
    for rs in rule_db.list_rule_sets(db):
        rid = str(rs["id"])
        try:
            cfg = rule_db.export_runtime_config(db_path=db, rule_set_id=rid)
        except Exception:
            continue
        spec = get_tile_spec(cfg)
        st = rule_db.stats(db, rule_set_id=rid)
        fans = rule_db.list_fan_types(db_path=db, rule_set_id=rid)
        core_fans = [f["name"] for f in fans if f.get("scope") == "core"][:8]
        options.append({
            "id": rid,
            "name": str(rs.get("name") or rid),
            "short_name": str(rs.get("name") or rid).split("（")[0],
            "region": str(rs.get("region") or ""),
            "family": str(rs.get("family") or ""),
            "tile_set": spec.set_id,
            "tile_count": spec.total,
            "tile_kinds": len(spec.tiles),
            "status": rs.get("status"),
            "status_label": str(rs.get("status_label") or ""),
            "summary": str(rs.get("summary") or ""),
            "rule_items": st["rule_items"],
            "fan_types": st["fan_types"],
            "open_questions": st["open_questions"],
            "core_fans": core_fans,
            "config": cfg,
        })
    return options


def load_ruleset_config(
    rule_set_id: Optional[str] = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """按玩法 id 导出运行配置（不传 id 时使用规则库当前选中的玩法）。"""
    db = Path(db_path) if db_path else rule_db.DEFAULT_DB_PATH
    return rule_db.export_runtime_config(db_path=db, rule_set_id=rule_set_id)


def ruleset_meta(rules: Mapping[str, Any], rule_set_id: Optional[str] = None,
                 rule_name: Optional[str] = None) -> dict[str, Any]:
    """从运行配置中提取界面展示所需的玩法元信息。"""
    spec = get_tile_spec(rules)
    return {
        "id": rule_set_id or str(rules.get("rule_id") or ""),
        "name": rule_name or str(rules.get("name") or ""),
        "tile_set": spec.set_id,
        "tile_count": spec.total,
        "tile_kinds": len(spec.tiles),
        "tiles": list(spec.tiles),
    }


# ---------------------------------------------------------------------------
# 记牌器
# ---------------------------------------------------------------------------

def visible_events_up_to(doc: Any, t: float) -> list[Event]:
    """返回时间点 t 之前（含）已确认的事件，按时间/序号排序。"""
    limit = float(t) + 1e-9
    events = [
        e for e in doc.events
        if e.confirmed and float(e.timestamp) <= limit
    ]
    return sorted(events, key=lambda e: (float(e.timestamp), e.seq or 0))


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


# ---------------------------------------------------------------------------
# 手牌静态检查（规则相关）
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# HUD 视图
# ---------------------------------------------------------------------------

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


def build_rivers(
    events: Sequence[Event],
    auto_rows: Sequence[Mapping[str, Any]],
    players: Sequence[str] = PLAYERS,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """把“用户标记的出牌”和“自动识别并判定了归属的桌面牌”合成一份牌河。

    ``auto_rows`` 是牌桌记忆的行（已被标记覆盖的应事先去掉，同一张牌只算一次）。归属拿不准的
    （``zone_uncertain`` 或还没判定）不进任何人的牌河，单独列成“待确认”，由用户点一下是谁打的。
    返回 ``(各玩家 {"marked": [...], "auto": [...]}, 待确认列表)``。
    """
    empty = lambda: {"marked": [], "auto": [], "ordered": []}   # noqa: E731
    rivers: dict[str, dict[str, Any]] = {p: empty() for p in players}
    for e in sorted(events, key=lambda e: (float(e.timestamp), int(getattr(e, "seq", 0) or 0))):
        if e.action == "discard" and e.tile:
            slot = rivers.setdefault(str(e.player), empty())
            slot["marked"].append(str(e.tile))
            slot["ordered"].append({
                "t": round(float(e.timestamp), 3), "tile": str(e.tile), "source": "marked",
                "action": str(e.action), "seq": int(getattr(e, "seq", 0) or 0),
            })
    pending: list[dict[str, Any]] = []
    for r in auto_rows:
        tile = str(r.get("tile") or "")
        # table_history（已确认历史）里即使历史行残留 tentative 标记也不应在显示层二次丢弃（防未归属忽隐忽现）；
        # 未 confirmed 的 tentative 行仍照旧不进入牌河。
        if not tile or tile == "?" or (r.get("tentative") and not r.get("confirmed")):
            continue
        zone = str(r.get("zone") or "")
        persisted_event = bool(r.get("event_id") or r.get("event_frozen") or r.get("saved_id"))
        # ev_turn：动态链路里按逆时针轮转确定归属的牌（zone_source=turn/turn_recovered 且非待确认）。
        # 旧语义/静态测试行没有该标记，仍按“没有动作见证的静态牌不进牌河”处理（pending）。
        turn_ok = bool(
            r.get("ev_turn") and zone in players and not r.get("zone_uncertain")
            and str(r.get("zone_source") or "") in ("turn", "turn_recovered")
        )
        witnessed = bool(
            r.get("ev_hand") or r.get("ev_origin") or r.get("user") or r.get("user_fixed")
            or persisted_event or turn_ok
        )
        trusted_owner = (
            str(r.get("zone_source") or "") in ("hand", "origin", "user", "mark")
            or turn_ok
            or (persisted_event and zone in players)
        )
        if r.get("zone_uncertain") or zone not in rivers or not witnessed or not trusted_owner:
            pending.append({
                "track_id": r.get("track_id"), "tile": tile, "t": r.get("first_t"),
                "guess": zone if r.get("zone_uncertain") else "", "box": r.get("box"),
                "unknown": not (zone if r.get("zone_uncertain") else ""),
                "owner_unknown": bool(r.get("owner_unknown", r.get("zone_uncertain"))),
                "owner_source": r.get("zone_source"),
                "event_id": r.get("event_id"),
                "saved_id": r.get("saved_id"),
                "collision": bool(r.get("collision")),
                "pending_association": bool(r.get("pending_association")),
                "reason": ("action_unverified" if not witnessed else "owner_unverified" if not trusted_owner else "zone_uncertain"),
            })
        else:
            slot = rivers[zone]
            slot["auto"].append(tile)
            slot["ordered"].append({
                "t": round(float(r.get("event_t") or r.get("first_t") or r.get("t") or 0.0), 3),
                "tile": tile, "source": "auto", "action": "discard",
                "seq": int(r.get("seq") or r.get("track_id") or 0),
            })
    for slot in rivers.values():
        slot["ordered"].sort(key=lambda x: (float(x.get("t") or 0.0), int(x.get("seq") or 0)))
    pending.sort(key=lambda p: float(p.get("t") or 0.0))
    return rivers, pending


def _turn_notes(turn: Any, pending: Sequence[Mapping[str, Any]]) -> list[str]:
    """按牌桌记忆的轮转状态给用户一两句话：现在轮到谁、哪里需要他点一下。"""
    out: list[str] = []
    n_pending = len(pending)
    if isinstance(turn, Mapping) and turn:
        last = turn.get("last_placed") or None
        nxt = turn.get("next_player")
        how = {
            "turn": "按逆时针轮转", "hand": "本家手牌刚好少了一张", "mark": "按你的标记",
            "user": "你确认过", "claim": "上一张被吃碰拿走，按规则猜的", "det": "按画面位置猜的",
        }.get(str((last or {}).get("source") or ""), "")
        if last and last.get("player"):
            text = f"轮转：上一张 {last['player']} 打 {last.get('tile') or '?'}"
            text += f"（{how}）" if how else ""
            text += f"→ 之后该 {nxt} 出牌" if nxt else ""
            out.append(text)
        if turn.get("conflict"):
            out.append(
                f"有 {int(turn.get('conflict') or 0)} 张牌的归属和轮转规则冲突（同一个人连出了两张）："
                "多半是中间有吃/碰/杠没标记，或其中一张记错了。"
            )
        if turn.get("chain_broken"):
            out.append("刚撤回了一张确认后马上消失的牌（多半是误检），它后面那张的归属需要你确认。")
        n_collision = int(turn.get("collision") or 0)
        if n_collision:
            out.append(
                f"有 {n_collision} 张牌在碰撞区（被推走/被挤动）：归属先标问号、不进牌河、不推进轮转；"
                "点“待确认”里的人物按钮即可确定，后面的牌会跟着重排。"
            )
        n_assoc = int(turn.get("pending_association") or 0)
        if n_assoc:
            out.append(
                f"有 {n_assoc} 张牌身份待确认（被推走/遮挡后重新出现，可能有多个旧位置对应）："
                "先不生成出牌事件、不进牌河，点“待确认”确定归属。"
            )
        n_moving = int(turn.get("moving") or 0)
        if n_moving:
            out.append(f"有 {n_moving} 张牌正在移动：移动中不改牌名，稳定后按连续多帧证据判断。")
        n_unknown = int(turn.get("owner_unknown") or 0)
        if n_unknown and not n_pending:
            out.append(f"有 {n_unknown} 张牌的出牌人不确定（多只手同时动作/缺少证据）：已标为 owner_unknown，不硬猜。")
    n_pending = len(pending)
    if n_pending:
        out.append(
            f"有 {n_pending} 张牌还不确定是谁打的：点画面上方“待确认”里的人物按钮，"
            "后面的牌会跟着按逆时针轮转自动归属，不用逐张点。"
        )
    return out


def order_own_hand_for_display(
    own: Sequence[str],
    hand_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    prev_order: Optional[Sequence[str]] = None,
) -> list[str]:
    """手牌 HUD 展示顺序对齐（不改 ``own`` 多重集，只调整显示顺序）。

    规则（与 ``glasses_page.py`` 的 ``orderOwnHandForDisplay`` 逐字同逻辑）：
    - ``hand_rows`` 非空、行数 == ``len(own)`` 且每行带合法 ``box``（len>=4）：按框中心 x（左边界/索引破并列）
      从左到右排槽位，用 ``own`` 的多重集逐槽位分配：该行牌名在剩余多重集中则取它（同名牌按出现顺序稳定匹配），
      否则该槽位留空；空槽位最后按从左到右顺序用 ``own`` 中剩余的牌依次补齐（保证不丢牌、不重牌）。
    - 无框或张数不一致：保持 ``prev_order`` 里仍存在于 ``own`` 多重集中的牌及其顺序，剩余新增牌按 ``own`` 原顺序补尾；
      ``prev_order`` 为空时即 ``own`` 原顺序。
    """
    tl = [str(x) for x in (own or [])]
    n = len(tl)
    if n == 0:
        return []
    rows = list(hand_rows or [])
    prev = [str(x) for x in (prev_order or [])]
    usable = len(rows) == n
    if usable:
        for r in rows:
            b = r.get("box") if isinstance(r, Mapping) else None
            if not (isinstance(b, (list, tuple)) and len(b) >= 4):
                usable = False
                break
    if usable:
        keyed = []
        for i, r in enumerate(rows):
            b = r["box"]
            x0 = float(b[0])
            cx = (x0 + float(b[2])) / 2.0
            keyed.append((cx, x0, i, str(r.get("tile") or "")))
        keyed.sort(key=lambda t: (t[0], t[1], t[2]))
        pool = list(tl)
        out: list[Optional[str]] = [None] * n
        defer: list[int] = []
        for k, item in enumerate(keyed):
            t = item[3]
            if t in pool:
                pool.remove(t)
                out[k] = t
            else:
                defer.append(k)
        for k in defer:
            out[k] = pool.pop(0)
        return [str(x) for x in out if x is not None]

    rem: dict[str, int] = {}
    for t in tl:
        rem[t] = rem.get(t, 0) + 1
    kept: list[str] = []
    for t in prev:
        if rem.get(t, 0) > 0:
            kept.append(t)
            rem[t] -= 1
    rest: list[str] = []
    for t in tl:
        if rem.get(t, 0) > 0:
            rest.append(t)
            rem[t] -= 1
    res = kept + rest
    return res if len(res) == n else list(tl)


def _turn_for_view(turn: Mapping[str, Any], owner_enabled: bool) -> dict[str, Any]:
    """归属关闭时裁掉 turn 里的“谁打的/轮到谁/是否确定”字段，避免界面误显示待确认归属。"""
    out = dict(turn or {})
    if owner_enabled:
        return out
    lp = out.get("last_placed")
    if isinstance(lp, Mapping):
        out["last_placed"] = {
            "t": lp.get("t"), "tile": lp.get("tile"), "player": "", "certain": True,
            "source": "auto", "owner_hidden": True,
        }
    else:
        out.pop("last_placed", None)
    for key in ("next_player", "last_player", "turn_certain", "turn_reason", "next_conf"):
        out.pop(key, None)
    return out


def _latest_event_for_view(latest: Any, owner_enabled: bool) -> Any:
    """归属关闭时剥离 latest_event 的玩家字段，避免横幅/toast 显示“上家 已打 …”（历史标记或事件归属）。"""
    if owner_enabled or not isinstance(latest, Mapping):
        return latest
    out = dict(latest)
    out["player"] = ""
    out["from_player"] = None
    try:
        ts = float(out.get("timestamp") or 0.0)
    except (TypeError, ValueError):
        ts = 0.0
    tile = str(out.get("tile") or "")
    out["text"] = (f"{ts:.2f}s 出牌 " + tile).strip() if tile else f"{ts:.2f}s"
    return out


def build_glasses_view(
    doc: Any,
    rules: Mapping[str, Any],
    analysis: Mapping[str, Any],
    own_hand: Sequence[str],
    t: float,
    meta: Mapping[str, Any],
    auto_result: Optional[Mapping[str, Any]] = None,
    owner_enabled: bool = True,
) -> dict[str, Any]:
    """把真实事件/自动识别结果整理成智能眼镜 HUD 所需的数据结构。

    - ``auto_result`` 为自动识别结果（vision_auto）时，本家手牌、桌面可见牌、
      记牌器、手牌分析与暗牌推断全部来自自动识别；
    - 没有自动识别结果时退回手动录入的 ``own_hand`` 与事件（真实事件同步）。

    牌河与记牌 = 用户标记的出牌 + 自动识别并判定了归属的桌面牌；一张牌如果已经被标记覆盖
    （牌桌记忆里的 ``marked``），只按标记算一次。归属拿不准的桌面牌列在 ``pending`` 里等用户点。
    """
    from .hand_analysis import analyze_hand

    auto = dict(auto_result or {}) if isinstance(auto_result, Mapping) else {}
    auto_available = bool(auto.get("ok"))
    auto_hand = [str(x) for x in (auto.get("hand_tiles") or [])] if auto_available else []
    auto_hand_rows = list(auto.get("hand") or []) if auto_available else []
    auto_table_all = [r for r in (auto.get("table") or []) if isinstance(r, Mapping)] if auto_available else []
    auto_melds = [dict(m) for m in (auto.get("melds") or []) if isinstance(m, Mapping)] if auto_available else []
    if not owner_enabled:
        # 归属功能关闭：副露只保留动作/牌名，不显示是哪一家的（否则“上家 碰 白板”仍会被当成自动归属）；
        # 桌面牌行也不带 zone/zone_source，避免 HUD 诊断/学习框继续显示“归属”。
        auto_melds = [
            {**m, "player": "", "from_player": "", "uncertain": False, "owner_hidden": True}
            for m in auto_melds
        ]
        # 用户自己纠正/标记过的牌保留他手动选的归属（那不是“自动归属”）；只剥离自动判定出来的 zone。
        auto_table_all = [
            ({**r, "owner_hidden": True} if (r.get("user_fixed") or r.get("user") or r.get("marked")
                                              or str(r.get("zone_source") or "") in ("user", "mark")) else
             {**r, "zone": "", "zone_source": "", "zone_uncertain": False,
              "owner_unknown": True, "owner_hidden": True})
            for r in auto_table_all
        ]
    # 被吃碰拿走的弃牌不再显示；副露牌（吃/碰/杠）保留在 table_tiles 里（带 meld=True），
    # 这样学习模式/桌面框仍能看到它们，但下面算牌河/待确认时会排除，不当成打出的牌。
    auto_table = [r for r in auto_table_all if not r.get("claimed")]
    # 牌河/记牌优先用牌桌记忆的“弃牌历史”（含被手挡住/离开画面的已确认牌），
    # 只有旧版/已保存的识别结果没有该字段时才退回当前可见桌面牌。
    auto_history = [r for r in (auto.get("table_history") or []) if isinstance(r, Mapping)] if auto_available else []
    # table_history 键存在但本帧为空时，严禁退回 auto_table（当前可见帧）：否则未归属列表会突然换源、
    # 顺序和最后一项全变，看起来像“死牌重认了一遍”。仅旧版/已保存结果没有该键时才退回 auto_table。
    # （MAHJONG_RIVER_SRC_NO_EMPTY_FALLBACK=0 可回退旧行为）
    _no_empty_fb = str(os.environ.get("MAHJONG_RIVER_SRC_NO_EMPTY_FALLBACK", "1") or "1").strip() != "0"
    if _no_empty_fb:
        auto_river_src = auto["table_history"] if auto.get("table_history") is not None else auto_table
    else:
        auto_river_src = auto_history if auto_history else auto_table
    turn = auto.get("turn") if isinstance(auto.get("turn"), Mapping) else {}
    region = auto.get("region") if isinstance(auto.get("region"), Mapping) else None
    hand_locked = bool(auto.get("hand_locked")) if auto_available else False

    events = visible_events_up_to(doc, t)
    manual_hand = list(own_hand or [])
    if auto_hand:
        effective_own = auto_hand
        hand_source = "auto"
    else:
        effective_own = manual_hand
        hand_source = "manual" if manual_hand else "none"

    # 牌河与记牌 = 用户标记的出牌 + 自动识别并判定了归属的桌面牌。
    # 已被标记覆盖的桌面牌（``marked``）不重复计：标记和识别指的是同一张物理牌。
    # 开局阶段（``predeal``：还没识别到手牌时刚冒出来的检测）先不当牌。
    spec = get_tile_spec(rules)
    auto_unmarked = [
        r for r in auto_river_src
        if not r.get("meld") and not r.get("marked") and not r.get("predeal") and not r.get("claimed")
    ]
    extra_visible = [str(r.get("tile")) for r in auto_unmarked if str(r.get("tile") or "") in spec.copies]
    # 副露牌也是桌面上可见的牌，计入“未见牌”扣除（不是打出的牌，不进牌河）
    # R8-P13（C5 溯源 pool_over 白板+6）：旧实现按 meld["tiles"] 长度计（peng 恒 3 张），
    # 一个只有 2 个 track_ids 的疑似副露会虚增成 3 张；被吃碰拿走的弃牌（from_track_id）已从
    # 牌河/未归属排除，补回 1 张。这里按真实轨迹计可见张数 + 认领张数，虚增归零。
    _rows_lookup = auto.get("table_tracks") or auto_table_all
    _track_tile_by_id = {
        r.get("track_id"): str(r.get("tile") or "")
        for r in _rows_lookup if isinstance(r, Mapping) and r.get("track_id") is not None
    }
    for meld in auto_melds:
        _tids = [t for t in (meld.get("track_ids") or []) if t is not None]
        _from_id = meld.get("from_track_id")
        if not _tids and _from_id is None:
            for tile in (meld.get("tiles") or []):
                if str(tile) in spec.copies:
                    extra_visible.append(str(tile))
            continue
        _mtiles = [str(x) for x in (meld.get("tiles") or [])]
        for _i, _tid in enumerate(_tids):
            _t = _track_tile_by_id.get(_tid) or (_mtiles[_i] if _i < len(_mtiles) else str(meld.get("tile") or ""))
            if _t in spec.copies:
                extra_visible.append(_t)
        if _from_id is not None:
            _ct = str(meld.get("tile") or "")
            if _ct in spec.copies:
                extra_visible.append(_ct)
    rivers, pending = build_rivers(events, auto_unmarked)
    if not owner_enabled:
        # 归属功能关闭（默认）：不判断“谁打的”，所有自动识别的桌面牌统一放进“未归属”栏，
        # 不再生成待确认归属。用户标记（events）仍按玩家保留。
        if str(os.environ.get("MAHJONG_UNOWNED_SEQ_ORDER", "1") or "1").strip() != "0":
            # 未归属顺序：严格按 table_history（账本 seq）原顺序构建，死牌只追加尾部、不因 t 或
            # pending 的 seq=0 重排到最前。auto_unmarked 经 build_rivers 后原本就全部进入 rivers 或 pending。
            # 归属关闭时，被标记（mark_key）认领的自动轨迹既不会出现在各家 events 栏（下面已清空/不在未归属），
            # 也不能再从“未归属”里排除——否则会出现“画面有框、记牌少牌/丢牌”。只排除副露/认领/开局旧物。
            # （MAHJONG_UNOWNED_INCLUDE_MARKED=0 可回退旧的排除逻辑）
            _include_marked = str(os.environ.get("MAHJONG_UNOWNED_INCLUDE_MARKED", "1") or "1").strip() != "0"
            _src_unowned = (
                [r for r in auto_river_src if not r.get("meld") and not r.get("predeal") and not r.get("claimed")]
                if _include_marked else auto_unmarked
            )
            unowned = []
            for r in _src_unowned:
                tile = str(r.get("tile") or "")
                if not tile or tile == "?" or (r.get("tentative") and not r.get("confirmed")):
                    continue
                unowned.append({
                    "t": round(float(r.get("event_t") or r.get("first_t") or r.get("t") or 0.0), 3),
                    "tile": tile, "source": "auto", "action": "discard",
                    "seq": int(r.get("seq") or r.get("track_id") or 0),
                    "track_id": r.get("track_id"),
                })
            for _p in PLAYERS:
                _slot = rivers.get(_p)
                if _slot:
                    _slot["auto"] = []
                    _slot["ordered"] = [x for x in (_slot.get("ordered") or []) if x.get("source") != "auto"]
            rivers[UNOWNED_ZONE] = {"marked": [], "auto": [x["tile"] for x in unowned], "ordered": unowned}
            pending = []
        else:
            unowned = []
            for _p in PLAYERS:
                _slot = rivers.get(_p)
                if not _slot:
                    continue
                for _it in _slot.get("ordered") or []:
                    if _it.get("source") == "auto":
                        unowned.append(dict(_it))
                _slot["auto"] = []
                _slot["ordered"] = [x for x in (_slot.get("ordered") or []) if x.get("source") != "auto"]
            for _pd in pending:
                unowned.append({"t": _pd.get("t"), "tile": _pd.get("tile"), "source": "auto",
                                "action": "discard", "seq": 0})
            unowned.sort(key=lambda x: (float(x.get("t") or 0.0), int(x.get("seq") or 0)))
            rivers[UNOWNED_ZONE] = {"marked": [], "auto": [x["tile"] for x in unowned], "ordered": unowned}
            pending = []
    # 逆时针轮转顺序校验：牌河（标记 + 自动识别归属）按时间排成序列，检查连出/跳人/张数失衡
    _turn_order = tuple(str(x) for x in (rules.get("turn_order") or ("我", "下家", "对家", "上家")))
    _setup = getattr(doc, "setup", None) or {}
    order_check = order_check_from_view(
        events, auto_unmarked, turn_order=_turn_order, dealer=str(_setup.get("dealer") or ""),
    )
    if owner_enabled:
        auto_table_by_zone = {
            zone: rivers[zone]["marked"] + rivers[zone]["auto"]
            for zone in rivers if rivers[zone]["marked"] or rivers[zone]["auto"]
        }
        if pending:
            auto_table_by_zone[UNKNOWN_ZONE] = [p["tile"] for p in pending]
    else:
        auto_table_by_zone = {UNOWNED_ZONE: list(rivers[UNOWNED_ZONE]["auto"])} if rivers[UNOWNED_ZONE]["auto"] else {}
    if events or extra_visible:
        counter = compute_tile_counter(rules, events, effective_own, extra_visible)
        river_source = "marked" if events else "auto"
    else:
        counter = compute_tile_counter(rules, [], effective_own)
        river_source = "none"
    remaining = {row["tile"]: int(row["remaining"]) for row in counter}
    unseen_total = sum(remaining.values())
    mark_issues = find_mark_issues(doc.events)

    marked_rivers: dict[str, dict[str, Any]] = {}
    for _p in PLAYERS:
        marked_rivers[_p] = {"discards": [], "melds": []}
    for _e in events:
        slot = marked_rivers.setdefault(_e.player, {"discards": [], "melds": []})
        if _e.action == "discard":
            if _e.tile:
                slot["discards"].append(_e.tile)
        else:
            slot["melds"].append({
                "action": _e.action,
                "action_label": _e.action_label,
                "tile": _e.tile or "",
                "tiles": list(_e.tiles or []),
                "from_player": _e.from_player or "",
                "timestamp": round(float(_e.timestamp), 3),
            })
    marked_rivers = {
        p: v for p, v in marked_rivers.items() if v["discards"] or v["melds"]
    }

    state = analysis.get("state") or {}
    records = [dict(r) for r in (analysis.get("records") or []) if isinstance(r, Mapping)]
    # 标记里不符合规则的那几条，在记录行上标出来（HUD 画红框）
    for iss in mark_issues:
        for r in records:
            if (
                r.get("player") == iss["player"] and str(r.get("tile") or "") == iss["tile"]
                and abs(float(r.get("timestamp") or 0.0) - float(iss["t"])) < 0.01
            ):
                r["issue"] = iss["type"]
                r["issue_text"] = iss["text"]
    observer = str(state.get("observer") or PLAYERS[0])
    players = list(state.get("players") or [])
    if not records and not effective_own and not auto_table and not events:
        phase = WAITING
    elif state.get("status") == "finished":
        phase = FINISHED
    else:
        phase = PLAYING

    my_melds: list[Mapping[str, Any]] = []
    for p in players:
        if p.get("name") == observer:
            my_melds = list(p.get("melds") or [])
            break

    rule_meta = dict(meta.get("rule") or {})
    rule_id = str(rule_meta.get("id") or "")
    if effective_own and rule_id == "qiqihar_mahjong":
        checks = qiqihar_ting_checks(effective_own, my_melds, rules)
    elif effective_own:
        checks = hainan_hand_facts(effective_own)
    else:
        checks = []

    hand_analysis = analyze_hand(effective_own, remaining, rules) if effective_own else {
        "available": False, "hand_count": 0, "note": "尚未识别到本家手牌。"
    }
    hidden_inference = _hidden_inference_block(remaining)

    notes: list[str] = []
    if phase == WAITING:
        notes.append("等待识别：当前时间点还没有识别到本家手牌或桌面牌。")
        if auto.get("warming"):
            notes.append("自动识别模型正在预热（首次加载约需 8~15 秒），请稍候或点播放。")
        elif auto.get("status") == "unavailable":
            notes.append("自动识别模型不可用（models/ 下缺少 ONNX 模型文件）；可在【录入】中手动录入。")
        elif auto.get("status") == "error":
            notes.append("自动识别线程出错：" + str(auto.get("error") or "未知错误") + "；可刷新页面重试或在【录入】中手动录入。")
        elif auto.get("t") is not None:
            n_dets = int(auto.get("n_dets") or 0)
            notes.append(
                f"已自动识别 t={float(auto.get('t')):.1f}s 的画面（检测到 {n_dets} 个候选框），"
                "但未识别到可用的本家手牌或桌面牌：可能画面里牌还扣着/未发完、被手遮挡、角度偏或模型漏检；"
                "识别线程会随画面变化自动重试，也可用【录入】手动修正。"
            )
        elif auto.get("last_t") is not None:
            notes.append(
                f"最近一次识别结果对应 t={float(auto.get('last_t')):.1f}s，与当前画面差距较大（可能识别线程正在追赶或刚拖动进度）。"
                "播放时识别会跳帧追赶，暂停 1~2 秒会自动补一次完整识别。"
            )
        else:
            notes.append("自动识别线程正在处理当前画面；被手遮挡或角度过大的牌可能暂时识别不到。")
    else:
        if auto_available:
            conf = float(auto.get("hand_conf") or 0.0)
            hand_from = auto.get("hand_from_t")
            extra = f"（沿用 t={float(hand_from):.1f}s 的较完整识别）" if hand_from is not None else ""
            n_discards = sum(len(v["marked"]) + len(v["auto"]) for v in rivers.values())
            zone_counts = "、".join(
                f"{z} {len(rivers[z]['marked']) + len(rivers[z]['auto'])} 张"
                for z in PLAYERS if rivers.get(z) and (rivers[z]["marked"] or rivers[z]["auto"])
            ) or "无"
            if pending:
                zone_counts += f"、{UNKNOWN_ZONE} {len(pending)} 张"
            source_label = "已保存识别结果" if auto.get("saved") else "自动识别（ONNX）"
            notes.append(
                f"{source_label}：本家手牌 {len(effective_own)} 张（平均置信度 {conf:.2f}）{extra}；"
                f"牌河 {n_discards} 张（{zone_counts}）；未见牌 {unseen_total} 张。"
            )
            if auto.get("saved"):
                notes.append(
                    f"当前时段回放本视频已保存的识别记录（{int(auto.get('saved_count') or 0)} 条，归属未知 "
                    f"{int(auto.get('saved_unknown') or 0)} 条）；其余时段仍实时识别并继续保存。"
                    "可点顶部“恢复实时识别”，或在【录入 / 纠错】里关闭“使用已保存的识别结果”立即恢复实时。"
                )
                if auto.get("hand_from_realtime"):
                    notes.append("当前时段没有保存的手牌快照，手牌沿用实时识别结果。")
            elif auto.get("saved_mode_enabled"):
                notes.append(
                    "已开启“使用已保存的识别结果”：当前时段附近没有保存记录，正在实时识别并继续保存。"
                )
            if hand_locked:
                lock_t = auto.get("hand_lock_t") or hand_from
                notes.append(
                    f"本家手牌已锁定（t={float(lock_t or 0.0):.1f}s，{len(effective_own)} 张）："
                    "清晰时认准一次后不再逐帧重认，之后按出牌/摸牌/吃碰杠事件更新。"
                )
            if region and region.get("locked"):
                how = {"auto": "按牌墙自动", "manual": "人工标定", "fallback": "整帧兜底"}.get(
                    str(region.get("method") or ""), str(region.get("method") or "")
                )
                notes.append(
                    f"区域已锁定（{how}，按视频保存）：上=对家、左=上家、右=下家、下=我；"
                    "镜头移动时跟随，大范围转动自动重锁。牌落在中间区域分不出是谁打的，归属看“谁的手伸进来”。"
                )
            if auto_melds:
                meld_txt = "；".join(
                    (f"{m.get('player') or '?'} " if owner_enabled else "")
                    + f"{m.get('action')} {' '.join(str(x) for x in (m.get('tiles') or []))}"
                    + ("（待确认）" if (owner_enabled and m.get("uncertain")) else "")
                    for m in auto_melds[-4:]
                )
                notes.append(
                    f"识别到副露（不算打出的牌）{'（归属已关，只显示动作和牌名）' if not owner_enabled else ''}：{meld_txt}。"
                )
            legacy = auto.get("legacy_learning") if isinstance(auto.get("legacy_learning"), Mapping) else {}
            legacy_n = int(legacy.get("corrections") or 0) + int(legacy.get("marks") or 0)
            if legacy_n:
                notes.append(
                    f"检测到旧版学习数据 {legacy_n} 条（旧版纠正/忽略/标记）：已停用、不再自动套用，"
                    "避免旧错误指挥当前识别；可在【录入 / 纠错】里清理旧版数据。"
                )
            stale_s = float(auto.get("stale_s") or 0.0)
            if stale_s >= 1.5:
                notes.append(
                    f"识别结果对应 t={float(auto.get('t') or 0.0):.1f}s，比当前画面滞后约 {stale_s:.1f} 秒"
                    "（播放时识别线程正在追赶，暂停后会自动补一次完整识别）。"
                )
            corr_n = int(auto.get("user_corrections") or 0)
            learned_n = int(auto.get("learned_applied") or 0)
            ltotal = int(auto.get("learning_total") or 0)
            annot_learned = int(auto.get("learned_annotation") or 0)
            annot_total = int(auto.get("annotations_total") or 0)
            if corr_n or learned_n or ltotal or annot_total:
                parts: list[str] = []
                if corr_n:
                    parts.append(f"用户纠正记忆 {corr_n} 处")
                if learned_n:
                    parts.append(f"纠正样本自动纠正 {learned_n} 处")
                if annot_learned:
                    parts.append(f"按你教过的样本复核 {annot_learned} 张")
                if ltotal:
                    parts.append(f"本视频学习库已记住 {ltotal} 条纠正")
                if annot_total:
                    parts.append(f"你已手动教 {annot_total} 张")
                notes.append("自我纠正学习：" + "、".join(parts) + "。")
            if events:
                notes.append(
                    "牌河与记牌 = 你标记的牌 + 自动识别并按轮转判定归属的牌（同一张牌只算一次）。"
                    "改了某张牌是谁打的（或删了标记），后面的牌会按顺序自动重排，不用逐张改。"
                )
                for p in players:
                    if p.get("is_observer") or int(p.get("discard_count") or 0) <= 0:
                        continue
                    danger = "、".join(p.get("danger_tiles") or []) or "暂无"
                    tags = "、".join(p.get("tags") or []) or "暂无标签"
                    notes.append(
                        f"{p.get('name')}（按记牌推演）：已出 {p.get('discard_count', 0)} 张；{tags}；"
                        f"听牌风险 {p.get('tenpai_hint', '—')}；危险牌 {danger}。"
                    )
            if owner_enabled:
                notes.append(
                    "自动识别基于本地视觉模型：本家手牌较可靠，桌面牌被手遮挡/倾斜/过小时会漏检。"
                    "桌面牌是谁打的不看画面位置，按轮转规则判定（庄家先出、逆时针，吃碰后从吃碰的人继续）；"
                    "拿不准的标“待确认”。"
                )
                notes.extend(_turn_notes(turn, pending))
            else:
                notes.append(
                    "自动识别基于本地视觉模型：本家手牌较可靠，桌面牌被手遮挡/倾斜/过小时会漏检。"
                    "归属显示已关闭（默认）：桌面打出的牌只识别牌名，不判断是谁打的，统一显示在“未归属”栏；"
                    "需要判断归属时点右上角/顶部的“归属：关”手动开启。"
                )
            if owner_enabled and order_check.get("checked") and not order_check.get("ok"):
                notes.append(
                    "⚠ 出牌顺序校验未通过：" + str(order_check.get("summary") or "")
                    + "。按规则庄家先出、逆时针轮转，没人吃碰杠时各家已出张数最多差 1 张；"
                    "请点“待确认”核对归属，或到【录入 / 纠错】改正记错的那张。"
                )
            rejected = auto.get("table_rejected") if isinstance(auto.get("table_rejected"), Mapping) else {}
            rej_total = sum(int(v or 0) for v in rejected.values())
            if rej_total:
                rej_parts = "、".join(
                    f"{label} {int(rejected.get(key) or 0)}"
                    for key, label in (("oversize", "过大"), ("back", "牌背"), ("face", "非牌面"), ("hand", "手牌区"))
                    if int(rejected.get(key) or 0)
                )
                notes.append(f"非牌面过滤：这一帧拦掉 {rej_total} 个不是牌的检测（{rej_parts}），不进牌桌。")
            n_ignored = int(turn.get("auto_ignored") or 0)
            if auto.get("auto_ignore", True) and n_ignored:
                notes.append(
                    f"自动忽略：最近有 {n_ignored} 处检测长得像你以前忽略过的东西（筹码、牌背之类），已直接忽略；"
                    "如果误伤了真牌，可在【录入 / 纠错】里关闭“自动忽略”。"
                )
            n_predeal = int(turn.get("predeal") or 0)
            if n_predeal and not turn.get("hand_seen"):
                notes.append(
                    f"开局阶段（还没识别到本家手牌，= 还没发牌）：桌面上的 {n_predeal} 处检测先不记牌"
                    "（筹码、骰子盘常被误认成牌），识别到手牌后才开始按轮转自动记牌。"
                )
            elif n_predeal:
                notes.append(
                    f"开局时就在桌上的 {n_predeal} 处东西（筹码、骰子盘之类）不算牌，也不会记到任何人头上。"
                )
            early_marks = marks_before_deal(events, turn, float(meta.get("start_time") or 0.0))
            if early_marks:
                notes.append(
                    f"有 {len(early_marks)} 条出牌标记记在发牌之前（最早 t={float(early_marks[0].timestamp):.1f}s）："
                    "发牌前不可能有人出牌，多半是旧版本自动归属出错时记下的。"
                    "到【录入 / 纠错】里点“清空全部标记”（改名/忽略的纠正不受影响）。"
                )
            n_hidden = int(turn.get("hidden_restored") or 0)
            if n_hidden:
                notes.append(
                    f"已按你以前点过的“忽略”自动忽略 {n_hidden} 处误检（筹码、骰子盘之类），不用再点；"
                    "如果误伤了真牌，到【录入 / 纠错】的“已保存的纠正记录”里撤销对应的“忽略误检”。"
                )
            for fx in list(auto.get("auto_fixes") or [])[-2:]:
                if isinstance(fx, dict) and fx.get("to"):
                    notes.append(
                        f"自动纠正：{fx.get('from') or '?'}→{fx.get('to')}（{fx.get('reason') or '规则校验'}）"
                    )
        else:
            notes.append(
                f"已记录公开动作 {len(records)} 条；未见牌 {unseen_total} 张；当前轮到 {state.get('current_player', '?')}。"
            )
            if not manual_hand:
                notes.append("尚未录入本家手牌：在【录入】中填写本家手牌后可看到规则校验与手牌事实。")
            for p in players:
                if p.get("is_observer"):
                    continue
                tags = "、".join(p.get("tags") or []) or "暂无标签"
                danger = "、".join(p.get("danger_tiles") or []) or "暂无"
                notes.append(
                    f"{p.get('name')}：已出 {p.get('discard_count', 0)} 张；{tags}；"
                    f"听牌风险提示 {p.get('tenpai_hint', '—')}；危险牌提示 {danger}。"
                )
        if hand_analysis.get("available"):
            if hand_analysis.get("recommendations"):
                rec = hand_analysis["recommendations"][0]
                notes.append(
                    f"手牌分析（通用牌型）：推荐打 {rec['discard']} → {rec['shanten_label']}，"
                    f"进张 {rec['waits_total']} 张（未计番种/听牌准入）。"
                )
            else:
                notes.append(
                    f"手牌分析（通用牌型）：{hand_analysis.get('shanten_label')}，"
                    f"进张 {hand_analysis.get('waits_total', 0)} 张（未计番种/听牌准入）。"
                )
        else:
            notes.append(f"手牌分析：{hand_analysis.get('note')}")
        notes.append("暗牌推断为均匀先验基线（未结合出牌行为），仅作概率参考；胡牌/番种/听牌判定引擎尚未接入。")

    if mark_issues:
        dup_n = sum(1 for i in mark_issues if i["type"] == "duplicate")
        turn_n = len(mark_issues) - dup_n
        issue_parts = []
        if dup_n:
            issue_parts.append(f"{dup_n} 条重复标记")
        if turn_n:
            issue_parts.append(f"{turn_n} 处同一个人连出两张")
        notes.append(
            "⚠ 已标记的牌不符合规则：" + "、".join(issue_parts)
            + "。到【录入 / 纠错】里删掉记错的那条（重复的可一键删除），牌河和记牌会跟着改正。"
        )

    # 对手信息：牌河（标记 + 自动识别）各出了什么；听牌风险/危险牌来自按标记的推演（有标记才有）
    if river_source in ("marked", "auto"):
        info_by_name = {str(p.get("name") or ""): p for p in players}
        opponents = []
        for zone in (p for p in PLAYERS if p != observer):
            riv = rivers.get(zone) or {"marked": [], "auto": []}
            tiles = riv["marked"] + riv["auto"]
            info = info_by_name.get(zone) or {}
            opp_inf = hidden_inference["by_player"].get(zone) or {}
            opponents.append({
                "name": zone,
                "discard_count": len(tiles),
                "marked_count": len(riv["marked"]),
                "auto_count": len(riv["auto"]),
                "hand_count": int(info.get("hand_count") or 13),
                "visible_tiles": tiles,
                "last_discard": tiles[-1] if tiles else None,
                "danger_tiles": list(info.get("danger_tiles") or []),
                "tenpai_hint": info.get("tenpai_hint") or "—",
                "tags": list(info.get("tags") or []),
                "hidden_top": list(opp_inf.get("top") or [])[:4],
                "inferred": bool(info),
            })
    else:
        opponents = [
            {
                "name": p.get("name"),
                "discard_count": p.get("discard_count", 0),
                "hand_count": p.get("hand_count", 0),
                "visible_tiles": [],
                "last_discard": (p.get("last_discard") or {}).get("tile") if p.get("last_discard") else None,
                "danger_tiles": list(p.get("danger_tiles") or []),
                "tenpai_hint": p.get("tenpai_hint"),
                "tags": list(p.get("tags") or []),
                "hidden_top": [],
            }
            for p in players
            if not p.get("is_observer")
            and (int(p.get("discard_count") or 0) > 0 or p.get("melds"))
        ]

    return {
        "session_id": meta.get("session_id"),
        "video_name": meta.get("video_name"),
        "start_time": meta.get("start_time"),
        "end_time": meta.get("end_time"),
        "time": round(float(t), 3),
        "mode": meta.get("mode"),
        "is_simulated": False,
        "rule": rule_meta,
        "phase": phase,
        "phase_label": PHASE_LABELS.get(phase, phase),
        "recognition": {
            "auto": bool(auto_available),
            "warming": bool(auto.get("warming")),
            "status": auto.get("status") or ("running" if auto_available else "idle"),
            "auto_t": auto.get("t"),
            "last_t": auto.get("last_t"),
            "n_dets": auto.get("n_dets"),
            "frame_w": auto.get("frame_w"),
            "frame_h": auto.get("frame_h"),
            "stale_s": float(auto.get("stale_s") or 0.0),
            "fresh": bool(auto.get("fresh", True)),
            "fast": bool(auto.get("fast")),
            "user_corrections": int(auto.get("user_corrections") or 0),
            "learned": int(auto.get("learned_applied") or 0),
            "learning_total": int(auto.get("learning_total") or 0),
            "learning_samples": int(auto.get("learning_samples") or 0),
            "hand_source": hand_source,
            "hand_conf": float(auto.get("hand_conf") or 0.0) if auto_available else 0.0,
            "hand_lock_t": auto.get("hand_lock_t"),
            "saved": bool(auto.get("saved")),
            "saved_count": int(auto.get("saved_count") or 0),
            "hand_locked": hand_locked,
            "region_locked": bool(region and region.get("locked")),
            "label": (
                "已保存识别结果 · 该时段回放"
                if auto.get("saved")
                else "自动识别 · 本地 ONNX 视觉模型（本家手牌 + 桌面可见牌）"
                if auto_available
                else "自动识别准备中 / 未识别到牌面"
                if auto.get("warming") or auto.get("status") == "running"
                else "未接入自动识牌（手动录入同步）"
            ),
        },
        "state": {
            "status": state.get("status"),
            "current_player": state.get("current_player"),
            "observer": observer,
            "wall_remaining": None if phase == WAITING else (None if auto_available else state.get("wall_remaining")),
            "unseen_total": unseen_total,
            "discard_count": (
                sum(len(v["marked"]) + len(v["auto"]) for v in rivers.values())
                if river_source in ("marked", "auto")
                else state.get("discard_count", 0)
            ),
            "conservation_ok": state.get("conservation_ok", True),
        },
        "records": records,
        "river_source": river_source,
        "marked_rivers": marked_rivers,
        "latest_event": _latest_event_for_view(analysis.get("latest_event"), owner_enabled),
        "tile_counter": counter,
        "tile_groups": group_tile_counter(counter),
        "own_hand": effective_own,
        "own_hand_rows": auto_hand_rows if hand_source == "auto" else [],
        "checks": checks,
        "hand_analysis": hand_analysis,
        "hidden_inference": hidden_inference,
        "table_tiles": auto_table if auto_available else [],
        "table_by_zone": auto_table_by_zone,
        # 自动识别到的副露（吃/碰/杠）：不算打出的牌
        "melds": auto_melds,
        # 区域锁定摘要（上=对家、左=上家、右=下家、下=我）与手牌锁定状态
        "region": dict(region) if region else None,
        "own_hand_locked": hand_locked,
        "saved_mode": bool(auto.get("saved")),
        "saved_summary": dict(auto.get("saved_summary") or {}),
        "legacy_learning": dict(auto.get("legacy_learning") or {}),
        # 牌河（各玩家已出的牌）= marked（用户标记）+ auto（自动识别并按轮转判定归属）
        "rivers": rivers,
        # 归属拿不准、等用户点一下是谁打的牌（归属功能关闭时恒为空）
        "pending": pending,
        # 归属（谁打的）功能开关：默认关，可在 HUD 顶部手动开启
        "owner_enabled": bool(owner_enabled),
        # 牌桌记忆的轮转状态：next_player / last_player / last_placed / chain_broken …
        # 归属关闭时不向界面暴露“谁打的/待确认”语义，只保留时间/手牌状态等字段
        "turn": _turn_for_view(turn, owner_enabled),
        # 逆时针轮转顺序校验（连出两张 / 跳过某家 / 各家张数相差超过 1 张）
        "order_check": order_check,
        "auto_ignore": bool(auto.get("auto_ignore", True)),
        "table_rejected": dict(auto.get("table_rejected") or {}) if isinstance(auto.get("table_rejected"), Mapping) else {},
        "mark_issues": mark_issues,
        "opponents": opponents,
        "notes": notes,
    }


def normalize_hand_input(text_or_list: Any, rules: Mapping[str, Any]) -> list[str]:
    """把录入的本家手牌（字符串或列表）规范化并校验属于当前牌池。"""
    spec = get_tile_spec(rules)
    if isinstance(text_or_list, str):
        cleaned = text_or_list.replace("，", " ").replace(",", " ").replace("、", " ").replace("\n", " ")
        tokens = [tok for tok in cleaned.split() if tok]
    elif isinstance(text_or_list, (list, tuple)):
        tokens = [str(tok) for tok in text_or_list if str(tok).strip()]
    else:
        raise ValueError("手牌格式应为空格分隔的牌名或牌名列表")
    if not tokens:
        return []
    try:
        return parse_tiles(tokens, allowed_tiles=spec.tiles)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc


def build_event_from_payload(payload: Mapping[str, Any], rules: Mapping[str, Any]) -> Event:
    """根据 HUD 录入表单构造 Event（不生成模拟数据，只接受用户输入）。"""
    from .rules import validate_event_errors

    player = str(payload.get("player") or "").strip()
    action = str(payload.get("action") or "").strip()
    tile_raw = payload.get("tile")
    tile = str(tile_raw).strip() if tile_raw not in (None, "") else None
    from_player = payload.get("from_player") or None
    if from_player is not None:
        from_player = str(from_player).strip() or None
    t = float(payload.get("t", 0.0) or 0.0)

    if action not in ("draw", "discard", "chi", "peng", "ming_gang", "an_gang", "bu_gang", "zimo", "dianpao", "hu"):
        raise ValueError(
            f"不支持的录入动作：{action}（支持摸牌/出牌/吃/碰/明杠/暗杠/补杠/自摸/点炮/胡）"
        )
    tiles: list[str] = []
    if action == "chi":
        raw_tiles = payload.get("tiles")
        if isinstance(raw_tiles, str):
            tokens = raw_tiles.replace(",", " ").replace("，", " ").split()
        elif isinstance(raw_tiles, (list, tuple)):
            tokens = [str(x).strip() for x in raw_tiles if str(x).strip()]
        else:
            tokens = []
        if len(tokens) != 3:
            raise ValueError("吃需要填写三张牌（如：3万 4万 5万）")
        from .rules import get_tile_spec

        try:
            tiles = parse_tiles(tokens, allowed_tiles=get_tile_spec(rules).tiles)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        if tile is None:
            tile = tiles[1] if len(tiles) == 3 else tiles[0]
        if from_player is None:
            from_player = "上家"
    else:
        if tile is None:
            raise ValueError("请选择一张牌")
        if action in ("peng",):
            tiles = [tile] * 3
        elif action in ("ming_gang", "an_gang", "bu_gang"):
            tiles = [tile] * 4
        else:
            tiles = [tile]
    event = Event(
        timestamp=max(0.0, t),
        player=player,
        action=action,
        tile=tile,
        tiles=tiles,
        from_player=from_player,
        source="manual",
        confirmed=True,
        note="智能眼镜手动录入",
    )
    errors = validate_event_errors(event, rules)
    if errors:
        raise ValueError("；".join(errors))
    return event
