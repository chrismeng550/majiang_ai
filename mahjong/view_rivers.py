# -*- coding: utf-8 -*-
"""牌河 / 归属 / 轮转视图的纯函数（从 glasses.py 逐字搬出）。

包含 ``build_rivers``、``_turn_notes``、``_turn_for_view``、``_latest_event_for_view``；
仅依赖 ``typing`` 与 ``.events`` 的 ``PLAYERS`` / ``Event`` 类型，无 glasses 内部符号，无循环依赖。
由 ``mahjong.glasses`` re-export，既有导入路径与对象身份不变。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .events import PLAYERS, Event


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
