# -*- coding: utf-8 -*-
"""DD 第十五轮（副露线·并行上屏）：旁路副露事件层——不碰 tm_melds.py 冻结面的独立事件视图。

定位（派工单）：副露/杠**旁路**账本模块。tm_melds.py 冻结只读勿改；本模块**旁路新建**，
接口对齐冻结面语义（chi/peng/ming_gang/an_gang_candidate/peng_gang 加杠），产出**上屏
数据结构**（MeldEvent dict），供真机 HUD 第二并行视图与离线量化消费。

纪律（派工单）：
- **接口先冻结**：本模块字段与 docs/副露旁路接口_v1.md 一一对应，先文档后施工；
- **开关默认关字节等价含 API**：``MAHJONG_MELD_SIDEBAND`` 默认 "0"，关闭时全 API
  调用即 RuntimeError（防误用为判定面）；生产代码零调用点（上屏由离线预案/真机
  手动启用），开关开=只读旁路；
- **旁路=不写 mem**：只读快照视图（``melds`` / ``pending_melds`` / ``_history()`` /
  ``_tracks`` / ``_gone``），任何返回值都是新建 dict/list，不持有 mem 内部对象引用；
- **不 import TableMemory**：事件检测从 mem 的**只读快照接口**驱动（鸭子类型，
  单测用 FakeMem 注入），与 tm_melds 的 Mixin 判定完全解耦——本模块漏判/多判不改
  生产判定，差异由离线量化如实披露。

事件四类（与冻结面对齐）：
- ``peng``（碰）：3 张同牌副露组（source=meld_zone/origin/meld_visual 任一）；
- ``ming_gang``（明杠）：4 张同牌组且有被吸收弃牌证据（from_track_id 非空）；
- ``an_gang_candidate``（暗杠候选）：4 张同牌组且无弃牌证据——暗杠与"弃牌没拍到
  的明杠"在画面上不可分（DD 1610 R3 同构问题），**只产候选不上屏实判**；
- ``peng_gang``（加杠候选）：同玩家先 peng 后同牌 4 张组（或 pending 两张同牌+已 peng）；
  画面证据同样不可分，只产候选。

pending（碰候选）：``pending_melds`` 两张同牌锚点原样透出（kind="peng_pending"）。
"""
from __future__ import annotations

import os
from collections import Counter
from typing import Any, Iterable, Mapping, Optional

__all__ = ["MELD_SIDEBAND_VERSION", "sideband_enabled", "events", "interface_frozen_fields",
           "build_candidate_view"]

MELD_SIDEBAND_VERSION = "meld_sideband_v1"   # 接口版本（docs/副露旁路接口_v1.md）

_GATE = "MAHJONG_MELD_SIDEBAND"


def sideband_enabled() -> bool:
    """开关读取（默认关）。"""
    return str(os.environ.get(_GATE, "0")).strip().lower() not in (
        "0", "false", "off", "no", "")


def _require_enabled() -> None:
    if not sideband_enabled():
        raise RuntimeError(
            "meld_sideband 是副露线并行上屏旁路（MAHJONG_MELD_SIDEBAND 默认 0）——"
            "关闭时全 API 拒用防误用为判定面；确需上屏/量化时显式开开关。")


def interface_frozen_fields() -> dict[str, Any]:
    """接口冻结声明（docs/副露旁路接口_v1.md §3）：字段名与版本号，供单测对表。"""
    return {
        "version": MELD_SIDEBAND_VERSION,
        "event_fields": ["kind", "t", "player", "tile", "tiles", "source", "uncertain",
                          "meld_id", "from_player", "from_tile", "track_ids",
                          "boxes", "candidate", "note"],
        "kinds": ["peng", "ming_gang", "an_gang_candidate", "peng_gang", "peng_pending"],
        "candidate_kinds": ["an_gang_candidate", "peng_gang", "peng_pending"],
        "read_surface": ["mem.melds", "mem.pending_melds", "mem._history()", "mem._tracks",
                          "mem._gone", "mem._chain()"],
        "write_surface": [],
    }


def _norm_player(p: Any) -> str:
    return str(p or "")


def _track_boxes(mem: Any, track_ids: Iterable[Any]) -> list[list[float]]:
    """从 mem 只读反查轨迹框（查不到的 id 跳过；返回新建 list）。"""
    out: list[list[float]] = []
    for tid in track_ids:
        tr = None
        try:
            tr = mem._tracks.get(int(tid))
        except (TypeError, ValueError, AttributeError):
            tr = None
        if tr is None:
            gone = [x for x in getattr(mem, "_gone", [])
                    if int(getattr(x, "track_id", -1)) == int(tid)]
            tr = gone[0] if gone else None
        box = getattr(tr, "box", None) if tr is not None else None
        if box and len(box) >= 4:
            out.append([round(float(v), 1) for v in box])
    return out


def _events_from_melds(mem: Any) -> list[dict[str, Any]]:
    """已转正副露 → 四类事件（只读 mem.melds，逐条新建 dict）。"""
    rows: list[dict[str, Any]] = []
    peng_index: dict[tuple[str, str], dict[str, Any]] = {}
    for m in getattr(mem, "melds", []):
        action = str(m.get("action") or "")
        player = _norm_player(m.get("player"))
        tile = str(m.get("tile") or "")
        from_tid = m.get("from_track_id")
        if action in ("chi", "peng"):
            ev = {
                "kind": "peng" if action in ("peng", "chi") else action,
                "t": m.get("t"),
                "player": player,
                "tile": tile,
                "tiles": list(m.get("tiles") or []),
                "source": str(m.get("source") or ""),
                "uncertain": bool(m.get("uncertain")),
                "meld_id": m.get("id"),
                "from_player": _norm_player(m.get("from_player")),
                "from_tile": str(m.get("from_tile") or ""),
                "track_ids": list(m.get("track_ids") or []),
                "boxes": _track_boxes(mem, m.get("track_ids") or []),
                "candidate": False,
                "note": "",
            }
            rows.append(ev)
            peng_index[(player, tile)] = ev
        elif action in ("gang", "ming_gang"):
            has_discard_evidence = from_tid is not None or bool(str(m.get("from_tile") or ""))
            kind = "ming_gang" if has_discard_evidence else "an_gang_candidate"
            ev = {
                "kind": kind,
                "t": m.get("t"),
                "player": player,
                "tile": tile,
                "tiles": list(m.get("tiles") or []),
                "source": str(m.get("source") or ""),
                "uncertain": bool(m.get("uncertain")),
                "meld_id": m.get("id"),
                "from_player": _norm_player(m.get("from_player")),
                "from_tile": str(m.get("from_tile") or ""),
                "track_ids": list(m.get("track_ids") or []),
                "boxes": _track_boxes(mem, m.get("track_ids") or []),
                "candidate": kind == "an_gang_candidate",
                # 画面不可分声明（DD 1610 R3 同构）：暗杠候选不上屏实判，note 显式带出
                "note": ("弃牌证据缺——真暗杠与弃牌没拍到的明杠画面不可分，只产候选不上屏实判"
                          if kind == "an_gang_candidate" else ""),
            }
            rows.append(ev)
    # 加杠候选：同玩家先 peng 后同牌又出现 4 张组（或杠组内含已 peng 的同牌 track）
    for ev in [r for r in rows if r["kind"] == "ming_gang" or r["kind"] == "an_gang_candidate"]:
        base = peng_index.get((ev["player"], ev["tile"]))
        if base is not None and base["meld_id"] != ev["meld_id"]:
            ev["kind"] = "peng_gang"
            ev["candidate"] = True
            ev["note"] = "同玩家先碰后同牌杠组——加杠与暗杠画面不可分，只产候选不上屏实判"
    return rows


def _events_from_pending(mem: Any) -> list[dict[str, Any]]:
    """pending 两张同牌锚点 → peng_pending 候选（原样透出，不确认）。"""
    rows: list[dict[str, Any]] = []
    for pm in getattr(mem, "pending_melds", []):
        rows.append({
            "kind": "peng_pending",
            "t": pm.get("t"),
            "player": _norm_player(pm.get("player")),
            "tile": str(pm.get("tile") or ""),
            "tiles": [str(pm.get("tile") or ""), str(pm.get("tile") or "")],
            "source": str(pm.get("source") or ""),
            "uncertain": True,
            "meld_id": None,
            "from_player": "",
            "from_tile": "",
            "track_ids": list(pm.get("track_ids") or []),
            "boxes": _track_boxes(mem, pm.get("track_ids") or []),
            "candidate": True,
            "note": "副露带两张同牌 pending 锚点（不确认、不进牌河），第三张出现转正",
        })
    return rows


def events(mem: Any) -> dict[str, Any]:
    """旁路事件主入口：从 mem 只读快照产副露/杠事件（上屏数据结构）。

    ``mem`` 鸭子类型：只需只读面 ``melds`` / ``pending_melds`` / ``_history()`` /
    ``_tracks`` / ``_gone``（生产 TableMemory 或单测 FakeMem 均可）。
    返回 dict 全新建对象，不持有 mem 内部引用——旁路零写 mem。
    """
    _require_enabled()
    meld_events = _events_from_melds(mem)
    pending_events = _events_from_pending(mem)
    all_events = meld_events + pending_events
    return {
        "version": MELD_SIDEBAND_VERSION,
        "gate": _GATE,
        "events": all_events,
        "counts": dict(Counter(str(e["kind"]) for e in all_events)),
        "candidate_note": ("an_gang_candidate/peng_gang/peng_pending 为画面不可分候选"
                          "（candidate=true），只上屏候选态不上屏实判"),
        "read_only": True,
    }


# ---------------------------------------------------------------------------
# DD 第十六轮（HUD 候选接线）：显示层 v2 —— schema 冻结于 docs/副露候选HUD显示接口_v2.md
# 纯函数：旁路事件 dict → 候选显示条目；不 gate（gate 在 worker If 门与 events()）、
# 不持 mem 引用、不改判定。an_gang 不实判红线在此层落死（solid 判定只认两个 kind）。
# ---------------------------------------------------------------------------

_MELD_DISPLAY_VERSION = "meld_candidate_display_v2"
_SOLID_KINDS = frozenset({"peng", "ming_gang"})
_MAX_ITEMS = 8
_KIND_LABEL = {"peng": "碰", "ming_gang": "明杠", "an_gang_candidate": "暗杠?",
               "peng_gang": "加杠?", "peng_pending": "碰?"}


def build_candidate_view(sideband: Mapping[str, Any], t_view: float) -> Optional[dict[str, Any]]:
    """旁路事件 → HUD 候选显示（view["meld_candidate_display_v2"]）。

    ``sideband``= v1 ``events(mem)`` 返回值（worker If 门已 gate；此处不重复 gate）。
    返回 None=无可显示内容（视图侧不产键）。纯新建对象；越界（t>t_view）丢弃；
    条数上限 8（超出截断并在 summary_note 记 truncated）。
    """
    if not isinstance(sideband, Mapping):
        return None
    rows = sideband.get("events") or []
    items: list[dict[str, Any]] = []
    truncated = False
    for e in rows:
        try:
            t_ev = float(e.get("t") or 0.0)
        except (TypeError, ValueError):
            continue
        if t_ev > float(t_view):
            continue  # 严格因果：不回显未来事件
        kind = str(e.get("kind") or "")
        if kind not in _KIND_LABEL:
            continue
        solid = kind in _SOLID_KINDS
        player = str(e.get("player") or "")
        tile = str(e.get("tile") or "")
        action = _KIND_LABEL[kind]
        if solid:
            label = f"{player} {action} {tile}" if player else f"{action} {tile}"
        else:
            who = player if player else "?"
            tail = "（待第三张）" if kind == "peng_pending" else ""
            label = f"{who} {action} {tile}{tail}"
        items.append({
            "kind": kind,
            "solid": solid,
            "player": player,
            "tile": tile,
            "boxes": [list(b) for b in (e.get("boxes") or []) if isinstance(b, (list, tuple))],
            "label": label,
            "candidate": not solid,
            "meld_id": e.get("meld_id"),
        })
        if len(items) >= _MAX_ITEMS:
            truncated = len(rows) > len(items)
            break
    if not items:
        return None
    counts = {"solid": sum(1 for i in items if i["solid"]),
              "candidate": sum(1 for i in items if not i["solid"])}
    cand_kinds = Counter(i["kind"] for i in items if not i["solid"])
    tail = "" if not truncated else "（截断）"
    note = (f"副露候选: solid {counts['solid']} / 候选 {counts['candidate']}"
            f"（暗杠?{cand_kinds.get('an_gang_candidate', 0)}"
            f" 加杠?{cand_kinds.get('peng_gang', 0)}"
            f" 碰?{cand_kinds.get('peng_pending', 0)}）{tail}")
    return {
        "version": _MELD_DISPLAY_VERSION,
        "t_view": round(float(t_view), 3),
        "items": items,
        "counts": counts,
        "summary_note": note,
    }
