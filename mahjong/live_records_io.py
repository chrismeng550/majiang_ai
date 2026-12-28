# -*- coding: utf-8 -*-
"""实时分析核心（记录导出）：公开出牌记录构造与 CSV/JSON 序列化。

从 ``mahjong/live.py`` 等价拆分，函数体与常量逐字保持原样。
"""
from __future__ import annotations

import csv
import io
import json
from typing import Any, Mapping, Optional, Sequence

from .events import ACTION_LABELS, Event
from .game_io import GameDocument
from .tiles import format_tiles

from .live_sim import PUBLIC_RECORD_ACTIONS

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
