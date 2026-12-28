"""动作标记（出牌/吃/碰/杠/胡）CRUD 与事件加载。

由 ``mahjong/learning.py`` 纯等价拆分而来；仅依赖 ``learning_core``。
"""
from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .learning_core import (
    DB_NAME,
    LEARNING_VERSION,
    LEGACY_VERSION,
    _now,
    resolve_dir,
    video_key,
    connect,
)

# ---------------------------------------------------------------------------
# 动作标记（出牌 / 吃 / 碰 / 杠 / 胡）
# ---------------------------------------------------------------------------

def add_mark(
    video_path: str | Path,
    t: float,
    player: str,
    action: str,
    tile: Optional[str] = None,
    tiles: Optional[Sequence[str]] = None,
    from_player: Optional[str] = None,
    note: str = "",
    learning_dir: Optional[str | Path] = None,
) -> int:
    p = Path(video_path)
    ldir = resolve_dir(learning_dir)
    vkey = video_key(p)
    with closing(connect(str(ldir / DB_NAME))) as conn:
        cur = conn.execute(
            "INSERT INTO marks (created_at, video_key, video_name, t, player, action, tile, tiles,"
            " from_player, note, version) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), vkey, p.name, float(t), str(player), str(action), str(tile or ""),
             json.dumps([str(x) for x in (tiles or [])], ensure_ascii=False),
             str(from_player or ""), note, LEARNING_VERSION),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def list_marks(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> list[dict[str, Any]]:
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return []
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        rows = conn.execute(
            "SELECT * FROM marks WHERE video_key = ? ORDER BY t, id", (vkey,)
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["version"] = int(item.get("version") or LEGACY_VERSION)
        item["legacy"] = item["version"] < LEARNING_VERSION
        try:
            item["tiles"] = json.loads(item.get("tiles") or "[]")
        except Exception:
            item["tiles"] = []
        out.append(item)
    return out


def delete_mark(
    video_path: str | Path,
    t: float,
    player: str,
    action: str,
    tile: Optional[str] = None,
    learning_dir: Optional[str | Path] = None,
) -> int:
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return 0
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        row = conn.execute(
            "SELECT id FROM marks WHERE video_key = ? AND ABS(t - ?) < 0.01 AND player = ?"
            " AND action = ? AND tile = ? ORDER BY id DESC LIMIT 1",
            (vkey, float(t), str(player), str(action), str(tile or "")),
        ).fetchone()
        if row is None:
            return 0
        conn.execute("DELETE FROM marks WHERE id = ?", (row["id"],))
        conn.commit()
        return 1


def load_mark_events(
    video_path: str | Path,
    rules: Mapping[str, Any],
    learning_dir: Optional[str | Path] = None,
) -> list[Any]:
    """把学习库里记住的动作标记转换成 Event，供新会话自动回放。"""
    from .events import Event
    from .rules import validate_event_errors

    events: list[Any] = []
    for m in list_marks(video_path, learning_dir=learning_dir):
        if m.get("legacy"):
            continue   # 旧版记录不再自动回放（旧版本归属/动作可能记错，只保留查看与清理）
        try:
            event = Event(
                timestamp=float(m["t"]),
                player=str(m["player"]),
                action=str(m["action"]),
                tile=str(m["tile"]) or None,
                tiles=[str(x) for x in (m.get("tiles") or [])],
                from_player=str(m.get("from_player") or "") or None,
                source="manual",
                confirmed=True,
                note="学习库记住的用户标记",
            )
        except Exception:
            continue
        try:
            errors = validate_event_errors(event, rules)
        except Exception:
            errors = []
        if errors:
            continue
        events.append(event)
    return events
