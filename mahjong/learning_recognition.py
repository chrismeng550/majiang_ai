"""识别事件与手牌快照持久化（saved_mode 回放数据源）。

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
    _now,
    resolve_dir,
    video_key,
    connect,
)

# ---------------------------------------------------------------------------
# 识别结果保存与回放（识别一次、以后直接分析，不用每次重新识别）
# ---------------------------------------------------------------------------

_SOURCE_PRIORITY = {
    "user": 60, "mark": 55, "hand": 50, "origin": 45, "turn": 30, "claim": 20, "auto": 10, "": 0,
}


def _source_rank(source: str) -> int:
    return int(_SOURCE_PRIORITY.get(str(source or ""), 15))


def save_recognition_event(
    video_path: str | Path,
    t: float,
    tile: str,
    player: str = "?",
    action: str = "discard",
    source: str = "auto",
    confidence: float = 0.0,
    box: Optional[Sequence[float]] = None,
    frame_size: Optional[Sequence[int]] = None,
    note: str = "",
    learning_dir: Optional[str | Path] = None,
) -> int:
    """保存一条识别成功的牌事件（默认是某家打出的牌；``player="?"`` 表示没看到谁打的）。

    去重规则：同一视频、同一动作、同一张牌、时间相差 ≤0.9 秒视为同一条；新结果的归属/来源
    优先级更高（用户 > 标记 > 手牌 > 手来向 > 轮转 > 猜）时更新旧记录，否则保持原样。
    返回记录 id（0 表示无效未保存）。
    """
    tile = str(tile or "").strip()
    if not tile or tile == "?":
        return 0
    p = Path(video_path)
    ldir = resolve_dir(learning_dir)
    vkey = video_key(p)
    at = float(t)
    player = str(player or "?")
    if player not in ("?", "", "我", "下家", "对家", "上家"):
        player = "?"
    if player == "":
        player = "?"
    box_text = json.dumps([round(float(v), 1) for v in box], ensure_ascii=False) if box else ""
    fw = int(frame_size[0]) if frame_size and len(frame_size) >= 2 else 0
    fh = int(frame_size[1]) if frame_size and len(frame_size) >= 2 else 0
    with closing(connect(str(ldir / DB_NAME))) as conn:
        row = conn.execute(
            "SELECT * FROM recognition_events WHERE video_key = ? AND action = ? AND tile = ?"
            " AND ABS(t - ?) <= 0.9 AND version >= ? ORDER BY ABS(t - ?) LIMIT 1",
            (vkey, str(action), tile, at, LEARNING_VERSION, at),
        ).fetchone()
        if row is not None:
            old_player = str(row["player"] or "?")
            old_source = str(row["source"] or "")
            old_conf = float(row["confidence"] or 0.0)
            new_rank, old_rank = _source_rank(source), _source_rank(old_source)
            new_known = player != "?"
            old_known = old_player != "?"
            better = False
            if new_known and not old_known:
                better = True
            elif new_known == old_known:
                if new_rank > old_rank:
                    better = True
                elif new_rank == old_rank and float(confidence) > old_conf + 0.05:
                    better = True
            if better:
                conn.execute(
                    "UPDATE recognition_events SET player = ?, source = ?, confidence = ?,"
                    " box = CASE WHEN ? <> '' THEN ? ELSE box END,"
                    " frame_w = CASE WHEN ? > 0 THEN ? ELSE frame_w END,"
                    " frame_h = CASE WHEN ? > 0 THEN ? ELSE frame_h END,"
                    " note = CASE WHEN ? <> '' THEN ? ELSE note END WHERE id = ?",
                    (player, str(source), float(confidence), box_text, box_text,
                     fw, fw, fh, fh, str(note or ""), str(note or ""), int(row["id"])),
                )
                conn.commit()
            return int(row["id"])
        cur = conn.execute(
            "INSERT INTO recognition_events (created_at, video_key, video_name, t, player, tile,"
            " action, source, confidence, box, frame_w, frame_h, note, version)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), vkey, p.name, at, player, tile, str(action), str(source),
             float(confidence), box_text, fw, fh, str(note or ""), LEARNING_VERSION),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def save_recognition_rows(
    video_path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    frame_size: Optional[Sequence[int]] = None,
    learning_dir: Optional[str | Path] = None,
) -> list[int]:
    """把牌桌记忆里的已确认行批量保存成识别事件。返回新保存/更新的 id 列表。"""
    ids: list[int] = []
    for row in rows or ():
        if not isinstance(row, Mapping):
            continue
        tile = str(row.get("tile") or "")
        if not tile or tile == "?" or row.get("tentative") or row.get("predeal"):
            continue
        if row.get("meld") or row.get("meld_id"):
            continue   # 副露单独记录，不算打出的牌
        if not (row.get("confirmed") or row.get("user")):
            continue
        zone = str(row.get("zone") or "")
        player = zone if (zone in ("我", "下家", "对家", "上家") and not row.get("zone_uncertain")) else "?"
        source = str(row.get("zone_source") or ("user" if row.get("user") else "auto"))
        if player == "?" and row.get("origin_zone") and not row.get("zone_uncertain"):
            player = str(row.get("origin_zone"))
            source = "origin"
        rid = save_recognition_event(
            video_path,
            float(row.get("first_t") if row.get("first_t") is not None else 0.0),
            tile,
            player=player,
            action="discard",
            source=source,
            confidence=float(row.get("conf") or 0.0),
            box=row.get("box"),
            frame_size=frame_size,
            learning_dir=learning_dir,
        )
        if rid:
            ids.append(rid)
    return ids


def list_recognition_events(
    video_path: str | Path,
    t_max: Optional[float] = None,
    t_min: Optional[float] = None,
    learning_dir: Optional[str | Path] = None,
    max_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    """读取本视频已保存的识别事件（按时间排序），供分析直接使用。

    ``max_id`` 给定时只取 id ≤ max_id 的记录（回放只使用开启“已保存结果”时已有的数据，
    之后实时识别新写入的记录不会混进回放）。
    """
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return []
    vkey = video_key(video_path)
    clauses = ["video_key = ?", "version >= ?"]
    params: list[Any] = [vkey, LEARNING_VERSION]
    if t_max is not None:
        clauses.append("t <= ?")
        params.append(float(t_max) + 1e-9)
    if t_min is not None:
        clauses.append("t >= ?")
        params.append(float(t_min))
    if max_id is not None:
        clauses.append("id <= ?")
        params.append(int(max_id))
    sql = (
        "SELECT id, created_at, t, player, tile, action, source, confidence, box, frame_w, frame_h, note"
        " FROM recognition_events WHERE " + " AND ".join(clauses) + " ORDER BY t, id"
    )
    with closing(connect(db)) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["t"] = round(float(item.get("t") or 0.0), 3)
        item["confidence"] = float(item.get("confidence") or 0.0)
        box = item.get("box")
        try:
            item["box"] = json.loads(box) if isinstance(box, str) and box else None
        except Exception:
            item["box"] = None
        out.append(item)
    return out


def update_recognition_event_player(
    event_id: int,
    player: str,
    source: str = "user",
    learning_dir: Optional[str | Path] = None,
) -> bool:
    """用户给“归属未知（?）”的已保存事件补上是谁打的。返回是否更新成功。"""
    if player not in ("我", "下家", "对家", "上家"):
        return False
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return False
    with closing(connect(db)) as conn:
        cur = conn.execute(
            "UPDATE recognition_events SET player = ?, source = ? WHERE id = ? AND version >= ?",
            (str(player), str(source), int(event_id), LEARNING_VERSION),
        )
        conn.commit()
        return bool(cur.rowcount)


def update_recognition_event(
    event_id: int,
    tile: Optional[str] = None,
    player: Optional[str] = None,
    source: str = "user",
    learning_dir: Optional[str | Path] = None,
) -> bool:
    """用户纠正已保存的识别事件（改牌名 / 改归属）。返回是否更新成功。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return False
    sets: list[str] = []
    params: list[Any] = []
    if tile is not None and str(tile).strip():
        sets.append("tile = ?")
        params.append(str(tile).strip())
    if player is not None and player in ("我", "下家", "对家", "上家", "?"):
        sets.append("player = ?")
        params.append(str(player))
    if not sets:
        return False
    sets.append("source = ?")
    params.append(str(source))
    params.append(int(event_id))
    with closing(connect(db)) as conn:
        cur = conn.execute(
            f"UPDATE recognition_events SET {', '.join(sets)} WHERE id = ? AND version >= ?",
            (*params, LEARNING_VERSION),
        )
        conn.commit()
        return bool(cur.rowcount)


def delete_recognition_events_near(
    video_path: str | Path,
    t: float,
    tile: Optional[str] = None,
    tol: float = 3.0,
    learning_dir: Optional[str | Path] = None,
) -> int:
    """删除时间 ``t`` 附近（±``tol`` 秒）的已保存识别事件；给了 ``tile`` 只删同牌名。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return 0
    vkey = video_key(video_path)
    clauses = ["video_key = ?", "version >= ?", "ABS(t - ?) <= ?"]
    params: list[Any] = [vkey, LEARNING_VERSION, float(t), float(tol)]
    if tile:
        clauses.append("tile = ?")
        params.append(str(tile))
    with closing(connect(db)) as conn:
        cur = conn.execute(
            "DELETE FROM recognition_events WHERE " + " AND ".join(clauses), tuple(params)
        )
        conn.commit()
        return int(cur.rowcount or 0)


def delete_recognition_event(event_id: int, learning_dir: Optional[str | Path] = None) -> int:
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return 0
    with closing(connect(db)) as conn:
        cur = conn.execute("DELETE FROM recognition_events WHERE id = ?", (int(event_id),))
        conn.commit()
        return int(cur.rowcount or 0)


def clear_recognition_events(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> int:
    """清空本视频保存的识别事件（下次需要重新识别）。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return 0
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        cur = conn.execute("DELETE FROM recognition_events WHERE video_key = ?", (vkey,))
        conn.commit()
        return int(cur.rowcount or 0)


def save_hand_snapshot(
    video_path: str | Path,
    t: float,
    tiles: Sequence[str],
    conf: float = 0.0,
    melds: Optional[Sequence[Mapping[str, Any]]] = None,
    learning_dir: Optional[str | Path] = None,
    dedupe_window: float = 60.0,
) -> int:
    """保存本家手牌快照（识别到手牌就按秒保存，后续可直接回放）。返回记录 id，重复/空手牌返回 0。

    同一手牌签名（牌 + 副露完全一致）在 ``dedupe_window`` 秒内重复保存会去重（默认 60 秒），
    超过窗口再存一条；手牌变化时立即保存新快照。
    """
    clean = [str(x) for x in (tiles or []) if str(x or "").strip()]
    if not clean:
        return 0
    p = Path(video_path)
    ldir = resolve_dir(learning_dir)
    db = str(ldir / DB_NAME)
    vkey = video_key(p)
    at = float(t)
    melds_text = json.dumps(list(melds or []), ensure_ascii=False)
    with closing(connect(db)) as conn:
        last = conn.execute(
            "SELECT id, t, tiles, melds FROM hand_snapshots WHERE video_key = ? AND version >= ?"
            " ORDER BY t DESC, id DESC LIMIT 1",
            (vkey, LEARNING_VERSION),
        ).fetchone()
        if last is not None and str(last["tiles"]) == " ".join(clean) and str(last["melds"] or "[]") == melds_text:
            gap = at - float(last["t"] or 0.0)
            if dedupe_window <= 0 or gap < float(dedupe_window):
                return 0
        cur = conn.execute(
            "INSERT INTO hand_snapshots (created_at, video_key, video_name, t, tiles, conf, melds, version)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (_now(), vkey, p.name, at, " ".join(clean), float(conf), melds_text, LEARNING_VERSION),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def latest_hand_snapshot(
    video_path: str | Path,
    t_max: Optional[float] = None,
    max_age: Optional[float] = None,
    learning_dir: Optional[str | Path] = None,
    max_id: Optional[int] = None,
) -> Optional[dict[str, Any]]:
    """取 ``t_max`` 之前最近的一条手牌快照；``max_age`` 限制与 ``t_max`` 的最大时间差，
    ``max_id`` 给定时只取 id ≤ max_id 的记录（回放截止线）。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return None
    vkey = video_key(video_path)
    clauses = ["video_key = ?", "version >= ?"]
    params: list[Any] = [vkey, LEARNING_VERSION]
    if t_max is not None:
        clauses.append("t <= ?")
        params.append(float(t_max) + 1e-9)
    if max_id is not None:
        clauses.append("id <= ?")
        params.append(int(max_id))
    sql = (
        "SELECT id, t, tiles, conf, melds FROM hand_snapshots WHERE " + " AND ".join(clauses)
        + " ORDER BY t DESC, id DESC LIMIT 1"
    )
    with closing(connect(db)) as conn:
        row = conn.execute(sql, tuple(params)).fetchone()
    if row is None:
        return None
    if max_age is not None and t_max is not None and abs(float(t_max) - float(row["t"])) > float(max_age):
        return None
    try:
        melds = json.loads(row["melds"] or "[]")
    except Exception:
        melds = []
    return {
        "id": int(row["id"]), "t": float(row["t"]),
        "tiles": [x for x in str(row["tiles"] or "").split() if x],
        "conf": float(row["conf"] or 0.0), "melds": melds,
    }


def clear_recognition_data(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> dict[str, int]:
    """清空本视频保存的识别事件与手牌快照（用于“重新识别”）。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return {"events": 0, "hand_snapshots": 0}
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        e = conn.execute("DELETE FROM recognition_events WHERE video_key = ?", (vkey,))
        h = conn.execute("DELETE FROM hand_snapshots WHERE video_key = ?", (vkey,))
        conn.commit()
    return {"events": int(e.rowcount or 0), "hand_snapshots": int(h.rowcount or 0)}


def recognition_summary(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """本视频保存的识别数据概况：事件数、归属未知数、手牌快照数、时间范围。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    empty = {"events": 0, "known": 0, "unknown": 0, "hand_snapshots": 0,
             "t_min": None, "t_max": None, "last_event_t": None, "last_hand_t": None}
    if not db.exists():
        return empty
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        ev = conn.execute(
            "SELECT COUNT(*) AS n, SUM(CASE WHEN player = '?' OR player = '' THEN 1 ELSE 0 END) AS u,"
            " MIN(t) AS t0, MAX(t) AS t1 FROM recognition_events WHERE video_key = ? AND version >= ?",
            (vkey, LEARNING_VERSION),
        ).fetchone()
        hs = conn.execute(
            "SELECT COUNT(*) AS n, MAX(t) AS t1 FROM hand_snapshots WHERE video_key = ? AND version >= ?",
            (vkey, LEARNING_VERSION),
        ).fetchone()
    n = int(ev["n"] or 0)
    u = int(ev["u"] or 0)
    return {
        "events": n, "known": n - u, "unknown": u,
        "hand_snapshots": int(hs["n"] or 0),
        "t_min": float(ev["t0"]) if ev["t0"] is not None else None,
        "t_max": float(ev["t1"]) if ev["t1"] is not None else None,
        "last_event_t": float(ev["t1"]) if ev["t1"] is not None else None,
        "last_hand_t": float(hs["t1"]) if hs["t1"] is not None else None,
    }


def get_recognition_event(
    event_id: int, learning_dir: Optional[str | Path] = None
) -> Optional[dict[str, Any]]:
    """按 id 取一条已保存的识别事件（供“点框纠正已保存结果”写回时定位记录）。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return None
    try:
        with closing(connect(db)) as conn:
            r = conn.execute(
                "SELECT id, created_at, t, player, tile, action, source, confidence, box, frame_w, frame_h, note"
                " FROM recognition_events WHERE id = ? AND version >= ?",
                (int(event_id), LEARNING_VERSION),
            ).fetchone()
    except Exception:
        return None
    if r is None:
        return None
    item = dict(r)
    item["t"] = round(float(item.get("t") or 0.0), 3)
    item["confidence"] = float(item.get("confidence") or 0.0)
    try:
        item["box"] = json.loads(item["box"]) if isinstance(item.get("box"), str) and item.get("box") else None
    except Exception:
        item["box"] = None
    return item


def saved_max_ids(
    video_path: str | Path, learning_dir: Optional[str | Path] = None
) -> tuple[int, int]:
    """本视频已保存识别数据（事件、手牌快照）的最大 id。

    开启“回放已保存结果”时把它作为截止线：之后实时识别新写入的记录不会反过来把当前时段切成回放。
    """
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return (0, 0)
    vkey = video_key(video_path)
    try:
        with closing(connect(db)) as conn:
            ev = conn.execute(
                "SELECT COALESCE(MAX(id), 0) AS mx FROM recognition_events"
                " WHERE video_key = ? AND version >= ?",
                (vkey, LEARNING_VERSION),
            ).fetchone()
            hs = conn.execute(
                "SELECT COALESCE(MAX(id), 0) AS mx FROM hand_snapshots"
                " WHERE video_key = ? AND version >= ?",
                (vkey, LEARNING_VERSION),
            ).fetchone()
    except Exception:
        return (0, 0)
    return (int(ev["mx"] or 0), int(hs["mx"] or 0))


def saved_near(
    video_path: str | Path,
    t: float,
    tol: float = 5.0,
    learning_dir: Optional[str | Path] = None,
    event_max_id: Optional[int] = None,
    hand_max_id: Optional[int] = None,
) -> dict[str, Any]:
    """当前时间点 ±``tol`` 秒内是否有已保存的识别事件/手牌快照（按时段混合回放的判定依据）。

    - ``any``：±tol 秒内存在保存的记录；
    - ``has_before``：当前时点之前已经有保存的数据。回放是因果的（只用 t 之前的记录），
      附近只有“未来”的记录时不能切成回放，否则当前时点会空白，应继续实时识别。
    """
    empty = {"events": 0, "hand_snapshots": 0, "any": False, "has_before": False}
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return empty
    vkey = video_key(video_path)
    at = float(t)
    window = abs(float(tol))
    try:
        with closing(connect(db)) as conn:
            def _counts(table: str, max_id: Optional[int]) -> tuple[int, int]:
                clauses = ["video_key = ?", "version >= ?"]
                params: list[Any] = [vkey, LEARNING_VERSION]
                if max_id is not None:
                    clauses.append("id <= ?")
                    params.append(int(max_id))
                sql = (
                    "SELECT"
                    " COALESCE(SUM(CASE WHEN ABS(t - ?) <= ? THEN 1 ELSE 0 END), 0) AS near_n,"
                    " COALESCE(SUM(CASE WHEN t <= ? THEN 1 ELSE 0 END), 0) AS before_n"
                    f" FROM {table} WHERE " + " AND ".join(clauses)
                )
                row = conn.execute(sql, (at, window, at + 1e-9, *params)).fetchone()
                return int(row["near_n"] or 0), int(row["before_n"] or 0)

            ev_near, ev_before = _counts("recognition_events", event_max_id)
            hs_near, hs_before = _counts("hand_snapshots", hand_max_id)
    except Exception:
        return empty
    return {
        "events": ev_near,
        "hand_snapshots": hs_near,
        "any": bool(ev_near or hs_near),
        "has_before": bool(ev_before or hs_before),
    }
