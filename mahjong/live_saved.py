# -*- coding: utf-8 -*-
"""RT_arch R6 —— “已保存识别结果回放”（saved_mode）函数簇（逐字搬自 live_server 模块级，零逻辑改动）。

职责：用户开启 saved_mode 后，HUD 在“附近有已保存数据”的时点直接用 learning 库（事件 + 手牌快照）
拼出与实时识别同构的 auto 结果，不重跑模型：
- `_manual_hand_active`：手动纠正手牌的生效窗口判定（MANUAL_HAND_WINDOW 内；空 t 旧语义一直生效）；
- `_saved_cutoff`：开回放时捕获的保存数据截止线（首用即固化在 record.saved_cutoff_ids，
  之后实时新写入的更大 id 不会反过来把当前时段切进回放）——注意它写的是 **record 参数对象**，
  不是 live_server 模块全局（AST 审计：本簇 4 函数零全局写/零 global 声明/零模块级可变对象变异）；
- `_saved_effective_at`：当前时点是否该走回放（主开关 _history_preload_enabled + saved_mode +
  saved_near 的 any/has_before 因果判定）；
- `_build_saved_auto`：事件→table_history 行（saved=True/locked/settled、track_id=saved-<id>）、
  快照→hand_lock、turn 汇总（next_player/last_placed/turn_certain）、saved_empty 回退实时标记。

与实时链路的关系：_auto_worker 与 HTTP 层每帧/每请求先问 _saved_effective_at，为 True 则
_build_saved_auto 回放、为 False 走实时识别；混放时段识别线程不退出（skipped_bucket 逻辑在本模块外）。

导入说明（与 live_routes/live_worker/live_origin 同一循环安全模式）：
- 顶层只 `from . import live_server as _LS`（不取名字）；
- 函数体内所有非内建自由名（MANUAL_HAND_WINDOW / SAVED_NEAR_TOL 常量，saved_max_ids / saved_near /
  list_recognition_events / latest_hand_snapshot 数据访问，_history_preload_enabled / _video_size_cached /
  同簇 _saved_cutoff）一律 `_LS.<name>` **调用期**解析 —— 与搬运前在 live_server globals 查找同一槽位，
  测试 monkeypatch 继续生效；本簇默认参数只有 None，无任何 import 期名字求值；
- 模块尾把 4 个原名回填 live_server globals（等效 re-export，调用点零改动）。
"""
from typing import Any, Optional

from . import live_server as _LS  # 仅模块对象引用，无初始化顺序依赖


def _manual_hand_active(record: "LiveSessionRecord", t: float) -> bool:
    """用户手动纠正的手牌在当前时刻是否生效（只作用于保存时刻附近，不锁死整段视频）。

    ``manual_override_t`` 为空时按旧语义视为一直生效（兼容旧会话与直接设置 ``manual_override`` 的测试）。
    """
    if not getattr(record, "manual_override", False) or not getattr(record, "own_hand", None):
        return False
    mt = getattr(record, "manual_override_t", None)
    if mt is None:
        return True
    try:
        return abs(float(t) - float(mt)) <= _LS.MANUAL_HAND_WINDOW
    except (TypeError, ValueError):
        return True


def _saved_cutoff(record: "LiveSessionRecord") -> tuple[int, int]:
    """开启回放时的保存数据截止线（首次用到时捕获，之后固定）。

    之后实时识别新写入的事件/快照 id 更大，不会反过来把当前时段切成回放。
    """
    ids = getattr(record, "saved_cutoff_ids", (-1, -1))
    if ids and int(ids[0]) >= 0:
        return (int(ids[0]), int(ids[1]))
    try:
        ids = _LS.saved_max_ids(record.video_path, learning_dir=record.learning_dir)
    except Exception:
        ids = (0, 0)
    record.saved_cutoff_ids = (int(ids[0]), int(ids[1]))
    return record.saved_cutoff_ids


def _saved_effective_at(record: "LiveSessionRecord", t: float) -> bool:
    """当前时点是否该用已保存的识别结果（回放）。

    条件：用户手动开了 saved_mode；当前时间 ±SAVED_NEAR_TOL 内有保存的事件/手牌快照；
    且当前时点之前已经有保存的数据（回放是因果的，避免附近只有未来记录时当前时点空白）。
    """
    if not _LS._history_preload_enabled("MAHJONG_SAVED_MODE"):
        return False
    if not bool(getattr(record, "saved_mode", False)):
        return False
    ev_max, hs_max = _LS._saved_cutoff(record)
    try:
        info = _LS.saved_near(
            record.video_path, float(t), tol=_LS.SAVED_NEAR_TOL, learning_dir=record.learning_dir,
            event_max_id=ev_max, hand_max_id=hs_max,
        )
    except Exception:
        return False
    return bool(info.get("any") and info.get("has_before"))


def _build_saved_auto(
    record: "LiveSessionRecord", t: float, rules: Any,
    cutoff: Optional[tuple[int, int]] = None,
) -> dict[str, Any]:
    """用已保存的识别结果（事件 + 手牌快照）构造一份与实时识别同构的 auto 结果。

    这样 HUD / 牌河 / 记牌器 / 手牌分析都不用重新跑模型，直接按保存的数据分析；
    归属未知的牌 ``player="?"`` 会进入 ``pending``，用户点一下即可补上（写回同一条记录）。
    ``cutoff`` = (事件 max id, 快照 max id)：只回放截止线之前保存的数据。
    """
    ev_max = int(cutoff[0]) if cutoff and cutoff[0] >= 0 else None
    hs_max = int(cutoff[1]) if cutoff and len(cutoff) > 1 and cutoff[1] >= 0 else None
    events = _LS.list_recognition_events(
        record.video_path, t_max=t, learning_dir=record.learning_dir, max_id=ev_max,
    )
    snap = _LS.latest_hand_snapshot(
        record.video_path, t_max=t, learning_dir=record.learning_dir, max_id=hs_max,
    )
    frame_w, frame_h = 0, 0
    for ev in reversed(events):
        fw, fh = int(ev.get("frame_w") or 0), int(ev.get("frame_h") or 0)
        if fw > 0 and fh > 0:
            frame_w, frame_h = fw, fh
            break
    if not (frame_w and frame_h):
        frame_w, frame_h = _LS._video_size_cached(record.video_path)
    order = [str(x) for x in (rules.get("turn_order") or ("我", "下家", "对家", "上家"))]
    rows: list[dict[str, Any]] = []
    last_known: Optional[str] = None
    last_source = ""
    last_row: Optional[dict[str, Any]] = None
    unknown = 0
    for idx, ev in enumerate(events):
        player = str(ev.get("player") or "?")
        known = player in order
        if known:
            last_known, last_source, last_row = player, str(ev.get("source") or ""), ev
        else:
            unknown += 1
        zone = player if known else ""
        source = str(ev.get("source") or "auto")
        row = {
            "tile": str(ev.get("tile") or "?"),
            "conf": round(float(ev.get("confidence") or 0.0), 3),
            "share": 1.0,
            "uncertain": False,
            "box": ev.get("box"),
            "zone": zone,
            "zone_source": source,
            "zone_uncertain": not known,
            "confirmed": True,
            # 保存的识别事件不是牌局文档里的“标记”（标记另算），始终作为自动识别的牌河显示
            "marked": False,
            "predeal": False,
            "origin_zone": player if (known and source == "origin") else "",
            "origin_conf": round(float(ev.get("confidence") or 0.0), 3) if source == "origin" else 0.0,
            "origin_side": "",
            "claimed": False,
            "claimed_by": "",
            "meld": False,
            "meld_id": None,
            "track_id": f"saved-{int(ev.get('id') or 0)}",
            "saved_id": int(ev.get("id") or 0),
            "seq": idx + 1,
            "first_t": round(float(ev.get("t") or 0.0), 3),
            "locked": True,
            "settled": True,
            "tentative": False,
            "occluded": False,
            "user": source in ("user", "mark"),
            "corrected": source == "user",
            "correction_id": None,
            "source": source,
            "conflict": False,
            "hits": 1,
            "candidates": [],
            "saved": True,
        }
        rows.append(row)
    next_player = None
    if last_known in order:
        next_player = order[(order.index(last_known) + 1) % len(order)]
    turn_certain = bool(last_known) and last_source in ("user", "mark", "hand", "origin", "turn")
    last_placed = None
    if last_row is not None:
        last_placed = {
            "player": last_known, "tile": str(last_row.get("tile") or "?"),
            "t": round(float(last_row.get("t") or 0.0), 3),
            "source": last_source, "certain": turn_certain,
        }
    turn = {
        "saved": True,
        "tracks": len(rows),
        "locked": len(rows),
        "uncertain": unknown,
        "tentative": 0,
        "occluded": 0,
        "conflict": 0,
        "fix_seq": 0,
        "fixes": [],
        "next_player": next_player,
        "last_player": last_known,
        "turn_certain": turn_certain,
        "pending_claim": False,
        "pending_decision": unknown,
        "chain_broken": False,
        "last_placed": last_placed,
        "hand_seen": bool(snap),
        "deal_seen": bool(snap or rows),
        "deal_t": None,
        "predeal_sticky": 6.0,
        "predeal": 0,
        "hidden_restored": 0,
        "auto_ignored": 0,
        "auto_ignores": [],
        "melds": [],
        "meld_count": 0,
    }
    hand_tiles = list(snap["tiles"]) if snap else []
    hand_lock = {
        "locked": bool(snap), "tiles": hand_tiles,
        "locked_t": float(snap["t"]) if snap else None,
        "conf": float(snap["conf"]) if snap else 0.0,
        "melds": list(snap.get("melds") or []) if snap else [],
        "warnings": [],
    }
    return {
        "ok": True,
        "t": round(float(t), 3),
        "stale_s": 0.0,
        "fresh": True,
        "saved": True,
        "status": "saved",
        "fast": False,
        "n_dets": len(rows),
        "frame_w": frame_w or None,
        "frame_h": frame_h or None,
        "hand": [],
        "hand_tiles": hand_tiles,
        "hand_conf": float(snap["conf"]) if snap else 0.0,
        "hand_locked": bool(snap),
        "hand_lock": hand_lock,
        "hand_lock_t": hand_lock["locked_t"],
        "hand_from_t": float(snap["t"]) if snap else None,
        "hand_snapshot_t": float(snap["t"]) if snap else None,
        "table": rows,
        "table_tracks": rows,
        "table_by_zone": {},
        "turn": turn,
        "melds": [],
        "auto_fixes": [],
        "saved_count": len(rows),
        "saved_unknown": unknown,
        # 当前时点之前还没有任何保存的数据（只有附近的未来记录）：调用方应回退实时识别
        "saved_empty": not rows and snap is None,
    }

# 回填 live_server globals（等效 re-export）：写入槽位与搬运前相同（LOAD_GLOBAL / setattr 语义不变），
# live_server 尾部只按模块 import（避免“先 import 本模块→反向触发 live_server→按名 import 拿不到”
# 的循环，见 live_routes R3 与 live_origin R5 的同类说明）。
_LS._manual_hand_active = _manual_hand_active
_LS._saved_cutoff = _saved_cutoff
_LS._saved_effective_at = _saved_effective_at
_LS._build_saved_auto = _build_saved_auto
