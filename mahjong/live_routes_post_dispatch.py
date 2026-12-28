# -*- coding: utf-8 -*-
"""POST action 分派表与请求解析分派（从 live_routes.py 逐字搬出）。"""
from __future__ import annotations

from . import live_server as _LS

from .live_routes_common import RESPONDED
from .live_routes_post_hand import (
    handle_post_hand, handle_post_correct, handle_post_hand_draw,
)
from .live_routes_post_events import (
    handle_post_annotate, handle_post_annotate_delete, handle_post_event,
    handle_post_undo, handle_post_event_delete, handle_post_correction_delete,
    handle_post_correction_clear,
)
from .live_routes_post_session import (
    handle_post_diag, handle_post_saved_mode, handle_post_saved_clear,
    handle_post_legacy_purge, handle_post_auto_ignore, handle_post_owner_mode,
    handle_post_marks_dedupe, handle_post_marks_clear, handle_post_auto,
)


POST_HANDLERS = {
    "hand": handle_post_hand, "correct": handle_post_correct, "hand_draw": handle_post_hand_draw,
    "annotate": handle_post_annotate, "annotate_delete": handle_post_annotate_delete,
    "event": handle_post_event, "undo": handle_post_undo, "event_delete": handle_post_event_delete,
    "correction_delete": handle_post_correction_delete, "correction_clear": handle_post_correction_clear,
    "diag": handle_post_diag, "saved_mode": handle_post_saved_mode, "saved_clear": handle_post_saved_clear,
    "legacy_purge": handle_post_legacy_purge, "auto_ignore": handle_post_auto_ignore,
    "owner_mode": handle_post_owner_mode, "marks_dedupe": handle_post_marks_dedupe,
    "marks_clear": handle_post_marks_clear, "auto": handle_post_auto,
}


def dispatch_post(h, server) -> None:
    parsed = _LS.urlparse(h.path)
    parts = [p for p in parsed.path.split("/") if p]
    try:
        length = int(h.headers.get("Content-Length") or 0)
    except (TypeError, ValueError):
        length = 0
    raw = h.rfile.read(length) if length > 0 else b"{}"
    try:
        payload = _LS.json.loads(raw.decode("utf-8") or "{}")
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是 JSON 对象")
    except Exception as exc:
        h._send_json({"error": f"请求 JSON 无效：{exc}"}, status=400)
        return

    if not (parts[:2] == ["api", "glasses"] and len(parts) >= 4):
        h._send_json({"error": "not found", "path": parsed.path}, status=404)
        return
    session_id, action = parts[2], parts[3]
    record = server.get_session(session_id)
    if record is None:
        h._send_json({"error": "会话不存在"}, status=404)
        return
    # 画面时间优先取 URL 上的 ?t=：“待确认”条提交的事件时间是牌落地的时刻，可能早于当前画面
    t = _LS._q_float(
        _LS.parse_qs(parsed.query), "t",
        _LS._q_float({"t": [str(payload.get("t", record.start_time))]}, "t", record.start_time),
    )
    try:
        rules = record.doc.effective_rules()
        message = ""
        handler = POST_HANDLERS.get(action)
        if handler is None:
            h._send_json({"error": f"未知操作：{action}"}, status=404)
            return
        out = handler(h, server, record, payload, t, rules)
        if out is RESPONDED:
            return
        message = out
        h._save_record(record)
        view = h._glasses_payload(record, t)
    except _LS.ApiError as exc:
        h._send_json({"error": str(exc), "code": exc.code}, status=400)
        return
    except ValueError as exc:
        h._send_json({"error": str(exc)}, status=400)
        return
    except Exception as exc:
        h._send_json({"error": f"操作失败：{exc}"}, status=500)
        return
    h._send_json({"ok": True, "message": message, "view": view})
