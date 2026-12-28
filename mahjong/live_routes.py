# -*- coding: utf-8 -*-
"""Live HTTP 传输/路由层门面（ROUTE_arch 等价拆分）。

按职责拆到单一职责子模块，本文件仅 re-export 保持所有既有导入路径与符号身份不变：
- ``live_routes_common``：RESPONDED 哨兵常量；
- ``live_routes_get``：12 个 GET 处理器 + GET_ROUTES + dispatch_get；
- ``live_routes_post_hand`` / ``live_routes_post_events`` / ``live_routes_post_session``：
  18 个 POST 处理器（按手牌纠错 / 事件标注 / 会话与标记分组）；
- ``live_routes_post_dispatch``：POST_HANDLERS + dispatch_post。

运行时解析约定：各子模块统一通过 ``_LS.<name>`` 从 live_server 命名空间动态读取，
以保持对既有 monkeypatch 的透明性；不要改为 from-import 值导入。典型解析点包括：
``_LS._ensure_table_memory``、``_LS._sync_auto_from_memory``、``_LS._sync_marks``、
``_LS.discard_conflict``、``_LS._find_track_for_item``、``_LS._find_track_for_correction``、
``_LS._patch_auto_rows_for_correction``、``_LS._saved_cutoff``、``_LS._manual_hand_active``。

修改这里会影响：HTTP 状态码、响应头、路由匹配顺序、404/400/500 语义。
不会影响：识别链路（那是 live_server._auto_worker 与 table_memory 的职责）。
"""
from __future__ import annotations

from .live_routes_common import RESPONDED
from .live_routes_get import (
    handle_health, handle_index, handle_glasses_new, handle_glasses_page,
    handle_api_rulesets, handle_api_glasses, handle_live_page, handle_stream,
    handle_frame, handle_api_analysis, handle_api_session, handle_export,
    GET_ROUTES, dispatch_get,
)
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
from .live_routes_post_dispatch import POST_HANDLERS, dispatch_post
