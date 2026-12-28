# -*- coding: utf-8 -*-
"""实时会话记录与手牌证据层门面（RECORDS_arch）。

本模块仅作 re-export，无任何 ``def`` / ``class`` 实现体；
所有原有顶层符号（7 个纯函数、2 个类、12 个 HAND_V2_* 常量与原有导入可见名）
均从单一职责子模块直通，保持 ``from mahjong.live_records / mahjong.live_server import ...`` 零变化。
"""
from __future__ import annotations

import contextlib
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .capabilities import RuntimeConfig, runtime_config_from_env
from .flags import env_flag as _env_flag  # live_server._env_flag 即此函数的直通包装（步骤二已证逐字等价）
from .live import LiveAnalysisSession, SIM_MODE
from .live_helpers import _filter_hand_rows
from .rules import get_tile_spec

from .live_hand_helpers import (
    HAND_V2_CONFIRM_LONG_S,
    HAND_V2_CONFIRM_OBS,
    HAND_V2_DRAW_GRACE_S,
    HAND_V2_FULL_WINDOW,
    HAND_V2_LOW_RECENT,
    HAND_V2_LOW_WINDOW,
    HAND_V2_RECHECK_GAP_S,
    HAND_V2_RESET_MIN_S,
    HAND_V2_RESET_OBS,
    HAND_V2_REST_COUNTS,
    HAND_V2_REST_MAP,
    HAND_V2_SETTLED_OBS,
    _hand_rest_count,
    _hand_tile_sort_key,
    _hand_v2_enabled,
    _order_tiles_by_box,
    _record_runtime_config,
    _should_run_hand,
    _stabilize_hand_display_order,
)
from .live_session_record import LiveSessionRecord
from .live_hand_evidence import HandEvidenceTracker
