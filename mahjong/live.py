# -*- coding: utf-8 -*-
"""实时分析核心：模拟推演牌局 + 四家出牌记录 + 实时启发式分析。

背景
----
当前版本还没有训练好的自动识牌模型，视频本身无法直接“看懂”牌面。
为了让上传视频后立刻能看到“边播边分析”的完整体验，本模块提供两种数据源：

1. ``mode="simulated"``：按真实牌池（136 张）与轮转规则自动模拟一局四家牌局，
   时间轴铺满所选视频片段；播放到任意时刻，只使用该时刻之前的出牌/副露。
   所有数据都会明确标注为“模拟推演（演示）”，不是真实识牌结果。
2. ``mode="document"``：直接使用当前牌局文档里人工录入/载入的事件。

分析部分只做**公开信息 + 启发式规则**：
- 每家牌河、最近出牌、副露、暗手张数、当前行动方；
- 牌河分布、字牌/幺九比例、缺门花色等标签；
- 听牌风险提示与危险牌提示（明确标注为启发式，不是校准概率）。

本模块不依赖 OpenCV 与 Streamlit，可单独测试。
"""
from __future__ import annotations

import csv
import io
import json
import math
import random
from collections import Counter
from typing import Any, Iterable, Mapping, Optional, Sequence

from .events import ACTION_LABELS, MELD_ACTIONS, PLAYERS, Event
from .game_io import GameDocument
from .replay import ReplaySession
from .rules import _as_config, get_initial_hand_size, get_tile_spec, get_turn_order
from .tiles import HONOR_TILES, SUITS, format_tiles, tile_rank, tile_sort_key

from .live_analysis import (
    LiveAnalysisSession,
    _danger_tiles,
    _is_terminal_or_honor,
    _meld_dict,
    _player_tags,
    _rebuild_rivers,
    _tenpai_hint,
    _tile_group,
    analyze_state,
)
from .live_records_io import (
    CSV_HEADERS,
    _is_simulated_event,
    build_discard_records,
    discard_records_csv_bytes,
    discard_records_json_bytes,
)
from .live_sim import (
    DOC_MODE,
    MAX_SIM_TURNS,
    PUBLIC_RECORD_ACTIONS,
    SIM_DOC_NOTE,
    SIM_EVENT_NOTE,
    SIM_MODE,
    SYNC_MODE,
    _base_tiles,
    _choose_discard,
    _discard_bias,
    _shape_score,
    build_replay_document,
    build_simulated_document,
    generate_simulated_events,
)
