# -*- coding: utf-8 -*-
"""Mahjong AI：海南麻将离线复盘与概率分析基础框架。"""
from __future__ import annotations

__version__ = "1.2.0"

from .errors import (  # noqa: F401
    GameFormatError,
    MahjongError,
    RuleConfigError,
    StateTransitionError,
    TileConservationError,
)
from .events import Event, EventLog  # noqa: F401
from .rules import RuleSet, load_rules  # noqa: F401
from .state import GameState  # noqa: F401
from .replay import ReplaySession  # noqa: F401

__all__ = [
    "__version__",
    "MahjongError",
    "RuleConfigError",
    "GameFormatError",
    "TileConservationError",
    "StateTransitionError",
    "Event",
    "EventLog",
    "RuleSet",
    "load_rules",
    "GameState",
    "ReplaySession",
]
