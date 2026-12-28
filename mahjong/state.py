# -*- coding: utf-8 -*-
"""公开牌局状态机门面：按职责组合 Mixin，保持原有导入路径与行为等价。"""
from __future__ import annotations

from .state_core import GameStateCoreMixin, MELD_HAND_COST
from .state_events import GameStateEventsMixin
from .state_claims import GameStateClaimsMixin

__all__ = ["GameState", "MELD_HAND_COST"]


class GameState(GameStateCoreMixin, GameStateEventsMixin, GameStateClaimsMixin):
    """可重放、可撤销（通过事件日志重放）的公开牌局状态机。

    组合顺序 Core -> Events -> Claims；门面仅负责组装与 re-export，
    不定义任何方法，全部方法来自三个职责 Mixin。
    """
