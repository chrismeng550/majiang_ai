# -*- coding: utf-8 -*-
"""项目统一异常类型。

所有业务异常都继承自 MahjongError，方便界面层统一捕获并给出中文提示。
"""
from __future__ import annotations


class MahjongError(Exception):
    """Mahjong AI 业务异常基类。"""


class RuleConfigError(MahjongError):
    """规则配置结构非法或无法加载。"""


class GameFormatError(MahjongError):
    """标准牌局 JSON 格式错误。"""


class TileConservationError(MahjongError):
    """牌张数量不守恒，例如某种牌出现超过 4 张。"""


class StateTransitionError(MahjongError):
    """严格模式下，事件无法应用到牌局状态机。"""
