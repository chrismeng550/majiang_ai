# -*- coding: utf-8 -*-
"""生成一份完全合成、可验证的示例牌局，用于演示标准 JSON 格式与状态机。

注意：这份示例是人工构造的测试数据，不是真实视频标注结果，也不代表海南麻将规则。
它包含：摸牌、出牌、碰、暗杠、自摸，以及完整的牌张数量守恒关系。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .events import Event
from .game_io import GameDocument
from .rules import load_rules

# 默认规则文件路径：项目根目录/config/hainan_rules.json
DEFAULT_RULES_PATH = Path(__file__).resolve().parents[1] / "config" / "hainan_rules.json"

# 事件脚本：(玩家, 动作, 关键牌, 完整牌张列表, 来源玩家)
_SCRIPT: list[tuple[str, str, Optional[str], Optional[list[str]], Optional[str]]] = [
    ("我", "draw", "东风", None, None),
    ("我", "discard", "东风", None, None),
    ("下家", "draw", "南风", None, None),
    ("下家", "discard", "9条", None, None),
    ("对家", "peng", "9条", ["9条", "9条", "9条"], "下家"),
    ("对家", "discard", "红中", None, None),
    ("上家", "draw", "北风", None, None),
    ("上家", "discard", "北风", None, None),
    ("我", "draw", "西风", None, None),
    ("我", "discard", "西风", None, None),
    ("下家", "draw", "7条", None, None),
    ("下家", "discard", "7条", None, None),
    ("对家", "draw", "8条", None, None),
    ("对家", "discard", "8条", None, None),
    ("上家", "draw", "4条", None, None),
    ("上家", "discard", "4条", None, None),
    ("我", "draw", "5万", None, None),
    ("我", "discard", "5万", None, None),
    ("下家", "draw", "4条", None, None),
    ("下家", "discard", "4条", None, None),
    ("对家", "draw", "6条", None, None),
    ("对家", "discard", "6条", None, None),
    ("上家", "draw", "8条", None, None),
    ("上家", "discard", "8条", None, None),
    ("我", "draw", "6筒", None, None),
    ("我", "discard", "6筒", None, None),
    ("下家", "draw", "9筒", None, None),
    ("下家", "discard", "9筒", None, None),
    ("对家", "draw", "5筒", None, None),
    ("对家", "an_gang", "5筒", ["5筒", "5筒", "5筒", "5筒"], None),
    ("对家", "draw", "7筒", None, None),
    ("对家", "discard", "7筒", None, None),
    ("上家", "draw", "3条", None, None),
    ("上家", "discard", "3条", None, None),
    ("我", "draw", "7筒", None, None),
    ("我", "discard", "7筒", None, None),
    ("下家", "draw", "2条", None, None),
    ("下家", "discard", "2条", None, None),
    ("对家", "draw", "8筒", None, None),
    ("对家", "discard", "8筒", None, None),
    ("上家", "draw", "9筒", None, None),
    ("上家", "discard", "9筒", None, None),
    ("我", "draw", "1条", None, None),
    ("我", "discard", "1条", None, None),
    ("下家", "draw", "8条", None, None),
    ("下家", "discard", "8条", None, None),
    ("对家", "draw", "3条", None, None),
    ("对家", "discard", "3条", None, None),
    ("上家", "draw", "2筒", None, None),
    ("上家", "discard", "2筒", None, None),
    ("我", "draw", "2条", None, None),
    ("我", "discard", "2条", None, None),
    ("下家", "draw", "3条", None, None),
    ("下家", "discard", "3条", None, None),
    ("对家", "draw", "6筒", None, None),
    ("对家", "discard", "6筒", None, None),
    ("上家", "draw", "6条", None, None),
    ("上家", "discard", "6条", None, None),
    ("我", "draw", "东风", None, None),
    ("我", "zimo", "东风", None, None),
]


def build_demo_events() -> list[Event]:
    """构造示例事件列表，时间戳从 2.0 秒开始、每条间隔 2.0 秒。"""
    events: list[Event] = []
    for idx, (player, action, tile, tiles, from_player) in enumerate(_SCRIPT, start=1):
        kwargs = {}
        if tiles is not None:
            kwargs["tiles"] = tiles
        if from_player is not None:
            kwargs["from_player"] = from_player
        event = Event(
            timestamp=2.0 + (idx - 1) * 2.0,
            player=player,
            action=action,
            tile=tile,
            confidence=1.0,
            note="合成示例事件（非真实牌局）",
            seq=idx,
            source="imported",
            confirmed=True,
            **kwargs,
        )
        events.append(event)
    return events


def build_demo_document(rules_path: Optional[str | Path] = None) -> GameDocument:
    """构造示例牌局文档（默认使用项目内的海南规则模板）。"""
    path = Path(rules_path) if rules_path else DEFAULT_RULES_PATH
    rules = load_rules(path)
    doc = GameDocument.create_new(
        rules,
        video={
            "path": "",
            "duration_seconds": 125.0,
            "fps": 30.0,
            "width": 1280,
            "height": 720,
            "rotation": 0,
        },
        setup={
            "dealer": "我",
            "round_wind": "东风",
            "observer": "我",
            "initial_hand_size": 13,
            "dealer_initial_extra_tile": False,
        },
        game_id="demo_game_001",
        notes="合成示例牌局，用于验证状态机、牌张守恒与标准 JSON 格式，不是真实视频标注结果。",
    )
    doc.metadata = {
        "synthetic": True,
        "purpose": "状态机/守恒/JSON 格式演示",
        "rule_status": "pending",
    }
    for event in build_demo_events():
        doc.add_event(event)
    return doc
