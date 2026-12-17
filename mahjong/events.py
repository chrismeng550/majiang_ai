# -*- coding: utf-8 -*-
"""牌局事件数据模型与事件日志。

事件是视频、人工标注、自动识别与状态机之间唯一的交换格式：
- 自动识别模块只能产出 ``Event``（未确认时 ``confirmed=False``）；
- 状态机只接受通过规则校验且已确认的事件；
- 所有事件都可以无损导出为 JSON，并保留 ``event_id`` 与 ``seq`` 以便撤销和纠错。

关于多张牌的副露
----------------
``tile`` 字段始终表示“本次动作的关键牌”：
- 吃/碰/明杠：表示被吃/碰/杠的那张弃牌；
- 暗杠/补杠：表示杠的牌种；
- 出牌/摸牌/胡牌：表示该张牌。
``tiles`` 字段保存完整副露牌张（例如吃牌 3 张、杠牌 4 张）。
只填 ``tile`` 时，``tiles`` 会自动规范化为 ``[tile]``。
"""
from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, field, fields
from typing import Any, Iterable, Iterator, Optional

from .tiles import ALL_TILE_NAMES, format_tiles, normalize_tile_name

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 四家座位（相对观察者/第一视角）。不同摄像头位置可以通过座位映射重新解释。
PLAYERS = ("我", "下家", "对家", "上家")

# 动作类型（兼容旧版 gang / hu / flower / unknown）
ACTIONS = (
    "draw",        # 摸牌
    "discard",     # 出牌
    "chi",         # 吃
    "peng",        # 碰
    "ming_gang",   # 明杠（直杠，吃别人打出的牌）
    "an_gang",     # 暗杠（手里 4 张）
    "bu_gang",     # 补杠/加杠（已有碰，再摸到第 4 张）
    "gang",        # 旧版通用杠，保留兼容；建议改用上面三种
    "flower",      # 补花/亮花
    "hu",          # 通用胡牌
    "zimo",        # 自摸
    "dianpao",     # 点炮胡（放炮）
    "pass",        # 过牌
    "unknown",     # 未知/待确认动作
)

ACTION_LABELS = {
    "draw": "摸牌",
    "discard": "出牌",
    "chi": "吃",
    "peng": "碰",
    "ming_gang": "明杠",
    "an_gang": "暗杠",
    "bu_gang": "补杠",
    "gang": "杠（旧版通用）",
    "flower": "补花",
    "hu": "胡牌",
    "zimo": "自摸",
    "dianpao": "点炮",
    "pass": "过",
    "unknown": "未知",
}

# 需要完整副露牌张的动作及张数
MELD_ACTIONS = ("chi", "peng", "ming_gang", "an_gang", "bu_gang", "gang")
CLAIM_ACTIONS = ("chi", "peng", "ming_gang")          # 需要夺取一张弃牌
CONCEALED_ACTIONS = ("an_gang",)                      # 牌面不公开的副露
WIN_ACTIONS = ("hu", "zimo", "dianpao")
SINGLE_TILE_ACTIONS = ("draw", "discard", "flower", "hu", "zimo", "dianpao")

EVENT_SOURCES = ("manual", "vision", "imported", "unknown")

# 向后兼容旧代码可能引用的动作集合
LEGACY_ACTIONS = ("discard", "draw", "chi", "peng", "gang", "hu", "flower", "unknown")


# ---------------------------------------------------------------------------
# 事件对象
# ---------------------------------------------------------------------------

@dataclass
class Event:
    """一条牌局事件。

    前 6 个字段保持与 v1.0 相同的顺序，旧代码 ``Event(ts, player, action, tile, confidence, note)``
    仍可直接使用；新增字段都有默认值。
    """

    timestamp: float
    player: str
    action: str
    tile: Optional[str] = None
    confidence: float = 1.0
    note: str = ""
    tiles: list[str] = field(default_factory=list)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    seq: Optional[int] = None
    frame_index: Optional[int] = None
    frame_path: str = ""
    bbox: Optional[list[float]] = None
    source: str = "manual"
    confirmed: bool = True
    from_player: Optional[str] = None
    hand_index: int = 1

    # ------------------------------------------------------------------ 初始化校验
    def __post_init__(self) -> None:
        # 时间戳：必须为有限非负数
        try:
            self.timestamp = float(self.timestamp)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"事件时间必须是数字：{self.timestamp!r}") from exc
        if not math.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("事件时间必须是非负有限数字")

        if self.player not in PLAYERS:
            raise ValueError(f"未知玩家：{self.player!r}（可选：{'、'.join(PLAYERS)}）")
        if self.action not in ACTIONS:
            raise ValueError(f"未知动作：{self.action!r}（可选：{'、'.join(ACTIONS)}）")

        try:
            self.confidence = float(self.confidence)
        except (TypeError, ValueError) as exc:
            raise ValueError("置信度必须是 0~1 之间的数字") from exc
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("置信度必须在 0 到 1 之间")

        # 牌张规范化
        if self.tiles is None:
            raw_tiles: list[Any] = []
        elif isinstance(self.tiles, (str, bytes)):
            raise ValueError("tiles 必须是牌名列表，不能是单个字符串")
        else:
            raw_tiles = list(self.tiles)
        normalized_tiles = [normalize_tile_name(t) for t in raw_tiles]

        normalized_tile: Optional[str] = None
        if self.tile is not None:
            normalized_tile = normalize_tile_name(self.tile)

        if normalized_tile is None and normalized_tiles:
            normalized_tile = normalized_tiles[0]
        if normalized_tile is not None and not normalized_tiles:
            normalized_tiles = [normalized_tile]
        if normalized_tile is not None and normalized_tile not in normalized_tiles:
            # 关键牌必须包含在完整副露牌张中，避免状态机无法判断哪张牌被吃/碰/杠
            raise ValueError(
                f"关键牌 {normalized_tile} 必须包含在 tiles={normalized_tiles} 中"
            )
        self.tile = normalized_tile
        self.tiles = normalized_tiles

        # 动作与牌张数量结构检查（规则级检查在 rules.validate_event 中完成）
        if self.action in SINGLE_TILE_ACTIONS:
            if normalized_tile is None:
                raise ValueError(f"动作 {self.action} 需要填写一张牌")
            if len(self.tiles) > 1:
                raise ValueError(f"动作 {self.action} 只能涉及一张牌")
        elif self.action in MELD_ACTIONS:
            if not self.tiles:
                raise ValueError(f"副露动作 {self.action} 需要填写牌张")
            if len(self.tiles) > 4:
                raise ValueError(f"副露动作 {self.action} 最多涉及 4 张牌")
        else:  # pass / unknown
            if len(self.tiles) > 1:
                raise ValueError(f"动作 {self.action} 最多涉及一张牌")

        # 来源玩家检查
        if self.from_player is not None:
            if self.from_player not in PLAYERS:
                raise ValueError(f"来源玩家未知：{self.from_player!r}")
            if self.from_player == self.player:
                raise ValueError("来源玩家不能与动作执行者相同")

        if self.source not in EVENT_SOURCES:
            raise ValueError(f"未知事件来源：{self.source!r}")
        self.confirmed = bool(self.confirmed)

        if self.frame_index is not None:
            try:
                self.frame_index = int(self.frame_index)
            except (TypeError, ValueError) as exc:
                raise ValueError("frame_index 必须是非负整数") from exc
            if self.frame_index < 0:
                raise ValueError("frame_index 不能为负数")

        if self.bbox is not None:
            if not isinstance(self.bbox, (list, tuple)) or len(self.bbox) != 4:
                raise ValueError("bbox 必须是 [x, y, w, h] 四个数字")
            try:
                self.bbox = [float(v) for v in self.bbox]
            except (TypeError, ValueError) as exc:
                raise ValueError("bbox 必须是四个数字") from exc
            if not all(math.isfinite(v) for v in self.bbox):
                raise ValueError("bbox 不能包含 NaN 或无穷大")

        if self.seq is not None:
            try:
                self.seq = int(self.seq)
            except (TypeError, ValueError) as exc:
                raise ValueError("seq 必须是整数") from exc
            if self.seq < 0:
                raise ValueError("seq 不能为负数")

        try:
            self.hand_index = int(self.hand_index)
        except (TypeError, ValueError) as exc:
            raise ValueError("hand_index 必须是正整数") from exc
        if self.hand_index < 1:
            raise ValueError("hand_index 必须从 1 开始")

        self.note = "" if self.note is None else str(self.note)
        self.frame_path = "" if self.frame_path is None else str(self.frame_path)
        if not self.event_id:
            self.event_id = uuid.uuid4().hex[:12]
        self.event_id = str(self.event_id)

    # ------------------------------------------------------------------ 便捷属性
    @property
    def action_label(self) -> str:
        """中文动作名称。"""
        return ACTION_LABELS.get(self.action, self.action)

    @property
    def is_meld(self) -> bool:
        """是否为副露动作。"""
        return self.action in MELD_ACTIONS

    @property
    def is_win(self) -> bool:
        """是否为胡牌动作。"""
        return self.action in WIN_ACTIONS

    @property
    def is_public(self) -> bool:
        """该事件涉及的牌是否对四家公开（暗杠不公开）。"""
        return self.action not in CONCEALED_ACTIONS

    # ------------------------------------------------------------------ 序列化
    def to_dict(self) -> dict[str, Any]:
        """转换为可 JSON 序列化的字典。"""
        return {
            "event_id": self.event_id,
            "seq": self.seq,
            "timestamp": self.timestamp,
            "player": self.player,
            "action": self.action,
            "action_label": self.action_label,
            "tile": self.tile,
            "tiles": list(self.tiles),
            "from_player": self.from_player,
            "confidence": self.confidence,
            "confirmed": self.confirmed,
            "source": self.source,
            "frame_index": self.frame_index,
            "frame_path": self.frame_path,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "hand_index": self.hand_index,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Event":
        """从字典构造事件，兼容 v1.0 缺少新字段的旧数据。"""
        if not isinstance(data, dict):
            raise ValueError("事件数据必须是 JSON 对象")
        known = {f.name for f in fields(cls)}
        payload = {k: v for k, v in data.items() if k in known}
        # action_label 只是展示字段，不进入 Event
        for required in ("timestamp", "player", "action"):
            if required not in payload:
                raise ValueError(f"事件缺少必需字段：{required}")
        return cls(**payload)

    def with_updates(self, **changes: Any) -> "Event":
        """返回修改后的新事件对象，原对象保持不变。"""
        if "event_id" in changes and changes["event_id"] != self.event_id:
            raise ValueError("不允许修改事件 ID；如需替换请删除后重新添加")
        payload = self.to_dict()
        payload.pop("action_label", None)
        # 只改关键牌 tile 时，同步单张牌的 tiles，避免出现 tile 不在 tiles 中的矛盾
        if "tile" in changes and "tiles" not in changes:
            new_tile = changes["tile"]
            if new_tile is None:
                if len(self.tiles) <= 1:
                    payload["tiles"] = []
            elif len(self.tiles) <= 1:
                payload["tiles"] = [new_tile]
            elif new_tile not in self.tiles:
                raise ValueError(
                    f"修改后的关键牌 {new_tile} 不在原副露牌张 {self.tiles} 中；"
                    "请同时提供新的 tiles"
                )
        payload.update(changes)
        payload["event_id"] = self.event_id
        return Event.from_dict(payload)

    def describe(self) -> str:
        """生成适合日志/界面显示的单行中文描述。"""
        tiles_text = format_tiles(self.tiles) if self.tiles else "无牌"
        source_text = f"，来自{self.from_player}" if self.from_player else ""
        return (f"[{self.timestamp:.2f}s] {self.player} {self.action_label}"
                f"（{tiles_text}{source_text}）置信度 {self.confidence:.2f}")


# ---------------------------------------------------------------------------
# 事件日志
# ---------------------------------------------------------------------------

class EventLog:
    """按 ``(timestamp, seq)`` 稳定排序保存事件，支持增删改、撤销和 JSON 往返。"""

    def __init__(self, events: Optional[Iterable[Event]] = None) -> None:
        self.events: list[Event] = []
        if events:
            for event in events:
                self.add(event)

    # ------------------------------------------------------------------ 内部工具
    def _max_seq(self) -> int:
        return max((e.seq or 0 for e in self.events), default=0)

    def _sort(self) -> None:
        self.events.sort(key=lambda e: (e.timestamp, e.seq if e.seq is not None else 0))

    def _ensure_unique_seq(self, event: Event) -> None:
        """保证 seq 唯一；冲突时顺延到当前最大值之后。"""
        if event.seq is None:
            event.seq = self._max_seq() + 1
            return
        existing = {e.seq for e in self.events if e is not event}
        if event.seq in existing:
            event.seq = self._max_seq() + 1

    # ------------------------------------------------------------------ 增删改查
    def add(self, event: Event, seq: Optional[int] = None) -> Event:
        """添加事件；同一 event_id 不允许重复添加。"""
        if not isinstance(event, Event):
            raise TypeError("EventLog.add 只接受 Event 对象")
        if any(e.event_id == event.event_id for e in self.events):
            raise ValueError(f"事件 ID 重复：{event.event_id}")
        if seq is not None:
            event.seq = int(seq)
        self._ensure_unique_seq(event)
        self.events.append(event)
        self._sort()
        return event

    def extend(self, events: Iterable[Event]) -> None:
        """批量添加事件。"""
        for event in events:
            self.add(event)

    def get(self, event_id: str) -> Optional[Event]:
        """按 ID 查找事件。"""
        for event in self.events:
            if event.event_id == event_id:
                return event
        return None

    def remove(self, event_id: str) -> bool:
        """按 ID 删除事件；返回是否删除成功。"""
        before = len(self.events)
        self.events = [e for e in self.events if e.event_id != event_id]
        return len(self.events) != before

    def update(self, event_id: str, **changes: Any) -> Event:
        """修改指定事件并重新排序。"""
        old = self.get(event_id)
        if old is None:
            raise KeyError(f"未找到事件：{event_id}")
        new_event = old.with_updates(**changes)
        index = self.events.index(old)
        self.events[index] = new_event
        self._ensure_unique_seq(new_event)
        self._sort()
        return new_event

    def undo(self) -> Optional[Event]:
        """撤销最近一次录入（seq 最大的事件），返回被移除的事件。"""
        if not self.events:
            return None
        last = max(self.events, key=lambda e: (e.seq if e.seq is not None else 0))
        self.remove(last.event_id)
        return last

    def clear(self) -> None:
        """清空全部事件。"""
        self.events.clear()

    def confirmed_events(self) -> list[Event]:
        """返回已人工确认的事件。"""
        return [e for e in self.events if e.confirmed]

    def pending_events(self) -> list[Event]:
        """返回尚未确认的事件（不进入牌局状态）。"""
        return [e for e in self.events if not e.confirmed]

    # ------------------------------------------------------------------ 序列化
    def to_dicts(self) -> list[dict[str, Any]]:
        """导出为按时间排序的字典列表。"""
        return [e.to_dict() for e in self.events]

    def to_json(self, indent: int = 2) -> str:
        """导出为 JSON 文本。"""
        return json.dumps(self.to_dicts(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dicts(cls, items: Iterable[dict[str, Any]]) -> "EventLog":
        """从字典列表恢复事件日志，自动修正缺失或重复的 seq。"""
        log = cls()
        loaded = [Event.from_dict(item) for item in items]
        # 先按输入顺序补全 seq，再交给 add 排序
        used: set[int] = set()
        next_seq = 1
        for event in loaded:
            if event.seq is None or event.seq in used:
                while next_seq in used:
                    next_seq += 1
                event.seq = next_seq
            used.add(event.seq)
            next_seq = max(next_seq, event.seq + 1)
        for event in loaded:
            log.add(event)
        return log

    @classmethod
    def from_json(cls, text: str) -> "EventLog":
        """从 JSON 文本恢复事件日志。"""
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("事件 JSON 顶层必须是数组")
        return cls.from_dicts(data)

    # ------------------------------------------------------------------ 容器协议
    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self.events)

    def __repr__(self) -> str:
        return f"EventLog(events={len(self.events)})"
