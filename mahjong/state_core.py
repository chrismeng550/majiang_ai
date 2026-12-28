# -*- coding: utf-8 -*-
"""公开牌局状态机与牌张数量守恒校验。

状态机维护的是**公开信息**：
- 四家当前牌河（被吃/碰/杠走的弃牌会从牌河移除）；
- 四家公开副露（吃、碰、明杠、补杠）；暗杠单独记录，不计入公开牌张；
- 四家花牌；
- 四家暗手张数（只知道数量，不知道具体牌面）；
- 牌墙剩余张数（由总牌数减去所有已定位牌得到）；
- 当前轮次、庄家、场风、牌局状态与结果。

重要约定
--------
1. 摸到的牌不进入公开牌张，只增加该玩家暗手张数。
2. 吃/碰/明杠会把对应弃牌从原玩家牌河中移除，再整体计入副露，避免同一张牌被重复计算。
3. 暗杠牌张不进入 ``public_tiles``（其他玩家看不到），但进入 ``identified_tiles`` 用于守恒检查。
4. 补花事件按“花牌从牌墙摸出并亮出”建模，暗手张数不变；随后补摸的牌必须另记一条 ``draw`` 事件。
5. 未确认事件（``confirmed=False``）默认不进入状态，避免低置信度识别结果污染牌局。
"""
from __future__ import annotations

import copy
from typing import Any, Iterable, Mapping, Optional

from .errors import StateTransitionError, TileConservationError
from .events import Event, PLAYERS
from .rules import (
    _as_config,
    get_initial_hand_size,
    get_tile_spec,
    get_turn_order,
)
from .tiles import tile_counts

# 副露需要从暗手拿出的牌数（吃/碰各 2 张，明杠 3 张，暗杠 4 张，补杠 1 张）
MELD_HAND_COST = {
    "chi": 2,
    "peng": 2,
    "ming_gang": 3,
    "an_gang": 4,
    "bu_gang": 1,
}


class GameStateCoreMixin:
    """牌局状态核心：初始化、座位轮转、牌张视图、守恒校验、快照与构造。"""

    def __init__(
        self,
        rules: Any,
        dealer: Optional[str] = None,
        round_wind: str = "东风",
        observer: str = "我",
        initial_hand_size: Optional[int] = None,
        strict: bool = False,
        check_turn_order: bool = False,
    ) -> None:
        self.rules: dict[str, Any] = copy.deepcopy(_as_config(rules))
        self.tile_spec = get_tile_spec(self.rules)
        self.players: tuple[str, ...] = tuple(self.rules.get("seats") or PLAYERS)
        self.turn_order: tuple[str, ...] = get_turn_order(self.rules)
        self.dealer: str = dealer if dealer in self.players else self.players[0]
        self.round_wind: str = round_wind
        self.observer: str = observer if observer in self.players else self.players[0]
        self.initial_hand_size: int = (
            int(initial_hand_size)
            if initial_hand_size is not None
            else get_initial_hand_size(self.rules)
        )
        if self.initial_hand_size < 1:
            raise ValueError("initial_hand_size 必须为正整数")
        self.strict: bool = bool(strict)
        self.check_turn_order: bool = bool(check_turn_order)
        # 庄家是否起手多一张：来自规则配置的工作假设，默认 False
        dealer_cfg = self.rules.get("dealer") or {}
        self.dealer_initial_extra_tile: bool = bool(
            dealer_cfg.get("initial_extra_tile", False)
        ) if isinstance(dealer_cfg, Mapping) else False
        self.total_tiles: int = self.tile_spec.total
        self.reset()

    # ------------------------------------------------------------------ 初始化/重置
    def reset(self) -> None:
        """恢复到牌局初始状态。"""
        self.hand_counts: dict[str, int] = {p: self.initial_hand_size for p in self.players}
        if self.dealer_initial_extra_tile:
            self.hand_counts[self.dealer] += 1
        self.discards: dict[str, list[str]] = {p: [] for p in self.players}
        self.melds: dict[str, list[dict[str, Any]]] = {p: [] for p in self.players}
        self.flowers: dict[str, list[str]] = {p: [] for p in self.players}
        self.claimed_discards: list[dict[str, Any]] = []
        self.draw_count: int = 0
        self.discard_count: int = 0
        self.current_player: str = self.dealer
        self.last_discard: Optional[dict[str, Any]] = None
        self.last_draw: Optional[dict[str, Any]] = None
        self.last_event: Optional[Event] = None
        self.status: str = "active"
        self.result: Optional[dict[str, Any]] = None
        self.warnings: list[dict[str, Any]] = []
        self.skipped_events: list[dict[str, Any]] = []
        self.skipped_unconfirmed: int = 0
        self.history: list[dict[str, Any]] = []
        self.applied_event_ids: list[str] = []

    # ------------------------------------------------------------------ 座位与轮转
    def next_player(self, player: str) -> str:
        """返回指定玩家的下一家。"""
        idx = self.turn_order.index(player)
        return self.turn_order[(idx + 1) % len(self.turn_order)]

    def previous_player(self, player: str) -> str:
        """返回指定玩家的上一家。"""
        idx = self.turn_order.index(player)
        return self.turn_order[(idx - 1) % len(self.turn_order)]

    # ------------------------------------------------------------------ 牌张视图
    @property
    def public_tiles(self) -> list[str]:
        """所有公开可见的已定位牌张：牌河 + 公开副露 + 花牌。"""
        result: list[str] = []
        for p in self.players:
            result.extend(self.discards[p])
        for p in self.players:
            for meld in self.melds[p]:
                if not meld.get("concealed", False):
                    result.extend(meld["tiles"])
        for p in self.players:
            result.extend(self.flowers[p])
        return result

    @property
    def visible_tiles(self) -> list[str]:
        """向后兼容别名，等同于 ``public_tiles``。"""
        return self.public_tiles

    @property
    def identified_tiles(self) -> list[str]:
        """所有已被识别/记录的牌张（含暗杠），用于数量守恒检查。"""
        result = self.public_tiles
        for p in self.players:
            for meld in self.melds[p]:
                if meld.get("concealed", False):
                    result.extend(meld["tiles"])
        return result

    @property
    def wall_remaining(self) -> int:
        """牌墙剩余张数（总牌数 - 暗手 - 牌河 - 副露 - 花牌）。"""
        accounted = (
            sum(self.hand_counts.values())
            + sum(len(v) for v in self.discards.values())
            + sum(len(m["tiles"]) for ms in self.melds.values() for m in ms)
            + sum(len(v) for v in self.flowers.values())
        )
        return self.total_tiles - accounted

    # ------------------------------------------------------------------ 守恒校验
    def conservation_report(self) -> dict[str, Any]:
        """返回完整的牌张数量守恒报告。

        检查项:
        - 牌墙剩余张数是否 >= 0；
        - 四家暗手张数是否为非负且不超过 ``起手张数 + 1``；
        - 每种牌已识别张数是否超过规则允许张数（例如超过 4 张）。
        """
        hand_total = sum(self.hand_counts.values())
        river_total = sum(len(v) for v in self.discards.values())
        meld_total = sum(len(m["tiles"]) for ms in self.melds.values() for m in ms)
        flower_total = sum(len(v) for v in self.flowers.values())
        accounted = hand_total + river_total + meld_total + flower_total
        wall = self.total_tiles - accounted

        hand_negative = {p: n for p, n in self.hand_counts.items() if n < 0}
        hand_over = {
            p: n for p, n in self.hand_counts.items()
            if n > self.initial_hand_size + 1
        }
        overflow: dict[str, int] = {}
        for tile, count in tile_counts(self.identified_tiles).items():
            limit = self.tile_spec.copies.get(tile)
            if limit is not None and count > limit:
                overflow[tile] = count

        ok = (
            wall >= 0
            and not hand_negative
            and not hand_over
            and not overflow
        )
        return {
            "ok": ok,
            "total_tiles": self.total_tiles,
            "accounted_tiles": accounted,
            "wall_remaining": wall,
            "hand_total": hand_total,
            "river_total": river_total,
            "meld_total": meld_total,
            "flower_total": flower_total,
            "hand_counts": dict(self.hand_counts),
            "hand_negative": hand_negative,
            "hand_over": hand_over,
            "tile_overflows": overflow,
        }

    def assert_conserved(self) -> None:
        """若不守恒则抛出 TileConservationError。"""
        report = self.conservation_report()
        if not report["ok"]:
            raise TileConservationError(f"牌张数量不守恒：{report}")

    # ------------------------------------------------------------------ 警告与严格模式
    def _warn(self, code: str, message: str, event: Optional[Event] = None) -> None:
        self.warnings.append({
            "code": code,
            "message": message,
            "event_id": event.event_id if event is not None else None,
            "seq": event.seq if event is not None else None,
        })

    def _fatal(self, code: str, message: str, event: Event) -> bool:
        """严格模式抛异常；普通模式记录警告并返回 False（调用方应放弃本次变更）。"""
        if self.strict:
            raise StateTransitionError(message)
        self._warn(code, message, event)
        return False

    def _soft(self, code: str, message: str, event: Event) -> bool:
        """严格模式抛异常；普通模式仅警告并允许继续。"""
        if self.strict:
            raise StateTransitionError(message)
        self._warn(code, message, event)
        return True

    # ------------------------------------------------------------------ 快照
    def snapshot(self) -> dict[str, Any]:
        """返回可 JSON 序列化的状态快照，用于界面展示、导出和回测。"""
        return {
            "dealer": self.dealer,
            "round_wind": self.round_wind,
            "observer": self.observer,
            "status": self.status,
            "result": copy.deepcopy(self.result),
            "current_player": self.current_player,
            "hand_counts": dict(self.hand_counts),
            "discards": {p: list(v) for p, v in self.discards.items()},
            "melds": copy.deepcopy(self.melds),
            "flowers": {p: list(v) for p, v in self.flowers.items()},
            "claimed_discards": copy.deepcopy(self.claimed_discards),
            "public_tiles": self.public_tiles,
            "identified_tiles": self.identified_tiles,
            "wall_remaining": self.wall_remaining,
            "draw_count": self.draw_count,
            "discard_count": self.discard_count,
            "last_discard": copy.deepcopy(self.last_discard),
            "conservation": self.conservation_report(),
            "warnings": copy.deepcopy(self.warnings),
            "applied_event_count": len(self.applied_event_ids),
            "skipped_events": copy.deepcopy(self.skipped_events),
            "skipped_unconfirmed": self.skipped_unconfirmed,
        }

    @classmethod
    def from_events(cls, events: Iterable[Event], rules: Any, **kwargs: Any) -> "GameState":
        """根据事件流直接构造并重放状态。"""
        state = cls(rules, **kwargs)
        state.apply_events(events)
        return state

    def __repr__(self) -> str:
        return (
            f"GameState(status={self.status}, wall={self.wall_remaining}, "
            f"hands={self.hand_counts}, events={len(self.applied_event_ids)})"
        )
