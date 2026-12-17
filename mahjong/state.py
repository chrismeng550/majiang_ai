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
from collections import Counter
from typing import Any, Iterable, Mapping, Optional

from .errors import StateTransitionError, TileConservationError
from .events import (
    CLAIM_ACTIONS,
    CONCEALED_ACTIONS,
    Event,
    EventLog,
    PLAYERS,
    WIN_ACTIONS,
)
from .rules import (
    _as_config,
    get_initial_hand_size,
    get_tile_spec,
    get_turn_order,
    validate_event_errors,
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


class GameState:
    """可重放、可撤销（通过事件日志重放）的公开牌局状态机。"""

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

    # ------------------------------------------------------------------ 事件应用
    def apply_events(self, events: Iterable[Event], include_unconfirmed: bool = False) -> "GameState":
        """重置状态后按时间顺序重放全部事件，返回自身。"""
        self.reset()
        items = list(events.events) if isinstance(events, EventLog) else list(events)
        # 稳定排序：时间戳相同则按录入顺序 seq，再按原列表顺序
        indexed = list(enumerate(items))
        indexed.sort(key=lambda pair: (
            pair[1].timestamp,
            pair[1].seq if pair[1].seq is not None else 10**12,
            pair[0],
        ))
        for _, event in indexed:
            self.apply_event(event, include_unconfirmed=include_unconfirmed)
        return self

    def apply_event(self, event: Event, validate: bool = True, include_unconfirmed: bool = False) -> "GameState":
        """应用单条事件。

        - 未确认事件默认跳过并计入 ``skipped_unconfirmed``；
        - 规则校验失败的事件不改变状态；
        - 严格模式下任何异常都会回滚并抛出 StateTransitionError；
        - 普通模式下记录警告并跳过，保证批量回放不会因单条坏数据中断。
        """
        if not isinstance(event, Event):
            raise TypeError("apply_event 只接受 Event 对象")

        if not event.confirmed and not include_unconfirmed:
            self.skipped_unconfirmed += 1
            self.skipped_events.append({
                "event_id": event.event_id,
                "reason": "事件未人工确认，未进入牌局状态",
            })
            return self

        if validate:
            errors = validate_event_errors(event, self.rules)
            if errors:
                message = "；".join(errors)
                if self.strict:
                    raise StateTransitionError(f"事件校验失败：{message}")
                self._warn("INVALID_EVENT", message, event)
                self.skipped_events.append({"event_id": event.event_id, "reason": message})
                return self

        if self.status == "finished":
            message = "牌局已结束，后续事件不再改变状态"
            if self.strict:
                raise StateTransitionError(message)
            self._warn("GAME_FINISHED", message, event)
            self.skipped_events.append({"event_id": event.event_id, "reason": message})
            return self

        backup = copy.deepcopy(self.__dict__)
        warnings_before = len(self.warnings)
        try:
            applied = self._apply_event(event)
        except StateTransitionError:
            self.__dict__.clear()
            self.__dict__.update(backup)
            raise
        except Exception as exc:  # 防御性：任何意外异常都不应留下半更新状态
            self.__dict__.clear()
            self.__dict__.update(backup)
            if self.strict:
                raise
            self._warn("STATE_ERROR", f"应用事件时发生异常：{exc}", event)
            self.skipped_events.append({"event_id": event.event_id, "reason": str(exc)})
            return self

        if not applied:
            # 非严格模式下事件被拒绝：回滚状态，但保留刚才产生的警告
            new_warnings = self.warnings[warnings_before:]
            self.__dict__.clear()
            self.__dict__.update(backup)
            self.warnings.extend(new_warnings)
            reason = new_warnings[-1]["message"] if new_warnings else "事件未应用"
            self.skipped_events.append({"event_id": event.event_id, "reason": reason})
            return self

        new_warnings = self.warnings[warnings_before:]
        record = event.to_dict()
        record["state_warnings"] = [w["message"] for w in new_warnings]
        self.history.append(record)
        self.applied_event_ids.append(event.event_id)
        self.last_event = event
        return self

    # ------------------------------------------------------------------ 各动作实现
    def _apply_event(self, event: Event) -> bool:
        action = event.action
        if action == "draw":
            return self._apply_draw(event)
        if action == "discard":
            return self._apply_discard(event)
        if action in ("chi", "peng", "ming_gang"):
            return self._apply_claim(event)
        if action == "an_gang":
            return self._apply_an_gang(event)
        if action == "bu_gang":
            return self._apply_bu_gang(event)
        if action == "gang":
            return self._apply_legacy_gang(event)
        if action == "flower":
            return self._apply_flower(event)
        if action in WIN_ACTIONS:
            return self._apply_win(event)
        if action == "pass":
            return True
        if action == "unknown":
            self._warn("UNKNOWN_ACTION", "未知动作事件已记录，但不改变牌局状态", event)
            return True
        return self._fatal("UNSUPPORTED_ACTION", f"不支持的动作：{action}", event)

    def _check_turn(self, event: Event, expected: str) -> None:
        if self.check_turn_order and event.player != expected:
            self._soft(
                "TURN_ORDER",
                f"轮次提示：当前应轮到 {expected}，但事件玩家为 {event.player}（规则轮转尚未核实，仅提示）",
                event,
            )

    def _apply_draw(self, event: Event) -> bool:
        if self.wall_remaining < 1:
            return self._fatal("WALL_EMPTY", "牌墙已空，不能再摸牌", event)
        self._check_turn(event, self.current_player)
        self.hand_counts[event.player] += 1
        self.draw_count += 1
        self.current_player = event.player
        self.last_draw = {
            "player": event.player,
            "tile": event.tile,
            "event_id": event.event_id,
        }
        # 新的一次摸牌意味着上一张弃牌已无人鸣牌/胡牌
        self.last_discard = None
        return True

    def _apply_discard(self, event: Event) -> bool:
        if self.hand_counts[event.player] < 1:
            return self._fatal(
                "NO_HAND_TILE",
                f"{event.player} 暗手张数为 {self.hand_counts[event.player]}，无法出牌",
                event,
            )
        self._check_turn(event, self.current_player)
        self.hand_counts[event.player] -= 1
        self.discards[event.player].append(event.tile)
        self.discard_count += 1
        self.last_discard = {
            "player": event.player,
            "tile": event.tile,
            "event_id": event.event_id,
            "seq": event.seq,
        }
        self.last_draw = None
        self.current_player = self.next_player(event.player)
        return True

    def _remove_river_tile(self, player: str, tile: str, event: Event) -> bool:
        """从指定玩家牌河移除最近打出的一张 tile（通常就是最后一张）。"""
        river = self.discards[player]
        for idx in range(len(river) - 1, -1, -1):
            if river[idx] == tile:
                del river[idx]
                return True
        return False

    def _claim_river_tile(self, event: Event, prefer_from: Optional[str]) -> Optional[str]:
        """为吃/碰/明杠/点炮寻找并移除被鸣走的弃牌，返回原弃牌玩家。"""
        candidates: list[str] = []
        if prefer_from is not None and prefer_from in self.players and prefer_from != event.player:
            candidates.append(prefer_from)
        previous = self.previous_player(event.player)
        if previous not in candidates and previous != event.player:
            candidates.append(previous)
        for p in self.players:
            if p != event.player and p not in candidates:
                candidates.append(p)

        for candidate in candidates:
            if self._remove_river_tile(candidate, event.tile, event):
                if prefer_from is not None and candidate != prefer_from:
                    self._soft(
                        "CLAIM_SOURCE_MISMATCH",
                        f"填写的来源玩家为 {prefer_from}，但 {event.tile} 实际从 {candidate} 的牌河移除",
                        event,
                    )
                if event.action == "chi" and candidate != previous:
                    self._soft(
                        "CHI_SOURCE",
                        f"吃牌来源为 {candidate}，不是上家 {previous}（是否允许吃及吃牌来源规则待核实）",
                        event,
                    )
                self.claimed_discards.append({
                    "tile": event.tile,
                    "from_player": candidate,
                    "claimed_by": event.player,
                    "reason": event.action,
                    "event_id": event.event_id,
                    "timestamp": event.timestamp,
                })
                return candidate
        return None

    def _apply_claim(self, event: Event, action_override: Optional[str] = None) -> bool:
        player = event.player
        action = action_override or event.action
        cost = MELD_HAND_COST[action]
        if self.hand_counts[player] < cost:
            return self._fatal(
                "NOT_ENOUGH_HAND",
                f"{player} 暗手张数为 {self.hand_counts[player]}，不足以完成 {action}（需要 {cost} 张）",
                event,
            )
        self._check_turn(event, self.current_player)
        source = self._claim_river_tile(event, event.from_player)
        if source is None:
            message = f"未在牌河找到 {event.tile} 对应的弃牌，可能漏记了出牌事件"
            if not self._soft("CLAIM_DISCARD_NOT_FOUND", message, event):
                return False
        self.hand_counts[player] -= cost
        self.melds[player].append({
            "type": action,
            "tiles": list(event.tiles),
            "from_player": source if source is not None else event.from_player,
            "concealed": False,
            "event_id": event.event_id,
            "seq": event.seq,
            "timestamp": event.timestamp,
        })
        self.current_player = player
        self.last_discard = None
        self.last_draw = None
        return True

    def _apply_an_gang(self, event: Event) -> bool:
        player = event.player
        if self.hand_counts[player] < 4:
            return self._fatal(
                "NOT_ENOUGH_HAND",
                f"{player} 暗手张数为 {self.hand_counts[player]}，不足以暗杠（需要 4 张）",
                event,
            )
        self._check_turn(event, self.current_player)
        self.hand_counts[player] -= 4
        self.melds[player].append({
            "type": "an_gang",
            "tiles": list(event.tiles),
            "from_player": None,
            "concealed": True,
            "event_id": event.event_id,
            "seq": event.seq,
            "timestamp": event.timestamp,
        })
        self.current_player = player
        self.last_discard = None
        self.last_draw = None
        return True

    def _apply_bu_gang(self, event: Event) -> bool:
        player = event.player
        # 找到同牌种的碰牌副露
        target_index: Optional[int] = None
        for idx, meld in enumerate(self.melds[player]):
            if meld.get("type") == "peng" and meld.get("tiles") and meld["tiles"][0] == event.tile:
                target_index = idx
                break
        if target_index is None:
            return self._fatal(
                "BU_GANG_NO_PENG",
                f"{player} 没有 {event.tile} 的碰牌副露，无法补杠；请先记录碰牌或改用暗杠/明杠",
                event,
            )
        if self.hand_counts[player] < 1:
            return self._fatal(
                "NOT_ENOUGH_HAND",
                f"{player} 暗手张数为 {self.hand_counts[player]}，无法补杠",
                event,
            )
        self._check_turn(event, self.current_player)
        meld = self.melds[player][target_index]
        meld["type"] = "bu_gang"
        meld["tiles"] = list(meld["tiles"]) + [event.tile]
        meld["upgraded_from"] = "peng"
        meld["bu_gang_event_id"] = event.event_id
        self.hand_counts[player] -= 1
        self.current_player = player
        self.last_discard = None
        self.last_draw = None
        return True

    def _apply_legacy_gang(self, event: Event) -> bool:
        """旧版通用 gang：按是否有来源玩家拆分为明杠或暗杠。"""
        self._warn(
            "LEGACY_GANG",
            "旧版 gang 动作已按来源玩家自动拆分，建议后续改用 ming_gang / an_gang / bu_gang",
            event,
        )
        if len(event.tiles) != 4:
            return self._fatal("LEGACY_GANG_INCOMPLETE", "旧版 gang 缺少完整 4 张牌，未计入状态", event)
        if event.from_player is not None:
            return self._apply_claim(event, action_override="ming_gang")
        return self._apply_an_gang(event)

    def _apply_flower(self, event: Event) -> bool:
        if event.tile not in self.tile_spec.flowers:
            return self._fatal(
                "NOT_FLOWER",
                f"{event.tile} 不是当前牌集合中的花牌",
                event,
            )
        if self.wall_remaining < 1:
            return self._fatal("WALL_EMPTY", "牌墙已空，无法补花", event)
        self._check_turn(event, self.current_player)
        # 工作假设：花牌从牌墙摸出后直接亮出，暗手张数不变；补摸的牌需另记 draw
        self.flowers[event.player].append(event.tile)
        self.current_player = event.player
        self.last_discard = None
        self.last_draw = None
        return True

    def _apply_win(self, event: Event) -> bool:
        player = event.player
        tile = event.tile
        action = event.action

        resolved_type: str
        from_player: Optional[str] = None
        if action == "dianpao":
            resolved_type = "dianpao"
            from_player = event.from_player
        elif action == "zimo":
            resolved_type = "zimo"
        else:  # hu：尽量根据来源玩家或最后一张弃牌自动判定
            if event.from_player is not None:
                resolved_type = "dianpao"
                from_player = event.from_player
            elif (
                self.last_discard is not None
                and self.last_discard.get("tile") == tile
                and self.last_discard.get("player") != player
            ):
                resolved_type = "dianpao"
                from_player = self.last_discard.get("player")
            else:
                resolved_type = "zimo"

        if resolved_type == "dianpao":
            if from_player is None or from_player == player:
                return self._fatal("DIANPAO_SOURCE", "点炮胡必须指明有效的放炮者", event)
            removed = self._remove_river_tile(from_player, tile, event)
            if removed:
                # 点炮牌从放炮者牌河移入胡牌者手中，总数不变
                self.hand_counts[player] += 1
                self.claimed_discards.append({
                    "tile": tile,
                    "from_player": from_player,
                    "claimed_by": player,
                    "reason": "dianpao",
                    "event_id": event.event_id,
                    "timestamp": event.timestamp,
                })
            else:
                message = f"未在 {from_player} 的牌河找到点炮牌 {tile}，可能漏记了出牌事件"
                if not self._soft("DIANPAO_DISCARD_NOT_FOUND", message, event):
                    return False
                if self.wall_remaining >= 1:
                    self.hand_counts[player] += 1
                else:
                    self._warn(
                        "DIANPAO_TILE_UNACCOUNTED",
                        "点炮牌既不在牌河、牌墙也已空，未增加胡牌者暗手张数，请核对漏记事件",
                        event,
                    )
        else:  # zimo
            prev = self.last_event
            has_matching_draw = (
                prev is not None
                and prev.action == "draw"
                and prev.player == player
                and prev.tile == tile
            )
            if not has_matching_draw:
                message = "自摸前缺少同一玩家、同一张牌的摸牌事件"
                if self.strict:
                    raise StateTransitionError(message)
                self._warn("ZIMO_WITHOUT_DRAW", message, event)
                if self.wall_remaining >= 1:
                    self.hand_counts[player] += 1
                else:
                    self._warn(
                        "ZIMO_TILE_UNACCOUNTED",
                        "自摸牌未记录摸牌且牌墙已空，未增加暗手张数，请核对漏记事件",
                        event,
                    )

        self.status = "finished"
        self.current_player = player
        self.last_discard = None
        self.last_draw = None
        self.result = {
            "winner": player,
            "from_player": from_player,
            "tile": tile,
            "type": resolved_type,
            "declared_action": action,
            "event_id": event.event_id,
            "timestamp": event.timestamp,
        }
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
