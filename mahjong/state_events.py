# -*- coding: utf-8 -*-
"""公开牌局状态机的事件应用与基础动作分发。"""
from __future__ import annotations

import copy
from typing import Iterable, Optional

from .errors import StateTransitionError
from .events import Event, EventLog, WIN_ACTIONS
from .rules import validate_event_errors


class GameStateEventsMixin:
    """事件重放、校验与回滚，以及摸牌、出牌、牌河移除等基础动作。"""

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
