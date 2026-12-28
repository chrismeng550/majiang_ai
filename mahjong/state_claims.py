# -*- coding: utf-8 -*-
"""公开牌局状态机的鸣牌、杠、补花与胡牌动作实现。"""
from __future__ import annotations

from typing import Optional

from .errors import StateTransitionError
from .events import Event

from .state_core import MELD_HAND_COST


class GameStateClaimsMixin:
    """吃/碰/明杠/暗杠/补杠/旧版 gang/补花/胡牌等状态变更实现。"""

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
