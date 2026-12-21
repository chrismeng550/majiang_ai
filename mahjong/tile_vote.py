# -*- coding: utf-8 -*-
"""跨帧牌名多数投票（TileVoter）：把同一位置在最近窗口内的多次识别结果做多数票。

背景
----
识别线程逐帧拿到桌面牌 / 手牌行（``box`` + ``tile`` + ``conf``）。单帧识别会抖动、
偶发误判（同一张牌这帧认成“南风”、下一帧认成“西风”）；牌名本身没有跨帧融合。
本模块把最近 ``window_s`` 秒内同一位置（框中心距离 ≤ ``match_px`` 像素）的多次识别
结果累计起来做多数票，用多数票作为该位置当前显示的牌名。

设计约束
--------
- 只改牌名（``row["tile"]``），不改位置、归属、事件；不碰 ``user_fixed`` /
  ``mark_key`` / ``event_frozen`` 的轨迹（调用方在识别线程里只对引擎原始行调用，
  用户结论由牌桌记忆覆盖，见 ``live_server._run``）。
- 每个 slot 只累计**单帧原始牌名**（投票前），不会把投票后的结果再投一次（防止自我强化）。
- **同一帧里的两行不会合并到同一个 slot**：只和“之前帧”留下的 slot 匹配（同一张牌
  在相邻帧之间位置漂移很小；同帧相邻的两张牌中心可能只差 20~40px，不能互相串票）。
- 平票取 conf 总和更高者；再平票保留当前帧的牌名（不抖动）。
- 票数不足 ``min_obs`` 时完全直通（单帧结果原样保留）。
- 原单帧牌名保留在 ``row["tile_raw"]``，票数/份额写 ``row["vote_n"]`` /
  ``row["vote_share"]``，便于诊断与回归测试。
"""
from __future__ import annotations

import math
from typing import Any, MutableMapping, Optional, Sequence


class TileVoter:
    """跨帧牌名多数投票器（按位置维护 slot，窗口内累计票数）。

    用法::

        voter = TileVoter(window_s=1.1, match_px=45.0)
        # 每帧识别完、喂给牌桌记忆之前：
        voter.vote(t, res["table"])     # 原地改写 row["tile"]（票数足够时）
        voter.vote(t, res["hand"])

    跳转/回放切换时调用 ``reset()``，避免把上一段画面的票带到新画面。
    """

    def __init__(
        self,
        window_s: float = 1.1,
        match_px: float = 45.0,
        min_obs: int = 2,
        max_slots: int = 120,
    ) -> None:
        self.window_s = float(window_s)
        self.match_px = float(match_px)
        self.min_obs = max(1, int(min_obs))
        self.max_slots = int(max_slots)
        self._slots: list[dict[str, Any]] = []
        self._next_id = 1

    # ------------------------------------------------------------------ 基础
    def reset(self) -> None:
        """清空所有 slot（换画面/跳转/回放切回实时后调用）。"""
        self._slots = []
        self._next_id = 1

    def slot_count(self) -> int:
        return len(self._slots)

    def _prune(self, t: float) -> None:
        self._slots = [s for s in self._slots if (t - float(s["last_t"])) <= self.window_s]
        if len(self._slots) > self.max_slots:
            self._slots.sort(key=lambda s: float(s["last_t"]))
            self._slots = self._slots[-self.max_slots:]

    def _match_slot(self, cx: float, cy: float, t: float) -> Optional[dict[str, Any]]:
        """找中心距最近的 slot（同一时间戳已用过的 slot 不参与匹配）。

        用 ``seen_t``（上次计票的时间戳）而不是 ``last_t`` 判断：暂停时识别线程会补看
        t±0.35s 的画面（时间戳可能先 1.0 再 0.65 再 1.35），这种回看帧仍应并入同一个 slot；
        同一帧里的第二行（重复框/相邻牌）因为 ``seen_t == t`` 不会重复计票或串票。
        """
        best: Optional[dict[str, Any]] = None
        best_d = self.match_px + 1e-9
        for slot in self._slots:
            if float(slot.get("seen_t", slot["last_t"])) == t:
                continue   # 这一时间戳已经用过（同帧另一行 / 重复框）
            d = math.hypot(cx - float(slot["cx"]), cy - float(slot["cy"]))
            if d <= self.match_px and d < best_d:
                best, best_d = slot, d
        return best

    @staticmethod
    def majority(slot: dict[str, Any], fallback: str = "") -> tuple[str, int, float]:
        """slot 的当前多数票：(牌名, 票数, 份额)；没有票时返回 (fallback, 0, 0.0)。"""
        counts: dict[str, int] = slot.get("counts") or {}
        wsum: dict[str, float] = slot.get("wsum") or {}
        n = int(slot.get("n") or 0)
        if not counts or n <= 0:
            return fallback, 0, 0.0
        best_count = max(counts.values())
        tied = [tile for tile, k in counts.items() if k == best_count]
        if len(tied) == 1:
            chosen = tied[0]
        else:
            chosen = max(tied, key=lambda tile: (wsum.get(tile, 0.0), 1 if tile == fallback else 0))
        return chosen, int(best_count), round(best_count / n, 3)

    def slot_tile(self, slot_id: Optional[int], fallback: str = "") -> str:
        """按 slot id 取当前多数票牌名（评测/诊断用：结算后的牌名）。"""
        if slot_id is None:
            return fallback
        for slot in self._slots:
            if slot.get("id") == slot_id:
                return self.majority(slot, fallback)[0]
        return fallback

    # ------------------------------------------------------------------ 投票
    def vote(
        self, t: float, rows: Optional[Sequence[MutableMapping[str, Any]]],
    ) -> list[Optional[int]]:
        """记录这一帧的 ``rows``，并用窗口内多数票原地改写 ``row["tile"]``。

        ``rows`` 为 ``analyze_frame`` 的 table / hand 行（需带 ``box`` / ``tile`` / ``conf``）。
        返回与 ``rows`` 对齐的 slot id 列表（没有 box 的行给 ``None``）。
        """
        t = float(t)
        self._prune(t)
        ids: list[Optional[int]] = []
        for row in rows or ():
            box = row.get("box")
            if not box or len(box) < 4:
                ids.append(None)
                continue
            try:
                cx = (float(box[0]) + float(box[2])) / 2.0
                cy = (float(box[1]) + float(box[3])) / 2.0
            except (TypeError, ValueError):
                ids.append(None)
                continue
            raw_tile = str(row.get("tile") or "")
            try:
                conf = max(0.0, float(row.get("conf") or 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            slot = self._match_slot(cx, cy, t)
            if slot is None:
                slot = {
                    "id": self._next_id, "cx": cx, "cy": cy, "last_t": t, "seen_t": t,
                    "counts": {}, "wsum": {}, "n": 0,
                }
                self._next_id += 1
                self._slots.append(slot)
            else:
                slot["cx"], slot["cy"] = cx, cy
                slot["seen_t"] = t
                slot["last_t"] = max(float(slot.get("last_t", t)), t)
            ids.append(int(slot["id"]))
            if not raw_tile or raw_tile == "?":
                continue
            counts: dict[str, int] = slot["counts"]
            wsum: dict[str, float] = slot["wsum"]
            counts[raw_tile] = counts.get(raw_tile, 0) + 1
            wsum[raw_tile] = wsum.get(raw_tile, 0.0) + conf
            slot["n"] = int(slot.get("n", 0)) + 1

            n = int(slot["n"])
            row["vote_n"] = n
            if n < self.min_obs:
                continue
            chosen, best_count, share = self.majority(slot, raw_tile)
            row["vote_share"] = share
            if chosen and chosen != raw_tile:
                row["tile_raw"] = raw_tile
                row["tile"] = chosen
            elif "tile_raw" in row:
                row.pop("tile_raw", None)
        return ids
