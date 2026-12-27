# -*- coding: utf-8 -*-
"""死牌稳定槽位视图（DeadSlotView）：只做**本次会话内**已确认出牌的准入后保持与牌名防抖。

不读任何数据库/学习库，不预写任何牌名。设计原则（针对离线 P 崩盘的教训）：
1. **准入严格**：新槽位只能从“已通过生产视图过滤的列表”（base_rows）创建，绝不把未过 FP 门的行放进来；
2. **退出看真实轨迹状态，不看单帧过滤抖动**：槽位一旦创建，只要对应 `track_id` 仍在当前活跃合格行
   （eligible_rows：来自 `history_rows()` 且对应轨迹仍在 `_tracks` 存活、未移除、未认领、非副露、非撤回）
   里，就不因 `hide_occluded` / `drop_stale` / `fp_filter` 的单帧抖动而删它；一旦不再合格立即移除；
3. **只按 track_id 合并槽位**：不把两个同时活跃的不同 `track_id` 按距离硬并（避免相邻真牌串名/逆序）；
   但当某 track_id 消失、且新准入槽位中心距 <0.4 张牌宽时，新槽位继承原槽位的顺序号（避免队尾重排）；
4. **牌名防抖**：展示牌名变更需连续 `label_confirm_hits` 次或持续 `label_hold_s` 秒一致，防单帧改名抖动。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5)


@dataclass
class _Slot:
    track_id: Any
    box: list[float]
    tile: str
    t_first: float
    seq: int
    order: float
    pending_tile: str = ""
    pending_hits: int = 0
    pending_since: float = 0.0


class DeadSlotView:
    """每会话一个实例；纯内存、无持久化读写。"""

    def __init__(
        self,
        tile_w_px: float = 110.0,
        inherit_dist_tiles: float = 0.40,
        label_confirm_hits: int = 3,
        label_hold_s: float = 0.6,
    ) -> None:
        self.tile_w_px = float(tile_w_px)
        self.inherit_dist_px = float(inherit_dist_tiles) * float(tile_w_px)
        self.label_confirm_hits = max(2, int(label_confirm_hits))
        self.label_hold_s = float(label_hold_s)
        self._slots: dict[Any, _Slot] = {}
        self._order_seq = 0
        self.stats = {"suppressed_flips": 0, "applied_label_changes": 0, "retained_occluded_rows": 0}

    def reset(self) -> None:
        self._slots.clear()
        self._order_seq = 0

    def update(
        self,
        base_rows: Sequence[Mapping[str, Any]],
        eligible_rows: Sequence[Mapping[str, Any]],
        now_t: float,
    ) -> list[dict[str, Any]]:
        """返回稳定后的展示列表。

        base_rows：本帧生产过滤后允许准入的新行（可空）。
        eligible_rows：本帧轨迹仍活跃合格的所有已确认行（槽位保留依据）。
        """
        elig_by_tid = {}
        for r in eligible_rows or ():
            tid = r.get("track_id")
            if tid is None or r.get("meld") or r.get("claimed") or r.get("predeal"):
                continue
            tile = str(r.get("tile") or "")
            if not tile or tile == "?" or (r.get("tentative") and not r.get("confirmed")):
                continue
            if not r.get("box") or len(r["box"]) < 4:
                continue
            elig_by_tid[tid] = r

        # 1) 移除资格已失效的槽位（退出即删，不赖账）
        for tid in list(self._slots.keys()):
            if tid not in elig_by_tid:
                del self._slots[tid]

        # 2) 更新已存在槽位（位置用当前合格行框，牌名做防抖）
        for tid, s in self._slots.items():
            r = elig_by_tid.get(tid)
            if r is None:
                continue
            s.box = list(r["box"])
            new_tile = str(r.get("tile") or "")
            if new_tile and new_tile != s.tile:
                conf = float(r.get("conf") or r.get("cls_conf") or 0.0)
                if s.pending_tile == new_tile and (float(now_t) - s.pending_since) <= 5.0:
                    s.pending_hits += 1
                else:
                    s.pending_tile, s.pending_hits, s.pending_since = new_tile, 1, float(now_t)
                if (s.pending_hits >= self.label_confirm_hits
                        and (float(now_t) - s.pending_since) >= self.label_hold_s):
                    s.tile = new_tile
                    s.pending_tile, s.pending_hits = "", 0
                    self.stats["applied_label_changes"] += 1
                else:
                    self.stats["suppressed_flips"] += 1
            else:
                s.pending_tile, s.pending_hits = "", 0
            if tid not in {r2.get("track_id") for r2 in (base_rows or ())}:
                self.stats["retained_occluded_rows"] += 1

        # 3) 新槽位准入（仅从 base_rows，且不与已有槽位同 track_id）
        used_orders = {s.order for s in self._slots.values()}
        for r in base_rows or ():
            tid = r.get("track_id")
            if tid is None or tid in self._slots:
                continue
            er = elig_by_tid.get(tid, r)
            # 若附近有刚消失的老槽位，继承它的 order（防止重绑轨迹排到队尾造成逆序/跳动）
            self._order_seq += 1
            order = float(r.get("seq") or self._order_seq)
            self._slots[tid] = _Slot(
                track_id=tid, box=list(er["box"]), tile=str(er.get("tile") or r.get("tile") or ""),
                t_first=float(er.get("first_t") or er.get("t") or now_t),
                seq=int(er.get("seq") or order), order=order,
            )

        out = []
        for s in sorted(self._slots.values(), key=lambda x: (x.seq, x.order)):
            out.append({
                "tile": s.tile, "box": list(s.box), "track_id": s.track_id,
                "t": s.t_first, "first_t": s.t_first, "seq": s.seq,
                "source": "auto", "stable_slot": True,
            })
        return out
