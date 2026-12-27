# -*- coding: utf-8 -*-
"""MotionAnchorRiver 原型：运动锚定位置槽位 + 跟随观测 + 固定槽位顺序 + 超时桥接摘除。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.tm_geometry import warp_box


def _c(b):
    return (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5


@dataclass
class _MEntry:
    slot_id: int
    disp_tid: int
    last_tid: Optional[int]
    tile: str
    box: list[float]
    last_seen_t: float
    first_t: float
    row_tpl: dict[str, Any] = field(default_factory=dict)


@dataclass
class MotionAnchorRiver:
    exit_grace_s: float = 2.0       # 从 _hist_out 消失后最多保留多少秒（桥接遮挡/过滤波动）
    match_px: float = 40.0          # 未匹配 track_id 时按 motion 补偿后中心距匹配阈值（px）
    margin_iou: bool = False
    enabled: bool = True

    _entries: list[_MEntry] = field(default_factory=list)
    _next_slot_id: int = 1

    def reset(self):
        self._entries.clear()
        self._next_slot_id = 1

    @property
    def dead_count(self):
        return len(self._entries)

    def dead_tiles(self):
        return [e.tile for e in self._entries]

    def dead_rows(self):
        return [self._emit(e) for e in self._entries]

    def _emit(self, e: _MEntry):
        r = dict(e.row_tpl)
        r.update({
            "track_id": e.disp_tid,
            "tile": e.tile,
            "box": [round(float(v), 1) for v in e.box],
            "first_t": e.first_t,
        })
        return r

    def update(
        self,
        rows: Sequence[Mapping[str, Any]],
        t: float,
        *,
        motion: Any = None,
        copies: Optional[Mapping[str, int]] = None,
        **_unused: Any,
    ) -> list[dict[str, Any]]:
        if not self.enabled:
            return [dict(r) for r in (rows or ())]
        now = float(t)
        row_list = [
            r for r in (rows or ())
            if isinstance(r, Mapping) and str(r.get("tile") or "") not in ("", "?", None)
            and not r.get("meld") and not r.get("predeal") and not r.get("claimed")
        ]

        # 1) 所有槽位先按本帧 motion 外推预测位置（单帧位移，误差极小）
        pred_boxes = []
        for e in self._entries:
            b = list(e.box)
            if motion is not None and b:
                wb = warp_box(b, motion)
                if wb is not None:
                    b = wb
            pred_boxes.append(b)

        # 2) 匹配：先 tid 精确匹配，再 motion 补偿中心距匹配（一对一贪心，高分/近距离优先）
        used_e: set[int] = set()
        matched_rows: dict[int, tuple[int, _MEntry]] = {}  # id(r) -> (row_idx, entry)

        # pass A: last_tid 相同且中心距不太离谱（< 120px 防轨迹换身份到远处）优先
        for ri, r in enumerate(row_list):
            tid = r.get("track_id")
            for ei, e in enumerate(self._entries):
                if ei in used_e:
                    continue
                if tid is not None and e.last_tid is not None and int(tid) == int(e.last_tid):
                    pb = pred_boxes[ei]
                    rc, ec = _c(r["box"]), _c(pb)
                    if math.hypot(rc[0] - ec[0], rc[1] - ec[1]) <= 130.0 or not pb:
                        used_e.add(ei)
                        matched_rows[id(r)] = (ri, e)
                        e.box = [float(v) for v in r["box"]]
                        e.tile = str(r["tile"])
                        e.last_seen_t = now
                        e.row_tpl = dict(r)
                        break

        # pass B: 剩余行按最近 motion 预测中心距配对（<= match_px）
        rem_pairs = []
        for ri, r in enumerate(row_list):
            if id(r) in matched_rows:
                continue
            rcx, rcy = _c(r["box"])
            for ei, e in enumerate(self._entries):
                if ei in used_e:
                    continue
                pb = pred_boxes[ei]
                ppx, ppy = _c(pb)
                d = math.hypot(rcx - ppx, rcy - ppy)
                if d <= self.match_px:
                    rem_pairs.append((d, ri, ei))
        rem_pairs.sort(key=lambda x: x[0])
        used_r: set[int] = set()
        for d, ri, ei in rem_pairs:
            if ri in used_r or ei in used_e:
                continue
            r = row_list[ri]
            e = self._entries[ei]
            used_r.add(ri)
            used_e.add(ei)
            matched_rows[id(r)] = (ri, e)
            e.last_tid = r.get("track_id") if r.get("track_id") is not None else e.last_tid
            e.box = [float(v) for v in r["box"]]
            e.tile = str(r["tile"])
            e.last_seen_t = now
            e.row_tpl = dict(r)
            # 如果同牌名且在匹配时，保留原槽位不变

        # 3) 超时未重现的槽位移除
        self._entries = [e for e in self._entries if now - e.last_seen_t <= self.exit_grace_s]

        # 4) 未匹配的新行 → 纯尾部追加（顺序永不插中间）
        out_existing_ids = {e.slot_id for e in self._entries}
        # 保序：self._entries 保持原有相对顺序（移除只删元素不重排，天然保持原顺序）
        ordered_entries = self._entries

        # 应用 4 张软约束：输出总数按 (先老槽位后新行) 限制 ≤ copies（仅显示层截断，不破坏槽位顺序）
        result: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for e in ordered_entries:
            tile = e.tile
            lim = 4
            if isinstance(copies, Mapping):
                try:
                    lim = int(copies.get(tile, 4))
                except (TypeError, ValueError):
                    lim = 4
            if counts.get(tile, 0) >= lim:
                continue
            counts[tile] = counts.get(tile, 0) + 1
            result.append(self._emit(e))

        # 未匹配输入行：追加为新槽位（去重靠与已输出行的位置已在上游 apply_fp_filter 30px 去重过）
        new_entries: list[_MEntry] = []
        for ri, r in enumerate(row_list):
            if id(r) in matched_rows:
                continue
            tid = r.get("track_id")
            # 若新行 track_id 已出现在现有 entries 的 disp_tid/last_tid 里，不重复开槽
            if tid is not None and any(e.disp_tid == int(tid) for e in ordered_entries):
                continue
            e = _MEntry(
                slot_id=self._next_slot_id, disp_tid=int(tid) if tid is not None else self._next_slot_id + 100000,
                last_tid=int(tid) if tid is not None else None,
                tile=str(r["tile"]), box=[float(v) for v in r["box"]],
                last_seen_t=now, first_t=float(r.get("first_t") or now), row_tpl=dict(r),
            )
            self._next_slot_id += 1
            new_entries.append(e)

        for e in new_entries:
            tile = e.tile
            lim = 4
            if isinstance(copies, Mapping):
                try:
                    lim = int(copies.get(tile, 4))
                except (TypeError, ValueError):
                    lim = 4
            if counts.get(tile, 0) >= lim:
                # 超上限不输出也不入 _entries（下次名额空出再作为新行进入）
                continue
            self._entries.append(e)
            counts[tile] = counts.get(tile, 0) + 1
            result.append(self._emit(e))

        return result
