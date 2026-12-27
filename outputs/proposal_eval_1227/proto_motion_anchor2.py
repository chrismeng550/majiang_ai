# -*- coding: utf-8 -*-
"""MotionAnchorRiver V2：生命周期死亡立即摘除 + 仅存活轨迹过滤遮挡给桥接 + 只跟锁定牌名 + 顺序恒定。"""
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
    deadish: bool = False
    row_tpl: dict[str, Any] = field(default_factory=dict)


@dataclass
class MotionAnchorRiverV2:
    exit_grace_s: float = 1.2
    match_px: float = 40.0
    only_locked_label: bool = True     # 只跟随 locked=True 的输入行牌名更新显示（未锁名不改字）
    follow_live_box_when_held: bool = True  # 桥接期间若绑定轨迹在 TableMemory 有框，跟随其位置

    _entries: list[_MEntry] = field(default_factory=list)
    _next_slot_id: int = 1

    def reset(self):
        self._entries.clear()
        self._next_slot_id = 1

    def dead_rows(self):
        return [self._emit(e) for e in self._entries]

    def dead_tiles(self):
        return [e.tile for e in self._entries]

    @property
    def dead_count(self):
        return len(self._entries)

    def _emit(self, e: _MEntry):
        r = dict(e.row_tpl)
        r.update({
            "track_id": e.disp_tid, "tile": e.tile,
            "box": [round(float(v), 1) for v in e.box], "first_t": e.first_t,
        })
        return r

    def _entry_dead(self, e: _MEntry, lt_by_tid: Mapping[int, Mapping[str, Any]]) -> bool:
        lt = lt_by_tid.get(int(e.last_tid)) if e.last_tid is not None else None
        if lt is None:
            return False
        if lt.get("hidden") or lt.get("retracted") or lt.get("claimed") or lt.get("meld_id") is not None:
            return True
        if lt.get("removed"):
            return True
        return False

    def update(
        self,
        rows: Sequence[Mapping[str, Any]],
        t: float,
        *,
        motion: Any = None,
        copies: Optional[Mapping[str, int]] = None,
        live_tracks: Optional[Sequence[Mapping[str, Any]]] = None,
        **_unused: Any,
    ) -> list[dict[str, Any]]:
        now = float(t)
        lt_by_tid: dict[int, Mapping[str, Any]] = {}
        for lt in (live_tracks or ()):
            tid = lt.get("track_id")
            if tid is not None:
                try:
                    lt_by_tid[int(tid)] = lt
                except (TypeError, ValueError):
                    pass

        row_list = [
            r for r in (rows or ())
            if isinstance(r, Mapping) and str(r.get("tile") or "") not in ("", "?", None)
            and not r.get("meld") and not r.get("predeal") and not r.get("claimed")
        ]

        # 0) 生命周期已终结的槽位立即摘除（不吃 grace）
        self._entries = [e for e in self._entries if not self._entry_dead(e, lt_by_tid)]

        # 1) motion 外推预测位置
        pred_boxes = []
        for e in self._entries:
            b = list(e.box)
            if motion is not None and b:
                wb = warp_box(b, motion)
                if wb is not None:
                    b = wb
            pred_boxes.append(b)

        # 2) pass A: track_id 一致优先配对
        used_e: set[int] = set()
        matched_rows: dict[int, int] = {}   # row index -> entry index
        for ri, r in enumerate(row_list):
            tid = r.get("track_id")
            for ei, e in enumerate(self._entries):
                if ei in used_e or tid is None or e.last_tid is None:
                    continue
                if int(tid) == int(e.last_tid):
                    pb = pred_boxes[ei]
                    rc, ec = _c(r["box"]), _c(pb)
                    if not pb or math.hypot(rc[0] - ec[0], rc[1] - ec[1]) <= 130.0:
                        used_e.add(ei)
                        matched_rows[ri] = ei
                        break

        # pass B: 剩余按 motion 预测位置中心距 <= match_px 贪心配对
        rem_pairs = []
        for ri, r in enumerate(row_list):
            if ri in matched_rows:
                continue
            rcx, rcy = _c(r["box"])
            for ei, e in enumerate(self._entries):
                if ei in used_e:
                    continue
                ppx, ppy = _c(pred_boxes[ei])
                d = math.hypot(rcx - ppx, rcy - ppy)
                if d <= self.match_px:
                    rem_pairs.append((d, ri, ei))
        rem_pairs.sort(key=lambda x: x[0])
        used_r = set(matched_rows.keys())
        for d, ri, ei in rem_pairs:
            if ri in used_r or ei in used_e:
                continue
            used_r.add(ri)
            used_e.add(ei)
            matched_rows[ri] = ei

        # 应用匹配结果到 entry
        for ri, ei in matched_rows.items():
            r = row_list[ri]
            e = self._entries[ei]
            e.last_tid = int(r["track_id"]) if r.get("track_id") is not None else e.last_tid
            e.box = [float(v) for v in r["box"]]
            if (not self.only_locked_label) or r.get("locked") or r.get("user") or not e.tile:
                e.tile = str(r["tile"])
            e.last_seen_t = now
            e.row_tpl = dict(r)

        # 3) 未匹配但仍在桥接期的槽位：位置轻随动（已在 pred_boxes）或跟活轨迹框
        kept_entries = []
        for ei, e in enumerate(self._entries):
            if now - e.last_seen_t > self.exit_grace_s:
                continue
            if not any(ei == v for v in matched_rows.values()):
                e.box = pred_boxes[ei] if pred_boxes[ei] else e.box
                if self.follow_live_box_when_held and e.last_tid in lt_by_tid:
                    lt = lt_by_tid[e.last_tid]
                    if not lt.get("removed") and not lt.get("hidden") and lt.get("box"):
                        lt_miss = int(lt.get("misses") or 0)
                        if lt_miss <= 2:
                            e.box = [float(v) for v in lt["box"]]
            kept_entries.append(e)
        self._entries = kept_entries

        # 4) 组装输出：已存槽位按原顺序，新槽位只加尾部，4 张上限保护
        result: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        matched_e_set = set(matched_rows.values())
        for e in self._entries:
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

        for ri, r in enumerate(row_list):
            if ri in matched_rows:
                continue
            tid = r.get("track_id")
            if tid is not None and any(e.disp_tid == int(tid) for e in self._entries):
                continue
            tile = str(r["tile"])
            lim = 4
            if isinstance(copies, Mapping):
                try:
                    lim = int(copies.get(tile, 4))
                except (TypeError, ValueError):
                    lim = 4
            if counts.get(tile, 0) >= lim:
                continue
            # 只准入非 tentative 或未锁但够稳的行（_hist_out 上游已确认/过滤）
            e = _MEntry(
                slot_id=self._next_slot_id, disp_tid=int(tid) if tid is not None else self._next_slot_id + 100000,
                last_tid=int(tid) if tid is not None else None,
                tile=tile, box=[float(v) for v in r["box"]],
                last_seen_t=now, first_t=float(r.get("first_t") or now), row_tpl=dict(r),
            )
            self._next_slot_id += 1
            self._entries.append(e)
            counts[tile] = counts.get(tile, 0) + 1
            result.append(self._emit(e))

        return result
