# -*- coding: utf-8 -*-
"""TrackRiverLedger 原型：以 TableMemory 轨迹生命周期为准的稳定有序牌河账本。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.table_regions import meld_zone_of_box


@dataclass
class _Entry:
    slot_id: int
    tid: int                 # 绑定的主 track_id（显示 track_id 恒为它，永不变）
    tids: set[int]           # 绑定过的所有轨迹 id
    seq: int
    first_t: float
    tile: str
    cand_label: str = ""
    cand_since_t: float = 0.0
    box: list[float] = field(default_factory=list)
    row_tpl: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrackRiverLedger:
    label_hold_s: float = 0.8        # 牌名变化需在轨迹上持续这么久才更新显示（防单帧刷新闪字）
    min_hits: int = 2                # TableMemory 轨迹最少观测次数
    min_age_s: float = 0.8           # 轨迹首见最小存活秒数（防一闪而过 FP）
    min_lock_age_s: float = 0.5      # 轨迹 label 锁定后的最短观察时间（可设 0）
    dedup_px: float = 30.0           # 与已入账活轨迹中心距去重（同 apply_fp_filter 尺度）
    gone_grace_s: float = 2.0        # 轨迹进 _gone(removed=True) 后的保留宽限（覆盖被短暂拿放/复活）
    max_misses_keep: Optional[int] = None  # 若设置，misses 超过此值也暂不显示（默认 None 不设，靠 45 帧 removed）
    exclude_meldzone: bool = True
    hand_band_y_ratio: float = 0.0   # >0 时中心 y/h 超过此比例的行不准入（如 0.66）

    _entries: list[_Entry] = field(default_factory=list)
    _by_tid: dict[int, _Entry] = field(default_factory=dict)
    _by_disp: dict[int, _Entry] = field(default_factory=dict)
    _removed_tids: set[int] = field(default_factory=set)
    _next_slot_id: int = 1

    def reset(self) -> None:
        self._entries.clear()
        self._by_tid.clear()
        self._by_disp.clear()
        self._removed_tids.clear()
        self._next_slot_id = 1

    def dead_rows(self) -> list[dict[str, Any]]:
        return [self._emit(e) for e in self._entries]

    def dead_tiles(self) -> list[str]:
        return [e.tile for e in self._entries]

    @property
    def dead_count(self) -> int:
        return len(self._entries)

    def remove_track(self, track_id: int) -> bool:
        try:
            tid = int(track_id)
        except (TypeError, ValueError):
            return False
        self._removed_tids.add(tid)
        e = self._by_tid.get(tid)
        if e is None:
            return False
        self._drop(e, tombstone=True)
        return True

    def _emit(self, e: _Entry) -> dict[str, Any]:
        r = dict(e.row_tpl)
        r.update({
            "track_id": e.tid, "seq": e.seq, "tile": e.tile,
            "box": [round(float(v), 1) for v in e.box], "first_t": e.first_t,
            "dead": True, "locked": True, "settled": True,
            "confirmed": True, "tentative": False, "occluded": False,
            "meld": False, "meld_id": None, "claimed": False, "predeal": False,
            "slot_id": e.slot_id,
        })
        return r

    def _drop(self, e: _Entry, tombstone: bool) -> None:
        self._entries = [x for x in self._entries if x is not e]
        for tid in list(e.tids):
            if self._by_tid.get(tid) is e:
                self._by_tid.pop(tid, None)
            if tombstone:
                self._removed_tids.add(tid)

    def _in_zone_ok(self, r: Mapping[str, Any], fw: float, fh: float) -> bool:
        b = r.get("box")
        if not b or len(b) < 4:
            return False
        if self.exclude_meldzone and meld_zone_of_box(b, int(fw), int(fh)):
            return False
        if self.hand_band_y_ratio > 0.0 and ((float(b[1]) + float(b[3])) * 0.5 / fh) >= self.hand_band_y_ratio:
            return False
        return True

    def update(
        self,
        t: float,
        tracks: Sequence[Mapping[str, Any]],
        *,
        motion: Any = None,
        copies: Optional[Mapping[str, int]] = None,
        removed_track_ids: Optional[Sequence[int]] = None,
        frame_wh: Sequence[int] = (1920, 1080),
    ) -> list[dict[str, Any]]:
        now = float(t or 0.0)
        fw, fh = float(frame_wh[0]), float(frame_wh[1])
        tmap: dict[int, Mapping[str, Any]] = {}
        for tr in tracks or ():
            try:
                tmap[int(tr["track_id"])] = tr
            except (KeyError, TypeError, ValueError):
                continue

        for x in (removed_track_ids or ()):
            try:
                tid = int(x)
            except (TypeError, ValueError):
                continue
            self._removed_tids.add(tid)
            e = self._by_tid.get(tid)
            if e is not None:
                self._drop(e, tombstone=True)

        # 1) 更新现有 entries（按 slot_id 固定顺序）
        for e in list(self._entries):
            # 找到该 entry 名下最合适的当前轨迹：优先 e.tid 在 _tracks 里；其次任一绑定 tid 在 _tracks 且未 removed
            bound_rows = [(tid, tmap[tid]) for tid in sorted(e.tids) if tid in tmap]
            alive_rows = [(tid, r) for tid, r in bound_rows if not r.get("removed")]
            # 生命周期硬移除
            user_hidden = any(r.get("hidden") for _, r in alive_rows)
            claimed_or_meld = any((r.get("claimed") or r.get("meld_id") is not None) for _, r in alive_rows)
            retracted_any = any(r.get("retracted") for _, r in bound_rows if not r.get("user"))
            if user_hidden or claimed_or_meld:
                self._drop(e, tombstone=True)
                continue
            if retracted_any and e.tid not in tmap:
                self._drop(e, tombstone=False)
                continue

            # 检查 gone_grace：所有绑定 tid 均不在 tmap（已 _gone）且超时未重现 → 移除
            if not alive_rows:
                # 是否曾进入 _gone（即 TableMemory 判离场）？用 last_in_gone 时间跟踪
                last_gone = getattr(e, "last_gone_t", None)
                if last_gone is None:
                    e.last_gone_t = now  # type: ignore[attr-defined]
                    last_gone = now
                if now - float(last_gone) > self.gone_grace_s:
                    # 不拉黑所有 tids（允许未来新轨迹作为新牌入帐，但原 tid 不再复活成新 entry）
                    self._drop(e, tombstone=False)
                    self._removed_tids.add(e.tid)
                continue
            else:
                e.last_gone_t = None  # type: ignore[attr-defined]

            # 选当前主轨迹：优先 e.tid 存活，其次最近观测到的存活轨迹
            pick_tid, pick = (e.tid, tmap[e.tid]) if (e.tid in tmap and not tmap[e.tid].get("removed")) else alive_rows[0]
            # 用户纠错立即生效
            if pick.get("user") and pick.get("locked_tile"):
                e.tile = str(pick["locked_tile"])
                e.cand_label = e.tile
            else:
                cur_lbl = str(pick.get("locked_tile") or "") or e.tile
                if cur_lbl and cur_lbl != e.tile:
                    if cur_lbl != e.cand_label:
                        e.cand_label = cur_lbl
                        e.cand_since_t = now
                    elif now - e.cand_since_t >= self.label_hold_s:
                        e.tile = cur_lbl
                else:
                    e.cand_label = e.tile
            if pick.get("box"):
                e.box = [float(v) for v in pick["box"]]
            e.tid_for_pos = pick_tid  # type: ignore[attr-defined]

        # 2) 新轨迹准入（按轨迹 seq / first_t 排序后逐个尝试尾部追加）
        candidates = []
        for tid, r in tmap.items():
            if tid in self._by_tid or tid in self._removed_tids:
                continue
            if r.get("removed") or r.get("hidden") or r.get("retracted"):
                continue
            if r.get("claimed") or r.get("meld_id") is not None:
                continue
            if r.get("tentative") or not r.get("confirmed") or r.get("predeal"):
                continue
            if r.get("collision") or r.get("pending_association"):
                continue
            lbl = str(r.get("locked_tile") or "")
            if not lbl or lbl in ("", "?", None):
                continue
            if int(r.get("hits") or 0) < self.min_hits:
                continue
            if (now - float(r.get("first_t") or now)) < self.min_age_s:
                continue
            # 轨迹当前位置须在正常河区域（非副露带/手牌带）且当前可见或近窗见过
            if int(r.get("misses") or 0) > 4:
                continue
            if not self._in_zone_ok(r, fw, fh):
                continue
            candidates.append((float(r.get("first_t") or now), int(r.get("seq") or tid), tid, r))
        candidates.sort(key=lambda x: (x[0], x[1]))

        counts: dict[str, int] = {}
        for e in self._entries:
            counts[e.tile] = counts.get(e.tile, 0) + 1

        # 当前已入账 entry 的位置列表（用于极近去重）
        slot_boxes = [e.box for e in self._entries if e.box]

        for _, _, tid, r in candidates:
            lbl = str(r["locked_tile"])
            limit = 4
            if isinstance(copies, Mapping):
                try:
                    limit = int(copies.get(lbl, 4))
                except (TypeError, ValueError):
                    limit = 4
            if counts.get(lbl, 0) >= limit:
                continue  # 4 张上限：本次不入帐，后续帧有余量自然可入
            b = r.get("box")
            if b and any(_dist_px(b, sb) <= self.dedup_px for sb in slot_boxes):
                continue
            e = _Entry(
                slot_id=self._next_slot_id, tid=tid, tids={tid},
                seq=int(r.get("seq") or tid), first_t=float(r.get("first_t") or now),
                tile=lbl, cand_label=lbl, cand_since_t=now,
                box=[float(v) for v in b] if b else [], row_tpl=dict(r),
            )
            e.last_gone_t = None  # type: ignore[attr-defined]
            self._next_slot_id += 1
            self._entries.append(e)
            self._by_tid[tid] = e
            slot_boxes.append(e.box)
            counts[lbl] = counts.get(lbl, 0) + 1

        return [self._emit(e) for e in self._entries]


def _dist_px(a, b):
    ax = (float(a[0]) + float(a[2])) * 0.5
    ay = (float(a[1]) + float(a[3])) * 0.5
    bx = (float(b[0]) + float(b[2])) * 0.5
    by = (float(b[1]) + float(b[3])) * 0.5
    return math.hypot(ax - bx, ay - by)
