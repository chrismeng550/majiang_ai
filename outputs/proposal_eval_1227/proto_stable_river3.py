# -*- coding: utf-8 -*-
"""StableRiverLedger 简洁版原型（V3）：
- 槽位身份（slot_id / 对外 disp_tid / 顺序）恒定，只在尾部追加；
- 位置 box 每帧取绑定活轨迹 tr.box（已被 TableMemory 镜头补偿），失联则按 motion 轻量随动；
- 牌名在活绑定期跟随 locked label（与 TableMemory 刷新一致），失联超时冻结；
- 只做 32px 极近去重，不做大范围空间吞并；接管仅在原轨迹彻底丢失且 ≤35px 时发生；
- 删除仅走：副露认领 / 用户 hidden / 上游 retracted。
"""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.dead_slots import _EMPTY_TILES, _MELD_ACTIONS
from mahjong.tm_geometry import warp_box


def _c(b):
    return (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5


def _dist(a, b):
    ax, ay = _c(a)
    bx, by = _c(b)
    return math.hypot(ax - bx, ay - by)


@dataclass
class _Slot:
    slot_id: int
    disp_tid: int
    active_tid: Optional[int]
    tids: set[int]
    seq: int
    first_t: float
    commit_t: float
    tile: str
    last_locked_tile: str
    box: list[float]
    last_obs_t: float
    user_locked: bool = False
    row_tpl: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Cand:
    tids: set[int] = field(default_factory=set)
    first_t: float = 0.0
    first_seen_t: float = 0.0
    last_seen_t: float = 0.0
    hits: int = 0
    tiles: deque = field(default_factory=lambda: deque(maxlen=6))
    last_row: dict[str, Any] = field(default_factory=dict)


@dataclass
class StableRiverV3:
    min_lock_age_s: float = 1.5
    min_hits: int = 2
    min_span_s: float = 0.3
    overflow_ttl_s: float = 8.0
    freeze_when_lost_s: float = 3.0     # 绑定轨迹超这么久未实测 → 冻结牌名
    dup_px: float = 32.0                # 与当前可见槽位中心距 ≤dup_px 视为同位置，不另开新槽
    handoff_px: float = 35.0            # 接管允许的最大中心距（px）
    handoff_lost_s: float = 4.0         # 接管要求原槽位最近观测距今秒数
    handoff_label_same: bool = True     # 接管是否要求牌名一致（降低吞并新牌风险）
    subtract_own_hand: bool = False

    _slots: list[_Slot] = field(default_factory=list)
    _by_tid: dict[int, _Slot] = field(default_factory=dict)
    _removed_tids: set[int] = field(default_factory=set)
    _cand: dict[int, _Cand] = field(default_factory=dict)
    _next_slot_id: int = 1

    def reset(self):
        self._slots.clear()
        self._by_tid.clear()
        self._removed_tids.clear()
        self._cand.clear()
        self._next_slot_id = 1

    def dead_rows(self):
        return [self._emit(s) for s in self._slots]

    def dead_tiles(self):
        return [s.tile for s in self._slots]

    @property
    def dead_count(self):
        return len(self._slots)

    def remove_track(self, track_id: int) -> bool:
        try:
            tid = int(track_id)
        except (TypeError, ValueError):
            return False
        self._removed_tids.add(tid)
        s = self._by_tid.get(tid)
        if s is not None:
            self._drop(s, tombstone=True)
        return True

    def _emit(self, s: _Slot) -> dict[str, Any]:
        r = dict(s.row_tpl)
        r.update({
            "track_id": s.disp_tid, "seq": s.seq, "tile": s.tile,
            "box": [round(float(v), 1) for v in s.box], "first_t": s.first_t,
            "dead": True, "locked": True, "settled": True,
            "confirmed": True, "tentative": False, "occluded": False,
            "meld": False, "meld_id": None, "claimed": False, "predeal": False,
            "slot_id": s.slot_id,
        })
        return r

    def _drop(self, s: _Slot, tombstone: bool) -> None:
        self._slots = [x for x in self._slots if x is not s]
        for tid in list(s.tids):
            if self._by_tid.get(tid) is s:
                self._by_tid.pop(tid, None)
            if tombstone:
                self._removed_tids.add(tid)

    def _limit(self, tile: str, copies, own_counts) -> int:
        total = 4
        if isinstance(copies, Mapping):
            try:
                total = int(copies.get(tile, 4))
            except (TypeError, ValueError):
                total = 4
        sub = int(own_counts.get(tile, 0)) if self.subtract_own_hand else 0
        return max(0, total - sub)

    @staticmethod
    def _eligible(r: Mapping[str, Any]) -> bool:
        if bool(r.get("tentative")) or r.get("confirmed") is False:
            return False
        if r.get("collision") or r.get("pending_association") or r.get("conflict"):
            return False
        if r.get("meld") or r.get("meld_id") is not None or r.get("claimed") or r.get("predeal"):
            return False
        if "locked" in r and not r.get("locked") and not r.get("user"):
            return False
        return True

    def _bind(self, s: _Slot, tid: int, make_active: bool = False) -> None:
        s.tids.add(tid)
        self._by_tid[tid] = s
        if make_active:
            s.active_tid = tid
        elif s.active_tid is None:
            s.active_tid = tid
        self._cand.pop(tid, None)

    def update(
        self,
        rows: Sequence[Mapping[str, Any]],
        t: float,
        turn: Optional[Mapping[str, Any]] = None,
        melds: Optional[Sequence[Mapping[str, Any]]] = None,
        removed_track_ids: Optional[Sequence[int]] = None,
        copies: Optional[Mapping[str, int]] = None,
        own_hand: Sequence[str] = (),
        motion: Any = None,
        live_tracks: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> list[dict[str, Any]]:
        now = float(t or 0.0)
        own_counts: dict[str, int] = {}
        for x in own_hand or ():
            if x:
                own_counts[str(x)] = own_counts.get(str(x), 0) + 1

        claim_tids: set[int] = set()
        for m in melds or ():
            if not isinstance(m, Mapping) or m.get("uncertain"):
                continue
            act = str(m.get("action") or "")
            if act and act not in _MELD_ACTIONS:
                continue
            for tid in (m.get("track_ids") or ()):
                try:
                    claim_tids.add(int(tid))
                except (TypeError, ValueError):
                    pass
            ft = m.get("from_track_id")
            if ft is not None:
                try:
                    claim_tids.add(int(ft))
                except (TypeError, ValueError):
                    pass
        for x in (removed_track_ids or ()):
            try:
                claim_tids.add(int(x))
            except (TypeError, ValueError):
                pass
        for tid in claim_tids:
            self._removed_tids.add(tid)
            self._cand.pop(tid, None)
            s = self._by_tid.get(tid)
            if s is not None:
                self._drop(s, tombstone=False)

        lt_by_tid: dict[int, Mapping[str, Any]] = {}
        for lt in (live_tracks or ()):
            tid = lt.get("track_id")
            if tid is not None:
                try:
                    lt_by_tid[int(tid)] = lt
                except (TypeError, ValueError):
                    pass

        def _usable(lt) -> bool:
            return lt is not None and not (lt.get("removed") or lt.get("hidden") or lt.get("claimed")) \
                and lt.get("meld_id") is None and bool(lt.get("box"))

        # 1) 槽位删除与状态同步
        for s in list(self._slots):
            hard_drop = False
            soft_drop = False
            for tid in sorted(s.tids):
                if tid in claim_tids:
                    hard_drop = True
                    self._removed_tids.add(tid)
                lt = lt_by_tid.get(tid)
                if lt is None:
                    continue
                if lt.get("hidden") or lt.get("claimed") or lt.get("meld_id") is not None:
                    hard_drop = True
                    self._removed_tids.add(tid)
                if lt.get("retracted"):
                    soft_drop = True
            if hard_drop:
                self._drop(s, tombstone=False)
                continue
            if soft_drop:
                self._drop(s, tombstone=False)
                continue

            pick_lt = lt_by_tid.get(s.active_tid) if s.active_tid is not None else None
            if not _usable(pick_lt):
                pick_lt = None
                for tid in sorted(s.tids):
                    cand_lt = lt_by_tid.get(tid)
                    if _usable(cand_lt):
                        pick_lt = cand_lt
                        s.active_tid = tid
                        break

            user_on_track = False
            if pick_lt is not None:
                s.box = [float(v) for v in pick_lt["box"]]
                misses = int(pick_lt.get("misses") or 0)
                if misses == 0:
                    s.last_obs_t = now
                user_on_track = bool(pick_lt.get("user") and pick_lt.get("tile"))
                locked_t = pick_lt.get("locked_tile")
                if user_on_track:
                    s.user_locked = True
                    s.tile = str(pick_lt["tile"])
                    s.last_locked_tile = str(pick_lt["tile"])
                elif not s.user_locked and locked_t and str(locked_t) not in _EMPTY_TILES:
                    if (now - s.last_obs_t) <= self.freeze_when_lost_s:
                        s.tile = str(locked_t)
                    s.last_locked_tile = str(locked_t)
                if not s.user_locked and (now - s.last_obs_t) > self.freeze_when_lost_s and s.last_locked_tile:
                    s.tile = s.last_locked_tile
            else:
                if s.last_locked_tile and (s.user_locked or (now - s.last_obs_t) > self.freeze_when_lost_s):
                    s.tile = s.last_locked_tile
                if s.box and motion is not None:
                    wb = warp_box(s.box, motion)
                    if wb is not None:
                        s.box = wb

        # 2) 候选处理
        present_tids = {
            tid for tid, lt in lt_by_tid.items()
            if int(lt.get("misses") or 0) == 0 and _usable(lt) and not lt.get("predeal")
        }
        counts: dict[str, int] = {}
        for s in self._slots:
            counts[s.tile] = counts.get(s.tile, 0) + 1

        for r in (rows or ()):
            if not isinstance(r, Mapping):
                continue
            tile = str(r.get("tile") or "")
            tid_r = r.get("track_id")
            try:
                tid = int(tid_r) if tid_r is not None else None
            except (TypeError, ValueError):
                tid = None

            if tid is not None and tid in self._removed_tids:
                continue
            if r.get("claimed"):
                if tid is not None:
                    self._removed_tids.add(tid)
                    s = self._by_tid.get(tid)
                    if s is not None:
                        self._drop(s, tombstone=True)
                continue

            ent = self._by_tid.get(tid) if tid is not None else None
            if ent is not None:
                lt = lt_by_tid.get(tid) if tid is not None else None
                if (lt is None or int(lt.get("misses") or 0) == 0) and r.get("box") and not ent.user_locked:
                    # 不覆盖健康 active 轨迹的主位置，除非该 tid 就是 active
                    if ent.active_tid == tid:
                        ent.box = [float(v) for v in r["box"]]
                        ent.last_obs_t = now
                continue

            if not tile or tile in _EMPTY_TILES or not self._eligible(r):
                continue
            box = r.get("box")
            if not box:
                continue

            # 与已在场（健康可见）的槽位极近重复：绑定为别名，不另开新槽
            dup_slot = None
            for s in self._slots:
                if s.box and s.active_tid in present_tids and _dist(box, s.box) <= self.dup_px:
                    dup_slot = s
                    break
            if dup_slot is not None:
                if tid is not None:
                    dup_slot.tids.add(tid)
                    self._by_tid[tid] = dup_slot
                continue

            # 累计候选证据
            cand = self._cand.get(tid) if tid is not None else None
            if cand is None:
                cand = _Cand(first_t=float(r.get("first_t") or now), first_seen_t=now, last_seen_t=now)
            cand.last_seen_t = now
            cand.last_row = dict(r)
            if tid is not None:
                cand.tids.add(tid)
                self._cand[tid] = cand
            cand.hits += 1
            cand.tiles.append(tile)

            ft = float(cand.last_row.get("first_t") or cand.first_t or now)
            age_ok = (now - ft) >= self.min_lock_age_s and (now - cand.first_seen_t) >= self.min_span_s
            hits_ok = cand.hits >= self.min_hits
            limit = self._limit(tile, copies, own_counts)
            under_limit = counts.get(tile, 0) < limit

            if age_ok and hits_ok:
                # 严格接管：原槽位所有绑定轨迹均不在场（或连续漏检）≥ handoff_lost_s，且中心距 ≤ handoff_px
                ho = self._find_handoff(box, tile, lt_by_tid, now)
                if ho is not None:
                    for bt in cand.tids:
                        self._bind(ho, bt, make_active=False)
                    if tid is not None:
                        self._bind(ho, tid, make_active=True)
                    ho.box = [float(v) for v in box]
                    ho.last_obs_t = now
                    # 接管后若新轨迹锁名与旧名不同，由活轨迹跟随逻辑下一帧统一更新
                    continue

                if under_limit:
                    votes = Counter(cand.tiles)
                    seq_tiles = list(cand.tiles)
                    frozen_tile = max(votes.keys(), key=lambda x: (votes[x], max(i for i, v in enumerate(seq_tiles) if v == x)))
                    disp_tid = int(min(cand.tids)) if cand.tids else (tid or 0)
                    s = _Slot(
                        slot_id=self._next_slot_id, disp_tid=disp_tid, active_tid=tid,
                        tids=set(cand.tids) | ({tid} if tid is not None else set()),
                        seq=int(r.get("seq") or self._next_slot_id),
                        first_t=float(cand.last_row.get("first_t") or ft), commit_t=now,
                        tile=frozen_tile, last_locked_tile=frozen_tile,
                        box=[float(v) for v in box], last_obs_t=now, row_tpl=dict(r),
                    )
                    self._next_slot_id += 1
                    self._slots.append(s)
                    for bt in s.tids:
                        self._by_tid[bt] = s
                        self._removed_tids.discard(bt)
                        self._cand.pop(bt, None)
                    counts[frozen_tile] = counts.get(frozen_tile, 0) + 1

        stale_tids = [k for k, c in self._cand.items() if now - c.last_seen_t > self.overflow_ttl_s]
        for k in stale_tids:
            self._cand.pop(k, None)

        return [self._emit(s) for s in self._slots]

    def _find_handoff(self, box, tile: str, lt_by_tid: Mapping[int, Mapping[str, Any]], now: float) -> Optional[_Slot]:
        cands: list[tuple[float, _Slot]] = []
        for s in self._slots:
            if not s.box or s.user_locked:
                continue
            # 任一绑定轨迹仍健康在场（未丢失到超时）→ 不接管
            any_alive = False
            for tid in s.tids:
                lt = lt_by_tid.get(tid)
                if lt is not None and not lt.get("removed") and not lt.get("hidden"):
                    if int(lt.get("misses") or 0) < 3:
                        any_alive = True
                        break
            if any_alive:
                continue
            if (now - s.last_obs_t) < self.handoff_lost_s:
                continue
            d = _dist(box, s.box)
            if d > self.handoff_px:
                continue
            if self.handoff_label_same and tile != s.tile:
                continue
            cands.append((d, s))
        if not cands:
            return None
        cands.sort(key=lambda x: x[0])
        if len(cands) >= 2 and cands[1][0] - cands[0][0] < 6.0:
            return None
        return cands[0][1]
