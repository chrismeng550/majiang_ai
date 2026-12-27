# -*- coding: utf-8 -*-
"""StableRiverLedger V2 原型：顺序/槽位身份恒定 + 位置活缓存 + 活时跟锁定牌名/丢失后冻名 + 槽位位置归一。"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.dead_slots import _EMPTY_TILES, _MELD_ACTIONS
from mahjong.tm_geometry import tile_distance, warp_box


@dataclass
class _Slot:
    slot_id: int
    disp_tid: int          # 对外不可变 track_id（前端 DOM key / 新增识别 key）
    active_tid: Optional[int]
    tids: set[int]
    seq: int
    first_t: float
    commit_t: float
    tile: str              # 当前对外牌名（活绑定期随锁定 label，失联后冻结）
    last_locked_tile: str
    box: list[float]
    last_obs_t: float      # 最近一次绑定轨迹直接实测(misses==0)的时刻
    ever_lost: bool = False
    row_tpl: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Cand:
    tids: set[int]
    seq: int
    first_t: float
    first_seen_t: float
    last_seen_t: float
    hits: int = 0
    tiles: deque = field(default_factory=lambda: deque(maxlen=6))
    last_row: dict[str, Any] = field(default_factory=dict)


@dataclass
class StableRiverLedger:
    min_lock_age_s: float = 1.5
    min_hits: int = 2
    min_span_s: float = 0.3
    overflow_ttl_s: float = 8.0
    handoff_after_s: float = 2.0       # 距原槽位最近一次直接实测超过此秒数才允许新轨迹接管位置
    handoff_dist: float = 0.60         # 接管位置中心距上限（牌宽倍数）
    slot_merge_dist: float = 0.50      # 槽位位置归一中心距上限（牌宽倍数，叠放上下张实测约 0.8）
    slot_merge_tight: float = 0.30     # 即使双方都活，极近（<0.3 牌宽）也归一
    near_slot_dist: float = 0.55       # 入新槽前与已有在场槽位的排斥半径
    subtract_own_hand: bool = False
    freeze_when_lost_s: float = 3.0    # 绑定轨迹超过这么久未直接实测 → 冻结牌名（防邻居污染）
    _slots: list[_Slot] = field(default_factory=list)
    _by_tid: dict[int, _Slot] = field(default_factory=dict)
    _removed_tids: set[int] = field(default_factory=set)
    _cand: dict[int, _Cand] = field(default_factory=dict)
    _next_slot_id: int = 1

    def reset(self) -> None:
        self._slots.clear()
        self._by_tid.clear()
        self._removed_tids.clear()
        self._cand.clear()
        self._next_slot_id = 1

    def dead_rows(self) -> list[dict[str, Any]]:
        return [self._emit_row(s) for s in self._slots]

    def dead_tiles(self) -> list[str]:
        return [s.tile for s in self._slots]

    @property
    def dead_count(self) -> int:
        return len(self._slots)

    def _emit_row(self, s: _Slot) -> dict[str, Any]:
        r = dict(s.row_tpl)
        r.update({
            "track_id": s.disp_tid,
            "seq": s.seq,
            "tile": s.tile,
            "box": list(s.box),
            "first_t": s.first_t,
            "dead": True, "locked": True, "settled": True,
            "confirmed": True, "tentative": False, "occluded": False,
            "meld": False, "meld_id": None, "claimed": False, "predeal": False,
            "slot_id": s.slot_id,
        })
        return r

    def _drop_slot(self, s: _Slot, tombstone: bool, tombstone_all: bool = False) -> None:
        self._slots = [x for x in self._slots if x is not s]
        for tid in list(s.tids):
            if self._by_tid.get(tid) is s:
                self._by_tid.pop(tid, None)
            if tombstone_all or (tombstone and tid == s.disp_tid):
                self._removed_tids.add(tid)
            elif tombstone:
                # 槽位删除只拉黑其原始 disp_tid（以及仍在场的旧指针由调用方决定），避免误伤未来重用位置的新轨迹
                pass

    def remove_track(self, track_id: int) -> bool:
        try:
            tid = int(track_id)
        except (TypeError, ValueError):
            return False
        self._removed_tids.add(tid)
        s = self._by_tid.get(tid)
        if s is None:
            return False
        for bt in list(s.tids):
            self._removed_tids.add(bt)
        self._drop_slot(s, tombstone=True, tombstone_all=True)
        return True

    def _limit(self, tile: str, copies: Optional[Mapping[str, int]], own_counts: Mapping[str, int]) -> int:
        total = 4
        if isinstance(copies, Mapping):
            try:
                total = int(copies.get(tile, 4))
            except (TypeError, ValueError):
                total = 4
        sub = int(own_counts.get(tile, 0)) if self.subtract_own_hand else 0
        return max(0, total - sub)

    def _eligible(self, r: Mapping[str, Any]) -> bool:
        if bool(r.get("tentative")) or r.get("confirmed") is False:
            return False
        if r.get("collision") or r.get("pending_association") or r.get("conflict"):
            return False
        if r.get("meld") or r.get("meld_id") is not None or r.get("claimed") or r.get("predeal"):
            return False
        if "locked" in r and not r.get("locked") and not r.get("user"):
            return False
        return True

    def _bind(self, s: _Slot, new_tid: int, make_active: bool = False) -> None:
        s.tids.add(new_tid)
        self._by_tid[new_tid] = s
        if make_active or s.active_tid is None:
            s.active_tid = new_tid
        self._cand.pop(new_tid, None)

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
        for _t in own_hand or ():
            if _t:
                own_counts[str(_t)] = own_counts.get(str(_t), 0) + 1

        # 1) 显式副露认领 / 移除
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
                self._drop_slot(s, tombstone=True, tombstone_all=False)
                self._removed_tids.add(tid)

        lt_by_tid: dict[int, Mapping[str, Any]] = {}
        if live_tracks is not None:
            for lt in live_tracks:
                tid = lt.get("track_id")
                if tid is None:
                    continue
                try:
                    lt_by_tid[int(tid)] = lt
                except (TypeError, ValueError):
                    pass

        # 2) 生命周期删除（只认 hidden / claimed / meld_id；retracted 也清）与位置/牌名更新
        for s in list(self._slots):
            hard_drop = False
            soft_drop = False
            for tid in sorted(s.tids):
                if tid in claim_tids:
                    hard_drop = True
                    self._removed_tids.add(tid)
                    continue
                lt = lt_by_tid.get(tid)
                if lt is None:
                    continue
                if lt.get("hidden") or lt.get("claimed") or lt.get("meld_id") is not None:
                    hard_drop = True
                    self._removed_tids.add(tid)
                if lt.get("retracted"):
                    soft_drop = True
            if hard_drop:
                self._drop_slot(s, tombstone=True, tombstone_all=False)
                continue
            if soft_drop:
                for tid in list(s.tids):
                    if self._by_tid.get(tid) is s:
                        self._by_tid.pop(tid, None)
                self._slots = [x for x in self._slots if x is not s]
                continue

            # 选位置源：active_tid 健康（未 removed/hidden/claimed/meld）优先
            def _usable(lt: Optional[Mapping[str, Any]]) -> bool:
                return lt is not None and not (lt.get("removed") or lt.get("hidden") or lt.get("claimed")) \
                    and lt.get("meld_id") is None and bool(lt.get("box"))

            pick_lt = lt_by_tid.get(s.active_tid) if s.active_tid is not None else None
            if not _usable(pick_lt):
                pick_lt = None
                for tid in sorted(s.tids):
                    cand_lt = lt_by_tid.get(tid)
                    if _usable(cand_lt):
                        pick_lt = cand_lt
                        s.active_tid = tid
                        break

            if pick_lt is not None:
                s.box = [float(v) for v in pick_lt["box"]]
                misses = int(pick_lt.get("misses") or 0)
                if misses == 0:
                    s.last_obs_t = now
                    s.ever_lost = False
                # 牌名：活绑定期内只要该轨迹有锁定 label 就跟随（用户纠错也在 label 里）；失联超时才冻结
                locked_t = pick_lt.get("locked_tile") or (pick_lt.get("tile") if pick_lt.get("locked") else None)
                if locked_t and str(locked_t) not in _EMPTY_TILES:
                    s.last_locked_tile = str(locked_t)
                    s.tile = str(locked_t)
                elif (now - s.last_obs_t) > self.freeze_when_lost_s and s.last_locked_tile:
                    s.tile = s.last_locked_tile
            else:
                if (now - s.last_obs_t) > self.freeze_when_lost_s and s.last_locked_tile:
                    s.tile = s.last_locked_tile
                elif s.last_locked_tile and not s.ever_lost:
                    s.tile = s.last_locked_tile
                if s.box and motion is not None:
                    wb = warp_box(s.box, motion)
                    if wb is not None:
                        s.box = wb

        # 3) 槽位位置归一：同一物理位置不保留两个槽位（保留 slot_id 更小的老槽位）
        self._merge_duplicate_slots(lt_by_tid, now)

        # 4) 候选入帐 / 接管 / 位置缓存同步
        present_tids: set[int] = set()
        for tid, lt in lt_by_tid.items():
            if int(lt.get("misses") or 0) == 0 and not (lt.get("removed") or lt.get("hidden") or lt.get("claimed")) \
                    and lt.get("meld_id") is None and not lt.get("predeal"):
                present_tids.add(tid)

        counts: dict[str, int] = {}
        for s in self._slots:
            counts[s.tile] = counts.get(s.tile, 0) + 1

        row_list = [r for r in (rows or ()) if isinstance(r, Mapping)]
        for r in row_list:
            tile = str(r.get("tile") or "")
            tid_r = r.get("track_id")
            try:
                tid: Optional[int] = int(tid_r) if tid_r is not None else None
            except (TypeError, ValueError):
                tid = None

            if tid is not None and tid in self._removed_tids:
                continue
            if r.get("claimed"):
                if tid is not None:
                    self._removed_tids.add(tid)
                    s = self._by_tid.get(tid)
                    if s is not None:
                        self._drop_slot(s, tombstone=False, tombstone_all=False)
                continue

            ent = self._by_tid.get(tid) if tid is not None else None
            if ent is not None:
                lt = lt_by_tid.get(tid) if tid is not None else None
                if lt is None or int(lt.get("misses") or 0) == 0:
                    if r.get("box"):
                        ent.box = [float(v) for v in r["box"]]
                    ent.last_obs_t = now
                    ent.ever_lost = False
                ent.active_tid = tid
                continue

            if not tile or tile in _EMPTY_TILES or not self._eligible(r):
                continue

            box = r.get("box")
            # 与当前在场的已有槽位位置重叠：这是已存在槽位的当前观测，不重复开槽
            if box:
                near_live = False
                for s in self._slots:
                    if s.box and (s.active_tid in present_tids or now - s.last_obs_t < 1.0) \
                            and tile_distance(box, s.box) <= self.near_slot_dist:
                        near_live = True
                        break
                if near_live:
                    continue

            # 累计候选证据
            cand = self._cand.get(tid) if tid is not None else None
            if cand is None:
                cand = _Cand(
                    tids=set(), seq=int(r.get("seq") or tid or 0),
                    first_t=float(r.get("first_t") or now),
                    first_seen_t=now, last_seen_t=now, hits=0, last_row=dict(r),
                )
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
                # 优先尝试接管“原轨迹已持续不在场”的已有死牌槽位
                ho = self._find_handoff(r, present_tids, now) if box else None
                if ho is not None:
                    for bt in cand.tids:
                        self._bind(ho, bt, make_active=False)
                    if tid is not None:
                        self._bind(ho, tid, make_active=True)
                    ho.box = [float(v) for v in box]
                    ho.last_obs_t = now
                    ho.ever_lost = False
                    if cand.tiles:
                        # 接管说明是同一张物理牌的新轨迹：若新轨迹锁定 label 可信且与冻结名不同，由后续活轨迹跟随刷新
                        pass
                    self._cand.pop(tid, None) if tid is not None else None
                    continue

                if under_limit:
                    votes = Counter(cand.tiles)
                    seq_tiles = list(cand.tiles)
                    frozen_tile = max(votes.keys(), key=lambda x: (votes[x], max(i for i, v in enumerate(seq_tiles) if v == x)))
                    disp_tid = int(min(cand.tids)) if cand.tids else (tid or 0)
                    s = _Slot(
                        slot_id=self._next_slot_id, disp_tid=disp_tid, active_tid=tid,
                        tids=set(cand.tids) | ({tid} if tid is not None else set()),
                        seq=int(r.get("seq") or cand.seq or self._next_slot_id),
                        first_t=float(cand.last_row.get("first_t") or ft), commit_t=now,
                        tile=frozen_tile, last_locked_tile=frozen_tile,
                        box=[float(v) for v in box] if box else [],
                        last_obs_t=now, row_tpl=dict(r),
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

        return [self._emit_row(s) for s in self._slots]

    def _merge_duplicate_slots(self, lt_by_tid: Mapping[int, Mapping[str, Any]], now: float) -> None:
        """把指向同一物理位置的槽位并入老槽位（保 slot_id/disp_tid 不变，继承新槽位的活位置/活轨迹指针）。"""
        # 按 slot_id 从老到新处理
        ordered = sorted(self._slots, key=lambda s: s.slot_id)
        alive: list[_Slot] = []
        dropped: set[int] = set()

        def _healthy(s: _Slot) -> bool:
            lt = lt_by_tid.get(s.active_tid) if s.active_tid is not None else None
            return lt is not None and int(lt.get("misses") or 0) == 0 and not (lt.get("removed") or lt.get("hidden"))

        for s in ordered:
            if id(s) in dropped or not s.box:
                alive.append(s)
                continue
            merged_into = None
            for a in alive:
                if not a.box:
                    continue
                d = tile_distance(s.box, a.box)
                if d > self.slot_merge_dist:
                    continue
                # 双方都健康可见且距离不极小 → 视为两张相邻真牌，不合并
                if _healthy(a) and _healthy(s) and d > self.slot_merge_tight:
                    continue
                # 距离满足归一条件 → 合并
                merged_into = a
                break
            if merged_into is None:
                alive.append(s)
                continue
            # 把 s 合并进 merged_into（老槽位 a 身份与顺序不变）
            a = merged_into
            # 若 a 不健康而 s 健康，把位置与 active 指针交给 a 但沿用 a 的 slot_id/disp_tid
            a.tids |= s.tids
            for bt in s.tids:
                self._by_tid[bt] = a
            if not _healthy(a) and _healthy(s) and s.active_tid is not None:
                a.active_tid = s.active_tid
                a.box = list(s.box)
                a.last_obs_t = s.last_obs_t
                a.last_locked_tile = s.last_locked_tile
                a.tile = s.tile
            # 清理被并槽位的候选绑定
            for bt in s.tids:
                self._cand.pop(bt, None)
            dropped.add(id(s))
        if dropped:
            self._slots = [x for x in self._slots if id(x) not in dropped]

    def _find_handoff(self, r: Mapping[str, Any], present_tids: set[int], now: float) -> Optional[_Slot]:
        box = r.get("box")
        tile = str(r.get("tile") or "")
        cands: list[tuple[float, _Slot]] = []
        for s in self._slots:
            if s.active_tid is None or not s.box:
                continue
            if s.tids & present_tids:
                continue  # 原绑定轨迹当前仍直接可见 → 同时在场的另一张牌，不接管
            lost_s = now - float(s.last_obs_t)
            if lost_s < self.handoff_after_s:
                continue
            d = tile_distance(box, s.box)
            if d > self.handoff_dist:
                continue
            # 异牌名接管要求更近
            if tile != s.tile and d > min(self.handoff_dist, 0.38):
                continue
            cands.append((d, s))
        if not cands:
            return None
        cands.sort(key=lambda x: x[0])
        if len(cands) >= 2 and cands[1][0] - cands[0][0] < 0.12:
            return None
        return cands[0][1]
