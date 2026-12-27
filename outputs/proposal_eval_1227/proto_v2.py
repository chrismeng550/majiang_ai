# -*- coding: utf-8 -*-
"""DeadSlotLedger V2 原型：身份冻结、位置缓存随动、严准入、生命周期联动、4张上限+overflow。"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.dead_slots import _EMPTY_TILES, _MELD_ACTIONS, _row_first_t, _row_seq, _row_tid
from mahjong.tm_geometry import tile_distance, warp_box


@dataclass
class _Cand:
    tids: set[int]
    seq: int
    first_t: float
    first_seen_t: float
    last_seen_t: float
    hits: int = 0
    tiles: deque = field(default_factory=lambda: deque(maxlen=8))
    last_row: dict[str, Any] = field(default_factory=dict)


@dataclass
class _DeadEntryV2:
    row: dict[str, Any]
    tid: Optional[int]
    seq: int
    first_t: float
    tile: str
    locked_at: float
    last_box: Any = None
    tids: set[int] = field(default_factory=set)


@dataclass
class DeadSlotLedgerV2:
    lock_delay_s: float = 2.0
    later_discard_gap_s: float = 0.25
    merge_iou_same_tile: float = 0.25
    merge_iou_any_tile: float = 0.60
    # ---- V2 参数 ----
    min_hits: int = 2
    min_span_s: float = 0.25
    later_lock_delay_s: float = 1.0
    rebind_dist: float = 0.55
    live_dup_dist: float = 0.40
    overflow_ttl_s: float = 6.0
    require_label_locked: bool = True
    subtract_own_hand: bool = False

    _dead: list[_DeadEntryV2] = field(default_factory=list)
    _by_tid: dict[int, _DeadEntryV2] = field(default_factory=dict)
    _by_seq: dict[int, _DeadEntryV2] = field(default_factory=dict)
    _removed_tids: set[int] = field(default_factory=set)
    _removed_seqs: set[int] = field(default_factory=set)
    _cand: dict[int, _Cand] = field(default_factory=dict)
    _cand_by_seq: dict[int, _Cand] = field(default_factory=dict)

    def reset(self) -> None:
        self._dead.clear()
        self._by_tid.clear()
        self._by_seq.clear()
        self._removed_tids.clear()
        self._removed_seqs.clear()
        self._cand.clear()
        self._cand_by_seq.clear()

    def dead_rows(self) -> list[dict[str, Any]]:
        return [dict(e.row) for e in self._dead]

    def dead_tiles(self) -> list[str]:
        return [e.tile for e in self._dead]

    @property
    def dead_count(self) -> int:
        return len(self._dead)

    def _find_dead(self, tid: Optional[int], seq: int) -> Optional[_DeadEntryV2]:
        if tid is not None and tid in self._by_tid:
            return self._by_tid[tid]
        if seq and seq in self._by_seq:
            return self._by_seq[seq]
        return None

    def _drop(self, ent: _DeadEntryV2) -> None:
        if ent in self._dead:
            self._dead.remove(ent)
        for k, v in list(self._by_tid.items()):
            if v is ent:
                self._by_tid.pop(k, None)
                self._removed_tids.add(k)

    def remove_track(self, track_id: int) -> bool:
        try:
            tid = int(track_id)
        except (TypeError, ValueError):
            return False
        self._removed_tids.add(tid)
        ent = self._by_tid.get(tid)
        if ent is None:
            return False
        self._drop(ent)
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
        if self.require_label_locked and "locked" in r and not r.get("locked") and not r.get("user"):
            return False
        return True

    def _near_any(self, box: Any, dist_tiles: float) -> bool:
        for e in self._dead:
            if e.last_box and tile_distance(box, e.last_box) <= dist_tiles:
                return True
        return False

    def _try_rebind_dead(self, r: Mapping[str, Any], present_tids: set[int]) -> Optional[_DeadEntryV2]:
        box = r.get("box")
        if not box:
            return None
        tile = str(r.get("tile") or "")
        cands: list[tuple[float, _DeadEntryV2]] = []
        for e in self._dead:
            if not e.last_box:
                continue
            tids = set(e.tids) | ({e.tid} if e.tid is not None else set())
            if tids & present_tids:
                continue  # 原轨迹仍在画面 → 两个不同物理牌同时在场，绝不合并
            d = tile_distance(box, e.last_box)
            if d > self.rebind_dist:
                continue
            if tile != e.tile and d > min(self.rebind_dist, 0.38):
                continue
            cands.append((d, e))
        if not cands:
            return None
        cands.sort(key=lambda x: x[0])
        if len(cands) >= 2 and cands[1][0] - cands[0][0] < 0.1:
            return None
        return cands[0][1]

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

        # 1) 副露认领 / 显式移除 → _removed_tids 真正拦截再入帐
        claimed: set[int] = set()
        for m in melds or ():
            if not isinstance(m, Mapping):
                continue
            act = str(m.get("action") or "")
            if act and act not in _MELD_ACTIONS:
                continue
            for tid in (m.get("track_ids") or ()):
                try:
                    claimed.add(int(tid))
                except (TypeError, ValueError):
                    pass
            ft = m.get("from_track_id")
            if ft is not None:
                try:
                    claimed.add(int(ft))
                except (TypeError, ValueError):
                    pass
        for tid in claimed:
            self._removed_tids.add(tid)
            ent = self._by_tid.get(tid)
            if ent is not None:
                self._drop(ent)
        for x in (removed_track_ids or ()):
            try:
                tid = int(x)
            except (TypeError, ValueError):
                continue
            self._removed_tids.add(tid)
            ent = self._by_tid.get(tid)
            if ent is not None:
                self._drop(ent)

        lt_by_tid: dict[int, Mapping[str, Any]] = {}
        if live_tracks is not None:
            for lt in live_tracks:
                tid = lt.get("track_id")
                if tid is None:
                    continue
                try:
                    tid_i = int(tid)
                except (TypeError, ValueError):
                    continue
                lt_by_tid[tid_i] = lt
                if lt.get("removed") or lt.get("hidden") or lt.get("claimed") or lt.get("meld_id") is not None:
                    self._removed_tids.add(tid_i)
                    ent = self._by_tid.get(tid_i)
                    if ent is not None:
                        self._drop(ent)
                if lt.get("user") and lt.get("tile"):
                    ent = self._by_tid.get(tid_i)
                    if ent is not None and str(lt["tile"]) != ent.tile:
                        ent.tile = str(lt["tile"])
                        ent.row["tile"] = ent.tile

        row_list = [r for r in (rows or ()) if isinstance(r, Mapping)]
        present_tids: set[int] = set()
        for r in row_list:
            tid = _row_tid(r)
            if tid is not None and not r.get("meld") and r.get("meld_id") is None and not r.get("claimed") and not r.get("predeal"):
                present_tids.add(tid)
        for tid_i, lt in lt_by_tid.items():
            if lt.get("misses", 0) == 0 and not (lt.get("removed") or lt.get("hidden") or lt.get("claimed")) \
                    and lt.get("meld_id") is None and not lt.get("predeal"):
                present_tids.add(tid_i)

        # 2) 位置缓存随动：先按 motion 平移所有死牌锚点，再用活轨迹当前实测框覆盖
        for tid, ent in self._by_tid.items():
            lt = lt_by_tid.get(tid)
            if lt is not None and lt.get("misses", 0) == 0 and not (lt.get("removed") or lt.get("hidden")) and lt.get("box"):
                ent.last_box = list(lt["box"])
        for ent in self._dead:
            if ent.last_box and motion is not None and id(ent) not in {
                id(self._by_tid[tid]) for tid in self._by_tid
                if lt_by_tid.get(tid, {}).get("misses", 0) == 0 and lt_by_tid.get(tid, {}).get("box")
                and not (lt_by_tid.get(tid, {}).get("removed") or lt_by_tid.get(tid, {}).get("hidden"))
            }:
                try:
                    wb = warp_box(ent.last_box, motion)
                    if wb is not None:
                        ent.last_box = wb
                except Exception:
                    pass

        dead_by_id: dict[int, dict[str, Any]] = {}
        matched_dead_ids: set[int] = set()
        for ent in self._dead:
            row_out = dict(ent.row)
            if ent.last_box:
                row_out["box"] = list(ent.last_box)
            dead_by_id[id(ent)] = row_out

        # 3) 输入候选处理
        counts: dict[str, int] = {}
        for e in self._dead:
            counts[e.tile] = counts.get(e.tile, 0) + 1

        first_ts = [_row_first_t(r) for r in row_list]
        max_first_t = max(first_ts) if first_ts else -1e9
        last_placed = (turn or {}).get("last_placed") if isinstance(turn, Mapping) else None
        try:
            turn_last_t = float((last_placed or {}).get("t")) if isinstance(last_placed, Mapping) and last_placed.get("t") is not None else -1e9
        except (TypeError, ValueError):
            turn_last_t = -1e9

        pending_rows: list[dict[str, Any]] = []
        passthrough_rows: list[dict[str, Any]] = []

        for r in row_list:
            tile = str(r.get("tile") or "")
            tid = _row_tid(r)
            seq = _row_seq(r)
            ft = _row_first_t(r)

            if tid is not None and tid in self._removed_tids:
                continue
            if r.get("claimed"):
                if tid is not None:
                    self._removed_tids.add(tid)
                    ent = self._by_tid.get(tid)
                    if ent is not None:
                        self._drop(ent)
                continue

            ent = self._find_dead(tid, seq)
            if ent is not None:
                if r.get("box"):
                    ent.last_box = list(r["box"])
                row_out = dict(ent.row)
                if ent.last_box:
                    row_out["box"] = list(ent.last_box)
                dead_by_id[id(ent)] = row_out
                matched_dead_ids.add(id(ent))
                continue

            if not tile or tile in _EMPTY_TILES or r.get("meld") or r.get("meld_id") is not None or r.get("predeal"):
                passthrough_rows.append(dict(r))
                continue

            # 新轨迹 → 先尝试并入原轨迹已不在场的已有死牌（位置缓存 LOST 重绑）
            bound = self._try_rebind_dead(r, present_tids)
            if bound is not None:
                if tid is not None:
                    bound.tids.add(tid)
                    self._by_tid[tid] = bound
                if r.get("box"):
                    bound.last_box = list(r["box"])
                row_out = dict(bound.row)
                if bound.last_box:
                    row_out["box"] = list(bound.last_box)
                dead_by_id[id(bound)] = row_out
                matched_dead_ids.add(id(bound))
                continue

            # 与已输死牌当前位置重合的重复框（如轨道分裂但旧 tid 仍活）：不重复显示
            if r.get("box") and self._near_any(r["box"], self.live_dup_dist):
                continue

            # 累计候选证据
            cand = self._cand.get(tid) if tid is not None else self._cand_by_seq.get(seq)
            if cand is None:
                cand = _Cand(
                    tids={tid} if tid is not None else set(), seq=seq, first_t=ft,
                    first_seen_t=now, last_seen_t=now, hits=0, last_row=dict(r),
                )
                if tid is not None:
                    self._cand[tid] = cand
                if seq:
                    self._cand_by_seq[seq] = cand
            else:
                cand.last_seen_t = now
                cand.last_row = dict(r)
                if tid is not None:
                    cand.tids.add(tid)
                    self._cand[tid] = cand

            eligible_now = self._eligible(r)
            if eligible_now:
                cand.hits += 1
                cand.tiles.append(tile)

            later = (max_first_t > ft + self.later_discard_gap_s) or (turn_last_t > ft + self.later_discard_gap_s)
            age_req = min(self.lock_delay_s, self.later_lock_delay_s) if later else self.lock_delay_s
            age_ok = (now - ft) >= age_req and (now - cand.first_seen_t) >= self.min_span_s
            hits_ok = cand.hits >= self.min_hits
            limit = self._limit(tile, copies, own_counts)
            under_limit = counts.get(tile, 0) < limit

            if eligible_now and age_ok and hits_ok and under_limit:
                votes = Counter(cand.tiles)
                seq_tiles = list(cand.tiles)
                # 平票取最近一次出现的牌名
                frozen_tile = max(votes.keys(), key=lambda x: (votes[x], max(i for i, v in enumerate(seq_tiles) if v == x)))
                frozen = dict(r)
                frozen.update({
                    "tile": frozen_tile, "dead": True, "locked": True, "settled": True,
                    "confirmed": True, "tentative": False, "occluded": False, "dead_at": round(now, 3),
                })
                ent = _DeadEntryV2(
                    row=frozen, tid=tid, seq=seq, first_t=ft, tile=frozen_tile,
                    locked_at=now, last_box=list(r["box"]) if r.get("box") else None,
                    tids=set(cand.tids) | ({tid} if tid is not None else set()),
                )
                for c_tid in ent.tids:
                    self._by_tid[c_tid] = ent
                    self._removed_tids.discard(c_tid)
                self._dead.append(ent)
                if tid is not None:
                    self._by_tid[tid] = ent
                    self._cand.pop(tid, None)
                if seq:
                    self._by_seq[seq] = ent
                    self._cand_by_seq.pop(seq, None)
                counts[frozen_tile] = counts.get(frozen_tile, 0) + 1
                dead_by_id[id(ent)] = dict(frozen)
                continue

            # 未转正：只展示当前帧出现且未超 4 张软上限的待判定行
            if counts.get(tile, 0) < limit:
                pend = dict(r)
                pend["dead"] = False
                counts[tile] = counts.get(tile, 0) + 1
                pending_rows.append(pend)

        stale_keys = [k for k, c in self._cand.items() if now - c.last_seen_t > self.overflow_ttl_s]
        for k in stale_keys:
            c = self._cand.pop(k, None)
            if c is not None:
                for sk, cv in list(self._cand_by_seq.items()):
                    if cv is c:
                        self._cand_by_seq.pop(sk, None)

        out: list[dict[str, Any]] = []
        emitted: set[tuple] = set()
        for row in sorted(list(dead_by_id.values()) + pending_rows + passthrough_rows, key=lambda r: (_row_first_t(r), _row_seq(r))):
            tid = _row_tid(row)
            seq = _row_seq(row)
            key = ("tid", tid) if tid is not None else ("seq", seq)
            if key in emitted:
                continue
            emitted.add(key)
            out.append(row)
        return out
