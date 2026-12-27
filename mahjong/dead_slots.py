# -*- coding: utf-8 -*-
"""牌河死牌稳定账本（DeadSlotLedger）：待判定牌 → 死牌永久锁定（只增不减）。

用户需求（2026-12-27）：
- 牌河中的牌分两种状态：
  1) **待判定牌**：刚打出、尚未确认是否有人碰/杠/胡，逐帧实时识别（牌名可随当前帧变化）；
  2) **死牌**：确认没人要（经过短延时，或后面又有人打了新牌/牌局继续推进）后锁定；
     只记录“打的是什么牌”，不再关心具体位置；后续任何帧的遮挡/漏检/碰撞/重新分类
     都不能再改它的牌名、删掉它或改变顺序。
- 只增不减：只有吃碰杠认领（meld 的 track_ids / from_track_id）或调用方显式移除时，
  才删除对应死牌记录。
- 碰撞/重叠：优先相信已锁定的死牌记录；新牌只作为新增候选追加，不会覆盖旧死牌。

本模块是纯 Python 逻辑（不调用视觉模型、不读写数据库、不依赖时间→牌名写死规则）。

⚠️ 生产状态（2026-12-27 晚验收）：`MAHJONG_DEAD_SLOT_LEDGER` 默认已改为 **0（关闭）**。
原因（官方 L.eval_frames 三缓存 + 真实 130s 画面叠加核查）：
1. 独立冻结行一旦进入 `_dead` 就每帧回填输出，架空上游 `apply_fp_filter` / `hide_occluded` /
   陈旧行与副露带过滤（实测大量冻结框落在袖子、手掌、外套、空牌墙上）；
2. `later_discard`（`max_first_t > ft + 0.25s`）几乎对非最新行首帧即触发瞬锁，且不看上游 `locked`
   （`track.label` 是否已锁定），把未稳定牌名永久冻错（稠密 Top1 0.964→0.245）；
3. `last_box` 锁定后不随镜头运动/活轨迹更新，位置去重失效并误杀落在新镜头坐标处的真牌；
4. `_removed_tids` 只写不读、`remove_track()` 无外部调用方，用户删除/轨迹 `claimed/hidden/removed`
   不会从账本移除，仍被复活；
5. 初版（无 4 张上限）实测在 40–145s 出现 228/351 帧同牌 >4、西风最高 8 张——即用户 2:10 看到的
   “西风 7 次”主要由本账本层自身跨帧攒轨迹造成，而非上游 `TableMemory.history_rows()`（其本有 ≤4 裁剪）。

同类“锁名+只增不删 / sticky”路径在 2026-12-25 `dead_exit_hysteresis.py` 与 `report_e_exit_hyst.md`
已被证伪过一次。保留本类供离线实验（显式 `MAHJONG_DEAD_SLOT_LEDGER=1` 才接入实时链路）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

_EMPTY_TILES = ("", "?", None)
_MELD_ACTIONS = ("chi", "peng", "ming_gang", "an_gang", "bu_gang", "gang")


def _box_iou(a: Any, b: Any) -> float:
    """两个 [x1,y1,x2,y2] 框的 IoU（无效框返回 0）。用于识别“死牌旧位置又被重新检测到”。"""
    if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) >= 4 and len(b) >= 4):
        return 0.0
    try:
        ax1, ay1, ax2, ay2 = (float(a[0]), float(a[1]), float(a[2]), float(a[3]))
        bx1, by1, bx2, by2 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    except (TypeError, ValueError):
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    bb = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (aa + bb - inter)


@dataclass
class DeadSlotConfig:
    """死牌转正参数（非写死坐标/时间→牌名，仅通用规则）。"""

    lock_delay_s: float = 2.0     # 新牌打出后至少观察这么久，确认无人碰/杠/胡才锁定为死牌
    later_discard_gap_s: float = 0.25   # 后面出现更晚的出牌（新牌上桌）也说明前一张没人要


def _row_first_t(row: Mapping[str, Any]) -> float:
    try:
        return float(row.get("event_t") or row.get("first_t") or row.get("t") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _row_seq(row: Mapping[str, Any]) -> int:
    try:
        return int(row.get("seq") or row.get("track_id") or 0)
    except (TypeError, ValueError):
        return 0


def _row_tid(row: Mapping[str, Any]) -> Optional[int]:
    tid = row.get("track_id")
    if tid is None:
        return None
    try:
        return int(tid)
    except (TypeError, ValueError):
        return None


@dataclass
class _DeadEntry:
    row: dict[str, Any]
    tid: Optional[int]
    seq: int
    first_t: float
    tile: str
    locked_at: float
    last_box: Any = None


@dataclass
class DeadSlotLedger:
    """牌河死牌稳定账本。

    用法：每帧 ``rows = ledger.update(rows, t, turn=turn, melds=melds)``；
    ``rows`` 为牌河历史视图行（按 seq/时间序）。返回：已锁定的死牌行（冻结，永久不变）
    + 尚未锁定的待判定牌行（当前帧识别结果）。
    """

    lock_delay_s: float = 2.0
    later_discard_gap_s: float = 0.25
    # 死牌旧位置又被重新检测到（碰撞/重绑成新轨迹）时视为同一张死牌，不再追加新牌：
    merge_iou_same_tile: float = 0.25     # 同牌名且与死牌旧位置 IoU≥此值 → 判为旧死牌重识别
    merge_iou_any_tile: float = 0.60      # 不同牌名但与死牌旧位置高度重合（IoU≥此值）→ 优先信死牌，不追加
    _dead: list[_DeadEntry] = field(default_factory=list)
    _by_tid: dict[int, _DeadEntry] = field(default_factory=dict)
    _by_seq: dict[int, _DeadEntry] = field(default_factory=dict)
    _removed_tids: set[int] = field(default_factory=set)
    _removed_seqs: set[int] = field(default_factory=set)

    @classmethod
    def from_config(cls, cfg: Optional[DeadSlotConfig] = None) -> "DeadSlotLedger":
        c = cfg or DeadSlotConfig()
        return cls(lock_delay_s=float(c.lock_delay_s), later_discard_gap_s=float(c.later_discard_gap_s))

    def reset(self) -> None:
        self._dead.clear()
        self._by_tid.clear()
        self._by_seq.clear()
        self._removed_tids.clear()
        self._removed_seqs.clear()

    # ------------------------------------------------------------------ 查询
    def dead_rows(self) -> list[dict[str, Any]]:
        """已锁定死牌（按入帐顺序/时间序）；返回副本，外部修改不影响账本。"""
        return [dict(e.row) for e in self._dead]

    def dead_tiles(self) -> list[str]:
        return [e.tile for e in self._dead]

    def dead_count(self) -> int:
        return len(self._dead)

    def _find_dead(self, tid: Optional[int], seq: int) -> Optional[_DeadEntry]:
        if tid is not None and tid in self._by_tid:
            return self._by_tid[tid]
        if seq and seq in self._by_seq:
            return self._by_seq[seq]
        return None

    def remove_track(self, track_id: int) -> bool:
        """显式移除（吃碰杠认领/用户删除）。"""
        try:
            tid = int(track_id)
        except (TypeError, ValueError):
            return False
        ent = self._by_tid.get(tid)
        if ent is None:
            return False
        self._drop(ent)
        self._removed_tids.add(tid)
        return True

    def _drop(self, ent: _DeadEntry) -> None:
        try:
            self._dead.remove(ent)
        except ValueError:
            pass
        if ent.tid is not None and self._by_tid.get(ent.tid) is ent:
            self._by_tid.pop(ent.tid, None)
        if ent.seq and self._by_seq.get(ent.seq) is ent:
            self._by_seq.pop(ent.seq, None)

    # ------------------------------------------------------------------ 主更新
    def update(
        self,
        rows: Sequence[Mapping[str, Any]],
        t: float,
        turn: Optional[Mapping[str, Any]] = None,
        melds: Optional[Sequence[Mapping[str, Any]]] = None,
        removed_track_ids: Optional[Sequence[int]] = None,
        copies: Optional[Mapping[str, int]] = None,
        own_hand: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """增量更新并返回稳定牌河列表（死牌 + 待判定牌）。

        ``copies``：当前玩法每种牌总张数（默认每种 4 张）；``own_hand``：已锁定的本家手牌。
        河里的同名牌数量绝不超过 ``copies[tile] - own_hand 里该牌张数``，避免碰撞重识别导致
        “西风出现 7 次”这类超过一副牌上限的重复。
        """
        now = float(t or 0.0)
        # 1) 吃碰杠认领：被副露拿走的牌从死牌账本移除（唯一自动删除通道）
        claimed: set[int] = set()
        for m in melds or ():
            if not isinstance(m, Mapping):
                continue
            act = str(m.get("action") or "")
            if act and act not in _MELD_ACTIONS:
                continue
            for k in ("track_ids",):
                for tid in (m.get(k) or ()):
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
        for tid in list(claimed) + [int(x) for x in (removed_track_ids or ()) if str(x).lstrip("-").isdigit()]:
            ent = self._by_tid.get(tid)
            if ent is not None:
                self._drop(ent)
                self._removed_tids.add(tid)

        row_list = [r for r in (rows or ()) if isinstance(r, Mapping)]
        # 2) 当前帧新牌的首见时间（用于判断“后面又有人打了新牌”）
        first_ts = [_row_first_t(r) for r in row_list]
        max_first_t = max(first_ts) if first_ts else -1e9
        last_placed = (turn or {}).get("last_placed") if isinstance(turn, Mapping) else None
        try:
            turn_last_t = float((last_placed or {}).get("t")) if isinstance(last_placed, Mapping) and last_placed.get("t") is not None else -1e9
        except (TypeError, ValueError):
            turn_last_t = -1e9

        # 牌数上限：总张数（默认 4）− 本家已锁定手牌占用张数
        _own_counts: dict[str, int] = {}
        for _t in own_hand or ():
            _ts = str(_t or "")
            if _ts:
                _own_counts[_ts] = _own_counts.get(_ts, 0) + 1

        def _limit(tile: str) -> int:
            total = 4
            if isinstance(copies, Mapping):
                try:
                    total = int(copies.get(tile, 4))
                except (TypeError, ValueError):
                    total = 4
            return max(0, total - int(_own_counts.get(tile, 0)))

        out: list[dict[str, Any]] = []
        seen_dead: set[int] = set()
        pending: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for _e in self._dead:
            counts[_e.tile] = counts.get(_e.tile, 0) + 1

        def _overlaps_dead(box: Any, tile: str) -> bool:
            """新候选与已锁定死牌旧位置重合：同牌名 IoU≥0.25 或任意牌名 IoU≥0.60 都判为旧死牌重现。"""
            if not box:
                return False
            for e in self._dead:
                if not e.last_box:
                    continue
                iou = _box_iou(box, e.last_box)
                if iou <= 0.0:
                    continue
                if e.tile == tile and iou >= self.merge_iou_same_tile:
                    return True
                if iou >= self.merge_iou_any_tile:
                    return True
            return False

        for r in row_list:
            tile = str(r.get("tile") or "")
            tid = _row_tid(r)
            seq = _row_seq(r)
            ft = _row_first_t(r)

            # 本帧被吃碰杠认领的牌：不进牌河账本（同时移除其死牌记录）
            if tid is not None and tid in claimed:
                continue
            if r.get("claimed"):
                continue

            # 已锁定死牌：永远沿用冻结记录（不改名/不删除/不换序）
            ent = self._find_dead(tid, seq)
            if ent is not None:
                seen_dead.add(id(ent))
                out.append(dict(ent.row))
                continue

            # 非牌河弃牌行（副露/被认领/开局旧物/无牌名）原样透传，不进入死牌账本
            if (
                not tile or tile in _EMPTY_TILES
                or r.get("meld") or r.get("meld_id") is not None or r.get("claimed")
                or r.get("predeal")
            ):
                pending.append(dict(r))
                continue

            # 碰撞/重识别合并：死牌旧位置再次被检测到（可能是新轨迹/改判）→ 视为同一张死牌，不追加新牌
            if _overlaps_dead(r.get("box"), tile):
                continue
            # 张数上限：该牌在河里的数量已达 总张数−手牌占用 → 多出来的是重复/误识别，不追加
            if counts.get(tile, 0) >= _limit(tile):
                continue

            # 新候选：是否已确认无人要 → 转正为死牌
            tentative = bool(r.get("tentative")) or (r.get("confirmed") is False)
            later_discard = (max_first_t > ft + self.later_discard_gap_s)
            turn_advanced = (turn_last_t > ft + self.later_discard_gap_s)
            old_enough = (now - ft) >= self.lock_delay_s
            if (not tentative) and (old_enough or later_discard or turn_advanced):
                frozen = dict(r)
                frozen.update({
                    "tile": tile,
                    "dead": True,
                    "locked": True,
                    "settled": True,
                    "confirmed": True,
                    "tentative": False,
                    "occluded": False,
                    "dead_at": round(now, 3),
                })
                ent = _DeadEntry(
                    row=frozen, tid=tid, seq=seq, first_t=ft, tile=tile,
                    locked_at=now, last_box=r.get("box"),
                )
                self._dead.append(ent)
                if tid is not None:
                    self._by_tid[tid] = ent
                if seq:
                    self._by_seq[seq] = ent
                seen_dead.add(id(ent))
                counts[tile] = counts.get(tile, 0) + 1
                out.append(dict(frozen))
            else:
                # 待判定牌：保持当前帧实时识别结果（牌名/位置可随帧更新）
                pend = dict(r)
                pend["dead"] = False
                counts[tile] = counts.get(tile, 0) + 1
                pending.append(pend)

        # 3) 本帧未出现的死牌（被遮挡/漏检/离开画面/被视图过滤掉）：仍必须保留在牌河账本里
        for ent in self._dead:
            if id(ent) not in seen_dead:
                out.append(dict(ent.row))

        # 4) 输出顺序：死牌与待判定牌按 (首见时间, seq) 稳定排序（历史列表只增不减、不换序）
        def _order_key(row: Mapping[str, Any]) -> tuple[float, int]:
            return (_row_first_t(row), _row_seq(row))

        # 去重（同一死牌/同一轨迹只出现一次），保留首次出现（死牌冻结行优先）
        dedup: list[dict[str, Any]] = []
        seen_keys: set[tuple] = set()
        for row in sorted(out + pending, key=_order_key):
            tid = _row_tid(row)
            seq = _row_seq(row)
            key = ("tid", tid) if tid is not None else ("seq", seq)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            dedup.append(row)
        return dedup
