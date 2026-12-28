# -*- coding: utf-8 -*-
"""P4 候选：`RiverStabilizerV4` —— 牌河稳定器生命周期治理（默认关，绝不改生产 `RiverHistoryStabilizer`）。

与原版（`mahjong/river_ledger.py` `RiverHistoryStabilizer`）的关系：update 主流程逐行为主克隆，
仅在三处做**可开关**的生命周期治理（全部默认关闭时行为与原版一致，单测验证）：

1. `trusted_meld_gate`（默认开）：`_track_hard_dead` 不再把 `claimed` / `meld_id is not None`
   一律当作立即永久死亡；只有通过 `is_trusted_meld_removal`（副露记录 source 可信、非 uncertain、
   且轨迹框确实落在副露区）的才算硬死亡。不可信的假副露轨迹改为进入
   `meld_kill_grace_s` 宽限桥接（超过宽限进墓碑而非直接蒸发），给上游纠错留时间。
2. `revive_label_gate`（默认 "refuse"）：墓碑复活时，若新行带高置信分类证据
   （`class_conf >= revive_min_cls_conf`）且牌名与墓碑 `tm.tile` 不同，则：
   - `"refuse"`（方案 a）：本次不复活（该行稍后按新槽处理，墓碑保留到自然过期）；
   - `"retire_new"`（方案 b）：该墓碑立即退休（永不再复活），该行按全新尾部槽处理。
   绝不把旧牌名贴到高置信异名新行上（原版 :487 `tile = tm.tile` 的害错通道）。
3. `guard_slot_rebind`（默认开）：活槽被**跨轨迹**输入行匹配时（`tid != e.last_tid`），
   若该行带高置信分类证据且牌名与槽位 `e.tile` 不同 → 拒绝这次匹配（防邻牌轨迹把槽位拖走，
   原版 :399-429 允许任意 40px 内异名行改写 `e.box` 与 `e.last_tid`）。

红线（与原版一致，单测锁定）：永久递增 `slot_id`；输出按 `slot_id` 升序；`track_id=disp_tid`
每槽固定；`seq=slot_id`、`first_t` 固定单调不减、`event_t=None`；copies 每种牌 <= 上限（默认 4）；
`exclude_circle`（骰盅内碗）活槽/墓碑立即清除且禁复活；`hidden`/`retracted` 立即硬清除不复活；
新建槽 ≤25px 极近去重。本类不读 GT、不用未来帧、不写死任何坐标/牌名。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from mahjong.river_ledger import RiverHistoryStabilizer, _center, _tget, _StableSlot, _EMPTY_TILES
from mahjong.tm_geometry import warp_box


@dataclass
class _TrustedMeldCfg:
    allow_sources: tuple[str, ...] = ("meld_zone", "origin")
    require_zone: bool = True
    max_uncertain: bool = False
    min_persist_s: float = 0.0
    meld_zone_lookup: Any = None


def is_trusted_meld_removal(
    tr: Any,
    melds_by_id: Mapping[int, Mapping[str, Any]],
    *,
    now_t: float,
    allow_sources: Sequence[str] = ("meld_zone", "origin"),
    require_zone: bool = True,
    max_uncertain: bool = False,
    min_persist_s: float = 0.0,
    meld_zone_lookup: Any = None,
) -> tuple[bool, str]:
    """纯函数：一条带 `meld_id`/`claimed` 标志的轨迹，其副露证据是否足以**立即硬杀**视图槽位。

    返回 (trusted, reason)。reason 便于审计与报告（'no_meld'/'claimed_no_record'/'no_record'/
    'source:<src>'/'uncertain'/'out_of_zone'/'persist<min'/'trusted'）。
    只读输入；不依赖未来帧（meld 记录用 `t <= now_t` 的既有事实）。
    """
    mid = _tget(tr, "meld_id", None)
    claimed = bool(_tget(tr, "claimed", False))
    if mid is None and not claimed:
        return False, "no_meld"
    if mid is None:
        return False, "claimed_no_record"
    try:
        mid_i = int(mid)
    except (TypeError, ValueError):
        return False, "bad_meld_id"
    m = melds_by_id.get(mid_i)
    if not isinstance(m, Mapping):
        return False, "no_record"
    src = str(m.get("source") or "")
    if src not in tuple(allow_sources):
        return False, f"source:{src or 'empty'}"
    if (not max_uncertain) and bool(m.get("uncertain")):
        return False, "uncertain"
    if require_zone and meld_zone_lookup is not None:
        try:
            zp = str(meld_zone_lookup(_tget(tr, "box", None)) or "")
        except Exception:
            zp = ""
        if not zp:
            return False, "out_of_zone"
    mt = m.get("t")
    if min_persist_s and mt is not None:
        try:
            if float(now_t) - float(mt) < float(min_persist_s):
                return False, "persist<min"
        except (TypeError, ValueError):
            pass
    return True, "trusted"


@dataclass
class RiverStabilizerV4:
    """默认参数 = 行为安全候选；类本身默认不被生产链启用（经 `make_stabilizer(v4_enabled=...)` 工厂）。"""

    exit_grace_s: float = 1.8
    tomb_ttl_s: float = 20.0
    match_px: float = 40.0
    revive_px: float = 50.0
    enabled: bool = True
    # ---- V4 治理参数 ----
    trusted_meld_gate: bool = True
    meld_allow_sources: tuple[str, ...] = ("meld_zone", "origin")
    meld_require_zone: bool = True
    meld_kill_grace_s: float = 5.0
    revive_label_gate: str = "refuse"       # off | refuse(方案a) | retire_new(方案b)
    revive_min_cls_conf: float = 0.80
    guard_slot_rebind: bool = True
    rebind_min_cls_conf: float = 0.80

    _entries: list = field(default_factory=list)
    _tombs: list = field(default_factory=list)
    _next_id: int = 1
    _epoch: int = 1
    _last_first_t: float = -1.0
    created_count: int = 0
    revive_count: int = 0
    retire_count: int = 0
    meld_grace_keeps: int = 0
    rebind_refusals: int = 0
    revive_refusals: int = 0

    @property
    def epoch(self) -> int:
        return self._epoch

    def reset(self) -> None:
        self._entries = []
        self._tombs = []
        self._epoch += 1

    def dead_rows(self, copies: Optional[Mapping[str, int]] = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cnts: dict[str, int] = {}
        for e in self._entries:
            tname = e.tile
            lim = self._limit_of(tname, copies)
            if cnts.get(tname, 0) >= lim:
                continue
            cnts[tname] = cnts.get(tname, 0) + 1
            out.append(self._emit(e))
        return out

    def dead_tiles(self) -> list[str]:
        return [e.tile for e in self._entries]

    @property
    def dead_count(self) -> int:
        return len(self._entries)

    def _emit(self, e: _StableSlot) -> dict[str, Any]:
        r = dict(e.row_tpl)
        r.update({
            "track_id": e.disp_tid,
            "table_track_id": e.last_tid,
            "tile": e.tile,
            "box": [round(float(v), 1) for v in e.box],
            "seq": e.slot_id,
            "first_t": e.first_t,
            "event_t": None,
            "locked": True,
            "river_stabilized": True,
            "slot_id": e.slot_id,
        })
        return r

    @staticmethod
    def _limit_of(tile: str, copies: Optional[Mapping[str, int]]) -> int:
        if isinstance(copies, Mapping):
            try:
                return max(0, int(copies.get(tile, 4)))
            except (TypeError, ValueError):
                return 4
        return 4

    def _meld_cfg(self) -> _TrustedMeldCfg:
        return _TrustedMeldCfg(
            allow_sources=tuple(self.meld_allow_sources),
            require_zone=bool(self.meld_require_zone),
            meld_zone_lookup=getattr(self, "_meld_zone_lookup", None),
        )

    def _track_hard_dead(self, lt: Any, *, now_t: float = 0.0, melds_by_id: Optional[Mapping] = None) -> bool:
        """明确的永久移除信号。hidden/retracted 永远立即死；claimed/meld_id 须经可信副露门。"""
        if lt is None:
            return False
        if bool(_tget(lt, "hidden", False)) or bool(_tget(lt, "retracted", False)):
            return True
        if bool(_tget(lt, "claimed", False)) or _tget(lt, "meld_id", None) is not None:
            if not self.trusted_meld_gate:
                return True  # 与原版一致
            trusted, _reason = is_trusted_meld_removal(
                lt, melds_by_id or {}, now_t=now_t,
                allow_sources=self.meld_allow_sources, require_zone=self.meld_require_zone,
                meld_zone_lookup=getattr(self, "_meld_zone_lookup", None),
            )
            return bool(trusted)
        return False

    def _row_strong_cls_conf(self, r: Mapping[str, Any]) -> bool:
        try:
            return float(r.get("class_conf") or 0.0) >= float(self.revive_min_cls_conf)
        except (TypeError, ValueError):
            return False

    def update(
        self,
        rows: Sequence[Mapping[str, Any]],
        t: float,
        *,
        motion: Any = None,
        copies: Optional[Mapping[str, int]] = None,
        tracks: Optional[Iterable[Any]] = None,
        exclude_circle: Optional[tuple[float, float, float]] = None,
        melds: Optional[Iterable[Any]] = None,
    ) -> list[dict[str, Any]]:
        def _in_excl(box: Any) -> bool:
            if not exclude_circle or not box or len(box) < 4:
                return False
            cx, cy = _center(box)
            return math.hypot(cx - exclude_circle[0], cy - exclude_circle[1]) <= exclude_circle[2]

        base = [
            dict(r) for r in (rows or ())
            if isinstance(r, Mapping) and str(r.get("tile") or "") not in _EMPTY_TILES
            and not r.get("meld") and not r.get("predeal") and not r.get("claimed") and not r.get("hidden")
            and r.get("box") and len(r.get("box")) >= 4 and not _in_excl(r.get("box"))
        ]
        if not self.enabled:
            return base

        now = float(t)
        melds_by_id: dict[int, Mapping[str, Any]] = {}
        for m in (melds or ()):
            if isinstance(m, Mapping):
                try:
                    melds_by_id[int(m.get("id"))] = m
                except (TypeError, ValueError):
                    continue
        tr_map: dict[int, Any] = {}
        for tr in (tracks or ()):
            tid = _tget(tr, "track_id", None)
            if tid is None:
                continue
            try:
                tid_i = int(tid)
            except (TypeError, ValueError):
                continue
            if tid_i not in tr_map or not _tget(tr, "removed", False):
                tr_map[tid_i] = tr

        # 1) 墓碑 TTL / 内碗禁区 / motion 随动（与原版一致）
        self._tombs = [
            tm for tm in self._tombs
            if (now - float(tm.last_seen_t)) <= self.tomb_ttl_s and not _in_excl(tm.box)
        ]
        for tm in self._tombs:
            if tm.box and motion is not None:
                try:
                    wb = warp_box(tm.box, motion)
                    if wb is not None:
                        tm.box = wb
                except Exception:
                    pass

        # 2) 现有显示槽位：硬生命周期终结直接删除；内碗禁区立即清除
        alive_entries: list[tuple[_StableSlot, str]] = []   # (entry, soft_reason) soft_reason: '' | 'meld'
        for e in self._entries:
            if _in_excl(e.box):
                continue
            lt = tr_map.get(int(e.last_tid)) if e.last_tid is not None else None
            if self._track_hard_dead(lt, now_t=now, melds_by_id=melds_by_id):
                continue
            soft = ""
            if self.trusted_meld_gate and lt is not None and (
                bool(_tget(lt, "claimed", False)) or _tget(lt, "meld_id", None) is not None
            ):
                # 已确认不可信（未被 _track_hard_dead 判死）→ 假副露，进入宽限桥接
                soft = "meld"
                self.meld_grace_keeps += 1
            e.pred_box = list(e.box)
            if motion is not None and e.box:
                try:
                    wb = warp_box(e.box, motion)
                    if wb is not None:
                        e.pred_box = wb
                except Exception:
                    pass
            alive_entries.append((e, soft))

        # 3) 一对一匹配：输入行 → 显示槽位（同 track_id 优先，其次 motion 补偿中心距 <= match_px）
        pairs: list[tuple[float, int, int]] = []
        soft_by_ei: dict[int, str] = {}
        for ei, (e, soft) in enumerate(alive_entries):
            soft_by_ei[ei] = soft
            ppx, ppy = _center(e.pred_box) if e.pred_box else (0.0, 0.0)
            for ri, r in enumerate(base):
                rb = r["box"]
                rcx, rcy = _center(rb)
                d = math.hypot(rcx - ppx, rcy - ppy)
                try:
                    tid_r = int(r["track_id"]) if r.get("track_id") is not None else None
                except (TypeError, ValueError):
                    tid_r = None
                same = tid_r is not None and e.last_tid is not None and tid_r == int(e.last_tid)
                if same and (not e.pred_box or d <= 130.0):
                    pairs.append((-1000.0 + d, ri, ei))
                elif not same and d <= self.match_px:
                    if self.guard_slot_rebind:
                        row_tile = str(r.get("tile") or "")
                        strong = self._row_strong_cls_conf(r)
                        if row_tile and row_tile != e.tile and strong:
                            # 高置信异名跨轨迹行：拒绝改绑（防邻牌把槽位拖走）
                            self.rebind_refusals += 1
                            continue
                    pairs.append((d, ri, ei))
        pairs.sort(key=lambda x: (x[0], x[1], x[2]))

        used_r: set[int] = set()
        used_e: set[int] = set()
        m: dict[int, int] = {}
        for _, ri, ei in pairs:
            if ri in used_r or ei in used_e:
                continue
            used_r.add(ri)
            used_e.add(ei)
            m[ei] = ri

        kept: list[_StableSlot] = []
        for ei, (e, soft) in enumerate(alive_entries):
            if ei in m:
                r = base[m[ei]]
                if r.get("track_id") is not None:
                    try:
                        e.last_tid = int(r["track_id"])
                    except (TypeError, ValueError):
                        pass
                e.box = [float(v) for v in r["box"]]
                e.last_seen_t = now
                e.row_tpl = dict(r)
                kept.append(e)
            else:
                grace = self.meld_kill_grace_s if soft == "meld" else self.exit_grace_s
                if now - e.last_seen_t <= grace:
                    e.box = list(e.pred_box) if e.pred_box else e.box
                    lt = tr_map.get(int(e.last_tid)) if e.last_tid is not None else None
                    if lt is not None and not _tget(lt, "removed", False) and not self._track_hard_dead(
                        lt, now_t=now, melds_by_id=melds_by_id
                    ) and _tget(lt, "box", None):
                        try:
                            lt_miss = int(_tget(lt, "misses", 0) or 0)
                        except (TypeError, ValueError):
                            lt_miss = 0
                        if lt_miss <= 2:
                            e.box = [float(v) for v in _tget(lt, "box")]
                    kept.append(e)
                else:
                    e.row_tpl = dict(e.row_tpl)
                    self._tombs.append(_StableSlot(
                        slot_id=e.slot_id, disp_tid=e.disp_tid, last_tid=e.last_tid,
                        tile=e.tile, box=list(e.pred_box or e.box), last_seen_t=e.last_seen_t,
                        first_t=e.first_t, pred_box=list(e.pred_box or e.box), row_tpl=dict(e.row_tpl),
                    ))
        self._entries = kept

        # 4) 未匹配输入行：先试墓碑复活（带牌名兼容门），再新建尾部槽
        t_pairs: list[tuple[float, int, int]] = []
        retire_t: set[int] = set()
        for ri, r in enumerate(base):
            if ri in used_r:
                continue
            rcx, rcy = _center(r["box"])
            for ti, tm in enumerate(self._tombs):
                if self._track_hard_dead(tr_map.get(int(tm.last_tid)) if tm.last_tid is not None else None,
                                         now_t=now, melds_by_id=melds_by_id):
                    continue
                tcx, tcy = _center(tm.box)
                d = math.hypot(rcx - tcx, rcy - tcy)
                if d <= self.revive_px:
                    if self.revive_label_gate != "off":
                        row_tile = str(r.get("tile") or "")
                        strong = self._row_strong_cls_conf(r)
                        if row_tile and row_tile != tm.tile and strong:
                            self.revive_refusals += 1
                            if self.revive_label_gate == "retire_new":
                                retire_t.add(ti)
                            continue  # 方案 a/b 都：不复活该墓碑
                    score = d - (12.0 if str(r["tile"]) == tm.tile else 0.0)
                    t_pairs.append((score, ri, ti))
        t_pairs.sort(key=lambda x: (x[0], x[1], x[2]))
        t_used_r: set[int] = set()
        t_used_t: set[int] = set()
        t_map: dict[int, int] = {}
        for _, ri, ti in t_pairs:
            if ri in t_used_r or ti in t_used_t:
                continue
            t_used_r.add(ri)
            t_used_t.add(ti)
            t_map[ri] = ti

        extra_entries: list[_StableSlot] = []
        popped_t: set[int] = set()

        def _count_tile(entries: list[_StableSlot], tname: str) -> int:
            return sum(1 for e in entries if e.tile == tname)

        for ri in sorted(t_map.keys()):
            ti = t_map[ri]
            tm = self._tombs[ti]
            r = base[ri]
            tile = tm.tile  # 复活沿用墓碑原牌名（此时已过牌名兼容门）
            if _count_tile(self._entries + extra_entries, tile) >= self._limit_of(tile, copies):
                continue
            extra_entries.append(_StableSlot(
                slot_id=tm.slot_id, disp_tid=tm.disp_tid,
                last_tid=int(r["track_id"]) if r.get("track_id") is not None else tm.last_tid,
                tile=tile, box=[float(v) for v in r["box"]], last_seen_t=now,
                first_t=tm.first_t, pred_box=[float(v) for v in r["box"]], row_tpl=dict(r),
            ))
            popped_t.add(ti)
            self.revive_count += 1
        self._tombs = [tm for i, tm in enumerate(self._tombs) if i not in popped_t and i not in retire_t]
        self.retire_count += len(retire_t - popped_t)

        for ri, r in enumerate(base):
            if ri in used_r or ri in t_used_r:
                continue
            tile = str(r["tile"])
            if _count_tile(self._entries + extra_entries, tile) >= self._limit_of(tile, copies):
                continue
            rb = r["box"]
            rcx, rcy = _center(rb)
            too_near = False
            for e in self._entries + extra_entries:
                ex, ey = _center(e.box)
                if math.hypot(rcx - ex, rcy - ey) <= 25.0:
                    too_near = True
                    break
            if too_near:
                continue
            slot_id = self._next_id
            self._next_id += 1
            try:
                last_tid = int(r["track_id"]) if r.get("track_id") is not None else None
            except (TypeError, ValueError):
                last_tid = None
            first_t = max(now, self._last_first_t)
            self._last_first_t = first_t
            extra_entries.append(_StableSlot(
                slot_id=slot_id, disp_tid=slot_id, last_tid=last_tid,
                tile=tile, box=[float(v) for v in rb], last_seen_t=now,
                first_t=first_t, pred_box=[float(v) for v in rb], row_tpl=dict(r),
            ))
            self.created_count += 1

        all_entries = self._entries + extra_entries
        all_entries.sort(key=lambda e: e.slot_id)
        self._entries = all_entries

        return self.dead_rows(copies)


def make_stabilizer(*, v4_enabled: bool = False, v4_kwargs: Optional[Mapping[str, Any]] = None,
                    orig_kwargs: Optional[Mapping[str, Any]] = None) -> Any:
    """工厂：`v4_enabled=False` 时返回原版 `RiverHistoryStabilizer(**orig_kwargs)`（逐字节一致）；True 返回 V4。"""
    if v4_enabled:
        return RiverStabilizerV4(**dict(v4_kwargs or {}))
    return RiverHistoryStabilizer(**dict(orig_kwargs or {}))
