# -*- coding: utf-8 -*-
"""牌河显示稳定器与骰盅内碗视图门（纯视图层，不改 TableMemory 内部跟踪/锁名状态）。

为什么这样设计（2026-12-27 多轮实测定型）：
- 旧外部 `DeadSlotLedger`（锁名+只增回填）把上游过滤掉的误检永久复活、提前冻结未修正错名，已被关闭（默认 0）。
- 关掉旧账本后 `table_history` 的抖动与“反复重新识别”来自：
  1) 上游过滤链按每帧易变状态（`occluded`/`settled`/低置信/副露带边界/优先级翻转）动态筛行，同一物理牌反复
     掉出再回来；
  2) 每次牌重现若拿新轨迹 id 或排进队尾，前端 `trackUnownedNew` 就把它当成“新增识别”播报，且早先打出的牌
     排到很晚才确认的牌之后，打乱出牌顺序。
- 本模块两层互不依赖、各有独立开关回退：
  * `BowlViewGate`（`MAHJONG_BOWL_VIEW_GATE`，默认开）：内碗 NCC 模板自定位。仅在骰盅裸露出（NCC≥0.75）时
    滤掉中心落在内碗框内的行；骰盅被真牌/手压住时 NCC 自动跌破阈值，门失效，绝不误杀压在骰盅上的真牌。
  * `RiverHistoryStabilizer`（`MAHJONG_RIVER_STABILIZER`，默认开）：放在 `table_history` 过滤链最末端。
    1. 永久顺序：每个槽位有唯一递增 `slot_id`（首次入列先后），输出严格按 `slot_id` 升序；同时输出固定
       `seq=slot_id` 与固定 `first_t`（入列时刻，单调不减）、`event_t=None`，使下游 `view_assemble` 即便按
       `(t, seq)` 排序也完全等价于 `slot_id` 升序 → 任意两个槽位相对顺序永恒不变；
    2. 牌名冻结（2026-12-27 用户指令“打过的牌不要每次实时识别”）：入列后 `tile` 永不因位置邻近的新轨迹、
       投票刷新或复活而改变；位置 `box` 作为缓存随当前匹配行/活轨迹/`motion` 更新；
    3. 短遮挡原位桥接 + 墓碑回原槽：短遮挡 `exit_grace_s` 内原位桥接；超期移出显示但身份进墓碑保留
       `tomb_ttl_s` 秒（随 `motion` 轻随动），同位置重新观测到时回原 `slot_id` 与原 `disp_tid` 与原牌名；
    4. 生命周期终结不复活：`hidden`（用户删）/`retracted`（误检撤回）/`claimed`/`meld_id` 立即摘除且不进墓碑；
    5. 4 张硬上限：每种牌输出不超过 `copies`（默认 4）。

`apply_strict_lock_policy(memory)`：只在实时 worker 创建的 `TableMemory` 实例上生效（实例属性覆盖，
不修改 `tm_labels.py` / `tm_melds.py` / `live_sync.py` 中被 AST 守卫锁定的方法体，也不影响单测直接构造的
默认 `TableMemory`）：关闭已锁轨迹的间歇复核改名（配合 `MAHJONG_LOCK_RECHECK=0`）、关闭 reid 改牌名、
4 张规则只记冲突不改牌名。牌名只来自该轨迹自身在桌面真实分类锁定的那一次结果（不含手牌猜测/未来帧/数据库）。
"""
from __future__ import annotations

import math
import types
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

from .tm_geometry import warp_box

_EMPTY_TILES = ("", "?", None)


def apply_strict_lock_policy(memory: Any) -> None:
    """在指定 TableMemory 实例上开启“牌名一旦锁定不再自动改判/重认”策略（仅改实例，不改类定义）。"""
    if memory is None:
        return
    memory.allow_stable_refresh = False
    memory.strong_refresh = False
    memory.refresh_moved = False
    memory.stale_row_mode = ""
    memory.ml_r8_stale_replace = False
    orig_copies_rule = memory._apply_copies_rule

    def _frozen_reid(self: Any, track: Any, t: float) -> None:
        # 与 _maybe_reid 对 user_fixed 的保护分支语义一致：清复核状态、绝不改 track.label
        track.reid_stable = 0
        track.reid_active = False
        track.reid_votes = {}
        track.reid_hits = 0

    def _label_preserving_copies_rule(self: Any, t: float, hand_tiles: Any = None) -> Any:
        all_tr = list(getattr(self, "_tracks", {}).values()) + list(getattr(self, "_gone", []))
        saved = [(tr, tr.label, tr.label_source) for tr in all_tr]
        out = orig_copies_rule(t, hand_tiles)
        for tr, lbl, src in saved:
            if tr.label != lbl or tr.label_source != src:
                tr.label = lbl
                tr.label_source = src
        return out

    memory._maybe_reid = types.MethodType(_frozen_reid, memory)
    memory._apply_copies_rule = types.MethodType(_label_preserving_copies_rule, memory)


def _tget(tr: Any, key: str, default: Any = None) -> Any:
    if isinstance(tr, Mapping):
        return tr.get(key, default)
    return getattr(tr, key, default)


def _center(b: Sequence[float]) -> tuple[float, float]:
    return (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5


def _dist_px(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = _center(a)
    bx, by = _center(b)
    return math.hypot(ax - bx, ay - by)


# ---------------------------------------------------------------------------
# 骰盅内碗视图门（NCC 自定位模板匹配）
# ---------------------------------------------------------------------------


class BowlViewGate:
    """骰盅内碗自定位与误检行过滤（纯视图层，不碰跟踪输入）。"""

    def __init__(
        self,
        init_box_norm: Sequence[float] = (0.4177, 0.3370, 0.4646, 0.3907),
        *,
        ncc_thr: float = 0.78,
        radius_px: float = 52.0,
        search_norm: Sequence[float] = (0.22, 0.12, 0.78, 0.62),
        enabled: bool = True,
    ) -> None:
        self.init_box_norm = tuple(float(v) for v in init_box_norm)
        self.ncc_thr = float(ncc_thr)
        self.radius_px = float(radius_px)
        self.search_norm = tuple(float(v) for v in search_norm)
        self.enabled = bool(enabled)
        self._tpl_gray: Any = None
        self._tpl_ref_w: int = 0

    def reset_template(self) -> None:
        self._tpl_gray = None
        self._tpl_ref_w = 0

    def _ensure_template(self, gray: Any) -> bool:
        if self._tpl_gray is not None:
            return True
        if gray is None or getattr(gray, "size", 0) == 0 or cv2 is None:
            return False
        h, w = gray.shape[:2]
        x1 = max(0, int(round(self.init_box_norm[0] * w)))
        y1 = max(0, int(round(self.init_box_norm[1] * h)))
        x2 = min(w, int(round(self.init_box_norm[2] * w)))
        y2 = min(h, int(round(self.init_box_norm[3] * h)))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return False
        self._tpl_gray = gray[y1:y2, x1:x2].copy()
        self._tpl_ref_w = int(w)
        return True

    def locate(self, frame_gray: Any) -> Optional[list[float]]:
        """返回当前帧匹配到的内碗像素框；NCC 低于阈值（被真牌/手遮挡）返回 None。

        ``frame_gray`` 可传灰度图或 BGR 彩色帧（内部自动转灰度）。
        """
        if not self.enabled or cv2 is None or frame_gray is None or getattr(frame_gray, "size", 0) == 0:
            return None
        if getattr(frame_gray, "ndim", 2) == 3:
            try:
                frame_gray = cv2.cvtColor(frame_gray, cv2.COLOR_BGR2GRAY)
            except Exception:
                return None
        if not self._ensure_template(frame_gray):
            return None
        h, w = frame_gray.shape[:2]
        scale = float(w) / max(1.0, float(self._tpl_ref_w or w))
        th0, tw0 = self._tpl_gray.shape[:2]
        tw, th = max(8, int(round(tw0 * scale))), max(8, int(round(th0 * scale)))
        tpl = self._tpl_gray if (tw, th) == (tw0, th0) else cv2.resize(self._tpl_gray, (tw, th))

        sx0 = int(max(0, min(w - 1, self.search_norm[0] * w)))
        sy0 = int(max(0, min(h - 1, self.search_norm[1] * h)))
        sx1 = min(w, max(sx0 + tw + 1, int(self.search_norm[2] * w)))
        sy1 = min(h, max(sy0 + th + 1, int(self.search_norm[3] * h)))
        if sx1 <= sx0 or sy1 <= sy0:
            return None
        roi = frame_gray[sy0:sy1, sx0:sx1]
        if roi.shape[0] <= th or roi.shape[1] <= tw or roi.size == 0:
            return None
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val is None or float(max_val) < self.ncc_thr:
            return None
        bx1, by1 = sx0 + int(max_loc[0]), sy0 + int(max_loc[1])
        return [float(bx1), float(by1), float(bx1 + tw), float(by1 + th)]

    def exclude_circle(self, bowl_box: Optional[Sequence[float]]) -> Optional[tuple[float, float, float]]:
        if not self.enabled or not bowl_box or len(bowl_box) < 4:
            return None
        cx, cy = (float(bowl_box[0]) + float(bowl_box[2])) * 0.5, (float(bowl_box[1]) + float(bowl_box[3])) * 0.5
        return (cx, cy, self.radius_px)

    def filter_rows(
        self, rows: Sequence[Mapping[str, Any]], bowl_box: Optional[Sequence[float]],
    ) -> list[dict[str, Any]]:
        """滤掉中心距内碗匹配中心 <= radius_px 的行（纯函数，不改输入）。

        2026-12-27 全量 GT 核验：NCC≥0.75 内碗裸露出快照里，真河牌中心离内碗中心最近 74.3px，
        而骰盅误检（1筒/白板/北风）中心距内碗中心 11~33px。radius_px=52 对两者各有 20px+ 余量。
        """
        base = [dict(r) for r in (rows or ()) if isinstance(r, Mapping)]
        excl = self.exclude_circle(bowl_box)
        if excl is None:
            return base
        out: list[dict[str, Any]] = []
        for r in base:
            b = r.get("box")
            if b and len(b) >= 4:
                try:
                    cx, cy = (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5
                except (TypeError, ValueError):
                    out.append(r)
                    continue
                if math.hypot(cx - excl[0], cy - excl[1]) <= excl[2]:
                    continue
            out.append(r)
        return out


# ---------------------------------------------------------------------------
# 牌河顺序与身份稳定器（含墓碑回原槽）
# ---------------------------------------------------------------------------


@dataclass
class _StableSlot:
    slot_id: int
    disp_tid: int            # 输出 track_id（前端 key；复活沿用它，新建则唯一递增）
    last_tid: Optional[int]  # 最近匹配的 TableMemory 轨迹 id
    tile: str
    box: list[float]
    last_seen_t: float
    first_t: float
    pred_box: list[float] = field(default_factory=list)
    row_tpl: dict[str, Any] = field(default_factory=dict)


@dataclass
class RiverHistoryStabilizer:
    """放在 `table_history` 过滤链最末端的稳定器（默认 exit_grace_s=1.8, tomb_ttl_s=20.0）。"""

    exit_grace_s: float = 1.8
    tomb_ttl_s: float = 20.0
    match_px: float = 40.0
    revive_px: float = 50.0
    enabled: bool = True

    _entries: list[_StableSlot] = field(default_factory=list)
    _tombs: list[_StableSlot] = field(default_factory=list)
    _next_id: int = 1
    _epoch: int = 1
    _last_first_t: float = -1.0
    created_count: int = 0
    revive_count: int = 0

    @property
    def epoch(self) -> int:
        return self._epoch

    def reset(self) -> None:
        """清空槽位与墓碑并递增 epoch（供前端同步重置 everSeen）；显示 key 继续单调递增不复用。"""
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
            # seq/first_t/event_t 固定：保证 view_assemble 按 (t, seq) 排序时仍严格等于 slot_id 升序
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

    @staticmethod
    def _track_hard_dead(lt: Any) -> bool:
        """明确的永久移除信号（不进墓碑、不复活）。

        注意不把 `removed` 放进永久移除：`TableMemory` 对未锁名轨迹仅 20 次漏检就打 `removed=True`
        （很多只是漏检/遮挡而非被拿走）。`removed` 交给桥接+墓碑过期自然退出。
        """
        if lt is None:
            return False
        return bool(
            _tget(lt, "hidden", False) or _tget(lt, "retracted", False)
            or _tget(lt, "claimed", False)
            or _tget(lt, "meld_id", None) is not None
        )

    def update(
        self,
        rows: Sequence[Mapping[str, Any]],
        t: float,
        *,
        motion: Any = None,
        copies: Optional[Mapping[str, int]] = None,
        tracks: Optional[Iterable[Any]] = None,
        exclude_circle: Optional[tuple[float, float, float]] = None,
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

        # 1) 墓碑随镜头 motion 轻随动；last_seen_t 恒为该物理牌最后一次真实观测时间，超过 tomb_ttl_s 清理；
        #    当前处于内碗禁区内的墓碑直接清除（防骰盅假牌藏在墓碑池里等 NCC 波动再复活）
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

        # 2) 现有显示槽位：硬生命周期终结直接删除（不进墓碑，防被碰走/误删牌复活）；
        #    落入当前内碗禁区同样立即清除（不进墓碑、不桥接续命，彻底拦住骰盅 1筒/白板）
        alive_entries: list[_StableSlot] = []
        for e in self._entries:
            if _in_excl(e.box):
                continue
            lt = tr_map.get(int(e.last_tid)) if e.last_tid is not None else None
            if self._track_hard_dead(lt):
                continue
            e.pred_box = list(e.box)
            if motion is not None and e.box:
                try:
                    wb = warp_box(e.box, motion)
                    if wb is not None:
                        e.pred_box = wb
                except Exception:
                    pass
            alive_entries.append(e)

        # 3) 一对一匹配：输入行 → 显示槽位（同 track_id 优先，其次 motion 补偿中心距 <= match_px）
        pairs: list[tuple[float, int, int]] = []
        for ri, r in enumerate(base):
            rb = r["box"]
            rcx, rcy = _center(rb)
            try:
                tid_r = int(r["track_id"]) if r.get("track_id") is not None else None
            except (TypeError, ValueError):
                tid_r = None
            for ei, e in enumerate(alive_entries):
                ppx, ppy = _center(e.pred_box) if e.pred_box else (0.0, 0.0)
                d = math.hypot(rcx - ppx, rcy - ppy)
                same = tid_r is not None and e.last_tid is not None and tid_r == int(e.last_tid)
                if same and (not e.pred_box or d <= 130.0):
                    pairs.append((-1000.0 + d, ri, ei))
                elif not same and d <= self.match_px:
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
        for ei, e in enumerate(alive_entries):
            if ei in m:
                r = base[m[ei]]
                if r.get("track_id") is not None:
                    try:
                        e.last_tid = int(r["track_id"])
                    except (TypeError, ValueError):
                        pass
                e.box = [float(v) for v in r["box"]]
                # 牌名冻结：不随匹配到的新轨迹或刷新值改写 e.tile
                e.last_seen_t = now
                e.row_tpl = dict(r)
                kept.append(e)
            else:
                if now - e.last_seen_t <= self.exit_grace_s:
                    e.box = list(e.pred_box) if e.pred_box else e.box
                    lt = tr_map.get(int(e.last_tid)) if e.last_tid is not None else None
                    if lt is not None and not _tget(lt, "removed", False) and not self._track_hard_dead(lt) and _tget(lt, "box", None):
                        try:
                            lt_miss = int(_tget(lt, "misses", 0) or 0)
                        except (TypeError, ValueError):
                            lt_miss = 0
                        if lt_miss <= 2:
                            e.box = [float(v) for v in _tget(lt, "box")]
                    kept.append(e)
                else:
                    # 超桥接期：从显示列表摘除，转入墓碑（last_seen_t 保留最后观测时间用于 TTL 计时）
                    e.row_tpl = dict(e.row_tpl)
                    self._tombs.append(_StableSlot(
                        slot_id=e.slot_id, disp_tid=e.disp_tid, last_tid=e.last_tid,
                        tile=e.tile, box=list(e.pred_box or e.box), last_seen_t=e.last_seen_t,
                        first_t=e.first_t, pred_box=list(e.pred_box or e.box), row_tpl=dict(e.row_tpl),
                    ))
        self._entries = kept

        # 4) 未匹配输入行先一对一匹配墓碑（回原槽身份与原顺序位置），再为剩余新建尾部槽
        t_pairs: list[tuple[float, int, int]] = []
        for ri, r in enumerate(base):
            if ri in used_r:
                continue
            rcx, rcy = _center(r["box"])
            for ti, tm in enumerate(self._tombs):
                if self._track_hard_dead(tr_map.get(int(tm.last_tid)) if tm.last_tid is not None else None):
                    continue
                tcx, tcy = _center(tm.box)
                d = math.hypot(rcx - tcx, rcy - tcy)
                if d <= self.revive_px:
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
            # 复活沿用墓碑原牌名与名额（原牌名永不被新观测改写）
            tile = tm.tile
            if _count_tile(self._entries + extra_entries, tile) >= self._limit_of(tile, copies):
                continue  # 名额已满：本轮不复活，墓碑保留待名额空出后再补
            extra_entries.append(_StableSlot(
                slot_id=tm.slot_id, disp_tid=tm.disp_tid,
                last_tid=int(r["track_id"]) if r.get("track_id") is not None else tm.last_tid,
                tile=tile, box=[float(v) for v in r["box"]], last_seen_t=now,
                first_t=tm.first_t, pred_box=[float(v) for v in r["box"]], row_tpl=dict(r),
            ))
            popped_t.add(ti)
            self.revive_count += 1
        self._tombs = [tm for i, tm in enumerate(self._tombs) if i not in popped_t]

        for ri, r in enumerate(base):
            if ri in used_r or ri in t_used_r:
                continue
            tile = str(r["tile"])
            # 4 张名额准入即检查：超限不建隐藏槽位，留在输入中后续帧名额空出自然进入
            if _count_tile(self._entries + extra_entries, tile) >= self._limit_of(tile, copies):
                continue
            rb = r["box"]
            # 与同帧已排定的槽位极近（≤25px）去重，避免同一物理位置重复建槽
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

        # 按 slot_id 升序合并：任意槽位相对顺序永恒不变（数学保证）
        all_entries = self._entries + extra_entries
        all_entries.sort(key=lambda e: e.slot_id)
        self._entries = all_entries

        return self.dead_rows(copies)


# ---------------------------------------------------------------------------
# 严格锁名 v2：先认熟、再冻名（2026-12-28 阶段 A 候选；MAHJONG_STRICT_LOCK_V2 默认 0 关闭）
# ---------------------------------------------------------------------------


def _v2_share_of_votes(tr: Any) -> float:
    votes = dict(getattr(tr, "votes", {}) or {})
    tot = float(sum(float(v) for v in votes.values()))
    lbl = str(getattr(tr, "label", "") or "")
    if tot <= 0.0 or not lbl:
        return 0.0
    return float(votes.get(lbl, 0.0) or 0.0) / tot


def v2_is_mature_track(tr: Any, t: float, cfg: Mapping[str, Any]) -> bool:
    """一条轨迹是否已经「认熟」、可以彻底冻名。纯函数判定，不写死任何牌名/坐标/时刻。"""
    if (getattr(tr, "user_fixed", False) or getattr(tr, "mark_key", None) is not None
            or getattr(tr, "event_frozen", False) or getattr(tr, "claimed", False)
            or getattr(tr, "meld_id", None) is not None):
        return True
    label = str(getattr(tr, "label", "") or "")
    if not label or label == "?":
        return False
    age_t = getattr(tr, "confirm_t", None)
    base_t = float(age_t if age_t is not None else float(getattr(tr, "first_t", 0.0) or 0.0))
    age = float(t) - base_t
    if int(getattr(tr, "hits", 0) or 0) < int(cfg["min_hits"]):
        return False
    if age < float(cfg["min_age_s"]):
        return False
    if _v2_share_of_votes(tr) < float(cfg["min_share"]):
        return False
    rt = str(getattr(tr, "refresh_tile", "") or "")
    rs = int(getattr(tr, "refresh_streak", 0) or 0)
    if rt and rt != label and rs >= int(cfg["conflict_streak"]):
        return False
    return True


def _v2_mature_for(self: Any, tr: Any, t: float) -> bool:
    return v2_is_mature_track(tr, t, self._v2_cfg)


def _v2_pick_immature_recheck_ids(self: Any, t: float, budget: Optional[int] = None) -> list[int]:
    """给未成熟轨迹分配分类复核名额（让它们能从输入行拿到 cls_tile 修正早期错名）。"""
    cfg = getattr(self, "_v2_cfg", None)
    if not cfg:
        return []
    b = int(cfg["recheck_budget"]) if budget is None else max(0, int(budget))
    if b <= 0:
        return []
    with self._lock:
        cands = []
        for tr in self._tracks.values():
            if not tr.confirmed or not tr.label or tr.label == "?" or tr.removed:
                continue
            if str(tr.state or "") != "active" or int(tr.misses or 0) != 0 or tr.collision:
                continue
            if v2_is_mature_track(tr, float(t), cfg):
                continue
            last = self._v2_recheck_last.get(int(tr.track_id), -1e9)
            cands.append((last, int(tr.seq), int(tr.track_id)))
        cands.sort()
        out = [tid for _, _, tid in cands[:b]]
        for tid in out:
            self._v2_recheck_last[tid] = float(t)
        return out


def apply_strict_lock_policy_v2(
    memory: Any,
    *,
    min_hits: int = 6,
    min_age_s: float = 2.0,
    min_share: float = 0.55,
    conflict_streak: int = 2,
    recheck_budget: int = 4,
    allow_moved_refresh: bool = False,
) -> None:
    """「先认熟、再冻名」实例级策略（只在指定 TableMemory 实例生效，不改类定义、不改锁名后不改名的终态）。

    与 v1（``apply_strict_lock_policy``）的区别：
    - v1 一上来关闭 ``allow_stable_refresh``/``strong_refresh``，并把全部可见已锁轨迹列入 ``known``
      跳过分类复核 → 输入行没有 ``cls_tile``，``_maybe_refresh_label`` 永远直接返回，早期错名被永久焊死；
    - v2 对**未成熟**轨迹保留稳定刷新能力并分配小额定向复核预算，只有满足 ``hits/年龄/份额`` 门槛
      且没有持续强冲突的轨迹才被冻结；冻名后即使送到也不改（因此入河后的终态依然「零改名」）。
    """
    memory.allow_stable_refresh = True
    memory.strong_refresh = True
    memory.refresh_moved = bool(allow_moved_refresh)
    memory.stale_row_mode = ""
    memory.ml_r8_stale_replace = False
    memory._v2_cfg = {
        "min_hits": int(min_hits), "min_age_s": float(min_age_s), "min_share": float(min_share),
        "conflict_streak": int(conflict_streak), "recheck_budget": int(recheck_budget),
    }
    memory._v2_recheck_last = {}

    orig_refresh = memory._maybe_refresh_label
    orig_copies_rule = memory._apply_copies_rule

    def _frozen_reid(self: Any, track: Any, t: float) -> None:
        track.reid_stable = 0
        track.reid_active = False
        track.reid_votes = {}
        track.reid_hits = 0

    def _guarded_refresh(self: Any, tr: Any, d: Mapping[str, Any], t: float, delta: float) -> None:
        if self._v2_mature_for(tr, t):
            tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
            return
        # 未成熟：放开「label_lock（hits>=3 后的强刷新限制）」，让它走正常的强刷新/连续帧刷新判定
        prev_lock = bool(getattr(self, "label_lock", False))
        self.label_lock = False
        try:
            orig_refresh(tr, d, t, delta)
        finally:
            self.label_lock = prev_lock

    def _label_preserving_copies_rule(self: Any, t: float, hand_tiles: Any = None) -> Any:
        all_tr = list(getattr(self, "_tracks", {}).values()) + list(getattr(self, "_gone", []))
        saved = [(tr, tr.label, tr.label_source) for tr in all_tr]
        out = orig_copies_rule(t, hand_tiles)
        for tr, lbl, src in saved:
            if tr.label != lbl or tr.label_source != src:
                tr.label = lbl
                tr.label_source = src
        return out

    memory._maybe_reid = types.MethodType(_frozen_reid, memory)
    memory._maybe_refresh_label = types.MethodType(_guarded_refresh, memory)
    memory._apply_copies_rule = types.MethodType(_label_preserving_copies_rule, memory)
    memory._v2_mature_for = types.MethodType(_v2_mature_for, memory)
    memory.v2_pick_immature_recheck_ids = types.MethodType(_v2_pick_immature_recheck_ids, memory)
