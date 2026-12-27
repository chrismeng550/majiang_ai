# -*- coding: utf-8 -*-
"""TrackRiverV2：准入严筛污染源 + 槽位固定顺序/固定显示ID + 实测可见才更新位置与锁定牌名 + 正规离场通道。"""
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
from mahjong.tm_geometry import warp_box


def _dist_px(a, b):
    ax, ay = (float(a[0]) + float(a[2])) * 0.5, (float(a[1]) + float(a[3])) * 0.5
    bx, by = (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5
    return math.hypot(ax - bx, ay - by)


def _iou(a, b):
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    bb = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / (aa + bb - inter)


@dataclass
class _Slot:
    slot_id: int
    disp_tid: int                 # 对外显示 track_id（永不变）
    active_tid: Optional[int]     # 位置/牌名源轨迹指针
    tids: set[int]                # 绑定别名集
    seq: int
    first_t: float
    tile: str
    box: list[float]
    pend_label: str = ""
    pend_since_t: float = 0.0
    gone_since_t: float = -1.0
    user_fixed: bool = False
    row_tpl: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrackRiverV2:
    min_hits: int = 2
    min_age_s: float = 1.0           # 轨迹首见至少这么久才准入
    max_admit_misses: int = 2        # 准入时最近观测漏检不超过此次数（挡陈旧鬼影轨迹）
    hand_band_y_ratio: float = 0.62  # 本家手牌带比例上限（中心 cy/h >= 此值不准入河牌）
    hand_overlap_iou: float = 0.35   # 与当前手牌框 IoU 超过此值视为手牌
    dedup_px: float = 35.0           # 新槽与已有健康槽位的最小中心距（px）
    label_hold_s: float = 1.0        # 牌名更新迟滞（秒），且只在 misses==0 时更新
    gone_grace_s: float = 5.0        # 轨迹彻底离开 _tracks（removed/进 _gone）后保留宽限
    bowl_margin_px: float = 4.0      # 内碗框外扩边距

    _slots: list[_Slot] = field(default_factory=list)
    _by_tid: dict[int, _Slot] = field(default_factory=dict)
    _removed_tids: set[int] = field(default_factory=set)
    _next_slot_id: int = 1

    def reset(self) -> None:
        self._slots.clear()
        self._by_tid.clear()
        self._removed_tids.clear()
        self._next_slot_id = 1

    def dead_rows(self) -> list[dict[str, Any]]:
        return [self._emit(s) for s in self._slots]

    def dead_tiles(self) -> list[str]:
        return [s.tile for s in self._slots]

    @property
    def dead_count(self) -> int:
        return len(self._slots)

    def remove_track(self, track_id: int) -> bool:
        try:
            tid = int(track_id)
        except (TypeError, ValueError):
            return False
        self._removed_tids.add(tid)
        s = self._by_tid.get(tid)
        if s is not None:
            for bt in list(s.tids):
                self._removed_tids.add(bt)
            self._drop(s)
        return True

    def _emit(self, s: _Slot) -> dict[str, Any]:
        r = dict(s.row_tpl)
        r.update({
            "track_id": s.disp_tid, "seq": s.seq, "tile": s.tile,
            "box": [round(float(v), 1) for v in s.box], "first_t": s.first_t,
            "dead": True, "locked": True, "settled": True,
            "confirmed": True, "tentative": False, "occluded": False,
            "meld": False, "meld_id": None, "claimed": False, "predeal": False,
            "slot_id": s.slot_id, "dead_slot": True,
        })
        return r

    def _drop(self, s: _Slot) -> None:
        self._slots = [x for x in self._slots if x is not s]
        for tid in list(s.tids):
            if self._by_tid.get(tid) is s:
                self._by_tid.pop(tid, None)

    def _in_bowl(self, box, bowl_box) -> bool:
        if not box or not bowl_box:
            return False
        cx, cy = (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5
        m = self.bowl_margin_px
        return (bowl_box[0] - m) <= cx <= (bowl_box[2] + m) and (bowl_box[1] - m) <= cy <= (bowl_box[3] + m)

    def _in_hand(self, box, hand_boxes, fh) -> bool:
        if not box or len(box) < 4:
            return False
        cy = (float(box[1]) + float(box[3])) * 0.5
        if self.hand_band_y_ratio > 0.0 and cy / max(1.0, fh) >= self.hand_band_y_ratio:
            return True
        for hb in hand_boxes or ():
            if hb and _iou(box, hb) >= self.hand_overlap_iou:
                return True
        return False

    def update(
        self,
        t: float,
        tracks: Sequence[Mapping[str, Any]],
        *,
        hand_boxes: Sequence[Any] = (),
        bowl_box: Any = None,
        motion: Any = None,
        copies: Optional[Mapping[str, int]] = None,
        removed_track_ids: Optional[Sequence[int]] = None,
        melds: Optional[Sequence[Mapping[str, Any]]] = None,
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

        # 显式移除/副露认领集合（非 uncertain 副露）
        ext_claim: set[int] = set()
        for m in melds or ():
            if not isinstance(m, Mapping) or m.get("uncertain"):
                continue
            for k in (m.get("track_ids") or ()):
                try:
                    ext_claim.add(int(k))
                except (TypeError, ValueError):
                    pass
            if m.get("from_track_id") is not None:
                try:
                    ext_claim.add(int(m["from_track_id"]))
                except (TypeError, ValueError):
                    pass
        for x in (removed_track_ids or ()):
            try:
                ext_claim.add(int(x))
            except (TypeError, ValueError):
                pass

        def _usable_pos(lt) -> bool:
            return lt is not None and not (lt.get("removed") or lt.get("hidden")) and lt.get("box")

        # 1) 更新已有槽位
        for s in list(self._slots):
            hard_drop = False
            for tid in s.tids:
                if tid in ext_claim:
                    hard_drop = True
                    self._removed_tids.add(tid)
                    break
                lt = tmap.get(tid)
                if lt is not None and (lt.get("hidden") or lt.get("retracted") or lt.get("claimed") or lt.get("meld_id") is not None):
                    hard_drop = True
                    self._removed_tids.add(tid)
            if hard_drop:
                self._drop(s)
                continue

            # 当前位置/牌名源轨迹：active_tid 可用则用，否则找同槽其他可用别名
            pick_lt = tmap.get(s.active_tid) if s.active_tid is not None else None
            if not _usable_pos(pick_lt):
                pick_lt = None
                for tid in sorted(s.tids):
                    cand = tmap.get(tid)
                    if _usable_pos(cand):
                        pick_lt = cand
                        s.active_tid = tid
                        break

            if pick_lt is not None:
                s.gone_since_t = -1.0
                misses = int(pick_lt.get("misses") or 0)
                # 位置缓存：最近观测到（misses<=2）才更新框；丢失期间按镜头 motion 轻随动
                if misses <= 2:
                    s.box = [float(v) for v in pick_lt["box"]]
                elif motion is not None and s.box:
                    wb = warp_box(s.box, motion)
                    if wb is not None:
                        s.box = wb
                # 牌名：用户纠错立即跟；非用户则只在 misses==0 且 label_hold 稳定后更新；否则冻结
                locked_t = pick_lt.get("locked_tile")
                if pick_lt.get("user") and locked_t:
                    s.user_fixed = True
                    s.tile = str(locked_t)
                    s.pend_label = s.tile
                elif not s.user_fixed and misses == 0 and locked_t and str(locked_t) not in ("", "?"):
                    lt_s = str(locked_t)
                    if lt_s != s.tile:
                        if s.pend_label != lt_s:
                            s.pend_label = lt_s
                            s.pend_since_t = now
                        elif now - s.pend_since_t >= self.label_hold_s:
                            s.tile = lt_s
                            s.pend_label = lt_s
                    else:
                        s.pend_label = lt_s
            else:
                if motion is not None and s.box:
                    wb = warp_box(s.box, motion)
                    if wb is not None:
                        s.box = wb
                # 所有绑定轨迹均不可用（进 _gone / removed）→ gone_grace 倒计时
                if s.gone_since_t < 0.0:
                    s.gone_since_t = now
                elif now - s.gone_since_t > self.gone_grace_s:
                    # 彻底离场超时：删除并立碑防止旧 tid 复活成“新牌”
                    for tid in s.tids:
                        self._removed_tids.add(tid)
                    self._drop(s)

        # 2) 新轨迹准入（按 seq 升序尝试，纯尾部追加）
        counts: dict[str, int] = {}
        for s in self._slots:
            counts[s.tile] = counts.get(s.tile, 0) + 1
        healthy_slot_boxes = []
        for s in self._slots:
            lt = tmap.get(s.active_tid) if s.active_tid is not None else None
            if lt is not None and int(lt.get("misses") or 0) <= 2 and s.box:
                healthy_slot_boxes.append(s.box)

        cands = []
        for tid, r in tmap.items():
            if tid in self._by_tid or tid in self._removed_tids:
                continue
            if r.get("removed") or r.get("hidden") or r.get("retracted") or r.get("claimed"):
                continue
            if r.get("meld_id") is not None or r.get("tentative") or not r.get("confirmed") or r.get("predeal"):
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
            if int(r.get("misses") or 0) > self.max_admit_misses:
                continue
            b = r.get("box")
            if not b or len(b) < 4:
                continue
            if meld_zone_of_box(b, int(fw), int(fh)):
                continue
            if self._in_hand(b, hand_boxes, fh) or self._in_bowl(b, bowl_box):
                continue
            cands.append((float(r.get("first_t") or now), int(r.get("seq") or tid), tid, r))
        cands.sort(key=lambda x: (x[0], x[1]))

        for _, _, tid, r in cands:
            lbl = str(r["locked_tile"])
            b = r["box"]
            # 极近重复：若附近已有健康槽位，则把该 tid 收编为该槽位的别名（不再另开新槽）
            dup_s = None
            for s in self._slots:
                if not s.box:
                    continue
                lt = tmap.get(s.active_tid) if s.active_tid is not None else None
                s_vis = lt is not None and int(lt.get("misses") or 0) <= 2
                if s_vis and _dist_px(b, s.box) <= self.dedup_px:
                    dup_s = s
                    break
            if dup_s is not None:
                self._by_tid[tid] = dup_s
                dup_s.tids.add(tid)
                continue

            limit = 4
            if isinstance(copies, Mapping):
                try:
                    limit = int(copies.get(lbl, 4))
                except (TypeError, ValueError):
                    limit = 4
            if counts.get(lbl, 0) >= limit:
                continue  # 4 张上限：暂不建槽（后续有空位且轨迹仍在可自然入帐）

            s = _Slot(
                slot_id=self._next_slot_id, disp_tid=tid, active_tid=tid, tids={tid},
                seq=int(r.get("seq") or tid), first_t=float(r.get("first_t") or now),
                tile=lbl, box=[float(v) for v in b], pend_label=lbl, pend_since_t=now,
                row_tpl=dict(r),
            )
            self._next_slot_id += 1
            self._slots.append(s)
            self._by_tid[tid] = s
            healthy_slot_boxes.append(s.box)
            counts[lbl] = counts.get(lbl, 0) + 1

        # 3) 最终保险：输出按 slot_id 严格有序，且每种牌不超上限（极端情况下 label 并发变更兜底）
        out: list[dict[str, Any]] = []
        final_counts: dict[str, int] = {}
        for s in self._slots:
            row = self._emit(s)
            tname = row["tile"]
            lim = 4
            if isinstance(copies, Mapping):
                try:
                    lim = int(copies.get(tname, 4))
                except (TypeError, ValueError):
                    lim = 4
            if final_counts.get(tname, 0) >= lim:
                continue
            final_counts[tname] = final_counts.get(tname, 0) + 1
            out.append(row)
        return out
