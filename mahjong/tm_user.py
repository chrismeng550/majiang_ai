# -*- coding: utf-8 -*-
"""TableMemory 用户交互接口 Mixin。

从 table_memory.py 逐字抽出：事件绑定 / 确认 / 标注 / 锚定 / 同步 / 回退 / 重置。
所有 self.* 经 MRO 解析（跟踪主链、账本、turn/geometry 等在其它 Mixin 或主类）。
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

from .tm_models import ACTIVE, ZONES, TileTrack
from .tm_geometry import _adjacent, as_box, tile_distance


class TableMemoryUserMixin:
    """用户接口：绑定事件、确认/标注牌、锚定最新、同步标记、回退、重置。"""

    def bind_event(
        self, track_id: int, event_id: int, tile: str, player: str = "", t: float = 0.0
    ) -> None:
        """把牌局事件（recognition_events.id）绑定到物理轨迹上：此后位置变化不再改牌名/归属/时间。"""
        with self._lock:
            tr = self._tracks.get(int(track_id))
            if tr is None:
                return
            tr.event_id = int(event_id)
            tr.event_tile = str(tile or tr.label or "")
            tr.event_zone = str(player or "?")
            tr.event_frozen = True
            tr.pending_association = False
            tr.moving = False
            tr.moving_streak = 0
            tr.reid_active = False
            tr.reid_votes = {}
            tr.reid_hits = 0
            if tr.event_tile and not tr.user_fixed:
                tr.label = tr.event_tile
                if not tr.label_source:
                    tr.label_source = "event"
            if tr.event_zone in ZONES and not tr.user_fixed:
                tr.zone = tr.event_zone
                if tr.zone_source not in ("user", "mark"):
                    tr.zone_source = tr.zone_source or "event"
                tr.zone_uncertain = False
                tr.owner_unknown = False
                tr.zone_conf = 1.0
                tr.decided = True
            else:
                # 用户已确认归属的牌：事件里的玩家仍按传入值记录（诊断/回放要能看到），
                # 但绝不覆盖用户确认过的 zone。
                if not (tr.user_fixed and tr.zone in ZONES):
                    tr.event_zone = "?"
                tr.zone_conf = 0.0 if not tr.user_fixed else tr.zone_conf

    def set_event_zone(self, track_id: int, player: str) -> None:
        """牌局事件归属从“未知”补成已知玩家（只补未知，不改已确认的归属）。"""
        with self._lock:
            tr = self._tracks.get(int(track_id))
            if tr is None or player not in ZONES:
                return
            tr.event_zone = player
            if not tr.user_fixed and (not tr.zone or tr.zone_uncertain):
                tr.zone = player
                tr.zone_uncertain = False
                tr.owner_unknown = False
                tr.zone_conf = 1.0
                tr.decided = True
                if tr.zone_source not in ("user", "mark"):
                    tr.zone_source = tr.zone_source or "event"

    def confirm(
        self, track_id: int, tile: Optional[str] = None, zone: Optional[str] = None,
        hide: bool = False, frame: Any = None,
    ) -> Optional[dict[str, Any]]:
        """用户确认一张牌（改牌名/归属）或标记“不是牌”。返回保存信息；track 不存在返回 None。

        被忽略的牌不再显示、不计数，但会继续吸收同一个位置的检测，所以同一个误检不需要反复忽略。
        改了归属之后，后面所有自动判定的牌都会按新的轮转顺序重推。
        """
        with self._lock:
            track = self._tracks.get(int(track_id))
            if track is None or track.removed:
                return None
            old = track.label or self._top(track)[0] or ""
            kind = "track_hide"
            if hide:
                track.hidden = True
                track.hidden_by = "user"
                track.pending_box = None
                track.collision = False
                track.pending_association = False
            else:
                if tile:
                    track.label = str(tile)
                    track.label_source = "user"
                    if track.event_frozen:
                        track.event_tile = str(tile)
                if zone in ZONES:
                    if track.mark_key is not None and str(zone) != track.zone:
                        track.mark_key = None   # 改了归属：和原来绑定的那条标记说法不一样了，解开（标记本身还在，可在列表里删）
                    track.zone = str(zone)
                    track.zone_source = "user"
                    track.zone_conf = 1.0
                    track.decided = True
                    track.zone_uncertain = False
                    track.collision = False
                    track.pending_association = False
                    track.owner_unknown = False
                    if track.event_frozen:
                        track.event_zone = str(zone)
                # 只改牌名、没选归属：是谁打的仍按规则判（可能还是“待确认”），不能因为改了牌名就变成确认
                track.confirmed = True
                track.origin_ambiguous = False
                if track.confirm_t is None:
                    track.confirm_t = track.first_t
                kind = "track"
            track.user_fixed = True
            track.conflict = False
            info: dict[str, Any] = {
                "track_id": track.track_id, "kind": kind, "tile": track.label or "", "zone": track.zone,
                "old": old, "first_t": track.first_t, "box": list(track.box),
                "first_box": list(track.first_box), "state": track.state,
            }
            if self.on_user_fix is not None:
                try:
                    info["id"] = self.on_user_fix(track, kind, frame)
                except Exception:
                    info["id"] = None
            track.fix_id = info.get("id")
            self._reattribute()
            return info

    def annotate_tile(
        self, t: float, box: Any, tile: Optional[str] = None, zone: Optional[str] = None,
        hidden: bool = False, fix_id: Optional[int] = None, force_new: bool = False,
    ) -> Optional[dict[str, Any]]:
        """用户在画面上手动框选一张牌（模型漏掉/框错的牌）：落到对应轨迹，没有就新建。

        - 位置 + 尺寸匹配已有轨迹：直接采用用户的牌名/归属（或忽略）；
        - ``force_new=True``：这是**新打的牌**，即使框和旧牌重叠也新建轨迹，绝不覆盖旧牌；
        - 没有对应轨迹：新建一条轨迹（模型漏掉的牌），当场出现在牌桌记忆里；
        - 没指定归属时标“待确认”（``zone_uncertain=True`` / ``collision=True``，不进牌河）；
        - ``hidden=True`` 表示“不是牌”：新建/复用轨迹并隐藏，继续吸收同位置的检测。
        返回该轨迹的行（字典）；框无效返回 None。
        """
        with self._lock:
            b = as_box(box)
            if b is None:
                return None
            target: Optional[TileTrack] = None
            best = 1e9
            if not force_new:
                for tr in self._live():
                    if tr.hidden and not hidden:
                        continue   # 之前被忽略的东西：手动标成牌时新建一条，不去复活旧的隐藏轨迹
                    score = self._match_score(b, tr.box)
                    if score is not None:
                        d = -score
                    elif _adjacent(b, tr.box, 1.2, self.size_ratio):
                        d = tile_distance(b, tr.box)
                    else:
                        continue
                    if d < best:
                        best, target = d, tr
            if target is None:
                target = TileTrack(
                    track_id=self._next_id, seq=self._next_seq, box=list(b), zone="",
                    first_t=float(t), first_box=list(b), last_t=float(t), det_zone="",
                )
                self._next_id += 1
                self._next_seq += 1
                target.hits = self.min_hits
                target.state = ACTIVE
                self._tracks[target.track_id] = target
                self.last_change = True
            else:
                target.box = list(b)
                target.last_t = float(t)
                target.settled = False
                target.settled_box = None
                target.misses = 0
                target.state = ACTIVE
            target.user_fixed = True
            target.conflict = False
            target.pending_association = False
            target.origin_ambiguous = False
            if fix_id is not None:
                target.fix_id = int(fix_id)
            if hidden:
                target.hidden = True
                target.hidden_by = "user"
                target.pending_box = None
                target.collision = False
            else:
                target.hidden = False
                target.hidden_by = ""
                if tile:
                    target.label = str(tile)
                    target.label_source = "user"
                    if target.event_frozen:
                        target.event_tile = str(tile)
                if zone in ZONES:
                    target.zone = str(zone)
                    target.zone_source = "user"
                    target.zone_conf = 1.0
                    target.decided = True
                    target.zone_uncertain = False
                    target.collision = False
                    target.owner_unknown = False
                    if target.event_frozen:
                        target.event_zone = str(zone)
                else:
                    # 归属问号：不指定是谁打的 → 待确认，不进牌河、不推进轮转
                    target.zone = ""
                    target.zone_source = "collision"
                    target.zone_conf = 0.2
                    target.decided = True
                    target.zone_uncertain = True
                    target.collision = True
                    target.owner_unknown = True
                target.confirmed = True
                if target.confirm_t is None:
                    target.confirm_t = float(t)
                    target.confirm_frame = self._frames
                target.hits = max(target.hits, self.min_hits)
            self._reattribute()
            return self._row(target)

    def anchor_latest(self, player: str, tile: Optional[str] = None, t: Optional[float] = None,
                      window: float = 6.0, track_id: Optional[int] = None) -> bool:
        """用户记了“``player`` 打 ``tile``”：把对应的那张牌（``track_id``，或最近一张还没人认领的）
        归到他名下，后面的轮转跟着对齐。"""
        with self._lock:
            if player not in self.turn_order:
                return False
            now = self._last_t if t is None else float(t)
            if track_id is not None:
                target = self._tracks.get(int(track_id))
                cands = [target] if target is not None and target.live else []
            else:
                cands = [
                    tr for tr in self._live()
                    if tr.confirmed and not tr.user_fixed and abs(float(tr.first_t) - now) <= window
                    and (tile is None or tr.label is None or tr.label == tile)
                ]
            if not cands:
                return False
            track = max(cands, key=lambda tr: tr.seq)
            track.zone, track.zone_source = player, "user"
            track.zone_conf = 1.0
            track.user_fixed = True
            track.decided = True
            track.zone_uncertain = False
            track.conflict = False
            self._reattribute()
            return True

    def user_marked_discard(self, t: float) -> bool:
        """用户记了一条出牌：说明已经发牌了（手牌可能一直识别不到，不能因此永远不记牌）。

        之前就在桌上的东西**不**固定为“开局就有”：手牌识别不到时，桌上的可能是跳转过来的一整条
        牌河，悄悄丢掉比多问几句更糟。它们照常进“待确认”，用户点一下是谁打的（筹码点 ✗）。
        返回是否有变化。
        """
        with self._lock:
            if self._deal_t is not None:
                return False
            self._mark_deal(t, sticky=False)
            self._need_reattribute = False
            self._reattribute()
            return True

    def sync_marks(self, marks: Sequence[Sequence[Any]]) -> bool:
        """把用户标记的出牌绑到桌上对应的牌：``marks`` 每项是 ``(标记 id, 玩家, 牌名, 时间)``。

        标记是轮转的锚点：一张牌一旦绑定了标记，它“是谁打的”以标记为准，后面的牌按轮转重推；
        同一张牌记牌时只算一次（标记和自动识别不重复计）。标记被删除后自动解绑、恢复自动判定，
        不需要用户再纠正一遍。每条标记认领“牌名相同、上桌时间离标记时间最近”的那张还没被认领的牌。
        返回是否有变化。
        """
        with self._lock:
            rows = [
                (str(m[0]), str(m[1]), str(m[2] or ""), float(m[3]))
                for m in (marks or ())
                if m and str(m[1]) in self.turn_order and str(m[2] or "")
            ]
            keys = {r[0] for r in rows}
            history = self._chain()   # “开局就有”的东西（筹码堆）不会被标记认领成一张出牌
            changed = False
            for tr in history:
                if tr.zone_source == "mark" and tr.mark_key not in keys:
                    tr.mark_key, tr.zone_source, tr.decided = None, "det", False
                    tr.conflict = False
                    if tr.label_source == "mark":
                        tr.label, tr.label_source = None, ""
                    changed = True
            taken = {tr.mark_key for tr in history if tr.zone_source == "mark"}
            for key, player, tile, t in sorted(rows, key=lambda r: r[3]):
                if key in taken:
                    continue
                cands = [
                    tr for tr in history
                    if tr.confirmed and tr.zone_source != "mark"
                    and (not tr.user_fixed or tr.zone == player)
                    and (
                        (tr.label == tile and abs(float(tr.first_t) - t) <= self.mark_window)
                        or (tr.label is None and not tr.user_fixed and abs(float(tr.first_t) - t) <= 3.0)
                    )
                ]
                if not cands:
                    continue
                tr = min(cands, key=lambda x: (abs(float(x.first_t) - t), x.seq))
                tr.zone, tr.zone_source, tr.mark_key = player, "mark", key
                tr.zone_conf = 1.0
                if tr.label is None:
                    tr.label, tr.label_source = tile, "mark"
                tr.decided, tr.zone_uncertain, tr.conflict, tr.collision = True, False, False, False
                taken.add(key)
                changed = True
            if changed:
                self._reattribute()
            return changed

    def revert(self, fix_id: Optional[int] = None) -> int:
        """撤销用户确认（按学习库记录 id；None 表示全部），这些牌恢复为自动识别。返回条数。"""
        with self._lock:
            n = 0
            for tr in self._tracks.values():
                if not tr.user_fixed or (fix_id is not None and tr.fix_id != int(fix_id)):
                    continue
                tr.user_fixed = False
                tr.fix_id = None
                if tr.hidden:
                    tr.hidden = False
                    tr.hidden_by = ""
                if tr.label_source in ("user", "memory"):
                    tr.label = None
                    tr.label_source = ""
                if tr.zone_source == "user":
                    tr.zone = ""
                    tr.zone_source = "det"
                    tr.decided = False
                n += 1
            if fix_id is not None:
                self._used_fix_ids.discard(int(fix_id))
            if n:
                self._reattribute()
            return n

    def reset(self) -> None:
        with self._lock:
            self._reset()
            self._last_t = None
