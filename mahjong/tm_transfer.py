# -*- coding: utf-8 -*-
"""TableMemory track 归属转移 / 合并 / 让位 Mixin。

从 table_memory.py 逐字抽出：拆分、落点占用、成对转移、重绑被遮挡、复活消失牌、
转移、碰撞标记与让位。所有 self.* 经 MRO 解析（跟踪主链 update/_decide/_observe、
账本、new_track、state/labels 等在其它 Mixin 或主类）。
"""
from __future__ import annotations

import contextlib
import math
from typing import Any, Mapping, Optional, Sequence

from .tm_models import ACTIVE, TENTATIVE, TileTrack
from .tm_geometry import _adjacent, tile_distance


class TableMemoryTransferMixin:
    """track 之间的归属转移、合并、重绑、复活与让位。"""

    def _split(self, tr: TileTrack, p: Mapping[str, Any], t: float) -> None:
        """嫌疑位置确实是另一张牌：拆成新轨迹（首次看到的时间按嫌疑位置第一次出现算）。"""
        new = self._new_track(tr.pending_t if tr.pending_t is not None else t, p)
        new.hits = max(2, tr.co_streak)
        new.state = ACTIVE
        new.votes = dict(tr.pending_votes)
        self._add_fix(t, new, None, f"与 #{tr.track_id} 连续 {tr.co_streak} 帧同时出现，判定为另一张牌")
        tr.co_streak = 0
        tr.pending_box, tr.pending_streak, tr.pending_votes = None, 0, {}

    def _landing_occupied(self, box: Sequence[float], subject_id: int) -> bool:
        """长跳落点上是否已经有另一条活轨迹（非本轨迹、非隐藏/开局/已拿走/已移除）。

        落点已有主时，这次“身份转移”会顶掉落点真牌的轨迹、让旧轨迹占用真牌位置（案例24：
        北风从 742 长跳到 1036，落点画面里本就有另一张活的北风）。这种情况宁可不转移，
        把这个检测交回主关联去匹配落点上的真牌。
        """
        for other in self._tracks.values():
            if other.track_id == subject_id or not other.live:
                continue
            if other.hidden or other.predeal or other.claimed or other.removed:
                continue
            ref = other.settled_box if (other.settled and other.settled_box) else other.box
            if tile_distance(box, ref) <= self.gate:
                return True
        return False

    def _pair_transfers(
        self,
        t: float,
        dets: Sequence[Mapping[str, Any]],
        free: Sequence[int],
        tracks: Sequence[TileTrack],
        prim: Mapping[int, int],
        pend: Mapping[int, int],
    ) -> tuple[set[int], dict[int, int]]:
        """身份转移：已确认的牌刚消失，1~2 秒内附近出现尺寸相近的孤立新框，且无相反证据
        → 判定为同一张牌被推走：新框继承旧轨迹的 seq、牌名、归属与用户标记，
        不新增牌河条目，也不触发“被吃碰”。返回 ``(被消耗的检测序号, {检测序号: 轨迹 id})``。

        关联依据：几何距离、尺寸、牌名候选、消失前运动方向连续性、遮挡间隔。
        - 只有一个合理候选 → 继承原轨迹；
        - 多个相似候选 / 多个新框争同一旧轨迹 / 方向相反 → 标 ``pending_association`` 进入待确认，
          创建临时新轨迹但**不自动生成牌局事件**；
        - 没有候选 → 正常新牌（真正的出牌）。
        “孤立新框”= 同一帧剩下的自由检测里没有别的框挨着它（挨着出现 2 张以上多半是吃/碰/杠
        那组牌，不是被推走的单张牌）；已被吃碰拿走/隐藏/开局就有的东西不参与转移。
        """
        used_tracks = set(prim.values()) | set(pend.values())
        olds = [
            tr for tr in tracks
            if tr.track_id not in used_tracks and tr.live and tr.confirmed
            and not tr.hidden and not tr.predeal and not tr.claimed and tr.meld_id is None
            and tr.state != TENTATIVE
            and 0.0 <= (t - float(tr.last_t)) <= self.transfer_window
        ]
        if not olds or not free:
            return set(), {}

        def _isolated(i: int) -> bool:
            box = dets[i]["box"]
            for j in free:
                if j != i and _adjacent(box, dets[j]["box"], 1.0, self.size_ratio):
                    return False
            return True

        cand: list[tuple[float, int, int]] = []
        release_map: dict[tuple[int, int], str] = {}   # (检测序号, 轨迹 id) → 近距异牌名释放时采纳的新牌名
        for i in free:
            if not _isolated(i):
                continue
            box = dets[i]["box"]
            d_tile = str(dets[i].get("tile") or "")
            d_conf = float(dets[i].get("conf") or 0.0)
            for tr in olds:
                ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
                if not _adjacent(box, ref, self.transfer_dist, self.transfer_size_ratio):
                    continue
                dist = tile_distance(box, ref)
                if dist <= max(self.gate, self.handover_dist):
                    continue   # 门限内由主关联匹配；0.45~0.9 张牌的小幅换框交给 handover 逻辑
                # 串牌守卫：非保护轨迹（非用户确认/非标记绑定/未写事件）的距离转移分两类处理。
                # 推牌的真实位移通常 ≤1.5 张牌；本视频 5 起串牌里 3 起位移 1.8~2.6 张牌。
                protected = bool(tr.user_fixed or tr.mark_key is not None or tr.event_frozen)
                if dist > self.jump_guard_dist and not protected:
                    # 类(a) 长跳：原来只要求同牌名高置信一致就放行，导致旧轨迹占用落点真牌的位置
                    # （案例24：北风 2.6 张牌跳到另一张活北风上，把真牌轨迹顶掉）。现在即便同牌名高置信，
                    # 也要检查落点是否已有别的活轨迹；有主则不转移，把这个检测交回主关联去匹配真牌。
                    same_label = bool(
                        d_tile and tr.label and d_tile == tr.label
                        and d_conf >= self.jump_guard_label_conf
                    )
                    if not same_label or self._landing_occupied(box, tr.track_id):
                        self.jump_guard_skips += 1
                        continue
                elif dist > max(self.gate, self.handover_dist) and not protected:
                    # 类(b) 近距（0.9~1.6 张牌）异牌名高置信：旧牌名应尽快释放、按新证据重识别
                    # （案例12：北风 1.33 张牌到发财牌位，检测标签=发财高置信，却一直继承“北风”到 69.268）。
                    # 位置照常跟过去，但不再继承旧牌名：进 reid 复核、首票新牌名、归属先不推进轮转。
                    if (
                        d_tile and tr.label and d_tile != tr.label
                        and d_conf >= self.jump_guard_label_conf
                    ):
                        release_map[(i, tr.track_id)] = d_tile
                # 运动方向连续性：旧轨迹消失前有速度时，位移方向应大体一致；明显相反视为相反证据
                vx, vy = getattr(tr, "vel", (0.0, 0.0))
                speed = math.hypot(vx, vy)
                dir_bonus = 0.0
                if speed >= self.assoc_min_vel:
                    ref_w = max(1.0, float(ref[2] - ref[0]))
                    dx = ((box[0] + box[2]) / 2.0 - (ref[0] + ref[2]) / 2.0) / ref_w
                    dy = ((box[1] + box[3]) / 2.0 - (ref[1] + ref[3]) / 2.0) / ref_w
                    norm = math.hypot(dx, dy)
                    if norm > 1e-6:
                        cos = (dx * vx + dy * vy) / (norm * speed)
                        if cos < -0.5:
                            continue   # 运动方向相反：相反证据，不认领
                        dir_bonus = 0.8 * max(0.0, cos)
                # 牌名一致的旧轨迹优先；牌名不一致不算“相反证据”（斜着的牌常被认错），只是不加分
                bonus = 1.5 if (d_tile and tr.label and d_tile == tr.label and d_conf >= 0.5) else 0.0
                gap = max(0.0, float(t) - float(tr.last_t))
                # 分数越高越好：距离越近、牌名一致、方向连续、间隔越短越可信
                cand.append((-dist + bonus + dir_bonus - 0.15 * gap, i, tr.track_id))

        # 没有任何旧轨迹候选的孤立新框：若附近还有刚消失的旧轨迹（只是不满足条件/被方向否决），
        # 也不能当成“新出牌”自动写事件，先标待确认。
        for i in free:
            if not _isolated(i):
                continue
            if any(c[1] == i for c in cand):
                continue
            box = dets[i]["box"]
            near_old = [
                tr.track_id for tr in olds
                if _adjacent(box, (tr.settled_box if (tr.settled and tr.settled_box) else tr.box),
                             self.transfer_dist, self.transfer_size_ratio)
            ]
            if near_old:
                dets[i]["pending_association"] = True
                dets[i]["assoc_candidates"] = near_old[:4]
                dets[i]["collision"] = True

        if not cand:
            return set(), {}
        # 每个新框的候选按分数从高到低；多个相似候选 / 多个新框争同一旧轨迹 → 歧义 → 待确认
        by_det: dict[int, list[tuple[float, int]]] = {}
        for score, i, tid in cand:
            by_det.setdefault(i, []).append((score, tid))
        best_for_track: dict[int, list[int]] = {}
        for i, items in by_det.items():
            items.sort(reverse=True)
            best_for_track.setdefault(items[0][1], []).append(i)
        consumed: set[int] = set()
        moved_map: dict[int, int] = {}
        matched = set(used_tracks)
        for i, items in by_det.items():
            items.sort(reverse=True)
            ambiguous = False
            if len(items) >= 2 and (items[0][0] - items[1][0]) < self.assoc_margin:
                ambiguous = True
            if len(best_for_track.get(items[0][1], [])) > 1:
                ambiguous = True
            if ambiguous:
                dets[i]["pending_association"] = True
                dets[i]["assoc_candidates"] = [tid for _s, tid in items[:4]]
                dets[i]["collision"] = True
                continue
            tid = items[0][1]
            tr = self._tracks.get(tid)
            if tr is None or not tr.live or tid in moved_map.values():
                continue
            matched.add(tid)
            with contextlib.suppress(Exception):
                dets[i]["assoc_score"] = round(-float(items[0][0]), 3)   # 诊断：关联分（越大越可信）
            # 类(b) 近距异牌名：位置照常转移，但旧牌名不继承，进 reid 复核（首票为新牌名）
            self._transfer(tr, dets[i], t, matched, release_label=release_map.get((i, tid)))
            consumed.add(i)
            moved_map[i] = tid
        return consumed, moved_map

    def _rebind_occluded(
        self,
        t: float,
        dets: Sequence[Mapping[str, Any]],
        free: Sequence[int],
        tracks: Sequence[TileTrack],
        prim: dict[int, int],
        pend: Mapping[int, int],
        ambiguous_dets: set[int],
    ) -> set[int]:
        """遮挡/短暂消失的旧轨迹在原位置附近重现：绑回原 track_id（仅动态链路）。

        主关联 gate=0.45 张牌、handover 只看 misses<=1、身份转移只看 >0.9 张牌：
        连续漏检 >=2 帧的轨迹在 0.45~1.0 张牌范围内重现时三条路都接不住，只能新建轨迹
        → 密集牌堆里身份一断、牌名就换到相邻牌上（Step 4 回放 280–320s 23 次切换全部牌名变化）。
        这里按 位置+尺寸+牌名+方向 综合评分重绑：
        - 唯一合理候选 → 继承原 track_id（第 4 步照常 _observe，OCCLUDED 会标 reappeared）；
        - 多个相似候选 / 多个新框争同一旧轨迹 → 标 pending_association 待确认，不强行重绑；
        - 高置信异牌名（>=0.70）是“原牌重现”的强相反证据 → 不重绑，交给新建轨迹。
        死牌身份修复 P0（开关 dead_tile_rebind，默认关）：已锁名且已确认的旧轨迹走“无牌名判据”
        几何通道——严格锁 v1 保证锁名后绝不改 tr.label，所以检测牌名与锁名不一致不能作为不重绑
        的理由；只按几何距离 + 尺寸连续性 + 时间窗接回，不改 label/seq/first_t。同物理位置已有
        活轨迹（prim/pend 已占用）时不接（防双身份）。
        返回被消耗（已重绑）的检测序号集合。
        """
        used = set(prim.values()) | set(pend.values())
        olds = [
            tr for tr in tracks
            if tr.track_id not in used and tr.live and not tr.hidden
            and not tr.predeal and not tr.claimed and tr.state != TENTATIVE
            and tr.misses >= 2
            and 0.0 <= (t - float(tr.last_t)) <= self.rebind_window
        ]
        if not olds or not free:
            return set()
        cand: list[tuple[float, int, int]] = []
        for i in free:
            if i in ambiguous_dets:
                continue   # 主关联双向歧义：保持待确认，不强行重绑
            box = dets[i]["box"]
            d_tile = str(dets[i].get("tile") or "")
            d_conf = float(dets[i].get("conf") or 0.0)
            for tr in olds:
                ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
                if not _adjacent(box, ref, self.rebind_dist, self.size_ratio):
                    continue
                # 死牌身份修复 P0（dead_tile_rebind 开关）：已锁名且已确认的旧轨迹走几何通道，
                # 但必须过方向判别（任务一，修真机 rel_dr 掉分：几何回绑把相邻牌错接进旧身份）：
                # 只有 (a) 检测无牌名；(b) 检测牌名 == 已锁 label；(c) 尺寸连续（宽高比差
                # ≤ size_ratio）且归一位移 ≤ 0.5 张牌 之一才放行；异名高置信在任何距离都拒。
                # 同物理位置已有活轨迹时不接：该检测必然已被 prim/pend 占用并在 used 中排除，
                # 此处只放宽异名否决，仍保留一对一与歧义门（见下方 by_det 判定）。
                geo_locked = bool(
                    getattr(self, "dead_tile_rebind", False)
                    and tr.label is not None and tr.confirmed
                )
                if geo_locked:
                    if tile_distance(box, ref) > self.dead_tile_rebind_dist:
                        continue
                    _bw, _bh = float(box[2] - box[0]), float(box[3] - box[1])
                    _rw, _rh = float(ref[2] - ref[0]), float(ref[3] - ref[1])
                    if _bw > 0 and _rw > 0 and _bh > 0 and _rh > 0:
                        _ar_box = _bw / _bh
                        _ar_ref = _rw / _rh
                        _ar_ok = max(_ar_box, _ar_ref) / min(_ar_box, _ar_ref) <= self.size_ratio
                    else:
                        _ar_ok = False
                    if not (not d_tile or d_tile == tr.label
                            or (_ar_ok and tile_distance(box, ref) <= 0.5)):
                        continue   # 异名且尺寸/位移不连续：多半是落在这附近的另一张新牌
                elif d_tile and tr.label and d_tile != tr.label and d_conf >= 0.70:
                    continue   # 高置信异牌名：多半是落在这附近的另一张新牌
                dist = tile_distance(box, ref)
                bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
                rw, rh = float(ref[2] - ref[0]), float(ref[3] - ref[1])
                size_term = 0.0
                if min(bw, bh, rw, rh) > 0.0:
                    size_term = 0.30 * (min(bw, rw) / max(bw, rw)) * (min(bh, rh) / max(bh, rh))
                bonus = 0.8 if (d_tile and tr.label and d_tile == tr.label and d_conf >= 0.5) else 0.0
                vx, vy = tr.vel
                speed = math.hypot(vx, vy)
                dir_bonus = 0.0
                if speed >= self.assoc_min_vel:
                    ref_w = max(1.0, rw)
                    dx = ((box[0] + box[2]) / 2.0 - (ref[0] + ref[2]) / 2.0) / ref_w
                    dy = ((box[1] + box[3]) / 2.0 - (ref[1] + ref[3]) / 2.0) / ref_w
                    norm = math.hypot(dx, dy)
                    if norm > 1e-6:
                        cos = (dx * vx + dy * vy) / (norm * speed)
                        dir_bonus = 0.30 * max(0.0, cos)
                gap = max(0.0, float(t) - float(tr.last_t))
                cand.append((-dist + size_term + bonus + dir_bonus - 0.15 * gap, i, tr.track_id))
        if not cand:
            return set()
        by_det: dict[int, list[tuple[float, int]]] = {}
        for score, i, tid in cand:
            by_det.setdefault(i, []).append((score, tid))
        best_for_track: dict[int, list[int]] = {}
        for i, items in by_det.items():
            items.sort(reverse=True)
            best_for_track.setdefault(items[0][1], []).append(i)
        consumed: set[int] = set()
        for i, items in by_det.items():
            ambiguous = (
                (len(items) >= 2 and (items[0][0] - items[1][0]) < self.assoc_margin)
                or len(best_for_track.get(items[0][1], [])) > 1
            )
            if ambiguous:
                dets[i]["pending_association"] = True
                dets[i]["assoc_candidates"] = [tid for _s, tid in items[:4]]
                dets[i]["collision"] = True
                continue
            tid = items[0][1]
            prim[i] = tid
            consumed.add(i)
            # 唯一候选重绑成功：解除“附近有刚消失旧轨迹”的保守待确认标记
            dets[i]["pending_association"] = False
            dets[i]["collision"] = False
            dets[i]["assoc_candidates"] = []
            with contextlib.suppress(Exception):
                dets[i]["assoc_score"] = round(float(items[0][0]), 3)
        return consumed

    def _revive_gone(
        self,
        t: float,
        dets: Sequence[Mapping[str, Any]],
        free: Sequence[int],
        tracks: list[TileTrack],
        prim: dict[int, int],
        pend: Mapping[int, int],
        ambiguous_dets: set[int],
    ) -> set[int]:
        """已确认后离开画面（长时间漏检进 ``_gone``）的牌重现：复活原轨迹，不新建。

        背景：已确认的牌被手挡住/被推走一段时间后（misses >= remove_locked_after）会进 ``_gone``
        并从 ``_tracks`` 删除。之后它再被检测到时，主关联/遮挡重绑/身份转移都看不到它，只能新建
        一条轨迹 → 同一张牌在 ``history_rows()``（“未归属”栏）里出现两次，且新条目排在队尾导致
        顺序错乱。这里在“建新轨迹”之前，把与 ``_gone`` 轨迹对得上的检测绑回原 track_id：保留原
        track_id / seq / first_t / 牌名 / 归属 / 用户标记，历史里只有一条。

        R8-P11B（阶段 B）放宽为两条路径，都必须过“一对一 + 无歧义”：
        1) **原位重现**：位移 ≤ revive_gone_dist（0.75 张牌）、尺寸相近；异名且 conf≥0.50 视为新牌；
        2) **被推动后重现**：位移 (revive_gone_dist, revive_gone_move_dist=1.8] 张牌，且
           - 尺寸相近（_adjacent / size_ratio）；
           - 位移方向与本帧其它已确认轨迹的位移同向（cos≥0.8、幅度差≤0.6 张牌）——即“本帧确实有
             一排牌被推走”的局部运动证据；没有局部运动证据的位移不复活；
           - 异名时：conf ≥ revive_gone_conf（0.70）一票否决（当新牌）；conf < 0.70 的异名不能单独作为
              resurrection 依据——本路径本身就以位移 + 局部运动 + 尺寸 + 时间窗为复合证据；
            没有牌名时只认几乎重合的原位（≤0.40 张牌）。
        3) 一对一：按得分（-位移 + 同名加分）贪心，一个旧 track_id 只能复活一个检测；一个检测对多条旧
           轨迹 / 多条检测争同一条旧轨迹 / 分差 < assoc_margin → 该检测标 ``pending_association`` +
           ``collision`` + ``assoc_candidates``（建临时待确认轨迹，不强制选一个）。
        死牌身份修复 P0（开关 dead_tile_rebind，默认关）：已锁名且已确认的 _gone 轨迹走“无牌名判据”
        几何复活通道——异名/无牌名不再一票否决（严格锁 v1 锁名后绝不改 label）；仍须过原位/局部运动
        复合证据 + 一对一 + 无歧义门。复活不改 label/seq/first_t。
        返回被消耗（已复活）的检测序号集合。
        """
        used = set(prim.values()) | set(pend.values())
        olds = [
            tr for tr in self._gone
            if tr.confirmed and not tr.hidden and not tr.claimed and not tr.retracted
            and tr.meld_id is None and not tr.pending_association
            and not self._is_predeal(tr) and tr.track_id not in used
            and 0.0 <= (t - float(tr.last_t)) <= self.revive_gone_window
        ]
        if not olds or not free:
            return set()

        # 本帧局部运动：已被匹配上的已确认轨迹的位移向量（按框宽归一，单位=张牌）。
        # 新弃牌落在牌河边上会把整排旧牌同向推走——待复活旧牌的位移要能被这组向量解释。
        motion: list[tuple[float, float]] = []
        for di, tid in list(prim.items()) + list(pend.items()):
            trk = self._tracks.get(int(tid))
            if trk is None or trk.state == TENTATIVE:
                continue
            ref = trk.settled_box if (trk.settled and trk.settled_box) else trk.box
            w = max(1.0, float(ref[2]) - float(ref[0]))
            db = dets[di]["box"]
            mv = (((db[0] + db[2]) - (ref[0] + ref[2])) / 2.0 / w,
                  ((db[1] + db[3]) - (ref[1] + ref[3])) / 2.0 / w)
            if (mv[0] ** 2 + mv[1] ** 2) ** 0.5 >= 0.35:
                motion.append(mv)

        def _dir_ok(vec: tuple[float, float]) -> bool:
            mag = (vec[0] ** 2 + vec[1] ** 2) ** 0.5
            if mag < 0.35:
                return False
            for mv in motion:
                mm = (mv[0] ** 2 + mv[1] ** 2) ** 0.5
                if mm < 1e-6:
                    continue
                if (vec[0] * mv[0] + vec[1] * mv[1]) / (mag * mm) >= 0.8 and abs(mag - mm) <= 0.6:
                    return True
            return False

        cand: list[tuple[float, int, int]] = []
        for i in free:
            if i in ambiguous_dets:
                continue
            box = dets[i]["box"]
            d_tile = str(dets[i].get("tile") or "")
            d_conf = float(dets[i].get("conf") or 0.0)
            for tr in olds:
                ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
                dist = tile_distance(box, ref)
                if dist > self.revive_gone_move_dist:
                    continue
                if not _adjacent(box, ref, self.revive_gone_move_dist, self.size_ratio):
                    continue
                w = max(1.0, float(ref[2]) - float(ref[0]))
                vec = (((box[0] + box[2]) - (ref[0] + ref[2])) / 2.0 / w,
                       ((box[1] + box[3]) - (ref[1] + ref[3])) / 2.0 / w)
                in_place = dist <= self.revive_gone_dist
                displaced = (not in_place) and _dir_ok(vec)
                if not (in_place or displaced):
                    continue    # 原位不够近，或位移没有本帧局部运动同向证据 → 不复活
                label_same = bool(d_tile and tr.label and d_tile == tr.label)
                # 阶段 A：用户手动纠错 / 事件冻结 / 绑定标记的旧轨迹身份最高优先级——
                # 重现时即使检测模型给出的牌名与用户结论不同，也不能因“异名高置信”被一票否决掉，
                # 否则会把用户改过的牌误当新牌重建（丢掉 user_fixed / mark_key / seq / first_t）。
                protected = bool(tr.user_fixed or tr.event_frozen or tr.mark_key is not None)
                # 死牌身份修复 P0（dead_tile_rebind 开关）：已锁名且已确认的 _gone 轨迹走几何复活通道，
                # 仍须过上面原位/局部运动复合证据 + 一对一 + 无歧义门，复活不改 label/seq/first_t。
                # 方向判别（任务一，修真机 rel_dr 掉分：原位异名接管）：几何放行只在原位
                # （in_place）且满足 (a) 检测无牌名；(b) 检测牌名 == 已锁 label；(c) 尺寸连续
                # （宽高比差 ≤ size_ratio）且归一位移 ≤ 0.5 张牌 之一时才放行；异名高置信
                # 在 in_place 也必须拒。displaced 路径仍走原异名门。
                geo_locked = bool(
                    getattr(self, "dead_tile_rebind", False)
                    and tr.label is not None and tr.confirmed and in_place
                )
                if geo_locked:
                    if not (not d_tile or label_same):
                        _bw, _bh = float(box[2] - box[0]), float(box[3] - box[1])
                        _rw, _rh = float(ref[2] - ref[0]), float(ref[3] - ref[1])
                        _ar_ok = bool(
                            _bw > 0 and _rw > 0 and _bh > 0 and _rh > 0
                            and max(_bw / _bh, _rw / _rh) / min(_bw / _bh, _rw / _rh) <= self.size_ratio
                        )
                        if not (_ar_ok and dist <= 0.5):
                            continue   # 异名且尺寸/位移不连续：当另一张新牌，不复活旧身份
                elif not protected:
                    if d_tile and tr.label and not label_same:
                        if d_conf >= self.revive_gone_conf:
                            continue    # 异名且置信度不低（>=0.70）：一票否决，当另一张新牌
                        if in_place and d_conf >= 0.50:
                            continue    # 原位 + 中置信异名：证据不足
                    if not d_tile:
                        if not in_place or dist > 0.40:
                            continue    # 没有牌名：只认几乎重合的原位
                score = -dist + (0.5 if (label_same or protected or geo_locked) else 0.0)
                cand.append((score, i, tr.track_id))
        if not cand:
            return set()

        by_det: dict[int, list[tuple[float, int]]] = {}
        for score, i, tid in cand:
            by_det.setdefault(i, []).append((score, tid))
        best_for_track: dict[int, list[int]] = {}
        for i, items in by_det.items():
            items.sort(reverse=True)
            best_for_track.setdefault(items[0][1], []).append(i)
        consumed: set[int] = set()
        revived_tracks: set[int] = set()
        for i, items in by_det.items():
            items.sort(reverse=True)
            tid = items[0][1]
            ambiguous = (
                (len(items) >= 2 and (items[0][0] - items[1][0]) < self.assoc_margin)
                or len(best_for_track.get(tid, [])) > 1
                or tid in revived_tracks
            )
            if ambiguous:
                # 歧义：不强制选一个。该检测标待确认（后续 _new_track 会建临时待确认轨迹，不进牌河/不出事件）
                dets[i]["pending_association"] = True
                dets[i]["collision"] = True
                dets[i]["assoc_candidates"] = [t_id for _s, t_id in items[:4]]
                continue
            tr = next((x for x in olds if x.track_id == tid), None)
            if tr is None or tr.track_id in used:
                continue
            d_tile = str(dets[i].get("tile") or "")
            _rev_dist = tile_distance(dets[i]["box"], tr.box)
            with contextlib.suppress(ValueError):
                self._gone.remove(tr)
            tr.removed = False
            tr.misses = 0
            tr.state = ACTIVE
            tr.last_t = float(t)
            tr.reappeared = True
            tr.settled = False
            tr.settled_box = None
            tr.reid_active = False
            tr.reid_votes = {}
            tr.reid_hits = 0
            tr.moving = False
            self._tracks[tr.track_id] = tr
            tracks.append(tr)   # 第 4 步照常 _observe 更新位置/牌名证据
            prim[i] = tr.track_id
            dets[i]["pending_association"] = False
            dets[i]["collision"] = False
            dets[i]["assoc_candidates"] = []
            used.add(tr.track_id)
            revived_tracks.add(tr.track_id)
            consumed.add(i)
            self.last_change = True
            self.revivals.append({
                "t": round(float(t), 3), "track_id": tr.track_id, "label": tr.label or "",
                "det_tile": d_tile, "det_conf": round(float(dets[i].get("conf") or 0.0), 3),
                "dist": round(float(_rev_dist), 3),
                "same_label": bool(d_tile and tr.label and d_tile == tr.label),
                "box": [round(float(v), 1) for v in dets[i]["box"]],
            })
            self.revivals = self.revivals[-200:]
        return consumed

    def _transfer(
        self, tr: TileTrack, det: Mapping[str, Any], t: float, matched_ids: Optional[set[int]] = None,
        release_label: Optional[str] = None,
    ) -> None:
        """同一张牌被推走：位置由第 4 步的 ``_observe`` 跟到新框；seq / 牌名 / 归属 / 用户标记全部保留，
        不新增牌河条目（本帧这个检测会作为该轨迹的匹配，不再新建轨迹）。

        ``release_label`` 非空时（类(b) 近距异牌名高置信）：旧牌名立即释放进 reid 复核，
        归属暂不推进轮转（``zone_uncertain=True``），由后续帧一致证据按 ``_maybe_reid`` 采纳新牌名。
        用户确认 / 标记绑定 / 事件冻结的轨迹不会走到这里（调用方已排除）。
        """
        ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
        dist = tile_distance(det["box"], ref)
        tr.moved = True
        tr.moved_t = float(t)
        tr.shift_t = float(t)
        if det.get("assoc_score") is not None:
            with contextlib.suppress(Exception):
                tr.assoc_score = round(float(det.get("assoc_score")), 3)
        tr.moving = True
        tr.moving_streak = 0
        tr.jump_streak = 0
        tr.reid_active = False
        tr.reid_votes = {}
        tr.reid_hits = 0
        tr.reid_stable = 0
        if release_label:
            # 旧牌名不当场改写（保证据门槛），但启动复核：新牌名第一票，归属先挂起
            tr.reid_active = True
            tr.reid_votes = {release_label: float(det.get("conf") or 0.0) * self._weight}
            tr.reid_hits = 1
            tr.zone_uncertain = True
            tr.owner_unknown = True
            self.last_change = True
        tr.settled = False
        tr.settled_box = None
        tr.move_streak = 0
        tr.stable_streak = 0
        tr.pending_box, tr.pending_streak, tr.pending_votes, tr.co_streak = None, 0, {}, 0
        self.last_change = True
        self.transfers.append({
            "t": round(float(t), 3), "track_id": tr.track_id, "tile": tr.label or "",
            "zone": tr.zone, "dist": round(dist, 2),
            "from": [round(float(v), 1) for v in ref],
            "to": [round(float(v), 1) for v in det["box"]],
        })
        self.transfers = self.transfers[-30:]
        # 回放/跳转后：按“牌名 + 尺寸 + 首次时间”把用户以前对这张牌的纠正恢复回来
        self._restore_by_tile(tr)
        self._mark_collision(t, tr, det["box"], matched_ids)

    def _mark_collision(
        self, t: float, subject: TileTrack, box: Sequence[float],
        matched_ids: Optional[set[int]] = None,
    ) -> list[TileTrack]:
        """碰撞隔离：落点周围（≤ ``collision_radius`` 张牌）还有别的旧轨迹同时位移、消失或新出现
        → 这一片进入“碰撞重组”：涉及的牌全部 ``zone_uncertain=True``（HUD 问号、不进牌河、
        不推进轮转），等用户点待确认或手来向证据足够再判定。用户确认过 / 绑定了标记的牌
        保持自己的牌名与归属不变（保身份优先）。返回受影响的轨迹列表。
        """
        if subject.event_frozen:
            # 已写入牌局事件的牌：画面位置可以变，牌名/归属/事件不变，也不牵连别人进碰撞重组
            return []
        if self.live_tracking:
            # 动态链路：牌被推走是每张弃牌都会发生的常态，不能再把周围一圈静止的牌都牵连进碰撞区
            # （否则每来一张新牌，牌河里一大片牌就翻成待确认、轮转链反复断）。这里只给“本帧大幅移动
            # 且归属尚未锁定”的牌自己一个短暂的待确认，稳定 2 帧后由 _resolve_live_flags 自动解除重判。
            if subject.user_fixed or subject.mark_key is not None or subject.owner_locked:
                return []
            subject.collision = True
            subject.collision_stable = 0
            self.last_change = True
            return [subject]
        matched = set(matched_ids or ())
        matched.add(subject.track_id)
        involved: list[TileTrack] = [subject]
        for tr in self._tracks.values():
            if tr.track_id == subject.track_id or not tr.live or tr.predeal or tr.hidden:
                continue
            if tr.event_frozen:
                continue
            ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
            if tile_distance(ref, box) > self.collision_radius:
                continue
            moved_now = bool(tr.moved) and (t - float(tr.moved_t)) <= self.transfer_window
            unmatched = tr.track_id not in matched
            # 同时消失：这一帧没匹配上（转移/大位移发生时旁边本来在的牌不见了，多半是被撞走/压住）
            # 动态模式下单帧漏检很常见（被手挡一下/检测抖动），只把“上一帧就已经没看到”的算消失，
            # 避免一帧漏检把旁边静止的牌全标成碰撞区（随后可由 _resolve_live_flags 自动解除）。
            disappeared = unmatched and (t - float(tr.last_t)) <= self.transfer_window
            if self.live_tracking:
                # 动态模式：牌被推走是常态（每张弃牌都会推进牌堆），只有“本帧真的在动”的牌才进碰撞区；
                # 单帧漏检/本帧新出现的牌不牵连（否则整桌每几秒就全标碰撞，轮转链永久待确认）。
                disappeared = False
                moved_now = bool(tr.moved) and abs(float(tr.moved_t) - float(t)) < 1e-6
                just_new = False
                shifted = tr.shift_t > 0.0 and abs(float(tr.shift_t) - float(t)) < 1e-6
            else:
                just_new = abs(float(tr.first_t) - float(t)) < 1e-6
                shifted = tr.shift_t > 0.0 and (t - float(tr.shift_t)) <= self.transfer_window
            if moved_now or disappeared or just_new or shifted:
                involved.append(tr)
        if len(involved) < 2:
            return []
        marked = 0
        for tr in involved:
            if tr.user_fixed or tr.mark_key is not None or tr.event_frozen:
                continue   # 保身份优先：用户确认过/标记过/已写入牌局事件的牌不被标问号、不被改写
            if self.live_tracking and tr.owner_locked:
                continue   # 动态链路：已经确定归属的牌不因旁边牌被推走而翻成待确认（避免历史牌河反复重排）
            tr.collision = True
            tr.zone_uncertain = True
            tr.owner_unknown = True
            marked += 1
        if marked:
            self.last_change = True
            self._need_reattribute = True
            if self.live_turn_recovery:
                self._break_turn_recovery()
        return involved

    def _handover(self, tr: TileTrack, t: float, matched_ids: Optional[set[int]] = None) -> None:
        """认定是同一张牌换了检测框：轨迹不动，位置跟到新的框上。
        大幅移动不再立即清空牌名：用户确认过 / 绑定标记 / 已写入牌局事件的牌只更新位置；
        其余进入“移动 + 多帧复核”，证据足够且一致才改判，冲突时保留原牌名与多个候选。"""
        old_box, new_box = list(tr.box), list(tr.pending_box or [])
        tr.pending_box, tr.pending_streak, tr.pending_votes = None, 0, {}
        if not new_box:
            return
        moved_far = tile_distance(new_box, old_box) > self.unlock_move
        tr.box = new_box
        if moved_far:
            tr.moved = True
            tr.moved_t = float(t)
            tr.shift_t = float(t)
            tr.moving = True
            tr.moving_streak = 0
            tr.settled = False
            tr.settled_box = None
            tr.move_streak = 0
            tr.stable_streak = 0
            self.last_change = True
            if not (tr.user_fixed or tr.mark_key is not None or tr.event_frozen):
                tr.reid_active = True
                tr.reid_votes = {}
                tr.reid_hits = 0
                tr.reid_stable = 0
            self._restore_by_tile(tr)
            self._mark_collision(t, tr, new_box, matched_ids)
