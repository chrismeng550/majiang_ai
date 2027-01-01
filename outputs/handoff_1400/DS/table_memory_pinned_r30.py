# -*- coding: utf-8 -*-
"""牌桌记忆：把逐帧检测变成“桌上有哪些牌、谁打的、什么顺序”。

为什么需要
----------
自动识别每秒给出一帧的桌面牌检测结果（牌名、归属、置信度、框）。同一个模型对同一张静止
的牌，不同帧可能给出不同牌名，逐帧展示就会“闪烁”，用户的纠正也只能管几秒。牌打上桌后
没人要就不会动，所以正确的做法是**记住这张牌**，而不是每一帧重新认一遍。

做法
----
1. **跟踪**：每张上桌的牌是一条 ``TileTrack``。镜头会动，所以先用特征点估计上一帧到
   当前帧的全局运动（``estimate_motion``），把旧牌的位置推到当前帧，再按位置一对一匹配。
   同一张牌在相邻两帧里框可能跳半个牌位，而紧挨着落下的两张新牌中心也只差半个牌位，
   光看位置分不清——所以“老牌刚才还在、这一帧没看到，旁边却冒出一个孤立的新框”先当作
   “同牌换框”嫌疑，连续几帧只在嫌疑位置看到才认定是同一张牌；主框和嫌疑框连续几帧同时
   出现才拆成两张牌。
2. **证据累加与锁定**：未确认的牌把每帧的牌名按置信度加权投票，份额达到阈值就“锁定”；
   锁定的牌不再重新分类，后续帧只更新位置（识别线程也据此跳过这些牌的分类复核）。
3. **容错**：只出现一帧的检测不建记忆；被手挡住几帧的牌保留为“遮挡”，不会因为暂时看不到
   就消失；长时间消失才移除（被吃/碰/杠拿走）。
4. **归属按麻将轮转规则判定**：一张牌连续看到几帧、确认是桌上真实的牌之后，才判定是谁打的
   （手牌证据 → 轮转顺序 → 吃碰），见 ``TableMemory``。误检、重复框不会再把“轮到谁”推乱。
5. **规则纠错**：同一种牌（含本家手牌）不可能超过 4 张；超出的那张把置信度最低的改判为
   它的次选牌名，并记一条可解释的“自动纠正”。
6. **用户纠正按牌保存**：用户确认/忽略的是这条 track（而不是某一秒的某个框），这张牌后续
   一直有效；被忽略的东西继续吸收同位置的检测，不用反复忽略。回放后同一时刻再次出现时通过
   ``memory_lookup`` 自动恢复；改了某张牌的归属，后面的牌按新顺序自动重推。

本模块只做逻辑（运动估计用到 OpenCV），不依赖识别模型与数据库；持久化由调用方通过
``memory_lookup`` / ``on_user_fix`` 回调接入。
"""
from __future__ import annotations

import contextlib
import math
import os
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from .capabilities import env_flag_truthy, env_release_hits
from .diagnostics import event_status_of, owner_confidence
# 领域模型与状态查询 Mixin 已抽出；re-export 保证 `from mahjong.table_memory import TileTrack/ZONES/...` 不变
from .tm_models import (ACTIVE, OCCLUDED, TENTATIVE, ZONES, TileTrack)  # noqa: F401
from .tm_state import TableMemoryStateMixin  # noqa: F401
from .tm_turn import TableMemoryTurnMixin  # noqa: F401
from .tm_melds import TableMemoryMeldsMixin  # noqa: F401
from .tm_history import TableMemoryHistoryMixin
from .tm_user import TableMemoryUserMixin
from .tm_labels import TableMemoryLabelsMixin
from .tm_transfer import TableMemoryTransferMixin
from .tm_stale import TableMemoryStaleMixin  # noqa: F401





# 几何与帧间运动工具已抽到 tm_geometry.py；此处 re-export 保证对外导入路径不变
from .tm_geometry import (  # noqa: F401
    _ORB, _ORB_LOCK, _adjacent, _area, _center, _plausible, _size, _small_gray,
    as_box, box_covered, box_iou, estimate_motion, tile_distance, warp_box,
)
from .tm_init import TableMemoryInitMixin  # noqa: F401
from .tm_live_flags import TableMemoryLiveFlagsMixin  # noqa: F401
from .tm_hand_lock import HandLock, HandStabilizer  # noqa: F401


class TableMemory(TableMemoryStateMixin, TableMemoryTurnMixin, TableMemoryMeldsMixin, TableMemoryHistoryMixin, TableMemoryUserMixin, TableMemoryLabelsMixin, TableMemoryTransferMixin, TableMemoryStaleMixin, TableMemoryInitMixin, TableMemoryLiveFlagsMixin):
    """线程安全的牌桌状态：跟踪、锁定、轮转归属、规则纠错、按牌保存用户纠正。

    归属怎么定
    ----------
    “轮到谁”不跟着原始检测走。一张牌要连续被看到 ``min_hits`` 帧、确认是桌上真实的一张牌之后，
    才按麻将轮转规则判定是谁打的：

    - 本家手牌刚好少了一张 → 是我打的（手牌证据最可靠）；
    - 不知道上一张是谁打的（刚开始 / 跳转后）→ 只给一个画面区域的猜测，标“待确认”；
    - 上一张弃牌已经不在桌上（被吃/碰/杠拿走）→ 出牌的是吃碰的人，系统不知道是谁，
      先按“上一位的下家”猜测并标“待确认”；
    - 其余情况严格按逆时针轮转：上一家的下家。

    同一个人不可能连出两张，所以自动判定的结果永远不会和上一张相同。用户确认了某张牌的归属
    （或记了一条“谁打了什么”的标记，见 ``sync_marks``）之后，后面所有自动判定的牌都按新的顺序
    重新推一遍（``_reattribute``），不用逐张纠正；拿不准的牌标“待确认”等用户点一下。

    开局
    ----
    没发牌就不可能有人出牌。识别到本家手牌（= 发牌，或用户记了一条出牌）之前上桌的检测一律
    不算牌；发牌那一刻已经在桌上待了一会儿的东西（筹码堆、骰子盘）固定为“开局就有”
    （``predeal``），整局都不计数、不进牌河顺序——开局几秒的筹码不会再被记成谁的出牌，
    也不会因为“在桌上待久了”就变成牌。
    """
    def _chain(self) -> list[TileTrack]:
        """进入牌河顺序的牌：已确认、不是“开局就有”的东西、不是副露/副露带待识别牌、不是身份待确认，按上桌顺序。"""
        out = []
        for tr in self._history():
            if getattr(tr, "ghost_stale", False):   # ML R11：已释放的陈旧错位行不再进牌河链（开关关时恒 False）
                continue
            if self._is_predeal(tr) or tr.meld_id is not None or tr.pending_association:
                continue
            if self.live_tracking and tr.zone_source == "meld_zone" and tr.meld_id is None:
                # 副露带里刚出现、暂列副露候补的明牌：先不算弃牌、不进轮转；若 6 秒内没凑成
                # 吃/碰/杠，_decide 会把它当普通牌处理（避免副露带里长期单个牌永远待确认）
                # Step5B：live_ambiguity_pass 时超过 6 秒仍未成组的候补必须回到链里，否则会永久卡住。
                _now = float(self._last_t if self._last_t is not None else 0.0)
                if not (self.live_ambiguity_pass and _now - float(tr.first_t) > 6.0):
                    continue
            out.append(tr)
        return out

    def _new_track(self, t: float, d: Mapping[str, Any]) -> TileTrack:
        track = TileTrack(
            track_id=self._next_id, seq=self._next_seq, box=list(d["box"]), zone="",
            first_t=t, first_box=list(d["box"]), last_t=t, det_zone=str(d.get("zone") or ""),
            origin_zone=str(d.get("origin_zone") or ""),
            origin_conf=float(d.get("origin_conf") or 0.0),
            origin_side=str(d.get("origin_side") or ""),
            origin_samples=int(d.get("origin_samples") or 0),
            origin_ambiguous=bool(d.get("origin_ambiguous")),
        )
        if track.origin_zone not in ZONES:
            track.origin_zone = ""
            track.origin_conf = 0.0
        track.det_id = d.get("det_id")
        track.det_conf = float(d.get("det_conf") or d.get("conf") or 0.0)
        track.det_tile = str(d.get("det_tile") or d.get("tile") or "")
        track.cls_top3 = [dict(x) for x in (d.get("cls_top3") or []) if isinstance(x, Mapping)][:3]
        track.cls_conf = 0.0 if d.get("cls_skipped") else float(d.get("cls_conf") or d.get("conf") or 0.0)
        if not d.get("cls_skipped"):
            track.cls_box = list(d["box"])
            track.cls_t = float(t)
        if d.get("collision"):
            # 落点周围正在发生碰撞：新牌归属先标问号，等用户点或证据足够
            track.collision = True
            track.zone_uncertain = True
            track.owner_unknown = True
        if self.gaze_guard and self.view_state == "realign":
            # R8-P15：视野刚回来、还没确认可信对齐 → 新框先挂起，不能把旧牌重记成新牌
            # （等重配准成功或挂起窗口结束后再正常建条目）。
            d = dict(d)
            d["pending_association"] = True
            d["collision"] = True
            d["assoc_candidates"] = list(d.get("assoc_candidates") or [])
        if d.get("pending_association"):
            # 身份关联有歧义（多个旧目标都可能匹配 / 无法确认）：先建临时轨迹，
            # 归属标问号、不进牌河、不推进轮转，也不自动生成牌局事件。
            track.pending_association = True
            track.collision = True
            track.zone_uncertain = True
            track.owner_unknown = True
            track.assoc_candidates = [int(x) for x in (d.get("assoc_candidates") or [])]
        if self.live_turn_recovery and (
            track.pending_association or track.collision or track.origin_ambiguous
        ):
            # 真实的关联歧义 / 碰撞 / 手来向歧义：必须保持待确认，并打断轮转链自洽恢复的连续计数
            self._break_turn_recovery()
        self._next_id += 1
        self._next_seq += 1
        track.hits = 1
        if d.get("tile"):
            weight = d.get("conf", 0.0) * self._weight
            if self.quality_weighting:
                weight = self._evidence_weight(track, d, t, weight)
            if weight > 0.0:
                track.votes[d["tile"]] = weight
        self._restore(track)
        self._tracks[track.track_id] = track
        self.last_change = True
        return track

    def _prune_duplicates(self) -> None:
        """两条轨迹高度重叠说明是同一张牌的重复检测：保留先出现的，合并证据与结论。

        空间预筛（严格等价、不改变任何合并判定）：先缓存每条轨迹的几何量，再用
        无相交（IoU=0）与 ``tile_distance>0.30`` 的必要条件跳过绝大多数远距对，
        避免 O(L^2) 全量调用 ``box_iou`` / ``tile_distance``。
        """
        tracks = sorted(self._live(), key=lambda tr: tr.seq)
        geo: dict[int, tuple[float, float, float, float]] = {}
        for tr in tracks:
            b = tr.box
            geo[tr.track_id] = ((float(b[0]) + float(b[2])) * 0.5,
                                (float(b[1]) + float(b[3])) * 0.5,
                                max(1.0, float(b[2]) - float(b[0])),
                                max(1.0, float(b[3]) - float(b[1])))
        for i, a in enumerate(tracks):
            acx, acy, aw, ah = geo[a.track_id]
            for b in tracks[i + 1:]:
                if b.removed or a.removed:
                    continue
                bcx, bcy, bw, bh = geo[b.track_id]
                mw = aw if aw >= bw else bw
                mh = ah if ah >= bh else bh
                # 相交的必要门：不相交则 IoU=0；与 tile_distance 的 0.30 门一起预筛
                if abs(acx - bcx) >= 0.5 * (aw + bw) or abs(acy - bcy) >= 0.5 * (ah + bh):
                    continue
                dup = box_iou(a.box, b.box) >= 0.60
                if not dup and self.live_tracking:
                    if abs(acx - bcx) > 0.30 * mw or abs(acy - bcy) > 0.30 * mh:
                        continue
                    # 动态视频的合并框/碎框可能 IoU 不高但中心几乎重合：同牌名中心 ≤0.30 张牌，
                    # 或不同牌名中心 ≤0.18 张牌，按同一张牌的重复检测合并（相邻牌中心约 0.6~1.0 张牌）。
                    la = str(a.label or self._top(a)[0] or "")
                    lb = str(b.label or self._top(b)[0] or "")
                    dx = abs(acx - bcx) / mw
                    dy = abs(acy - bcy) / mh
                    d = dx if dx >= dy else dy
                    dup = (bool(la and lb and la == lb) and d <= 0.30) or d <= 0.18
                if not dup:
                    continue
                if self._is_predeal(a) != self._is_predeal(b):
                    continue   # 一个是“开局就有”的东西、一个是牌：不是同一张的重复检测，不合并
                if a.user_fixed or b.user_fixed or a.mark_key is not None or b.mark_key is not None:
                    # 保身份优先：用户确认过 / 绑定了标记的轨迹绝不与别的轨迹合并（牌名/归属不被改写）
                    continue
                if a.event_frozen or b.event_frozen:
                    # 已写入牌局事件的轨迹身份固定，不能与别的轨迹合并
                    continue
                if a.label is None and not a.user_fixed:
                    for tile, v in b.votes.items():
                        a.votes[tile] = a.votes.get(tile, 0.0) + v
                if b.user_fixed and not a.user_fixed:
                    # 用户确认过的是哪一条都一样，把结论搬到保留下来的这条上
                    a.label, a.label_source = b.label, b.label_source
                    a.zone, a.zone_source = b.zone, b.zone_source
                    a.fix_id, a.user_fixed = b.fix_id, True
                if b.confirmed and not a.confirmed:
                    a.confirmed, a.confirm_t, a.confirm_frame = True, b.confirm_t, b.confirm_frame
                if b.decided and not a.decided:
                    (a.zone, a.zone_source, a.zone_uncertain, a.decided,
                     a.ev_hand, a.ev_claim) = (b.zone, b.zone_source, b.zone_uncertain, True, b.ev_hand, b.ev_claim)
                elif b.decided and a.decided:
                    self._need_reattribute = True
                if b.settled and not a.settled:
                    a.settled, a.settled_box = True, b.settled_box
                b.removed = True

    def _decide(self, tr: TileTrack, prev: Optional[TileTrack], t: float, *, replay: bool) -> None:
        """判定一张已确认的牌是谁打的。

        证据优先级（从强到弱）：
        1. 本家手牌刚好少了一张 → 我打的（最可靠）；
        2. 手来向（看谁的手从哪一侧伸进来放的）→ 对应玩家；与轮转一致或开局第一张时可信，
           与“已确定的轮转”不一致时说明可能有人吃碰漏了、或手来向误判 → 标待确认，不硬判；
        3. 严格按逆时针轮转（同一个人不连出两张）；
        4. 什么证据都没有（开局第一张且没拍到谁的手）→ 只给画面区域猜测并标待确认。
        拿不准的牌 ``zone_uncertain=True``，在 HUD 里列进“待确认（?）”。
        """
        was_decided = tr.decided
        turn_was_certain = self._turn_certain
        # Step5B：副露接棒锚点（上家碰白板后下一张由上家打）。超过 12s 未消费则过期。
        if self.live_meld_turn and self._meld_override in ZONES and self._meld_override_t is not None:
            if t - float(self._meld_override_t) > 12.0:
                self._meld_override = None
                self._meld_override_t = None
        has_meld_anchor = bool(self.live_meld_turn and self._meld_override in ZONES)
        if (
            replay and self.live_tracking and tr.owner_locked and not tr.user_fixed
            and tr.zone in ZONES and not tr.zone_uncertain
        ):
            # 动态链路：自动判定为“确定”的牌归属已锁定，后续自动重排只把它当锚点沿用，
            # 不重新猜（否则每来一张新牌/每次碰撞解除都会把历史牌河整体错位重排）。
            tr.decided, tr.conflict, tr.owner_unknown = True, False, False
            self._last_player = tr.zone
            self._last_discard_id = tr.track_id
            self._turn_certain = True
            self._claim, self._next_override = False, None
            self._chain_broken_t = None
            self._rot_advance(tr)   # Step5B-R5：锁定牌也占一个轮次槽位（重推时按链序计数）
            return
        # DS 1400 轮 F2：predeal（开局旧物，筹码堆/骰子盘/发牌前残留）永不消费 hand hint。
        # 发牌帧 update 先设 _hand_hint 再 _mark_deal，回溯补判的 predeal 旧轨迹若经 _hint_active
        # 抢先消费，真 discard 新轨迹拿不到 hand 锚。不变量：predeal 轨迹不认领 hint。
        # 默认关（MAHJONG_HAND_HINT_PREDEAL_NO_CONSUME）时保持旧行为逐字节等价。
        _predeal_no_consume = (
            env_flag_truthy("MAHJONG_HAND_HINT_PREDEAL_NO_CONSUME", default=False)
            and self._is_predeal(tr)
        )
        hand = (tr.ev_hand if (replay and was_decided) else
                (False if _predeal_no_consume else self._hint_active(t)))
        # “上一张弃牌被吃碰拿走”：漏检达到阈值时先当作这种可能，但归属仍受轮转约束（见下）。
        # live_tracking：视频里牌被手挡一下/被推走很常见，按“上一张消失=被吃碰”会把几乎每张新牌
        # 都带进 claim 待确认、轮转链永远恢复不了；动态链路只在真正识别出吃碰（meld/claimed）时用
        # _next_override，不再用“上一张暂时看不到”作为不确定依据。
        if replay and was_decided:
            claim = tr.ev_claim
        elif self.live_tracking:
            claim = False
        else:
            claim = prev is not None and self._missing(prev) and not prev.claimed
        origin_zone = tr.origin_zone if tr.origin_zone in ZONES else ""
        origin_ok = bool(
            self.use_origin and origin_zone and float(tr.origin_conf) >= self.origin_min_conf
            and not tr.origin_ambiguous
        )
        origin_strong = origin_ok and float(tr.origin_conf) >= self.origin_strong_conf
        used_origin = False
        weak_conflict = False
        weak_agree = False
        if tr.event_frozen:
            # 牌局事件层：已经写入牌局事件的牌，牌名/归属/时间不被自动改写；只作为轮转锚点或不确定断点
            if self.live_turn_recovery:
                self._break_turn_recovery()
            tr.decided = True
            tr.conflict = False
            if tr.zone in ZONES and not tr.zone_uncertain:
                tr.owner_unknown = False
                tr.zone_conf = 1.0
                self._last_player = tr.zone
                self._last_discard_id = tr.track_id
                self._turn_certain = True
            else:
                tr.owner_unknown = True
                tr.zone_conf = 0.0
                self._last_player = tr.zone if tr.zone in ZONES else None
                self._last_discard_id = tr.track_id
                self._turn_certain = False
            self._claim = False
            self._next_override = None
            return
        if self.live_tracking and not hand and self.meld_zone_lookup is not None:
            mz = self._meld_zone_of(tr.settled_box if (tr.settled and tr.settled_box) else tr.box)
            _now = float(self._last_t if self._last_t is not None else t)
            if mz in ZONES and (_now - float(tr.first_t)) <= 6.0:
                # 落在副露带里的明牌：先标为该家副露候补，**不推进轮转、不当弃牌、不打断恢复**；
                # 三张凑成吃/碰/杠后由 _detect_melds 归入 melds；否则留在待确认（不进牌河）。
                tr.zone, tr.zone_source, tr.zone_uncertain = mz, "meld_zone", True
                tr.owner_unknown, tr.decided, tr.conflict = True, True, False
                tr.zone_conf = 0.5
                tr.ev_hand, tr.ev_claim, tr.ev_origin = False, False, False
                return
        if tr.pending_association:
            if hand:
                # Step5B-R3：本家手牌减少是最强锚点，不能被“身份待确认”提前 return 挡掉
                # （否则密集碰撞区里“我打的牌”永远判不出我，链也起不来——R3 追踪实证）。
                if tr.collision:
                    self._need_reattribute = True
                tr.pending_association = False
                tr.collision = False
                tr.assoc_candidates = []
                tr.pending_stable = 0
                tr.collision_stable = 0
            else:
                # 身份关联有歧义：归属不猜、不推进轮转，等用户点待确认
                if self.live_turn_recovery:
                    self._break_turn_recovery()
                tr.zone, tr.zone_source, tr.zone_uncertain = "", "pending_association", True
                tr.owner_unknown, tr.decided, tr.conflict = True, True, False
                tr.zone_conf = 0.1
                tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, False
                if self.live_ambiguity_pass and self._last_strong_anchor():
                    # Step5B：歧义降级传递——保留强锚点上游的轮转链，本身仍待确认
                    tr.ambiguity_passed = True
                    self._last_discard_id = tr.track_id
                    self._claim = False
                else:
                    # 身份待确认：不把上一张“是谁打的”抹掉，否则下一张会重新按第一张牌处理，
                    # 同一个玩家可以再次被判成出牌人（跳过中间那家）。只把轮转标记为不确定。
                    self._last_discard_id = tr.track_id
                    self._turn_certain, self._claim, self._next_override = False, False, None
                self._rot_advance(tr)   # Step5B-R5：待确认牌也消耗轮转槽位（物理上它是一张入河牌）
                return
        if tr.origin_ambiguous and not hand and not tr.collision:
            # 多只手同时在动：手来向不可靠，也不能仅凭轮转硬判 → owner_unknown
            if self.live_turn_recovery:
                self._break_turn_recovery()
            tr.zone, tr.zone_source, tr.zone_uncertain = "", "origin_ambiguous", True
            tr.owner_unknown, tr.decided, tr.conflict = True, True, False
            tr.zone_conf = 0.0
            tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, True
            # 多手同时动作：保留上一家作为轮转锚点，只把“确定”改成“不确定”，
            # 避免下一张从“第一张牌”重新开始，让同一个人连出两张。
            self._last_discard_id = tr.track_id
            self._turn_certain, self._claim, self._next_override = False, False, None
            self._rot_advance(tr)   # Step5B-R5：同样消耗轮转槽位
            return
        if tr.collision:
            # 碰撞重组：落点周围的牌归属拿不准。只有本家手牌减少（我打的，最可靠）才自动解除，
            # 否则一律标问号：不进任何人的牌河，不把后面的牌带成“确定”的轮转。
            if hand:
                if tr.collision:
                    # 碰撞解除：上游重新确定后，下游此前被牵连成待确认的牌要跟着重排回来，
                    # 否则会出现“牌河里确定过的牌弹回 pending 且再也回不来”。
                    self._need_reattribute = True
                tr.collision = False
                if self.live_turn_recovery:
                    self._break_turn_recovery()   # 强锚点（手牌）面前清零恢复计数
            else:
                if self.live_turn_recovery:
                    self._break_turn_recovery()
                if self.live_ambiguity_pass and self._last_strong_anchor():
                    # Step5B：单张歧义降级传递——牌本身 owner_unknown，但强锚点上游的轮转链不被打断
                    tr.zone = origin_zone if origin_ok else tr.det_zone
                    tr.zone_source = "origin" if origin_ok else "collision"
                    tr.zone_uncertain = True
                    tr.owner_unknown = True
                    tr.zone_conf = round(min(0.5, float(tr.origin_conf or 0.0)), 3) if origin_ok else 0.2
                    tr.decided = True
                    tr.conflict = False
                    tr.ambiguity_passed = True
                    tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, origin_ok
                    self._last_discard_id = tr.track_id
                    self._claim = False
                    self._rot_advance(tr)   # Step5B-R5：碰撞牌也消耗轮转槽位（防相位跳变）
                    return   # 保留 _last_player/_turn_certain（强锚点）
                tr.zone = origin_zone if origin_ok else tr.det_zone
                tr.zone_source = "origin" if origin_ok else "collision"
                tr.zone_uncertain = True
                tr.owner_unknown = True
                tr.zone_conf = round(min(0.5, float(tr.origin_conf or 0.0)), 3) if origin_ok else 0.2
                tr.decided = True
                tr.conflict = False
                tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, origin_ok
                self._last_player = tr.zone or None
                self._last_discard_id = tr.track_id
                self._turn_certain = False
                self._claim = False
                self._next_override = None
                self._rot_advance(tr)   # Step5B-R5：碰撞牌也消耗轮转槽位
                return
        chain_uncertain = bool(
            prev is not None and prev.zone_source != "meld_zone"
            and (prev.collision or prev.zone_uncertain)
            and not (self.live_ambiguity_pass and prev.ambiguity_passed)
        )
        if self._last_player is None and not has_meld_anchor and not (
                self.live_rotation_counting and self._next_turn in ZONES):
            # 还不知道上一位是谁：手牌证据最可靠；其次是手来向；都没有才按画面区域猜
            if hand:
                zone, source, uncertain = "我", "hand", False
            elif origin_ok:
                zone, source, uncertain = origin_zone, "origin", not origin_strong
                used_origin = True
            else:
                zone, source, uncertain = tr.det_zone, "det", True
        elif claim:
            # 上一张弃牌被吃/碰/杠拿走了：出牌的是吃碰的人。手来向只有和“上一家的下家”
            # 一致（或明确就是拿走那张牌的人）时才可信；否则仍按轮转猜并标待确认，
            # 不能让手来向把某个玩家连续判两次，跳过中间那家。
            expected_claim = ((self._next_turn
                               if (self.live_rotation_counting and self._next_turn in ZONES) else "")
                              or self._next_of(self._last_player) or "")
            if hand:
                zone, source, uncertain = "我", "hand", False
            elif origin_ok:
                if origin_zone == expected_claim or (prev is not None and prev.claimed_by == origin_zone):
                    zone, source, uncertain = origin_zone, "origin", not origin_strong
                else:
                    zone, source, uncertain = expected_claim, "claim", True
                used_origin = True
            else:
                zone, source, uncertain = expected_claim, "claim", True
        else:
            # Step5B：副露确认后的接棒玩家独立保存，优先级高于纯逆时针猜测。
            # Step5B-R5：开启轮转计数后，_next_turn 计数器是轮转相位的权威来源
            # （每张入河牌都会 _rot_advance 消耗一格，碰撞/待确认牌不再造成相位跳变）。
            expected = (self._next_override
                        or (self._meld_override if has_meld_anchor else "")
                        or (self._next_turn if (self.live_rotation_counting
                                                and self._next_turn in ZONES) else "")
                        or self._next_of(self._last_player) or "")
            if hand:
                if expected != "我":
                    # DS 1400 轮 F4：KEEP_FIRST=1 且 hint 牌名与轨迹牌名一致时，hint 与轨迹
                    # 互证（连打两张的真实场景：第一张 hand 锚确立 turn_certain 后 0.5s 内
                    # 第二张 hint 到来）——压制分支的"识别抖动"假设不成立，放行 hand 锚。
                    # 默认关时保持压制行为逐字节等价。
                    _hint_corroborated = (
                        env_flag_truthy("MAHJONG_HAND_HINT_KEEP_FIRST", default=False)
                        and isinstance(self._hand_hint, list)
                        and self._hint_matches_track(tr)
                    )
                    if self._turn_certain and not _hint_corroborated:
                        # 轮转本身可靠，手牌却说此刻我在出牌：没人能连出两张，多半是手牌识别抖动的假信号
                        hand = False
                        zone, source, uncertain = expected, "turn", False
                        # DS 1400 轮 F5：压制分支受控清 hint（牌名匹配才清，防残留被后续轨迹认领）
                        self._hint_clear_if_matched(tr)
                    elif self.live_turn_recovery or _hint_corroborated:
                        # live 恢复模式：不确定轮转链只是猜测，本家手牌减少是直接证据（强锚点最高优先），
                        # 直接判“我打的”并触发 _reattribute() 重排下游。
                        zone, source, uncertain = "我", "hand", False
                    else:
                        # 轮转链本身不确定（上一张在碰撞区/归属未知）：手牌证据虽强，但与逆时针轮转
                        # 冲突时不能直接判“我打的”——留空标待确认，不让不可能的出牌顺序进入牌河。
                        zone, source, uncertain = "", "hand_conflict", True
                        # DS 1400 轮 F6：hand_conflict 分支同样受控清 hint（牌名匹配才清）
                        self._hint_clear_if_matched(tr)
                else:
                    zone, source, uncertain = "我", "hand", False
            elif origin_ok:
                if origin_zone == expected:
                    if origin_strong:
                        # 强手来向与轮转一致：直接确定
                        zone, source, uncertain = origin_zone, "origin", not (self._turn_certain or origin_strong)
                    else:
                        # Step5B-R3：弱 origin 与轮转**一致**时不改成 origin 来源——
                        # 轮转本来就是猜测，弱证据只是佐证；改成 origin 来源会被
                        # turn_recovered 的“干净轮转弃牌”排除（used_origin），密集牌堆里
                        # 链永远凑不满恢复计数、整桌停在待确认（R3 追踪 8/24 卡在这）。
                        zone, source, uncertain = expected, "turn", not self._turn_certain
                        weak_agree = True
                else:
                    # 手来向与逆时针轮转冲突（典型：下家打完直接认成上家，跳过对家）：
                    # 不再把这个玩家显示出来，否则 HUD 上就会出现“跳过对家”的假顺序。
                    # 留空 = owner_unknown，不进牌河、不推进轮转，等用户点“待确认”。
                    # Step5B-R2：弱 origin（conf<0.72 或 samples<3）冲突不再留空洪水——保留轮转
                    # zone 但标待确认（zone_conf=0.4）；强 origin 冲突仍留空。
                    strong_origin = origin_strong and int(tr.origin_samples) >= self.origin_strong_samples
                    if self.origin_weak_mode and not strong_origin:
                        zone, source, uncertain, weak_conflict = expected, "turn", True, True
                    else:
                        zone, source, uncertain = "", "origin_conflict", True
                used_origin = True
            else:
                zone, source, uncertain = expected, "turn", not (self._turn_certain or has_meld_anchor)
        broken_chain = False
        if not replay and self._chain_broken_t is not None and source != "origin":
            uncertain = True   # 刚撤回过一张“其实不是牌”的东西，这一张该是谁打的拿不准
            broken_chain = True
        if chain_uncertain and source != "origin" and not hand:
            uncertain = True   # 上一张在碰撞区/待确认，这一张也不跟着硬判，等用户确认后重排
        tainted = False
        if (
            self.live_turn_recovery and self._recover_block_frame is not None
            and tr.confirm_frame > self._recover_block_frame
        ):
            # 撤回误检后的第一张新确认的牌：不参与恢复计数（对应 _chain_broken_t 的语义，跨 replay 也成立）
            tainted = True
            self._recover_block_frame = None
        # live 恢复模式：不确定链上的手牌锚点覆盖（prior _last_player 只是猜的，不算“同人连打”）
        hand_anchor_override = bool(
            self.live_turn_recovery and hand and source == "hand" and not turn_was_certain
            and zone in ZONES and not claim
        )
        conflict = bool(zone) and zone == self._last_player and not claim and not hand_anchor_override
        if conflict:
            # 同一个人连出两张，不符合规则：标出来等用户处理，这条不推进轮转
            tr.conflict = True
            uncertain = True
        else:
            tr.conflict = False
        tr.zone, tr.zone_source, tr.zone_uncertain = zone, source, uncertain
        tr.owner_unknown = bool(uncertain) and not tr.user_fixed
        # 归属置信度（诊断展示用）：确定 / 待确认两档，按证据来源给分
        if tr.user_fixed:
            tr.zone_conf = 1.0
        elif not zone:
            tr.zone_conf = 0.0
        elif uncertain:
            tr.zone_conf = {
                "hand": 0.5,
                "origin": round(min(0.5, float(tr.origin_conf or 0.0)), 3),
                "turn": 0.55,
                "claim": 0.35,
                "det": 0.25,
            }.get(source, 0.2)
        else:
            tr.zone_conf = {
                "hand": 0.9,
                "origin": round(float(tr.origin_conf or 0.0), 3),
                "turn": 0.85,
                "claim": 0.45,
                "det": 0.3,
            }.get(source, 0.5)
        if weak_conflict:
            tr.zone_conf = 0.4   # Step5B-R2：弱 origin 冲突保留轮转 zone 但置信度显著低于确定轮转 0.85
        tr.decided = True
        tr.ev_hand, tr.ev_claim, tr.ev_origin = hand, claim, used_origin
        if hand and not replay and self._hand_hint is not None:
            # 2026-12-31 归属证据解耦：_hand_hint 的「归属锚」用途（_hint_active/ev_hand）常开；
            # 只有「牌名回填」（未翻亮先写 tr.label，防剧透）受 MAHJONG_HAND_LABEL_HINT 门控（默认关）。
            # 兼容：旧开关 MAHJONG_HAND_DISCARD_LABEL_HINT=1 也打开牌名回填（保留旧语义）。
            # hint 无论开关与否都消费清空——discard 只锚一次，防残留跨帧误锚。
            if self._hand_label_hint_enabled and tr.label is None and not tr.user_fixed \
                    and self._hint_tile_of():
                tr.label, tr.label_source = self._hint_tile_of(), "hand"
            # DS 1400 轮 F4：KEEP_FIRST 队列模式消费队首；默认关保持单槽清空行为。
            if env_flag_truthy("MAHJONG_HAND_HINT_KEEP_FIRST", default=False) \
                    and isinstance(self._hand_hint, list):
                self._hand_hint.pop(0)
                if not self._hand_hint:
                    self._hand_hint = None
            else:
                self._hand_hint = None
        if conflict:
            if self.live_turn_recovery:
                self._break_turn_recovery()   # 同人连打：保持待确认，打断恢复计数
            self._rot_advance(tr)   # Step5B-R5：冲突牌也已入河，照样消耗槽位（相位不因此停住）
            return
        # ---- live 轮转链自洽恢复（opt-in）：连续 N 张干净轮转弃牌后把这段标为 turn_recovered ----
        recovered_here = False
        if self.live_turn_recovery:
            clean_turn = bool(
                source == "turn" and zone in ZONES and uncertain and not conflict
                and (self._anchored or not self.live_recovery_require_anchor)   # Step5B-R4：需锚点恢复
                and not claim and not hand and (not used_origin or weak_agree) and not broken_chain and not tainted
                and not weak_conflict   # Step5B-R3：弱 origin 冲突降级牌有相反证据，不算“干净”轮转
                and not tr.collision and not tr.pending_association and not tr.origin_ambiguous
                and tr.meld_id is None and not tr.user_fixed and tr.mark_key is None
                and not tr.event_frozen
            )
            recovered_here = self._maybe_recover_turn(tr, t, clean=clean_turn)
            if recovered_here:
                uncertain = False
                tr.zone_source = "turn_recovered"
                tr.zone_uncertain = False
                tr.owner_unknown = False
                tr.zone_conf = self.turn_recover_conf
        # 强锚点（手牌减少）在不确定链上确立了确定态：触发 _reattribute() 重排下游
        if (
            not replay and self.live_turn_recovery and hand and not uncertain and source == "hand"
            and not turn_was_certain
        ):
            self._need_reattribute = True
        # 归属与轮转冲突时留空（owner_unknown）：不把冲突玩家写进牌河，
        # 但保留上一家作为轮转锚点，让“该谁出牌”仍指向正确的下一位（只是不确定）。
        if zone or source not in ("origin_conflict", "hand_conflict"):
            self._last_player = zone or None
        self._last_discard_id = tr.track_id
        self._turn_certain = bool(zone) and not uncertain
        if self.live_tracking and zone in ZONES and not uncertain and not tr.user_fixed:
            tr.owner_locked = True
        # Step5B-R4：手牌证据确定的“我打的”、用户确认/标记、事件冻结都是强锚点，
        # 链上出现过一次即允许后续 turn_recovered 自洽恢复（_anchored 单调，reset 才清）。
        if not uncertain and (
            source in ("hand", "claim") or tr.user_fixed or tr.mark_key is not None
            or tr.event_frozen
        ):
            self._anchored = True
        self._claim = False
        self._next_override = None
        self._chain_broken_t = None
        # Step5B：副露接棒被“下一张弃牌确实由副露者打出”消费后清除（否则 12s 超时自动过期）
        if self.live_meld_turn and self._meld_override in ZONES and zone in ZONES:
            if zone == self._meld_override and not uncertain and tr.meld_id is None:
                self._meld_override = None
                self._meld_override_t = None
        self._rot_advance(tr)   # Step5B-R5：主路径同样消耗轮转槽位

    def update(
        self,
        t: float,
        rows: Sequence[Mapping[str, Any]],
        *,
        motion: Any = None,
        fast: bool = False,
        hand_tiles: Sequence[str] = (),
        hand_discard: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """并入一帧的桌面牌检测结果，返回当前画面里可见的牌（按上桌顺序）。

        ``rows`` 是 ``GlassesVision.analyze_frame`` 的 ``table`` 行（带 ``non_tile`` 标记的行——像用户
        忽略过的误检——不建轨迹，除非那个位置上已经有确认过的真牌）；``motion`` 是上一帧到本帧的
        运动矩阵（``estimate_motion`` 的结果，None 表示按镜头没动处理）；``hand_discard`` 是本家手牌
        在这一帧确认“少了一张”时的牌名。
        """
        t = float(t)
        cands: list[dict[str, Any]] = []
        for r in rows or ():
            box = as_box(r.get("box"))
            if box is None:
                continue
            zone = str(r.get("zone") or "")
            origin = r.get("origin") if isinstance(r.get("origin"), Mapping) else {}
            origin_zone = str(r.get("origin_zone") or origin.get("player") or "")
            origin_conf = r.get("origin_conf", origin.get("confidence", 0.0))
            try:
                origin_conf = max(0.0, min(1.0, float(origin_conf or 0.0)))
            except (TypeError, ValueError):
                origin_conf = 0.0
            cands.append({
                "box": box,
                "tile": str(r.get("tile") or ""),
                "zone": zone if zone in ZONES else "",
                "conf": max(0.0, min(1.0, float(r.get("conf") or 0.0))),
                "origin_zone": origin_zone if origin_zone in ZONES else "",
                "origin_conf": origin_conf,
                "origin_side": str(r.get("origin_side") or origin.get("side") or ""),
                "origin_samples": int(r.get("origin_samples") or origin.get("samples") or 0),
                "origin_ambiguous": bool(r.get("origin_ambiguous") or origin.get("ambiguous")),
                "non_tile": bool(r.get("non_tile")),
                "non_tile_score": r.get("non_tile_score"),
                "non_tile_from": r.get("non_tile_from"),
                # 诊断用：当前帧检测编号 / 检测原始置信度 / 分类 Top3（缺省不影响判定）
                "det_id": r.get("det_id"),
                "det_conf": float(
                    r.get("det_conf") if r.get("det_conf") is not None else (r.get("conf") or 0.0)
                ),
                "det_tile": str(r.get("det_tile") or ""),
                "cls_skipped": bool(r.get("cls_skipped")),
                "cls_top3": [dict(x) for x in (r.get("class_top3") or []) if isinstance(x, Mapping)][:3],
                "cls_conf": 0.0 if r.get("cls_skipped") else float(
                    r.get("cls_conf") if r.get("cls_conf") is not None
                    else (r.get("class_conf") if r.get("class_conf") is not None else (r.get("conf") or 0.0))
                ),
                "cls_tile": str(r.get("cls_tile") or ""),
                # 画面质量（清晰度/亮度/对比度/综合分）：quality_weighting 开启时决定该帧是否作牌名证据
                "sharpness": r.get("sharpness"),
                "brightness": r.get("brightness"),
                "contrast": r.get("contrast"),
                "quality": r.get("quality"),
                "quad": r.get("quad"),
                "assoc_candidates": [int(x) for x in (r.get("assoc_candidates") or []) if str(x).isdigit()],
            })

        with self._lock:
            self.last_change = False
            dets: list[dict[str, Any]] = []
            ignored: list[dict[str, Any]] = []
            for det in cands:
                if det["non_tile"] and not self._is_confirmed_tile(det["box"]):
                    # 负样本只拦新出现的东西；已经确认是牌的轨迹不受影响（宁可多留一张，也不悄悄丢掉真牌）
                    ignored.append({
                        "t": round(t, 3), "box": [round(v, 1) for v in det["box"]],
                        "tile": det["tile"], "score": det["non_tile_score"],
                        "from_t": det["non_tile_from"],
                    })
                    continue
                dets.append(det)
            dets.sort(key=lambda d: -d["conf"])
            # R8-P15：眼镜场景守卫——视线离开牌桌（桌面牌与本家手牌都看不到）时**冻结账本**：
            # 不建轨迹、不累加 misses（不把旧牌老化成 OCCLUDED/_gone）、不改牌名、不推副露，历史条目原样保留。
            # 回来后先做纯几何重配准（realign_matrix，只用框中心，不看牌名）：配准成功 → 把冻结轨迹位置
            # 投到当前坐标系后继续正常关联（旧牌绑回原 track_id/seq/first_t，不会重记成新牌）；
            # 配准未成功期间新框先挂起（pending_association，不进未归属/不出事件），避免“旧位幽灵 + 新位重复”。
            # 判定只用数量/几何证据，不看牌名，也不按时间戳写死。
            if self.gaze_guard and self._deal_t is not None:
                self._rows_peak = max(self._rows_peak, len(dets))
                hand_n = len(hand_tiles or ())
                away_now = False
                if self._rows_peak >= self.away_min_recent_rows and hand_n <= self.away_hand_rows_max:
                    if len(dets) <= self.away_table_rows_max:
                        away_now = True
                    else:
                        # 视野挪到房间别处时，检测器也会吐一堆假框（S5）：数量判据会失效。
                        # 改看“冻结/在跟轨迹的原位置在当前画面还能对上多少”，对不上且本家手牌也不见 → 离开。
                        olds = [tr.box for tr in self._tracks.values()
                                if tr.live and tr.box and tr.state != TENTATIVE]
                        if olds:
                            hit = sum(
                                1 for ob in olds
                                if any(tile_distance(nb, ob) <= 0.5 for nb in (d["box"] for d in dets if d.get("box")))
                            )
                            if hit / float(len(olds)) < self.away_view_match_min:
                                away_now = True
                if away_now:
                    # 从第一帧候选起就冻结（不建轨迹/不老化/不改名/不推副露）：S5 那种第一帧就是假框的场景，
                    # 若等满 away_min_frames 再冻结，假框已经建进账本了。away_min_frames 仅决定 view_state 标记。
                    self._away_run += 1
                    if self._away_since is None:
                        self._away_since = float(t)
                    if self._away_run >= self.away_min_frames:
                        self.view_state = "away"
                    self._freeze_ledger_labels()
                    self._last_t = float(t)   # 看别处不算“回拖/大跳”，时间照常推进，避免误触发整桌 reset
                    return self._rows_locked()
                if self._away_run and self.view_state != "away":
                    self._away_run = 0
                    self._away_since = None
                    self.view_state = "normal"
                self._away_run = 0
                if self.view_state == "away":
                    self._pre_away_boxes = {
                        tr.track_id: list(tr.box) for tr in self._tracks.values() if tr.live and tr.box
                    }
                    self._protect_until = float(t) + self.realign_protect_s
                    self._try_realign(t, dets)   # 内部无论成败都把 view_state 置回 normal
            # 回拖或大跳：画面换了一段，之前的跟踪位置已无意义，整桌重来
            if self._last_t is not None and (
                t < self._last_t - 0.5 or t - self._last_t > self.reset_gap
            ):
                if self.gaze_guard and self.ledger_keep_on_gap and t > self._last_t:
                    # 长时间看别处 / 暂停很久后继续同一局：只清“当前可见轨迹”，弃牌账本（含 seq/first_t）保留
                    self._reset_keep_ledger(t, dets)
                else:
                    self._reset()
            self._last_t = t
            self._frames += 1
            self._weight = self.fast_weight if fast else 1.0
            if hand_discard:
                # DS 1400 轮 F4：MAHJONG_HAND_HINT_KEEP_FIRST=1 时 hint 走惰性 FIFO 队列——
                # 前一条未消费则追加，不覆盖（连打两张的牌名提示都不丢）；过期项在读取时惰性剔除。
                # 默认关时保持旧的单槽 overwrite 行为逐字节等价。
                if env_flag_truthy("MAHJONG_HAND_HINT_KEEP_FIRST", default=False):
                    if not isinstance(self._hand_hint, list):
                        self._hand_hint = ([self._hand_hint]
                                           if self._hand_hint is not None else [])
                    self._hand_hint.append((str(hand_discard), t))
                else:
                    self._hand_hint = (str(hand_discard), t)
            if self._deal_t is None:
                n_hand = len(hand_tiles or ())
                if n_hand >= self.hand_seen_min:
                    self._mark_deal(t)   # 识别到本家手牌 = 已经发牌，之后桌上的新牌才可能是出牌
                elif n_hand > 0:
                    # 副露多的手牌只剩四五张：连续几帧都认到手牌，同样说明已经发牌
                    self._hand_frames += 1
                    if self._hand_frames >= self.hand_seen_frames:
                        self._mark_deal(t)
                else:
                    self._hand_frames = 0
            if ignored:
                self.auto_ignores = (self.auto_ignores + ignored)[-12:]

            tracks = list(self._tracks.values())
            orig_boxes: dict[int, list[float]] = {}
            if motion is not None:
                for tr in tracks:
                    orig_boxes[tr.track_id] = list(tr.box)
                    moved = warp_box(tr.box, motion)
                    if moved is not None:
                        tr.box = moved
                    if tr.pending_box is not None:
                        pending = warp_box(tr.pending_box, motion)
                        if pending is not None:
                            tr.pending_box = pending

            # 1) 主框关联：先做几何门控，再检查双向歧义；不能让贪心排序把近似同分的牌
            #    强行接到某条旧轨迹上。歧义检测保留为待确认的新轨迹，不参与转移/换框吸收。
            prim: dict[int, int] = {}   # 检测序号 → 轨迹 id
            pair_scores: dict[tuple[int, int], tuple[float, bool]] = {}
            for i, d in enumerate(dets):
                for tr in tracks:
                    score = self._match_score(d["box"], tr.box, tr)
                    via_orig = False
                    if score is None:
                        orig = orig_boxes.get(tr.track_id)
                        if orig is not None:
                            score = self._match_score(d["box"], orig, tr)
                            via_orig = score is not None
                    if score is not None:
                        key = (i, tr.track_id)
                        old = pair_scores.get(key)
                        if old is None or score > old[0]:
                            pair_scores[key] = (float(score), via_orig)

            ambiguous_dets: set[int] = set()
            ambiguous_tracks: dict[int, set[int]] = {}
            # 一个检测同样像多条旧轨迹，拒绝继承任一旧身份。
            by_det: dict[int, list[tuple[float, int]]] = {}
            by_track: dict[int, list[tuple[float, int]]] = {}
            for (i, tid), (score, _via_orig) in pair_scores.items():
                by_det.setdefault(i, []).append((score, tid))
                by_track.setdefault(tid, []).append((score, i))
            for i, choices in by_det.items():
                choices.sort(reverse=True)
                if len(choices) >= 2 and choices[0][0] - choices[1][0] <= self.assoc_margin:
                    ambiguous_dets.add(i)
                    for score, tid in choices:
                        if choices[0][0] - score <= self.assoc_margin:
                            ambiguous_tracks.setdefault(i, set()).add(tid)
            # 一条旧轨迹也不能在两个近似同分的新检测之间被贪心抢占。
            for tid, choices in by_track.items():
                choices.sort(reverse=True)
                if len(choices) >= 2 and choices[0][0] - choices[1][0] <= self.assoc_margin:
                    near = [i for score, i in choices if choices[0][0] - score <= self.assoc_margin]
                    # 同牌名且高度重叠的重复框是检测器重复输出，不是身份冲突；留给原来的
                    # pending-box / duplicate-prune 逻辑合并，避免把一个实体拆成待确认新轨迹。
                    duplicate_cluster = len(near) >= 2 and all(
                        dets[a].get("tile") and dets[a].get("tile") == dets[b].get("tile")
                        and box_iou(dets[a]["box"], dets[b]["box"]) >= 0.75
                        for pos, a in enumerate(near) for b in near[pos + 1:]
                    )
                    if duplicate_cluster:
                        continue
                    for score, i in choices:
                        if choices[0][0] - score <= self.assoc_margin:
                            ambiguous_dets.add(i)
                            ambiguous_tracks.setdefault(i, set()).add(tid)
            for i in ambiguous_dets:
                dets[i]["pending_association"] = True
                dets[i]["collision"] = True
                dets[i]["assoc_candidates"] = sorted(ambiguous_tracks.get(i, set()))

            pairs = sorted(
                (-score, i, tid, via_orig)
                for (i, tid), (score, via_orig) in pair_scores.items()
                if i not in ambiguous_dets
            )
            used: set[int] = set()
            for neg, i, tid, via_orig in pairs:
                if i in prim or tid in used:
                    continue
                prim[i] = tid
                used.add(tid)
                if via_orig:
                    self._tracks[tid].box = list(orig_boxes[tid])
                with contextlib.suppress(Exception):
                    self._tracks[tid].assoc_score = round(-float(neg), 3)
            # 2) 上一步留下的“同牌换框嫌疑位置”也参与关联（只认这一步没配上的检测）
            pend: dict[int, int] = {}
            for tr in tracks:
                if tr.pending_box is None:
                    continue
                best: Optional[tuple[float, int]] = None
                for i, d in enumerate(dets):
                    if i in prim:
                        continue
                    score = self._match_score(d["box"], tr.pending_box, tr)
                    if score is not None and (best is None or score > best[0]):
                        best = (score, i)
                if best is not None:
                    pend[best[1]] = tr.track_id

            # 3) 剩下的检测：新牌 / 老牌的换框嫌疑 / 被忽略的东西 / 身份转移
            free = [i for i in range(len(dets)) if i not in prim and i not in pend]
            if self.live_tracking and free:
                # 动态模式：先吸收同一张牌的重复框/合并大框/碎片框，避免每帧多造一堆轨迹
                refs: list[tuple[Sequence[float], str]] = [
                    (tr.box, str(tr.label or self._top(tr)[0] or ""))
                    for tr in tracks if tr.live and not tr.hidden
                ]
                for _idx in sorted(set(prim) | set(pend)):
                    _dd = dets[_idx]
                    refs.append((_dd["box"], str(_dd.get("tile") or "")))
                free = [i for i in free if not self._is_duplicate_detection(dets[i], refs)]
            # live_tracking 下 fast 帧也允许建新轨迹（只是票权重低）：否则播放追赶/快速帧里
            # 新打出的牌完全不建轨迹 = 直接漏记（本轮用户反馈“漏检太多”的主因之一）。
            if free and (not fast or self.live_tracking):
                # 歧义关联不能在后续转移/换框逻辑里被“补成”某条旧牌身份。
                transfer_free = [i for i in free if i not in ambiguous_dets]
                # 2.5) 身份转移：已确认的牌刚消失，1~2 秒内附近出现尺寸相近的孤立新框 → 同一张牌被推走
                consumed, moved_map = self._pair_transfers(t, dets, transfer_free, tracks, prim, pend)
                free = [i for i in free if i not in consumed]
                prim.update(moved_map)   # 转移后的轨迹在本帧“匹配上了”，第 4 步照常更新位置/漏检计数
                moved_ids = set(moved_map.values())
                # 2.6) 遮挡重出现重绑：连续漏检 >=2 帧的旧轨迹在原位置附近（<1 张牌）重现
                # → 按位置+尺寸+牌名+方向绑回原 track_id，而不是新建轨迹造成身份切换/牌名互换。
                if self.live_tracking and free:
                    rebound = self._rebind_occluded(t, dets, free, tracks, prim, pend, ambiguous_dets)
                    free = [i for i in free if i not in rebound]
                # 2.7) 已确认后离开画面的牌（_gone）又在原位置被看到：复活原轨迹而不是新建轨迹。
                # 否则同一张牌会以新 track_id/新 seq 再进一次“未归属”历史（用户反馈的“一张牌重复
                # 识别”与“打牌顺序错乱”主因之一：旧条目在旧位置，新条目排到队尾）。
                if self.live_tracking and free and self._gone:
                    revived = self._revive_gone(t, dets, free, tracks, prim, pend, ambiguous_dets)
                    free = [i for i in free if i not in revived]
                taken: set[int] = set()
                # 刚才还在、这一帧没看到的老牌旁边冒出的孤立新框，多半是同一张牌换了个框。
                # 但被用户忽略的轨迹只在“刚还在、就在原地”时才继续吸收（避免很久以前忽略的筹码
                # 跟着镜头漂移，把旁边新打出的真牌当成同一个东西吃掉）。
                lost = [
                    tr for tr in tracks
                    if tr.track_id not in prim.values() and tr.track_id not in pend.values()
                    and tr.track_id not in moved_ids
                    and not tr.predeal
                    and (
                        (tr.hidden and tr.misses <= 1 and (t - tr.last_t) <= self.hidden_absorb_gap)
                        or (not tr.hidden and tr.state != TENTATIVE and tr.misses <= 1 and tr.pending_box is None)
                    )
                ]
                cand: list[tuple[float, int, int, bool]] = []
                for i in free:
                    if i in ambiguous_dets:
                        continue   # 多候选的牌先待确认，不吸收成相邻旧轨迹
                    new_box = dets[i]["box"]
                    for tr in lost:
                        ref_box = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
                        if tr.hidden:
                            # 忽略过的东西：必须是同一个位置（紧贴门限内），不能把旁边的新牌吸走
                            if self._match_score(new_box, ref_box) is None:
                                continue
                        else:
                            if not _adjacent(new_box, tr.box, self.handover_dist, self.size_ratio):
                                continue
                            if tr.settled and tr.settled_box is not None:
                                # 已落定的牌：只有框基本重合（抖动）或被整体推走（位移 > unlock_move）
                                # 才认作同一张；紧挨着出现的新牌不能顶替它的身份
                                iou = box_iou(new_box, tr.settled_box)
                                dist = tile_distance(new_box, tr.settled_box)
                                if iou < 0.5 and dist <= self.unlock_move:
                                    continue
                        cand.append((tile_distance(new_box, ref_box), i, tr.track_id, tr.hidden))
                cand.sort()
                for _dist, i, tid, is_hidden in cand:
                    if i not in free or tid in taken:
                        continue
                    free.remove(i)
                    taken.add(tid)
                    if is_hidden:
                        prim[i] = tid   # 用户忽略过的东西：继续吸收同位置的检测
                    else:
                        pend[i] = tid
                        tr = self._tracks[tid]
                        tr.pending_box = list(dets[i]["box"])
                        tr.pending_t = t
                        tr.pending_votes = {}
                        tr.pending_streak = 0
                # 歧义检测各自保留临时未知轨迹，不和相邻新框合并为“同牌换框”。
                for i in free:
                    if i in ambiguous_dets:
                        self._new_track(t, dets[i])
                rest = [dets[i] for i in free if i not in ambiguous_dets]
                if (not self.live_tracking) and len(rest) == 2 and _adjacent(rest[0]["box"], rest[1]["box"], self.handover_dist, self.size_ratio):
                    # 同一帧冒出两个挨着的框：先按一张牌记（置信度高的那个），另一个当作换框嫌疑位置
                    # （动态链路已在上面对重复框做吸收；两框不相近到“同一张牌重复框”的程度时，
                    #  它们是两张相邻的新牌——比如副露一排，不能合并成一条轨迹只记一张）
                    tr = self._new_track(t, rest[0])
                    tr.pending_box, tr.pending_t = list(rest[1]["box"]), t
                    tr.pending_votes, tr.pending_streak, tr.co_streak = {}, 0, 0
                else:
                    for d in rest:
                        self._new_track(t, d)
                # 落点周围正在碰撞重组：这一帧新出现的牌也标问号（不进牌河、不推进轮转）
                live_now = self._live()
                for tr in live_now:
                    if tr.first_t != t or tr.collision or tr.user_fixed or tr.mark_key is not None or tr.event_frozen:
                        continue
                    if any(
                        o.collision and o.track_id != tr.track_id
                        and tile_distance(o.box, tr.box) <= self.collision_radius
                        for o in live_now
                    ):
                        tr.collision = True
                        tr.zone_uncertain = True
                        if self.live_turn_recovery:
                            self._break_turn_recovery()
                        self.last_change = True

            # 4) 逐轨迹更新（只更新本帧之前就在的轨迹；新建的已经记好第一眼）
            for tr in tracks:
                d = p = None
                for i, tid in prim.items():
                    if tid == tr.track_id:
                        d = dets[i]
                for i, tid in pend.items():
                    if tid == tr.track_id:
                        p = dets[i]
                if tr.hidden:
                    src = d if d is not None else p
                    if src is not None:
                        tr.box = list(src["box"])
                        tr.last_t = t
                        tr.misses = 0
                    else:
                        tr.misses += 1
                        # 忽略过的东西长时间不再出现就过期，不再跟着镜头漂移、也不能再吸收新牌
                        if tr.misses >= self.remove_after or (t - tr.last_t) > self.hidden_ttl:
                            tr.removed = True
                    continue
                if d is None and p is None:
                    if tr.track_id in orig_boxes:
                        tr.box = list(orig_boxes[tr.track_id])   # 没对上任何检测：运动估计在这一块多半是错的，退回原位
                    tr.misses += 1
                    tr.pending_box, tr.pending_streak, tr.co_streak = None, 0, 0
                    if (
                        self._is_predeal(tr) and tr.state != TENTATIVE
                        and (tr.predeal or tr.hits >= self.lock_fallback_hits)
                    ):
                        # “开局就有”的东西（筹码堆）被手挡住、被挪走也不删：留着它继续吸收同一位置的
                        # 检测，免得它再被看到时成了一张“新牌”、被算到某人头上。还没发牌时只保留确实
                        # 在桌上待过的（看过好几帧的），一闪而过的误检照常删掉
                        if tr.misses >= self.occlude_after:
                            tr.state = OCCLUDED
                        continue
                    limit = self.remove_locked_after if tr.label is not None else self.remove_after
                    if tr.state == TENTATIVE or tr.misses >= limit:
                        # 已确认的牌离开桌面（被吃/碰/杠拿走）：留着它重推归属用
                        if tr.confirmed:
                            self._gone.append(tr)
                            self.last_change = True
                        tr.removed = True
                        if tr.state != TENTATIVE:
                            self.last_change = True
                    elif tr.misses >= self.occlude_after:
                        tr.state = OCCLUDED
                    continue
                tr.last_t = t
                tr.hits += 1
                tr.misses = 0
                if getattr(tr, "ghost_stale", False):
                    # ML R11：被释放的旧行若重新连续匹配到检测（2 帧），复活回牌河
                    tr.ghost_hits += 1
                    if tr.ghost_hits >= 2:
                        tr.ghost_stale = False
                        tr.ghost_hits = 0
                if tr.state == OCCLUDED:
                    tr.reappeared = True
                tr.state = ACTIVE
                if d is not None and p is not None:
                    # 主框和嫌疑框同时被看到：可能是两张牌，连续几帧都这样才拆开
                    tr.co_streak += 1
                    tr.pending_streak = 0
                    tr.pending_box = list(p["box"])
                    if p["tile"]:
                        tr.pending_votes[p["tile"]] = tr.pending_votes.get(p["tile"], 0.0) + p["conf"] * self._weight
                    if tr.co_streak >= self.split_frames:
                        self._split(tr, p, t)
                        p = None
                if d is not None:
                    if p is None:
                        tr.co_streak = 0
                        tr.pending_box, tr.pending_streak, tr.pending_votes = None, 0, {}
                    self._observe(tr, d, t)
                else:
                    # 这一帧只在嫌疑位置看到它：连续几帧都这样，就认定是同一张牌换了框
                    tr.co_streak = 0
                    tr.pending_streak += 1
                    tr.pending_box = list(p["box"])
                    if p["tile"]:
                        tr.pending_votes[p["tile"]] = tr.pending_votes.get(p["tile"], 0.0) + p["conf"] * self._weight
                    if tr.pending_streak >= self.handover_frames:
                        self._handover(tr, t, set(prim.values()) | set(pend.values()))
                        self._observe(tr, p, t)

            # 本帧匹配上但位置大幅变化的牌：也可能撞动了旁边的牌（_observe 已记下 shift_t）
            for tr in self._live():
                if tr.shift_t == t and not tr.collision:
                    self._mark_collision(t, tr, tr.box, set(prim.values()) | set(pend.values()))
            for tr in self._live():
                self._lock_ready(tr)
            self._apply_copies_rule(t, hand_tiles)
            self._prune_duplicates()
            for tr in sorted(self._live(), key=lambda x: x.seq):
                # 连续看到几帧、确认是桌上真实的牌，才进入牌河顺序去判定是谁打的
                if not tr.confirmed and tr.state != TENTATIVE and tr.hits >= self.min_hits:
                    tr.confirmed = True
                    tr.confirm_t = t
                    tr.confirm_frame = self._frames
            self._retract_vanished(t)
            self._detect_melds(t)
            self._resolve_live_flags(t)
            self._advance_turn()
            if self._need_reattribute:
                self._need_reattribute = False
                self._reattribute(user=False)
            if getattr(self, "stale_row_mode", ""):
                self._stale_row_scan(t)   # ML R11 候选扫描（开关关闭时绝不执行）

            for tr in list(self._tracks.values()):
                if tr.removed:
                    del self._tracks[tr.track_id]
                    continue
                if len(tr.votes) > 4:
                    keep = sorted(tr.votes.items(), key=lambda kv: -kv[1])[:4]
                    tr.votes = dict(keep)
            return self._rows_locked()

    def _observe(self, tr: TileTrack, d: Mapping[str, Any], t: float) -> None:
        prev_box = list(tr.box)
        tr.box = list(d["box"])
        # 诊断旁路：记录最近一帧匹配到的检测/分类原始结果（不参与任何判定）
        if d.get("det_id") is not None:
            tr.det_id = d.get("det_id")
        if d.get("det_conf") is not None:
            tr.det_conf = float(d.get("det_conf") or 0.0)
        if d.get("det_tile"):
            tr.det_tile = str(d.get("det_tile"))
        skip_label_evidence = bool(d.get("cls_skipped") and tr.label is not None and tr.label_source != "user")
        if not skip_label_evidence:
            if d.get("cls_top3"):
                tr.cls_top3 = [dict(x) for x in (d.get("cls_top3") or []) if isinstance(x, Mapping)][:3]
            if d.get("cls_conf") is not None:
                tr.cls_conf = float(d.get("cls_conf") or 0.0)
            cls_tile = str(d.get("cls_tile") or "")
            disagree = bool(
                cls_tile and tr.label is not None and cls_tile != tr.label
                and tr.cls_conf >= 0.70 and not tr.user_fixed and not tr.event_frozen
            )
            if not disagree:
                # 分类复核与当前牌名一致（或还没锁定）：记录复核位置/时间，之后可继续跳过分类
                tr.cls_box = list(d["box"])
                tr.cls_t = float(t)
            # 若分类复核不同意当前锁定牌名：不更新 cls_box，下一帧继续复核，凑齐稳定刷新所需证据
        delta = tile_distance(prev_box, d["box"])
        # 记录最近稳定速度（张/帧），供“消失-出现”身份关联做方向连续性
        pcx, pcy = (prev_box[0] + prev_box[2]) / 2.0, (prev_box[1] + prev_box[3]) / 2.0
        ncx, ncy = (d["box"][0] + d["box"][2]) / 2.0, (d["box"][1] + d["box"][3]) / 2.0
        width = max(1.0, float(prev_box[2] - prev_box[0]))
        if delta <= self.settle_tol * 2.0:
            vx, vy = (ncx - pcx) / width, (ncy - pcy) / width
            if abs(vx) + abs(vy) > 0.02:
                tr.vel = (vx, vy)
        # 运动状态：未落定的轨迹连续大位移 → moving；已落定的由 _update_settle 按位移计数判断
        if not tr.settled:
            if delta > self.moving_tol:
                tr.shift_t = float(t)
                tr.reid_active = True
                tr.jump_streak += 1
                if tr.jump_streak >= self.move_settle_frames and not tr.moving:
                    tr.moving = True
                    tr.moving_streak = 0
                    tr.settled = False
                    tr.settled_box = None
                    tr.stable_streak = 0
            else:
                tr.jump_streak = 0
        else:
            if tile_distance(d["box"], tr.settled_box or prev_box) > self.unlock_move:
                tr.reid_active = True
        if tr.moving:
            if delta <= self.settle_tol:
                tr.moving_streak += 1
                if tr.reid_active and tr.reid_hits >= 2:
                    # 已经在新位置连续看到两帧且证据足够：可以按多帧一致结果改判（冲突则保留旧牌名）
                    self._maybe_reid(tr, t)
                if tr.moving_streak >= self.move_settle_frames:
                    tr.moving = False
                    tr.moving_streak = 0
                    self._maybe_reid(tr, t)
            else:
                tr.moving_streak = 0
        elif tr.reid_active and not tr.settled:
            if delta <= self.settle_tol:
                tr.reid_stable += 1
                if tr.reid_stable >= self.move_settle_frames:
                    self._maybe_reid(tr, t)
            else:
                tr.reid_stable = 0
        # 手来向证据只在轨迹早期（还没判定归属前）补记；判定后不再改
        if not tr.decided and not tr.origin_zone and d.get("origin_zone"):
            tr.origin_zone = str(d["origin_zone"])
            tr.origin_conf = float(d.get("origin_conf") or 0.0)
            tr.origin_side = str(d.get("origin_side") or "")
            tr.origin_samples = int(d.get("origin_samples") or 0)
        if d.get("origin_ambiguous") and not tr.decided:
            tr.origin_ambiguous = True
            tr.origin_conf = max(float(tr.origin_conf or 0.0), float(d.get("origin_conf") or 0.0))
        # 牌名证据：未锁定 → votes；已锁定但正在移动/复核 → reid_votes（不立即覆盖旧牌名）
        # 已知框跳过分类的行（d.cls_skipped）在牌名已锁定时不再贡献票/改判证据（见上）。
        skip_label_evidence = bool(d.get("cls_skipped") and tr.label is not None and tr.label_source != "user")
        if d["tile"] and not skip_label_evidence:
            weight = d["conf"] * self._weight
            if self.quality_weighting:
                weight = self._evidence_weight(tr, d, t, weight)
            if weight > 0.0:
                if tr.label is None:
                    tr.votes[d["tile"]] = tr.votes.get(d["tile"], 0.0) + weight
                elif (
                    not tr.user_fixed and not tr.event_frozen
                    and (tr.moving or tr.reid_active or tr.moved or delta > self.moving_tol)
                ):
                    tr.reid_votes[d["tile"]] = tr.reid_votes.get(d["tile"], 0.0) + weight
                    tr.reid_hits += 1
        if tr.reid_active and not tr.moving and tr.reid_hits >= 2 and delta <= self.settle_tol:
            self._maybe_reid(tr, t)
        self._update_settle(tr, prev_box, d["box"], t)
        if skip_label_evidence:
            # cls_skipped 帧不贡献证据；已锁定牌的重新分类是间歇性的（见 pick_recheck_ids），
            # 因此不立即清空已累积的刷新证据，只在超过 refresh_window 秒没有新证据时作废。
            if tr.refresh_tile and (float(t) - float(tr.refresh_t)) > self.refresh_window:
                tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
        else:
            self._maybe_refresh_label(tr, d, t, delta)
        # ML R8 接入点：只读生产送入 _observe 的 d（cls_skipped 帧无新分类证据），关闭时不做任何事
        if getattr(self, "ml_r8_stale_replace", False):
            self._ml_r8_stale_replace_check(tr, d, t)
