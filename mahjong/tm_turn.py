# -*- coding: utf-8 -*-
"""TableMemory 的"轮转链 / 归属重判"职责（Mixin）。

单一职责：只负责"这张牌是谁打的、轮转到谁"的推进与重排——
  · _rot_advance / _advance_turn：按逆时针轮转推进计数、给已确认未判定的牌补判归属；
  · _reattribute：用户纠正/事件变更后整链重推（锚点：用户确认/标记/手牌减少/事件冻结/副露接棒）；
  · _maybe_recover_turn / _last_strong_anchor / _break_turn_recovery：轮转链自洽恢复与强锚点判定；
  · _hint_active：本家手牌证据窗口。
不改任何判定语义；方法体逐字来自 table_memory.py。`_decide`（单牌归属判定核心）与 `_apply_copies_rule`
（同牌 4 张规则）暂留主类，后续单独拆。共享 `self` 状态仍由宿主 `TableMemory` 提供。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from .capabilities import env_flag_truthy
from .tm_models import ZONES, TileTrack


class TableMemoryTurnMixin:
    """轮转推进与归属重排；被 `TableMemory` 继承。"""

    def _hint_active(self, t: float) -> bool:
        # DS 1400 轮 F4：MAHJONG_HAND_HINT_KEEP_FIRST=1 时 _hand_hint 是 FIFO 队列，
        # 只看队首（最早未消费的）；过期项惰性剔除，全过期则清槽返回 False。
        # 注意：过期剔除只在本方法做一次——队列的 t 必须按"本帧确认时刻"对齐（见下）。
        if env_flag_truthy("MAHJONG_HAND_HINT_KEEP_FIRST", default=False) \
                and isinstance(self._hand_hint, list):
            q = self._hand_hint
            while q and (float(t) - q[0][1]) > self.hand_window:
                q.pop(0)
            if not q:
                self._hand_hint = None
                return False
            # F1 下界（队列模式）：早于队首 hint 时刻的轨迹不消费；晚于队首但早于
            # 更晚 hint 的轨迹按队首消费（连打两张时第二张 hint 留给下一条轨迹）。
            if env_flag_truthy("MAHJONG_HAND_HINT_LOWER_BOUND", default=False) \
                    and float(t) < q[0][1]:
                return False
            return (float(t) - q[0][1]) <= self.hand_window
        if not self._hand_hint:
            return False
        # DS 1400 轮 F1：hint 只能被"hint 时刻之后确认"的轨迹消费。负时间差（t < hint_t，
        # confirm_t 更早的轨迹反向认领未来 hint）返回 False。默认关（MAHJONG_HAND_HINT_LOWER_BOUND）
        # 时保持旧行为逐字节等价。
        if env_flag_truthy("MAHJONG_HAND_HINT_LOWER_BOUND", default=False) \
                and float(t) < self._hand_hint[1]:
            return False
        return (float(t) - self._hand_hint[1]) <= self.hand_window

    def _hint_tile_of(self) -> str:
        """消费点的牌名来源：KEEP_FIRST 队列模式取队首，单槽模式取唯一值（F4）。"""
        hint = self._hand_hint
        if env_flag_truthy("MAHJONG_HAND_HINT_KEEP_FIRST", default=False) \
                and isinstance(hint, list):
            hint = hint[0] if hint else None
        return str(hint[0]) if hint else ""

    def _hint_matches_track(self, tr: TileTrack) -> bool:
        """DS 1400 轮 F5/F6：hand hint 与轨迹的牌名是否一致（外部审阅边界：匹配才清）。

        证据优先级：锁定牌名 label → 投票池最高票牌名 votes（label 未锁时轨迹的实际牌名）。
        hint 无牌名或轨迹无牌名证据视为不匹配（保守：宁可保留也不误清/误放）。
        F4 队列模式：取队首 hint 比较。
        """
        hint = self._hand_hint
        if env_flag_truthy("MAHJONG_HAND_HINT_KEEP_FIRST", default=False) \
                and isinstance(hint, list):
            hint = hint[0] if hint else None
        if not hint or not hint[0]:
            return False
        hint_tile = str(hint[0])
        tr_tile = str(getattr(tr, "label", None) or "")
        if not tr_tile:
            votes = getattr(tr, "votes", None) or {}
            if votes:
                tr_tile = str(max(votes.items(), key=lambda kv: kv[1])[0])
        return bool(tr_tile) and tr_tile == hint_tile

    def _hint_clear_if_matched(self, tr: TileTrack) -> None:
        """DS 1400 轮 F5/F6：压制/早退分支的受控清 hint——牌名匹配才清，不匹配保留。

        背景：hand 证据被轮转信任压制（turn_certain）或冲突（hand_conflict）的分支，
        旧行为不消费 hint，残留窗口内可被后续无关轨迹认领（F5/F6 污染机制）。
        修复语义：若当前轨迹的牌名恰好就是 hint 牌名（大概率就是这张），受控清掉防残留；
        牌名不匹配（轮转判断对了、hint 是识别抖动）则保留 hint 给真正的轨迹。
        默认关（MAHJONG_HAND_HINT_LABEL_MATCH_CLEAR）时不做任何事，行为逐字节等价。
        """
        if not env_flag_truthy("MAHJONG_HAND_HINT_LABEL_MATCH_CLEAR", default=False):
            return
        if self._hand_hint is not None and self._hint_matches_track(tr):
            if env_flag_truthy("MAHJONG_HAND_HINT_KEEP_FIRST", default=False) \
                    and isinstance(self._hand_hint, list):
                self._hand_hint.pop(0)
                if not self._hand_hint:
                    self._hand_hint = None
            else:
                self._hand_hint = None

    def _break_turn_recovery(self) -> None:
        """打断“轮转链自洽恢复”的连续计数：遇到歧义/冲突/锚点/断链/撤回都必须清零。"""
        self._recover_run = []
        self._recover_last_t = None

    def _maybe_recover_turn(
        self, tr: TileTrack, t: float, *, clean: bool,
    ) -> bool:
        """live 轮转链自洽恢复：连续 ``turn_recover_streak`` 张干净弃牌后，把这段轮转链恢复为确定态。

        - 只改这 ``turn_recover_streak`` 张干净轮转牌：``zone_source="turn_recovered"``、``zone_conf=0.75``
          （低于强锚点 hand 0.9 / user 1.0 / 确定轮转 0.85，保留证据分层）；
        - 恢复后 ``_turn_certain=True``，后续牌按正常逆时针轮转推进；
        - 不是干净弃牌（歧义/冲突/碰撞/待确认/断链/间隔过大/同人连打）→ 清零计数，绝不洗白。
        返回当前这张是否属于被恢复的片段。
        """
        if not self.live_turn_recovery:
            return False
        if not clean:
            self._break_turn_recovery()
            return False
        if (
            self._recover_last_t is not None
            and not (0.0 <= float(t) - self._recover_last_t <= self.turn_recover_max_gap)
        ):
            self._break_turn_recovery()
        if self._recover_run:
            last_tr = self._tracks.get(self._recover_run[-1])
            if (
                last_tr is None
                or last_tr.zone not in ZONES
                or last_tr.zone == tr.zone
                or self._next_of(last_tr.zone) != tr.zone
            ):
                self._break_turn_recovery()
        if not self._recover_run or self._recover_run[-1] != tr.track_id:
            self._recover_run.append(tr.track_id)
        self._recover_last_t = float(t)
        if len(self._recover_run) < self.turn_recover_streak:
            return False
        recovered_ids = list(self._recover_run)
        self._recover_run = []
        self._recover_last_t = None
        for tid in recovered_ids:
            item = self._tracks.get(tid)
            if item is None:
                continue
            item.zone_source = "turn_recovered"
            item.zone_uncertain = False
            item.owner_unknown = False
            item.conflict = False
            item.decided = True
            item.zone_conf = self.turn_recover_conf
        self._turn_certain = True
        return tr.track_id in recovered_ids

    def _last_strong_anchor(self) -> bool:
        """上一位弃牌是否是“强锚点”（Step5B：歧义降级传递只允许强锚点传，不洗白）。"""
        if not self._turn_certain or self._last_discard_id is None:
            return False
        p = self._tracks.get(self._last_discard_id)
        if p is None:
            return False
        return (p.owner_locked or p.user_fixed or p.mark_key is not None or p.event_frozen
                or p.zone_source in ("hand", "turn_recovered", "origin"))

    def _rot_advance(self, tr: TileTrack) -> None:
        """Step5B-R5：轮转计数——每张新入河的牌消耗一个轮次槽位（哪怕归属待确认）。

        物理事实：牌河里多一张牌 = 有人打了一张牌，轮转就前进一格。旧实现里碰撞/待确认牌
        会把链打断（_turn_certain=False、相位停住），后续牌要么整体错一格、要么全部待确认——
        正是“出牌顺序不符逆时针轮转”的来源。计数器 _next_turn 只由强证据重锚：
        手牌减少(我)、副露接棒(副露者)、用户确认、claim。
        """
        if not self.live_rotation_counting or tr.turn_counted:
            return
        if tr.meld_id is not None or tr.predeal or str(tr.zone_source or "") == "meld_zone":
            return
        tr.turn_counted = True
        zone = str(tr.zone or "")
        if self._next_turn is None:
            # 尚无锚点：只有强证据确定的牌才初始化计数器，否则维持旧行为
            if zone in ZONES and not tr.zone_uncertain and (
                    tr.ev_hand or tr.user_fixed or tr.mark_key is not None
                    or tr.zone_source in ("hand", "claim", "meld", "turn_recovered", "origin")):
                self._next_turn = self._next_of(zone)
                self._anchored = True
            return
        owner = zone if zone in ZONES else self._next_turn
        # 强证据与计数器冲突（如手牌说“我”但计数器指向下家）：以证据为准重锚
        if zone in ZONES and not tr.zone_uncertain and (
                tr.ev_hand or tr.user_fixed or tr.mark_key is not None or tr.zone_source == "claim"):
            owner = zone
        self._next_turn = self._next_of(owner)

    def _advance_turn(self) -> None:
        """给已确认但还没判定的牌按顺序判定归属。"""
        if not self.ownership:
            return    # R8-P8：归属模块关闭——只做动态识别+记牌，不推进轮转判定
        history = self._chain()
        for i, tr in enumerate(history):
            if tr.decided:
                continue
            j = i - 1
            while j >= 0 and history[j].zone_source == "meld_zone":
                j -= 1
            prev = history[j] if j >= 0 else None
            if (
                prev is not None and self._missing(prev) and not prev.claimed
                and self._frames - tr.confirm_frame < self.claim_grace
            ):
                break  # 上一张弃牌可能只是被手挡住：再等几帧才决定算不算被吃碰
            self._decide(tr, prev, tr.confirm_t if tr.confirm_t is not None else 0.0, replay=False)

    def _reattribute(self, *, user: bool = True) -> None:
        """用户确认/忽略/撤销之后：从第一条已确认的牌开始，把所有自动判定的归属重推一遍。

        ``user=False``（自动流程内部触发，如碰撞自动解除）：动态链路保持已锁定归属不变，
        只重推未确定/待确认的牌；``user=True``（用户纠正/标记/事件绑定）：解除锁定并整链重排。
        """
        if not self.ownership:
            return    # R8-P8：归属模块关闭——不重推归属
        if self.live_tracking and user:
            for _tr in list(self._tracks.values()) + list(self._gone):
                _tr.owner_locked = False
        self._last_player = None
        self._last_discard_id = None
        self._turn_certain = False
        self._claim = False
        self._next_override = None
        self._break_turn_recovery()   # 重推时恢复计数从头来（replay 会按同样规则重建）
        if self.live_rotation_counting:
            # Step5B-R5：重推前清空轮转计数器与各牌计数标记，由 replay 逐张重建；
            # 开局庄家锚点保留（它是全局相位基准，不依赖链上牌存在）。
            self._next_turn = self._dealer_anchor
            if self._dealer_anchor in ZONES:
                self._anchored = True
                self._turn_certain = True
            for _tr in list(self._tracks.values()) + list(self._gone):
                _tr.turn_counted = False
        history = self._chain()
        for i, tr in enumerate(history):
            if tr.event_frozen:
                # 已写入牌局事件的牌：保持事件里的牌名/归属不变，只按它是否确定继续往下推
                self._break_turn_recovery()
                tr.decided = True
                tr.conflict = False
                if tr.zone in ZONES and not tr.zone_uncertain:
                    tr.owner_unknown = False
                    tr.zone_conf = 1.0
                    self._last_player = tr.zone
                    self._last_discard_id = tr.track_id
                    self._turn_certain = True
                    self._anchored = True   # Step5B-R4：事件冻结牌（用户确认写入）= 强锚点
                else:
                    tr.owner_unknown = True
                    tr.zone_conf = 0.0
                    self._last_player = tr.zone if tr.zone in ZONES else None
                    self._last_discard_id = tr.track_id
                    self._turn_certain = False
                continue
            if tr.zone in ZONES and tr.zone_source in ("user", "mark"):
                # 用户指定过归属的牌、用户标记过的牌是锚点，其余的按顺序往下推
                # （只改了牌名的牌不算锚点：它“是谁打的”仍按规则判）
                tr.decided = True
                tr.zone_uncertain = False
                tr.owner_unknown = False
                tr.conflict = False
                tr.zone_conf = 1.0
                self._last_player = tr.zone
                self._last_discard_id = tr.track_id
                self._turn_certain = True
                self._anchored = True   # Step5B-R4：用户确认/标记 = 强锚点
                if self.live_rotation_counting:
                    self._next_turn = self._next_of(tr.zone)   # Step5B-R5：用户锚点重锚计数器
                self._break_turn_recovery()
                continue
            if (
                tr.decided and not tr.zone_uncertain and tr.zone in ZONES
                and tr.zone_source == "hand" and tr.ev_hand
            ):
                # 已经确定、且有本家手牌减少证据（我打的）的牌是锚点：
                # 归属来自手牌、不依赖上游轮转，上游短暂碰撞/待确认触发的整链重推不该把它拉回 pending
                # （案例：牌河里已 confirmed 的“发财/我”，上游一张牌进碰撞区后被判 hand_conflict 弹回）。
                # 保持结论并继续作为轮转锚点；用户确认/事件冻结的牌已在上面单独处理。
                # 注意：手来向（origin）不算锚点——它与轮转冲突时本就应回待确认（origin_conflict）。
                tr.conflict = False
                tr.zone_conf = 1.0
                self._last_player = tr.zone
                self._last_discard_id = tr.track_id
                self._turn_certain = True
                self._anchored = True   # Step5B-R4：手牌减少证据 = 强锚点
                if self.live_rotation_counting:
                    self._next_turn = self._next_of(tr.zone)   # Step5B-R5：手牌锚点重锚计数器
                self._break_turn_recovery()
                continue
            j = i - 1
            while j >= 0 and history[j].zone_source == "meld_zone":
                j -= 1
            self._decide(tr, history[j] if j >= 0 else None,
                         tr.confirm_t if tr.confirm_t is not None else 0.0, replay=True)
        # 最后一张弃牌被吃/碰/杠拿走：下一张由吃碰的人打
        claimed = [tr for tr in history if tr.claimed and tr.claimed_by in ZONES]
        if claimed and history and claimed[-1].track_id == history[-1].track_id:
            self._next_override = claimed[-1].claimed_by
            self._turn_certain = True
            self._break_turn_recovery()
        elif self.live_meld_turn and self._meld_override in ZONES:
            # Step5B：_reattribute 结束也要从副露接棒锚点恢复 _next_override（原实现只读 claimed，
            # 会丢掉“上家碰白板后继续出牌”的 override → 截图主诉）
            self._next_override = self._meld_override
            self._turn_certain = True
            if self.live_rotation_counting:
                self._next_turn = self._meld_override   # Step5B-R5：重推后轮转计数器同步回副露者
