# -*- coding: utf-8 -*-
"""TableMemory 陈旧 / 消失牌扫描与回收 Mixin。

从 table_memory.py 逐字抽出：消失牌撤回、消失 amid 新牌判定、已确认邻牌判定、
陈旧行扫描与 ML_r8 陈旧替换检查。所有 self.* 经 MRO 解析（跟踪主链 update/_decide/
_observe、账本、transfer/labels 等在其它 Mixin 或主类）。
"""
from __future__ import annotations

import math
from typing import Any, Mapping

from .tm_models import TENTATIVE, TileTrack
from .tm_geometry import tile_distance


class TableMemoryStaleMixin:
    """陈旧/消失牌的扫描、撤回与替换判定。"""

    def _retract_vanished(self, t: float) -> None:
        """牌河最靠后、确认后没几秒就不见了的那张 → 多半根本不是牌（筹码堆、牌背），从牌河里撤回。

        真牌被吃/碰/杠拿走也会很快消失，所以撤回之后的下一张归属标“待确认”，由用户点一下；
        有手牌证据或用户确认过的牌不会撤回。一串连着的误检（开局的几摞筹码）会在这里被整串清掉，
        不会在“轮到谁”的链条里挂几十秒。
        """
        changed = False
        while True:
            history = [tr for tr in self._chain() if tr.decided]   # “开局就有”的东西不是出牌，不在牌河顺序里
            if not history:
                break
            last = history[-1]
            if (
                last.user_fixed or last.mark_key is not None or last.zone_source == "user" or last.ev_hand
                or last.misses < self.retract_miss or last.hits >= self.retract_hits
            ):
                break   # 用户点过/标记过的牌、有手牌证据的牌、已经看了好几帧的牌，都不是误检
            confirm_t = float(last.confirm_t if last.confirm_t is not None else last.first_t)
            if t - confirm_t > self.retract_age:
                break   # 在桌上待够了时间才不见：是被吃碰拿走或被手挡住，不是误检
            if self._vanished_amid_new_tiles(last) and self._has_confirmed_neighbor(last):
                break   # 它不见的那几秒正好有新牌上桌、而且它就在牌堆里：多半是被新牌压住/被手挡住
            last.retracted = True
            self._add_fix(t, last, last.label, "确认后几秒就消失，判为误检并撤回")
            changed = True
        if changed:
            self._chain_broken_t = t
            self._need_reattribute = True
            if self.live_turn_recovery:
                # 刚撤回过一张误检：恢复计数清零，且下一张新确认的牌不参与恢复（对应 _chain_broken_t 语义）
                self._break_turn_recovery()
                self._recover_block_frame = self._frames

    def _vanished_amid_new_tiles(self, track: TileTrack, window: float = 2.5) -> bool:
        """``track`` 最后一次被看到的前后 ``window`` 秒内，有没有更晚上桌、现在还在的牌。

        牌堆被搅动、新牌摞在旧牌上的时候，旧牌会暂时检测不到，这不是误检。
        """
        for tr in self._tracks.values():
            if tr.seq <= track.seq or not tr.live or tr.misses >= self.retract_miss or self._is_predeal(tr):
                continue
            if abs(float(tr.first_t) - float(track.last_t)) <= window:
                return True
        return False

    def _has_confirmed_neighbor(self, track: TileTrack, dist: float = 1.2) -> bool:
        """``track`` 旁边有没有别的已确认的牌（弃牌都堆在一起；孤零零在牌墙边的不算）。"""
        for tr in self._chain():
            if tr.track_id == track.track_id:
                continue
            box = tr.settled_box or tr.box
            if box and tile_distance(box, track.box) <= dist:
                return True
        return False

    def _stale_row_scan(self, t: float) -> None:
        """ML R11 候选：陈旧行释放/重绑（仅 MAHJONG_STALE_ROW_RELEASE=1|rebind 时被调用）。

        目标桶：ML_r8 取证「旧行错位」——GT 位置已有正确新检测/新轨迹，但旧错名行仍停在
        牌河里（已确认轨迹连续 miss、未到期删除）。规则（全通用几何/状态量，无写死牌名）：
        - 旧行：已确认、有牌名、连续 miss >= stale_row_min_misses、非保护名单（用户确认/事件
          冻结/用户标记/已认领/副露/待确认关联）、非 hidden/predeal/retracted；
        - 新行：更新（first_t/seq 更大）、已确认且 hits >= stale_row_new_hits、与旧行中心距
          （按平均框宽归一）<= stale_row_dist、框宽比合理，且（牌名不同 或 明显位移）；
        - release：旧行 ghost_stale=True 暂时移出牌河链；若之后连续 2 帧重新匹配到检测会复活；
        - rebind：旧行继承新行牌名与框位（保持牌河序号连续），新行合并消失；rebind 只消耗
          非用户保护的 new 轨迹。
        每帧最多处理 stale_row_max_per_frame 对。
        """
        live = [tr for tr in self._tracks.values() if tr.live]

        def _prot_o(tr: TileTrack) -> bool:
            return (
                tr.label is None or not tr.confirmed or tr.state == TENTATIVE
                or tr.user_fixed or tr.event_frozen or tr.mark_key is not None
                or tr.claimed or tr.meld_id is not None or tr.pending_association
                or tr.hidden or tr.retracted or self._is_predeal(tr)
            )

        handled = 0
        for o in sorted(live, key=lambda x: x.track_id):
            if o.removed or not o.live:
                continue   # 本帧已被前面配对释放/合并掉的行，绝不能再当旧行（防连环改名级联）
            if o.ghost_stale or _prot_o(o) or int(o.misses) < self.stale_row_min_misses:
                continue
            if int(getattr(o, "srr_cnt", 0)) >= self.stale_row_max_changes:
                continue  # 同一条旧行最多处理一次（防“旧行连环改名”级联）
            ox1, oy1, ox2, oy2 = (float(v) for v in o.box[:4])
            aw = max(1.0, ox2 - ox1)
            for n in sorted(live, key=lambda x: x.track_id):
                if n.track_id == o.track_id or n.removed or not n.confirmed or int(n.hits) < self.stale_row_new_hits:
                    continue
                if n.hidden or self._is_predeal(n) or not (n.first_t > o.first_t and n.seq > o.seq):
                    continue
                if self.stale_row_mode == "rebind" and (
                        n.user_fixed or n.event_frozen or n.mark_key is not None
                        or n.claimed or n.meld_id is not None):
                    continue
                nx1, ny1, nx2, ny2 = (float(v) for v in n.box[:4])
                bw = max(1.0, nx2 - nx1)
                if not (0.6 <= aw / bw <= 1.7):
                    continue
                scale = max(40.0, (aw + bw) / 2.0)
                dist = math.hypot((ox1 + ox2 - nx1 - nx2) / 2.0, (oy1 + oy2 - ny1 - ny2) / 2.0) / scale
                if dist > self.stale_row_dist:
                    continue
                olabel = str(o.label or "")
                nlabel = str(n.label or self._top(n)[0] or "")
                if nlabel == olabel and tile_distance(o.box, n.box) <= 0.55:
                    continue  # 同名且未明显错位：交给 hist_dedup 既有合并，不越权
                if self.stale_row_mode == "rebind" and nlabel:
                    old = o.label
                    o.label = nlabel
                    o.label_source = "stale_rebind"
                    o.box = list(n.box)
                    o.ghost_stale = False
                    o.votes = {nlabel: max(float(self._top(n)[1] or 0.0), 0.0)}
                    o.conflict = False
                    o.label_conflict = None
                    n.removed = True
                    self._add_fix(t, o, old, "R11陈旧行重绑（新行接管位置与牌名）")
                else:
                    o.ghost_stale = True
                    o.ghost_hits = 0
                    self._add_fix(t, o, o.label, "R11陈旧行释放（错位幽灵，新行已接管该位置）")
                o.srr_cnt = int(getattr(o, "srr_cnt", 0)) + 1
                self._stale_row_events.append({
                    "t": round(float(t), 3), "old": int(o.track_id), "new": int(n.track_id),
                    "mode": self.stale_row_mode, "from": olabel, "to": nlabel, "dist": round(dist, 3),
                })
                if len(self._stale_row_events) > 400:
                    del self._stale_row_events[:-400]
                self.last_change = True
                handled += 1
                if handled >= self.stale_row_max_per_frame:
                    return
                break

    def _ml_r8_stale_replace_check(self, tr: TileTrack, d: Mapping[str, Any], t: float) -> None:
        """MAHJONG_ML_R8_STALE_REPLACE=1 时调用 ML R8 s2_prod 状态机：连续 2 帧高置信冲突替换陈旧错名。"""
        # 用户确认 / 事件冻结 / 用户标记 / 已认领 / 副露 / pending_association 绝对不动
        if (tr.user_fixed or tr.event_frozen or tr.mark_key is not None or tr.claimed
                or tr.meld_id is not None or tr.pending_association):
            return
        from .ml_r8_stale_label_replace_cand import StaleReplaceState

        if self._stale_replace_state is None:
            self._stale_replace_state = StaleReplaceState()   # DEFAULT_CFG 即 s2_prod（streak=2 / cooldown=1.5s / max=2）
        cls_skipped = bool(d.get("cls_skipped"))
        ev = {
            "cls_tile": "" if cls_skipped else str(d.get("cls_tile") or ""),
            "cls_conf": 0.0 if cls_skipped else float(d.get("cls_conf") or 0.0),
            "det_tile": str(d.get("det_tile") or d.get("tile") or ""),
        }
        dec = self._stale_replace_state.observe(tr, ev, t)
        if dec.replace:
            old = str(tr.label or "")
            tr.label = dec.new_tile
            tr.label_source = "ml_r8_replace"
            tr.votes = {dec.new_tile: dec.conf}
            tr.conflict = False
            tr.label_conflict = None
            self._add_fix(t, tr, old, "R8连续高置信分类冲突替换")
