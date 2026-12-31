# -*- coding: utf-8 -*-
"""TableMemory 的"牌河历史视图 / 分类复核调度"职责（Mixin）。

单一职责：把已确认轨迹投影成牌河历史（history_rows，含同牌上限裁剪与位置去重），并决定
哪些锁定轨迹本帧要重新分类复核（pick_recheck_ids / _pick_recheck_ids_conflict）与已知框
（locked_boxes，供识别线程跳过分类）。不改判定语义；方法体逐字来自 table_memory.py。
共享 `self` 状态仍由宿主 `TableMemory` 提供（_tracks/_gone/_lock/_chain/_row/_top 等）。
"""
from __future__ import annotations

import math
import os
from typing import Any, Optional, Sequence

from .tm_geometry import box_iou, warp_box
from .tm_models import ACTIVE, OCCLUDED, TileTrack


class TableMemoryHistoryMixin:
    """牌河历史视图与复核调度；被 `TableMemory` 继承。"""

    def history_rows(self) -> list[dict[str, Any]]:
        """已经上桌确认过的弃牌历史（含当前被手挡住/已移出画面的轨迹），按上桌顺序。

        供 HUD 牌河/记牌使用：牌被打出后即使后来被手挡住、被推走或离开画面，也仍应留在牌河里，
        不能因为“这一帧看不到”就从各家的已出牌里消失。

        R8-P7：同一种牌最多 ``copies_of`` 张（麻将规则硬约束）。副本规则（``_apply_copies_rule``）
        没来得及改判掉的多余条目（证据最弱、非用户确认的）在这里不再显示——HUD 不会出现“5 张西风”。
        """
        with self._lock:
            self._restore_protected_labels()
            chain = [tr for tr in self._chain() if not tr.hidden and not tr.claimed]
            by_tile: dict[str, list[TileTrack]] = {}
            for tr in chain:
                tile = str(tr.label or "")
                if tile:
                    by_tile.setdefault(tile, []).append(tr)
            drop: set[int] = set()
            for tile, group in by_tile.items():
                limit = self.copies_of(tile)
                if len(group) <= limit:
                    continue
                ranked = sorted(
                    group,
                    key=lambda tr: (bool(tr.user_fixed or tr.mark_key is not None),
                                    round(float(self._top(tr)[1]), 4), -int(tr.seq)),
                    reverse=True,
                )
                for tr in ranked[limit:]:
                    drop.add(tr.track_id)
            kept = [tr for tr in chain if tr.track_id not in drop]
            if self.hist_dedup:
                kept = self._dedup_history_positions(kept)
            return [self._row(tr) for tr in kept]

    def _dedup_history_positions(self, items: list[TileTrack]) -> list[TileTrack]:
        """去掉"同一物理牌被记成两条轨迹"的历史项（只影响 ``history_rows`` 输出，不动轨迹本体）。

        碰撞/遮挡/推牌时同一张物理牌常被拆成多条轨迹：旧轨迹（可能已 OCCLUDED、连续漏检多帧）停在
        旧位置继续留在牌河历史里，随后在原位置附近又新建一条已确认轨迹（牌名可能还被改成别的）。
        结果牌河/记牌器把一张牌算成 2~3 张。这里按几何重合度合并：
          - 同名记录，欧氏中心距（按平均框宽归一）<= ``hist_dup_dist``（0.72，小于相邻牌间距 ~1.0）或 IoU >= ``hist_dup_iou``；
          - 若两条里有一条已很久不在画面（OCCLUDED / misses>0），且另一方在其位置附近 → 也合并；
        保留优先级：用户确认/标记 > 当前仍在画面 > 非碰撞 > ACTIVE（非 OCCLUDED） > 置信份额高 > 上桌早（seq 小，保持牌河顺序）。
        正常相邻两张同名出牌中心距约 ≥1 张牌宽、且都在画面，不会被合并。
        """
        if len(items) < 2:
            return items

        def _rank(tr: TileTrack) -> tuple:
            return (
                1 if (tr.user_fixed or tr.mark_key is not None or tr.event_frozen) else 0,
                1 if (tr.misses == 0 and tr.state != OCCLUDED) else 0,
                1 if not tr.collision else 0,
                1 if (not tr.moving and tr.state == ACTIVE) else 0,
                round(float(self._top(tr)[1]), 4),
                -int(tr.seq),
            )

        ordered = sorted(items, key=_rank, reverse=True)
        kept: list[TileTrack] = []
        dropped: set[int] = set()
        for tr in ordered:
            label = str(tr.label or self._top(tr)[0] or "")
            drop_it = False
            for k in kept:
                klabel = str(k.label or self._top(k)[0] or "")
                if label and klabel and label != klabel:
                    continue
                # 两条都"当前在画面且稳定"（无漏检、非遮挡、非碰撞、非移动）→ 视为两张不同的真牌，不合并。
                # 只有碰撞/遮挡/移动等不稳定态参与合并，避免把相邻两张同名牌（如两张西风/多张北风）误并成一条
                # 导致牌河行随帧忽隐忽现。
                if getattr(self, "hist_dedup_live_guard", True):
                    live_a = (tr.misses == 0 and tr.state != OCCLUDED and not tr.collision and not tr.moving)
                    live_b = (k.misses == 0 and k.state != OCCLUDED and not k.collision and not k.moving)
                    if live_a and live_b:
                        continue
                ax1, ay1, ax2, ay2 = (float(v) for v in tr.box[:4])
                bx1, by1, bx2, by2 = (float(v) for v in k.box[:4])
                aw, bw = max(1.0, ax2 - ax1), max(1.0, bx2 - bx1)
                scale = max(40.0, (aw + bw) / 2.0)
                dist = math.hypot(((ax1 + ax2) - (bx1 + bx2)) / 2.0, ((ay1 + ay2) - (by1 + by2)) / 2.0) / scale
                iou = box_iou(tr.box, k.box)
                if dist <= self.hist_dup_dist or iou >= self.hist_dup_iou:
                    drop_it = True
                    break
                # 一方已经长时间不在画面（遮挡/离场）而另一方出现在其附近：视为同一物理牌的后继记录
                stale = (tr.misses >= self.occlude_after or tr.state == OCCLUDED
                         or k.misses >= self.occlude_after or k.state == OCCLUDED)
                if stale and dist <= 1.05:
                    drop_it = True
                    break
            if drop_it:
                dropped.add(tr.track_id)
            else:
                kept.append(tr)
        if not dropped:
            return items
        return [tr for tr in items if tr.track_id not in dropped]

    def locked_boxes(
        self, motion: Any = None, exclude_ids: Optional[Sequence[int]] = None,
    ) -> list[list[float]]:
        """已确认且**上一帧还看得见**的牌在（按 ``motion`` 推算后的）当前帧里的框，供识别线程跳过分类复核。

        只返回 ``misses == 0`` 且非遮挡的轨迹：被挡住/离开桌面的旧牌框如果继续算“已知框”，
        会把落在同一位置的新牌吞掉（新牌不再送分类复核，直接沿用检测模型的错牌名——
        动态回放实测 西风 被检测成 南风 后锁死）。

        ``exclude_ids``：本帧要做分类复核（``pick_recheck_ids``）的轨迹 id，它们的框不算“已知框”，
        让识别引擎照常分类，给稳定错名刷新提供证据。
        """
        exclude = {int(x) for x in (exclude_ids or ())}
        with self._lock:
            boxes: list[list[float]] = []
            # RT 1510 轮 K1 保守档（MAHJONG_KNOWN_SUPPLY_WIDE，默认 0=逐字节原行为）：
            # known 供给扩容——动态链路 misses 上限 2→3。1500 轮探针定位：未命中行 78% 是
            # truly_new（供给外），其中 44% 有邻近 known 痕迹=牌还在原位但被资格过滤踢出；
            # 放宽 1 帧漏检容忍让短暂遮挡牌回供 known（理论 ~25ms/帧复核节省的一半）。
            # 只动 misses 上限：不碰 OCCLUDED 保留（激进档留观察）、moving 判定、
            # _box_in_known 匹配容差（0.30/0.25）与过滤链顺序；静态链路恒 0（原状）。
            if str(os.environ.get("MAHJONG_KNOWN_SUPPLY_WIDE", "0")).strip().lower() not in (
                    "0", "false", "off", "no", "") and self.live_tracking:
                max_miss = 3
            else:
                max_miss = 2 if self.live_tracking else 0
            now_t = self._last_t or 0.0
            for tr in self._tracks.values():
                if tr.label is None or tr.removed or tr.misses > max_miss or tr.moving:
                    continue
                if tr.track_id in exclude:
                    continue
                if tr.state == OCCLUDED and not self.live_tracking:
                    continue
                # 跳过复核的行在 analyze_frame 里会标 cls_skipped：只更新位置/状态，
                # 不拿“只有检测模型标签”的结果去刷新锁定牌名（牌名准确性由分类首帧锁定 + 高置信分类刷新保证）。
                box = warp_box(tr.box, motion) if motion is not None else list(tr.box)
                if box is not None:
                    boxes.append(box)
            return boxes

    def pick_recheck_ids(self, t: float, budget: int = 0) -> list[int]:
        """动态链路：挑本帧要做分类复核的已锁定轨迹（间歇复核，给稳定错名刷新提供证据）。

        已锁定牌默认每帧跳过分类（省耗时），导致“首帧锁错”后再也拿不到分类证据、刷新通道永远不触发。
        每帧按预算挑少量轨迹重新分类：检测标签与锁定牌名不一致的优先，其次按上次复核时间轮转。
        """
        if budget <= 0:
            return []
        with self._lock:
            if getattr(self, "recheck_conflict", False):
                return self._pick_recheck_ids_conflict(t, int(budget))
            cands: list[tuple[int, float, int]] = []
            for tr in self._tracks.values():
                if tr.label is None or tr.removed or tr.moving:
                    continue
                if tr.user_fixed or tr.event_frozen or tr.mark_key is not None:
                    continue
                if tr.claimed or tr.meld_id is not None:
                    continue
                if tr.state != ACTIVE or tr.misses > 1:
                    continue
                last = float(self._recheck_last.get(tr.track_id, -1e9))
                prio = 0 if (tr.det_tile and tr.det_tile != tr.label) else 1
                cands.append((prio, last, tr.track_id))
            cands.sort()
            picked = [tid for _, _, tid in cands[:int(budget)]]
            for tid in picked:
                self._recheck_last[tid] = float(t)
            return picked

    def _pick_recheck_ids_conflict(self, t: float, budget: int) -> list[int]:
        """MAHJONG_RECHECK_CONFLICT=1：原预算、原资格过滤不变，只改候选排序优先级。

        优先级从高到低：
          rank 0 — ML R8 状态机里已有 1 帧高置信冲突证据、正在等下一帧凑满 streak 的轨迹
                   （且未超 max_changes / 不在 cooldown 内）——下一轮优先让它拿到连续第 2 次分类；
          rank 1 — 已有 `label_conflict` 记录、或正处于 `refresh_streak` 稳定刷新连续证据中的轨迹；
          rank 2 — `conflict` 标记或检测标签与锁定牌名不一致（原 prio=0）的疑似错名轨迹；
          rank 3 — 其余普通轨迹按上次复核时间轮转。
        同级内仍按 `_recheck_last` 最久未复核优先（公平轮转），返回数量永不超过 `budget`。
        """
        st = self._stale_replace_state
        window_s, cooldown_s, max_changes = 3.0, 1.5, 2
        if st is not None:
            window_s = float(st.cfg.get("window_s", 3.0))
            cooldown_s = float(st.cfg.get("cooldown_s", 1.5))
            max_changes = int(st.cfg.get("max_changes", 2))
        now = float(t)
        cands: list[tuple[int, float, int]] = []
        for tr in self._tracks.values():
            if tr.label is None or tr.removed or tr.moving:
                continue
            if tr.user_fixed or tr.event_frozen or tr.mark_key is not None:
                continue
            if tr.claimed or tr.meld_id is not None:
                continue
            if tr.state != ACTIVE or tr.misses > 1:
                continue
            rank = 3
            ev = st.tracks.get(tr.track_id) if (st is not None and tr.track_id in st.tracks) else None
            if (
                ev is not None and ev.tile and ev.streak > 0
                and (now - float(ev.last_t)) <= window_s
                and int(ev.changes) < max_changes
                and (now - float(ev.last_replace_t)) >= cooldown_s
            ):
                rank = 0
            elif tr.label_conflict is not None or (tr.refresh_tile and tr.refresh_streak > 0):
                rank = 1
            elif tr.conflict or (tr.det_tile and tr.det_tile != tr.label):
                rank = 2
            last = float(self._recheck_last.get(tr.track_id, -1e9))
            cands.append((rank, last, tr.track_id))
        cands.sort()
        picked = [tid for _, _, tid in cands[:int(budget)]]
        for tid in picked:
            self._recheck_last[tid] = now
        return picked
