# -*- coding: utf-8 -*-
"""TableMemory 实时标志 Mixin。

从 table_memory.py 逐字抽出：锁定就绪判定、重复框识别、假歧义/假碰撞解除。
所有 self.* 经 MRO 解析（账本、跟踪主链在其它 Mixin 或主类）。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .tm_geometry import _area, tile_distance
from .tm_models import TENTATIVE, TileTrack


class TableMemoryLiveFlagsMixin:
    """锁定就绪判定与实时标志解析。"""

    def _lock_ready(self, track: TileTrack) -> None:
        if track.label is not None or track.state == TENTATIVE or track.hidden:
            return
        if track.moving or track.pending_association:
            return   # 移动中不锁定牌名；身份待确认的牌先不锁定
        label, share, total = self._top(track)
        need_hits = max(self.min_hits, self.lock_min_hits)
        need_votes = self.lock_votes
        if (
            self.live_tracking and self._weight >= 0.99 and track.cls_conf >= 0.80
        ) or (not self.live_tracking):
            # 动态链路：完整帧（带四方向分类复核，_weight=1.0）且分类置信度高时首帧即锁定牌名，
            # 下一帧起就能进 known_boxes 跳过重复分类；低置信/锁错由后续分类复核与稳定错名刷新兜底。
            if self.live_tracking:
                need_hits = max(1, min(need_hits, self.lock_min_hits))
                need_votes = min(need_votes, 0.55)
        if not label or track.hits < need_hits or total < need_votes:
            return
        # 证据一致且看够 lock_min_hits 帧才锁定（跨帧票数，避免最早两帧的误判把牌名定死）；
        # 模型反复改口的牌看到 lock_fallback_hits 帧后按最高票锁定，
        # 之后不再重新识别/不再跳标签（矛盾交给 4 张规则或用户纠正处理）。
        if share >= self.lock_share or track.hits >= self.lock_fallback_hits:
            track.label = label
            track.label_source = "auto"

    def _is_duplicate_detection(
        self, det: Mapping[str, Any], refs: Sequence[tuple[Sequence[float], str]],
    ) -> bool:
        """live_tracking：当前检测是不是某个已有框（或本帧已匹配框）的重复框/合并大框/碎片框。

        动态视频里同一张牌常被整帧检测与 ROI 放大检测各框一次（大小不同、IoU 不一定高），
        旧逻辑会把它当成“新牌”再建一条轨迹 → 下一帧两条轨迹相互歧义 → pending_association /
        collision。这里在“建新轨迹”之前把这类重复检测吸收掉，只保留已匹配的那条轨迹。
        """
        box = det["box"]
        label = str(det.get("tile") or "")
        b_area = max(1.0, _area(box))
        for ref_box, ref_label in refs:
            if not ref_box or len(ref_box) < 4:
                continue
            ref_box = list(ref_box[:4])
            r_area = max(1.0, _area(ref_box))
            dist = tile_distance(box, ref_box)
            if label and ref_label and label == ref_label and dist <= 0.30:
                return True
            if dist <= 0.18:
                return True
            # 注意：不能用“框中心落在另一个框里”判重复——牌堆密集时两张真实牌（如发财/东风）
            # 的框经常互相套住，按包含关系吞掉会把整张牌从记忆里丢掉（动态回放漏牌主因之一）。
        return False

    def _resolve_live_flags(self, t: float) -> None:
        """live_tracking：自动解除“假歧义/假碰撞”标记，避免轨迹永久卡在待确认。

        - pending_association：身份关联有歧义的新轨迹，如果连续 2 帧都稳定匹配到同一个位置、
          不再移动 → 判定为独立新牌（歧义来自重复框/抖动，已消散），清标记并重推归属；
        - collision：碰撞涉及轨迹在不再有邻居移动/待确认、且自己稳定 2 帧后解除碰撞，重推归属。
          真正持续在动的碰撞区会因 near_busy 保持待确认，不会洗白。
        """
        if not self.live_tracking:
            return
        changed = False
        live_tracks = [o for o in self._tracks.values() if o.live and not o.hidden]
        for tr in live_tracks:
            if tr.user_fixed or tr.mark_key is not None or tr.event_frozen:
                continue
            if tr.pending_association:
                if tr.hits >= 2 and tr.misses == 0 and not tr.moving:
                    tr.pending_stable += 1
                    # Step5B：高置信已确认轨迹可单帧解除（live_flag_release_hits>0）
                    _need = 1 if (self.live_flag_release_hits > 0 and tr.confirmed
                                  and tr.hits >= self.live_flag_release_hits) else 2
                    if tr.pending_stable >= _need:
                        tr.pending_association = False
                        tr.collision = False
                        tr.assoc_candidates = []
                        tr.pending_stable = 0
                        tr.decided = False
                        tr.owner_locked = False
                        tr.zone_uncertain = False
                        tr.owner_unknown = False
                        tr.conflict = False
                        changed = True
                else:
                    tr.pending_stable = 0
                continue
            if tr.collision:
                near_busy = any(
                    o.track_id != tr.track_id and o.live and not o.hidden
                    and (o.moving or o.pending_association)
                    and tile_distance(o.box, tr.box) <= self.collision_radius
                    for o in live_tracks
                )
                if tr.hits >= 2 and tr.misses == 0 and not tr.moving and not near_busy:
                    tr.collision_stable += 1
                    # Step5B：高置信已确认轨迹可单帧解除（live_flag_release_hits>0）
                    _need = 1 if (self.live_flag_release_hits > 0 and tr.confirmed
                                  and tr.hits >= self.live_flag_release_hits) else 2
                    if tr.collision_stable >= _need:
                        tr.collision = False
                        tr.collision_stable = 0
                        tr.decided = False
                        tr.owner_locked = False
                        tr.zone_uncertain = False
                        tr.owner_unknown = False
                        tr.conflict = False
                        changed = True
                else:
                    tr.collision_stable = 0
            else:
                tr.collision_stable = 0
        if changed:
            self._need_reattribute = True
            self._break_turn_recovery()
