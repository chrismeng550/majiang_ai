# -*- coding: utf-8 -*-
"""TableMemory 的“状态查询 / 牌桌快照输出”职责（Mixin）。

只负责把内部轨迹状态投影成对外可读的行/汇总（rows、history 视图入口、summary、counted_tiles 等），
不做检测关联、不改状态。`TableMemory` 继承本 Mixin；方法体逐字来自原 `table_memory.py`，行为不变。
所有 `self.*` 属性/方法在运行时由 `TableMemory` 实例解析（含仍留在主类的 update/_chain/_match_score 等）。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from .diagnostics import event_status_of, owner_confidence
from .tm_models import ACTIVE, OCCLUDED, TENTATIVE, ZONES, TileTrack


class TableMemoryStateMixin:
    """状态查询与快照输出；被 `TableMemory` 继承。"""

    @property
    def last_t(self) -> Optional[float]:
        with self._lock:
            return self._last_t

    def copies_of(self, tile: str) -> int:
        return int(self._copies.get(tile, 4))

    @staticmethod
    @staticmethod
    def _top_of(votes: Mapping[str, float]) -> tuple[Optional[str], float, float]:
        """(票数最高的牌名, 它的份额, 总票数)。"""
        total = float(sum(votes.values()))
        if not votes or total <= 0.0:
            return None, 0.0, 0.0
        label = max(votes, key=lambda k: votes[k])
        return label, votes[label] / total, total

    def _top(self, track: TileTrack) -> tuple[Optional[str], float, float]:
        """(票数最高的牌名, 它的份额, 总票数)。"""
        return self._top_of(track.votes)

    def _next_of(self, player: Optional[str]) -> Optional[str]:
        if not player or player not in self.turn_order:
            return None
        return self.turn_order[(self.turn_order.index(player) + 1) % len(self.turn_order)]

    def _live(self) -> list[TileTrack]:
        return [tr for tr in self._tracks.values() if tr.live]

    def _history(self) -> list[TileTrack]:
        """已确认的牌（含已离开桌面的），按上桌顺序。身份关联待确认的牌不进牌河顺序。"""
        tracks = [
            tr for tr in self._tracks.values()
            if tr.confirmed and tr.live and not tr.retracted and not tr.pending_association
        ]
        tracks += [
            tr for tr in self._gone
            if tr.confirmed and not tr.hidden and not tr.retracted and not tr.pending_association
        ]
        return sorted(tracks, key=lambda tr: tr.seq)

    def _missing(self, track: TileTrack) -> bool:
        """这张牌是否已经不在画面里（连续漏检或已移除）。"""
        return track.removed or track.misses >= self.claim_miss

    def _is_confirmed_tile(self, box: Sequence[float]) -> bool:
        """这个位置上是不是已经有确认过的真牌（负样本判定推翻不了它）。"""
        return any(
            tr.confirmed and tr.live and not tr.retracted and self._match_score(box, tr.box) is not None
            for tr in self._tracks.values()
        )

    @staticmethod
    def _track_state(track: TileTrack) -> str:
        """显式的物理追踪状态（HUD/事件层判断用）。"""
        if track.hidden or track.removed:
            return "removed"
        if track.state == TENTATIVE:
            return "unknown"
        if track.pending_association:
            return "pending_association"
        if track.collision:
            return "collision"
        if track.moving:
            return "moving"
        if track.state == OCCLUDED:
            return "occluded"
        if track.reappeared:
            return "reappeared"
        if track.confirmed and track.label is not None:
            return "stable" if track.settled else "confirmed"
        return "unknown"

    def _row(self, track: TileTrack) -> dict[str, Any]:
        label, share, total = self._top(track)
        locked = track.label is not None
        cands: list[dict[str, Any]] = []
        if not locked and total > 0.0:
            ranked = sorted(track.votes.items(), key=lambda kv: -kv[1])[:3]
            cands = [{"tile": tile, "share": round(v / total, 3)} for tile, v in ranked]
        # 移动后复核的多帧候选（与当前牌名冲突时保留多个候选，不随意选择）
        reid_cands: list[dict[str, Any]] = []
        r_total = float(sum(track.reid_votes.values()))
        if r_total > 0.0:
            r_ranked = sorted(track.reid_votes.items(), key=lambda kv: -kv[1])[:3]
            reid_cands = [{"tile": tile, "share": round(v / r_total, 3)} for tile, v in r_ranked]
        owner_unknown = bool(
            not track.user_fixed and (track.owner_unknown or track.zone_uncertain or track.zone not in ZONES)
        )
        row: dict[str, Any] = {
            "tile": track.label or label or "?",
            "conf": round(max(share, 0.999) if track.user_fixed else share, 3),
            "share": round(share, 3),
            "uncertain": bool(not track.user_fixed and share < self.lock_share),
            "box": [round(v, 1) for v in (
                track.box if self.row_box_mode == "current"
                else (track.settled_box if (track.settled and track.settled_box) else track.box)
            )],
            "zone": track.zone,
            "zone_source": track.zone_source,
            "zone_uncertain": bool(track.zone_uncertain),
            "owner_unknown": owner_unknown,
            "owner_source": track.zone_source,
            "origin_ambiguous": bool(track.origin_ambiguous),
            "confirmed": bool(track.confirmed),
            "marked": track.mark_key is not None,
            "predeal": not track.hidden and self._is_predeal(track),
            "origin_zone": track.origin_zone,
            "origin_conf": round(float(track.origin_conf), 3),
            "origin_side": track.origin_side,
            "ev_hand": bool(track.ev_hand),
            "ev_origin": bool(track.ev_origin),
            # live_tracking：按轮转规则确定归属（非待确认）的牌也标记为“轮转见证”，
            # 供牌河/对手出牌展示计入；旧静态语义下恒为 False，不改变既有测试与行为。
            "ev_turn": bool(
                self.live_tracking and track.zone in ZONES and not track.zone_uncertain
                and track.zone_source in ("turn", "turn_recovered")
                and not track.user_fixed and not track.ev_hand and not track.ev_origin
            ),
            "claimed": bool(track.claimed),
            "claimed_by": track.claimed_by,
            "moved": bool(track.moved),
            "moving": bool(track.moving),
            "collision": bool(track.collision),
            "pending_association": bool(track.pending_association),
            "assoc_candidates": list(track.assoc_candidates),
            "reappeared": bool(track.reappeared),
            "track_state": self._track_state(track),
            "meld": track.meld_id is not None,
            "meld_id": track.meld_id,
            "track_id": track.track_id,
            "seq": track.seq,
            "first_t": round(float(track.first_t), 3),
            "locked": locked,
            "settled": bool(track.settled),
            "tentative": track.state == TENTATIVE,
            "occluded": track.state == OCCLUDED,
            "user": track.user_fixed,
            "corrected": bool(track.user_fixed),
            "correction_id": track.fix_id,
            "source": track.label_source,
            "conflict": track.conflict,
            "hits": track.hits,
            "candidates": cands,
            "reid_candidates": reid_cands,
            "event_id": track.event_id,
            "event_frozen": bool(track.event_frozen),
            "event_tile": track.event_tile,
            "event_zone": track.event_zone,
            # ---- 识别诊断字段（旁路记录，不影响判定）----
            "det_id": track.det_id,
            "det_conf": round(float(track.det_conf or 0.0), 3),
            "det_tile": track.det_tile,
            "class_top3": [dict(x) for x in (track.cls_top3 or [])[:3]],
            "class_conf": round(float(track.cls_conf or 0.0), 3),
            "association_score": (
                round(float(track.assoc_score), 3) if track.assoc_score is not None else None
            ),
            "zone_conf": round(float(track.zone_conf or 0.0), 3),
        }
        row["owner_conf"] = owner_confidence(row)
        row["event_status"] = event_status_of(row)
        row["motion_state"] = row["track_state"]
        return row

    def _rows_locked(self) -> list[dict[str, Any]]:
        self._restore_protected_labels()
        return [
            self._row(tr) for tr in sorted(self._live(), key=lambda tr: tr.seq)
            if tr.state in (ACTIVE, TENTATIVE)
        ]

    def rows(self) -> list[dict[str, Any]]:
        """当前画面里可见的牌（含只看到一帧的 tentative），按上桌顺序。"""
        with self._lock:
            return self._rows_locked()

    def counted_tiles(self) -> list[str]:
        """参与记牌的牌：已认出、仍在桌上的（含被手暂时挡住的），不含开局旧东西、已被吃碰拿走和副露牌。"""
        with self._lock:
            return [
                tr.label for tr in sorted(self._live(), key=lambda tr: tr.seq)
                if tr.label and tr.state != TENTATIVE and not self._is_predeal(tr)
                and not tr.claimed and tr.meld_id is None
            ]

    def summary(self) -> dict[str, Any]:
        """给 HUD 的概览：各状态的张数、轮转进度、最近的自动纠正。"""
        with self._lock:
            rows = [self._row(tr) for tr in sorted(self._live(), key=lambda tr: tr.seq)]
            placed = [r for r in rows if r["confirmed"] and not r["tentative"] and not r["occluded"]]
            last = None
            if self._last_discard_id is not None:
                tr = self._tracks.get(self._last_discard_id)
                if tr is not None:
                    last = {
                        "player": tr.zone, "tile": tr.label or self._top(tr)[0] or "?",
                        "t": tr.first_t, "source": tr.zone_source, "certain": not tr.zone_uncertain,
                    }
            return {
                "tracks": sum(1 for r in rows if not r["tentative"]),
                "locked": sum(1 for r in rows if r["locked"] and not r["tentative"]),
                "uncertain": sum(1 for r in rows if not r["locked"] and not r["tentative"] and not r["occluded"]),
                "tentative": sum(1 for r in rows if r["tentative"]),
                "occluded": sum(1 for r in rows if r["occluded"]),
                "conflict": sum(1 for r in rows if r["conflict"]),
                "fix_seq": len(self.fixes),
                "fixes": [dict(f) for f in self.fixes[-4:]],
                # 吃/碰/杠后下一张由吃碰的人出（_next_override）；否则按逆时针轮到上一位的下家
                "next_player": self._next_override or self._next_of(self._last_player),
                "last_player": self._last_player,
                "turn_certain": bool(self._turn_certain),
                "pending_claim": bool(self._claim),
                "pending_decision": sum(1 for tr in self._chain() if not tr.decided),
                "chain_broken": self._chain_broken_t is not None,
                "last_placed": last,
                "hand_seen": bool(self._hand_seen),
                "deal_seen": self._deal_t is not None,
                "deal_t": self._deal_t,
                "predeal_sticky": self.predeal_sticky,
                "predeal": sum(1 for r in rows if r["predeal"] and not r["tentative"]),
                "hidden_restored": sum(1 for tr in self._tracks.values() if tr.hidden and tr.hidden_by == "memory"),
                "auto_ignored": len(self.auto_ignores),
                "auto_ignores": [dict(x) for x in self.auto_ignores[-4:]],
                "melds": [dict(m) for m in self.melds[-6:]],
                "meld_count": len(self.melds),
                "moved": sum(1 for r in rows if r.get("moved") and not r["tentative"]),
                "collision": sum(1 for r in rows if r.get("collision") and not r["tentative"]),
                "moving": sum(1 for r in rows if r.get("moving") and not r["tentative"]),
                "pending_association": sum(1 for r in rows if r.get("pending_association")),
                "owner_unknown": sum(1 for r in rows if r.get("owner_unknown") and not r["tentative"]),
                # GEMMA 1600 轮（守恒 R1 漏网计数）：疑似打牌漏网笔数——从未 confirmed 的非开局轨迹
                # （一闪而过/被上游过滤，既不进打牌分母也无任何标记）。纯诊断导出，不进判定。
                # 口径与 1510 主线复算一致：终局账本快照里 confirmed=False 且非 predeal 的轨迹数
                # （_tracks 残留 + _gone；1510 口径复现 稠密 2/稀疏 3）。
                "tentative_dropped": sum(
                    1 for tr in list(self._tracks.values()) + list(self._gone)
                    if not tr.confirmed and not getattr(tr, "predeal", False)
                ),
                "events_bound": sum(1 for tr in self._tracks.values() if tr.event_frozen),
                "transfers": [dict(x) for x in self.transfers[-4:]],
            }

    def get(self, track_id: int) -> Optional[TileTrack]:
        with self._lock:
            return self._tracks.get(int(track_id))
