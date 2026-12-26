# -*- coding: utf-8 -*-
"""ML R8 候选：陈旧错名行「连续高置信分类冲突替换」（纯函数/默认不接入生产）。

针对 R8 取证主桶 `冲突记录挡住强刷新(label_lock)`：轨迹已确认且看够 label_lock_hits 帧后，
单帧强证据只记 label_conflict 不改写，导致 det 首帧锁错、后续连续 0.95+ 分类反证仍挂错名。

规则（全部通用物理/统计量，不写死牌名/帧号/坐标）：
- 连续 `streak` 帧内同一 `cls_tile` 与已锁 `label` 不同且 `cls_conf >= cls_conf`；
- 已锁定轨迹（confirmed 且 hits>=label_lock_hits）要求检测同向（det_tile==cls_tile）或
  分类置信 >= `locked_any_conf`；
- 用户确认 / 事件冻结 / 用户标记 / 已认领 / 副露 / pending_association 绝对不动；
- 冷却 `cooldown_s` + 单轨迹最多 `max_changes` 次 + 同牌名不触发，防抖动与反向改错；
- 冲突记录不丢（返回 `note_conflict` 供调用方保留告警），仅在替换成功时清掉旧冲突。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

DEFAULT_CFG: dict[str, Any] = {
    "cls_conf": 0.90,             # 参与反证的分类置信门槛
    "locked_any_conf": 0.97,      # 已锁定且 det 不同向时所需的分类置信
    "streak": 2,                  # 连续多少帧同一冲突牌名才允许替换
    "window_s": 3.0,              # 连续帧的最大时间窗（秒）
    "cooldown_s": 1.5,            # 同一轨迹两次替换的最小间隔（秒）
    "max_changes": 2,             # 同一轨迹最多替换次数
    "require_quality": False,     # 是否要求 sharpness/brightness 质量帧（有字段时）
}

REASON_REPLACE = "REPLACE_CONFLICT_STREAK"
REASON_NO_CLS = "NO_CLS_EVIDENCE"
REASON_SAME_LABEL = "SAME_LABEL"
REASON_LOW_CONF = "LOW_CLS_CONF"
REASON_BLOCKED_LOCKED = "BLOCKED_LOCKED_WEAK_EVIDENCE"
REASON_BLOCKED_PROTECTED = "BLOCKED_PROTECTED"
REASON_BLOCKED_COOLDOWN = "BLOCKED_COOLDOWN"
REASON_BLOCKED_MAX_CHANGES = "BLOCKED_MAX_CHANGES"
REASON_WAIT_STREAK = "WAIT_STREAK"


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


@dataclass(frozen=True)
class ReplaceDecision:
    replace: bool
    reason: str
    old_tile: str
    new_tile: str
    streak: int
    conf: float
    note_conflict: bool


@dataclass
class TrackEvidence:
    tile: str = ""
    streak: int = 0
    first_t: float = 0.0
    last_t: float = 0.0
    last_replace_t: float = -1e9
    changes: int = 0


@dataclass
class StaleReplaceState:
    cfg: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_CFG))
    tracks: dict[int, TrackEvidence] = field(default_factory=dict)

    def __post_init__(self) -> None:
        merged = dict(DEFAULT_CFG)
        merged.update(self.cfg or {})
        self.cfg = merged

    def release(self, tid: int) -> None:
        """轨迹释放/移除时清掉累积证据（不残留旧状态）。"""
        self.tracks.pop(int(tid), None)

    def observe(self, track: Any, det: Any, t: float) -> ReplaceDecision:
        """返回本帧替换决策；不修改 track 对象。"""
        tid = int(_get(track, "track_id", -1))
        old = str(_get(track, "label", None) or "")
        ev = self.tracks.setdefault(tid, TrackEvidence())
        cls_tile = str(_get(det, "cls_tile", None) or "")
        cls_conf = float(_get(det, "cls_conf", None) or 0.0)
        det_tile = str(_get(det, "det_tile", None) or "")
        base = ReplaceDecision(False, REASON_NO_CLS, old, cls_tile, ev.streak, cls_conf, False)
        if not cls_tile:
            return base
        if not old or cls_tile == old:
            ev.tile, ev.streak = "", 0
            return ReplaceDecision(False, REASON_SAME_LABEL, old, cls_tile, 0, cls_conf, False)
        if cls_conf < float(self.cfg["cls_conf"]):
            return ReplaceDecision(**{**base.__dict__, "reason": REASON_LOW_CONF})
        if (bool(_get(track, "user_fixed", False)) or bool(_get(track, "event_frozen", False))
                or _get(track, "mark_key", None) is not None
                or bool(_get(track, "claimed", False)) or _get(track, "meld_id", None) is not None
                or bool(_get(track, "pending_association", False))):
            return ReplaceDecision(**{**base.__dict__, "reason": REASON_BLOCKED_PROTECTED, "note_conflict": True})
        # 已确认且看够帧的锁定牌名：需要 det 同向，或分类置信达到 locked_any_conf
        locked = bool(_get(track, "confirmed", False)) and int(_get(track, "hits", 0) or 0) >= int(
            _get(track, "label_lock_hits", 3) or 3
        )
        if locked and det_tile != cls_tile and cls_conf < float(self.cfg["locked_any_conf"]):
            return ReplaceDecision(**{**base.__dict__, "reason": REASON_BLOCKED_LOCKED, "note_conflict": True})
        if self.cfg["require_quality"]:
            sharp = _get(det, "sharpness", None)
            bright = _get(det, "brightness", None)
            if sharp is not None and float(sharp) < 40.0:
                return ReplaceDecision(**{**base.__dict__, "reason": REASON_BLOCKED_LOCKED, "note_conflict": True})
            if bright is not None and (float(bright) < 20.0 or float(bright) > 235.0):
                return ReplaceDecision(**{**base.__dict__, "reason": REASON_BLOCKED_LOCKED, "note_conflict": True})
        if ev.changes >= int(self.cfg["max_changes"]):
            return ReplaceDecision(**{**base.__dict__, "reason": REASON_BLOCKED_MAX_CHANGES, "note_conflict": True})
        if float(t) - ev.last_replace_t < float(self.cfg["cooldown_s"]):
            return ReplaceDecision(**{**base.__dict__, "reason": REASON_BLOCKED_COOLDOWN, "note_conflict": True})
        # 连续同牌名证据累计
        if ev.tile == cls_tile and float(t) - ev.last_t <= float(self.cfg["window_s"]):
            ev.streak += 1
        else:
            ev.tile, ev.streak, ev.first_t = cls_tile, 1, float(t)
        ev.last_t = float(t)
        if ev.streak < int(self.cfg["streak"]):
            return ReplaceDecision(**{**base.__dict__, "reason": REASON_WAIT_STREAK, "streak": ev.streak,
                                      "note_conflict": True})
        # 触发替换：重置累计、进入冷却
        streak_now = ev.streak
        ev.changes += 1
        ev.last_replace_t = float(t)
        ev.tile, ev.streak = "", 0
        return ReplaceDecision(True, REASON_REPLACE, old, cls_tile, streak_now, cls_conf, False)
