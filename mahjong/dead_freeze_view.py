# -*- coding: utf-8 -*-
"""RT 第十五轮：死牌冻结显示表（DeadFreezeView，默认关）。

接口契约见 outputs/handoff_1710/RT/dead_freeze_interface_v1.md（冻结稿）。
派工单：死牌落账后冻结——已确认死牌不重识别、显示不跳动；新牌入河才更新。
输入=落账事件，输出=冻结显示表；开关 MAHJONG_DEAD_FREEZE_VIEW 默认 0（关），
关时不 import、输出与现状逐字节一致（live_server `_apply_river_tail_view` 末端 If 门短路）。

四不变（显示层，与 dead_ledger 四不变同源）：
1. 不重识别：已落账行 tile/box/seq 永不随后续观测改写；
2. 不删除：漏检/遮挡/手牌带扫过不自动移除（仅 removed 事件移除）；
3. 不换序：按落账顺序 slot_id 单调递增恒序输出；
4. 事件驱动：仅落账事件改变显示表；无事件帧输出上一表深拷贝。

纯 Python 显示层：不调视觉模型、不写 TableMemory 内部状态、不落库。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

_EMPTY_TILES = ("", "?", None)
_CONFIRM_KEYS = ("confirmed", "event_frozen", "event_id", "saved_id", "ev_turn", "user_fixed")
_HARD_DEAD_KEYS = ("claimed", "meld", "hidden", "retracted")


def _box_ok(box: Any) -> bool:
    return (isinstance(box, (list, tuple)) and len(box) >= 4
            and all(isinstance(v, (int, float)) for v in box[:4]))


def _row_t(r: Mapping[str, Any]) -> float:
    try:
        return float(r.get("event_t") or r.get("first_t") or r.get("t") or 0.0)
    except (TypeError, ValueError):
        return 0.0


class DeadFreezeView:
    """死牌冻结显示表：输入落账事件，输出冻结显示表。

    v2 双轨（track_motion=True，接口 dead_freeze_interface_v2.md）：牌名/顺序仍冻结，
    位置随 motion 轻随动 + 同 seq 观测重现回填（dead_refill=True 标注，牌名不回改）。
    """

    def __init__(self, *, freeze_delay_s: float = 2.0, enabled: bool = True,
                 track_motion: bool = False):
        self.freeze_delay_s = float(freeze_delay_s)
        self.enabled = bool(enabled)
        self.track_motion = bool(track_motion)
        self._table: dict[int, dict[str, Any]] = {}   # seq -> 冻结行
        self._seq_order: list[int] = []               # slot 顺序（恒序）
        self._first_t_seen: dict[int, float] = {}     # seq -> 首次观测 t（freeze_delay 计时）
        self._last_out: list[dict[str, Any]] = []
        self.added_n = 0
        self.removed_n = 0
        self.rejected_n = 0
        self.refill_n = 0
        self.tables_out_n = 0

    # ------------------------------------------------------------------
    # 落账事件准入
    # ------------------------------------------------------------------
    def on_ledger_events(self, events: Sequence[Mapping[str, Any]]) -> None:
        if not self.enabled:
            return
        for ev in events or ():
            if not isinstance(ev, Mapping):
                self.rejected_n += 1
                continue
            kind = str(ev.get("kind") or "")
            try:
                seq = int(ev.get("seq"))
            except (TypeError, ValueError):
                self.rejected_n += 1
                continue
            if kind == "added":
                tile = str(ev.get("tile") or "")
                box = ev.get("box")
                if not tile or tile in _EMPTY_TILES or not _box_ok(box):
                    self.rejected_n += 1
                    continue
                if seq in self._table:
                    continue  # 同 seq 只落账一次（不重发不重识别）
                try:
                    first_t = float(ev.get("first_t") or _row_t(ev))
                except (TypeError, ValueError):
                    first_t = _row_t(ev)
                self._table[seq] = {
                    "tile": tile,
                    "box": [float(v) for v in list(box)[:4]],
                    "seq": seq,
                    "first_t": round(first_t, 3),
                    "track_id": seq,
                    "dead_frozen": True,
                }
                self._seq_order.append(seq)
                self.added_n += 1
            elif kind == "removed":
                if seq in self._table:
                    del self._table[seq]
                    self._seq_order.remove(seq)
                    self.removed_n += 1
            else:
                self.rejected_n += 1

    # ------------------------------------------------------------------
    # 从观测行派生落账事件
    # ------------------------------------------------------------------
    def derive_events(self, rows: Sequence[Mapping[str, Any]], t: float) -> list[dict]:
        if not self.enabled:
            return []
        now = float(t)
        out: list[dict] = []
        seen_seqs: set[int] = set()
        for r in rows or ():
            if not isinstance(r, Mapping):
                continue
            tile = str(r.get("tile") or "")
            if not tile or tile in _EMPTY_TILES:
                continue
            try:
                seq = int(r.get("seq") if r.get("seq") is not None else r.get("track_id"))
            except (TypeError, ValueError):
                continue
            # removed：被吃碰/副露/硬移除信号 → 落账行移除
            if any(r.get(k) for k in ("claimed", "meld")) or str(r.get("zone_source") or "") == "claim_tombstone":
                if seq in self._table:
                    out.append({"kind": "removed", "seq": seq, "reason": "claimed_or_meld", "t": now})
                continue
            if seq in self._table:
                seen_seqs.add(seq)
                continue  # 已落账：不重发（不重识别）
            # added 准入：确认历史标记 + freeze_delay 观察窗已过
            confirmed = any(r.get(k) for k in _CONFIRM_KEYS)
            if not confirmed:
                continue
            ft0 = self._first_t_seen.get(seq)
            if ft0 is None:
                ft0 = _row_t(r)
                self._first_t_seen[seq] = ft0
            if now - ft0 < self.freeze_delay_s:
                continue
            box = r.get("box")
            if not _box_ok(box):
                continue
            out.append({
                "kind": "added", "seq": seq, "tile": tile,
                "box": [float(v) for v in box[:4]],
                "first_t": ft0, "t": now,
            })
        # 观测中彻底消失的已落账行不移除（四不变 2）——removed 仅由 claimed/meld/hard_dead 触发。
        return out

    # ------------------------------------------------------------------
    # 输出
    # ------------------------------------------------------------------
    def freeze_table(self) -> list[dict]:
        """冻结显示表：深拷贝；无事件帧与上一帧逐字节相同。"""
        out = [dict(self._table[s], box=list(self._table[s]["box"])) for s in self._seq_order]
        self.tables_out_n += 1
        self._last_out = out
        return out

    def update(self, rows: Sequence[Mapping[str, Any]], t: float, motion: Any = None) -> list[dict]:
        """一步式：derive_events → on_ledger_events → freeze_table（v2 时 motion 随动+回填）。"""
        if not self.enabled:
            return [dict(r) for r in (rows or ()) if isinstance(r, Mapping)]
        self.on_ledger_events(self.derive_events(rows, t))
        if self.track_motion:
            self._apply_v2(rows, motion)
            out = [dict(self._table[s], box=list(self._table[s]["box"])) for s in self._seq_order]
            self.tables_out_n += 1
            self._last_out = out
            return out
        return self.freeze_table()

    def _apply_v2(self, rows: Sequence[Mapping[str, Any]], motion: Any) -> None:
        """v2 双轨：位置轻随动 + 同 seq 观测回填（牌名/顺序/移除通道不变）。"""
        from .table_memory import warp_box
        # 1) 位置轻随动：无观测回写的槽按 motion 外推
        for s in self._seq_order:
            e = self._table[s]
            e.pop("dead_refill", None)
            if motion is not None and e.get("box"):
                try:
                    wb = warp_box(e["box"], motion)
                    if wb is not None:
                        e["box"] = [float(v) for v in wb[:4]]
                except Exception:
                    pass
        # 2) 同 seq 观测回填：观测框回写、牌名不回改、dead_refill 标注
        for r in rows or ():
            if not isinstance(r, Mapping):
                continue
            try:
                seq = int(r.get("seq") if r.get("seq") is not None else r.get("track_id"))
            except (TypeError, ValueError):
                continue
            if seq not in self._table:
                continue
            box = r.get("box")
            if not _box_ok(box):
                continue
            e = self._table[seq]
            nb = [float(v) for v in list(box)[:4]]
            if e["box"] != nb:
                e["box"] = nb
                e["dead_refill"] = True
                self.refill_n += 1
            else:
                e.pop("dead_refill", None)

    def reset(self) -> None:
        self._table.clear()
        self._seq_order.clear()
        self._first_t_seen.clear()
        self._last_out = []
