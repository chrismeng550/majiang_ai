# -*- coding: utf-8 -*-
"""F1 度量模块：行级闪烁（掉出-重入）与框级消失事件的纯 Python 统计。

口径（防分母作弊）：
- 全部统计覆盖【处理帧序列】（40–100s 全部帧，或模拟轨迹的逐工作帧），不是只看 GT 快照；
- 框级关联半径 30px（与生产 fp_filter dedup_px 同尺度），对 `L.filter_output_rows` 后的输出统计；
- 「掉出-重入」= 某（框位置 / 显示 track_id）在相邻处理帧间消失 1..K 帧（K=3）后又出现；
  消失 >K 帧视为永久消失（真实被吃碰拿走/移走），不计为闪烁但单独计数；
- 另报 `L.eval_frames` 的 churn（removed/renamed/order_inversions，GT 快照口径）作对照。
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Optional, Sequence

import dead_ledger_eval_lib as L  # noqa: E402

MATCH_PX = 30.0
MAX_GAP_FRAMES = 3


def clean(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    return L.filter_output_rows(rows or ())


def center(b: Sequence[float]) -> tuple[float, float]:
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


class FlickerTracker:
    """框级闪烁跟踪器：跨处理帧维护开放位置轨迹（30px 关联），统计掉出-重入与永久消失。"""

    def __init__(self, *, match_px: float = MATCH_PX, max_gap: int = MAX_GAP_FRAMES) -> None:
        self.match_px = float(match_px)
        self.max_gap = int(max_gap)
        self.open: list[dict[str, Any]] = []   # {box, last_t, absent_streak, tid, tile, events: [gap_frames]}
        self.reentries = 0                     # 框级掉出-重入次数（gap 1..K）
        self.permanent = 0                     # 消失 >K 帧（真实离场）
        self.gap_hist = Counter()              # 重入事件的消失帧数分布
        self.permanent_hist = Counter()
        self.tid_reentries = 0                 # 显示 track_id 口径的重入
        self._tid_open: dict[int, dict[str, Any]] = {}

    def _match(self, box: Sequence[float]) -> Optional[dict[str, Any]]:
        cx, cy = center(box)
        best, bd = None, self.match_px
        for o in self.open:
            ox, oy = center(o["box"])
            d = math.hypot(cx - ox, cy - oy)
            if d <= bd:
                bd, best = d, o
        return best

    def step(self, rows: Sequence[Mapping[str, Any]]) -> None:
        rows = clean(rows)
        matched: set[int] = set()
        claimed_rows: set[int] = set()
        for r in rows:
            o = self._match(r.get("box") or [])
            if o is not None:
                idx = self.open.index(o)
                matched.add(idx)
                claimed_rows.add(id(r))
                if o["absent_streak"] > 0:
                    gap = o["absent_streak"]
                    if gap <= self.max_gap:
                        self.reentries += 1
                        self.gap_hist[gap] += 1
                        o["events"].append(gap)
                    else:
                        self.permanent += 1
                        self.permanent_hist[gap] += 1
                    o["absent_streak"] = 0
                o["box"] = [float(x) for x in r.get("box") or o["box"]]
                o["last_t"] = r.get("_t", o["last_t"])
                tid = r.get("track_id")
                o["tid"] = int(tid) if tid is not None else o["tid"]
                o["tile"] = str(r.get("tile") or o["tile"])
        # 未匹配的开放轨迹：缺席计数
        for i, o in enumerate(self.open):
            if i not in matched:
                o["absent_streak"] += 1
        # 关闭超过 max_gap 的（真实离场）
        still_open = []
        for o in self.open:
            if o["absent_streak"] > self.max_gap:
                self.permanent += 1
                self.permanent_hist[o["absent_streak"]] += 1
            else:
                still_open.append(o)
        self.open = still_open
        # 新行：开新轨迹
        for r in rows:
            if id(r) in claimed_rows:
                continue
            b = r.get("box") or []
            if len(b) >= 4 and self._match(b) is None:
                tid = r.get("track_id")
                self.open.append({"box": [float(x) for x in b], "last_t": r.get("_t"),
                                  "absent_streak": 0, "tid": int(tid) if tid is not None else None,
                                  "tile": str(r.get("tile") or ""), "events": []})

    def track_id_step(self, rows: Sequence[Mapping[str, Any]]) -> None:
        """显示 track_id 口径：tid 消失 1..K 帧后重现计一次。"""
        rows = clean(rows)
        seen: dict[int, dict[str, Any]] = {}
        for r in rows:
            tid = r.get("track_id")
            if tid is None:
                continue
            try:
                tid = int(tid)
            except (TypeError, ValueError):
                continue
            seen[tid] = {"tile": str(r.get("tile") or "")}
            o = self._tid_open.get(tid)
            if o is not None and 0 < o["absent"] <= self.max_gap:
                self.tid_reentries += 1
            if o is not None:
                o["absent"] = 0
        for tid, o in self._tid_open.items():
            if tid not in seen:
                o["absent"] = o.get("absent", 0) + 1
        self._tid_open = {tid: o for tid, o in self._tid_open.items()
                          if tid in seen or o["absent"] <= self.max_gap}
        for tid, v in seen.items():
            self._tid_open.setdefault(tid, {"absent": 0, **v})

    def summary(self) -> dict[str, Any]:
        return {
            "box_reentries": self.reentries,
            "box_permanent_gone": self.permanent,
            "box_gap_hist": dict(sorted(self.gap_hist.items())),
            "tid_reentries": self.tid_reentries,
        }


def flicker_metrics(u_frames: Sequence[tuple[float, Sequence[Mapping[str, Any]]]],
                    seg: tuple[float, float], *, eval_frames_fn=L.eval_frames) -> dict[str, Any]:
    """L.eval_frames churn（GT 快照口径）+ 框级/track_id 口径的全帧闪烁统计。"""
    fr = [(float(t), list(rows)) for t, rows in u_frames if seg[0] - 1e-9 <= float(t) <= seg[1] + 1e-9]
    for t, rows in fr:
        for r in rows:
            r["_t"] = t
    ev = eval_frames_fn([(t, [dict(r) for r in rows]) for t, rows in fr], seg)
    ch = ev["churn"]
    tr = FlickerTracker()
    for _t, rows in fr:
        tr.step(rows)
    tr2 = FlickerTracker()
    for _t, rows in fr:
        tr2.track_id_step(rows)
    return {
        "churn_keys": list(ch.keys()),
        "removed_events": ch["removed_events"],
        "renamed_at_pos_events": ch["renamed_at_pos_events"],
        "order_inversions": ch["order_inversions"],
        "box_reentries": tr.reentries,
        "box_permanent_gone": tr.permanent,
        "box_gap_hist": dict(sorted(tr.gap_hist.items())),
        "tid_reentries": tr.tid_reentries,
        "n_frames": len(fr),
        "P": ev["precision"], "R": ev["recall"], "Top1": ev["top1"], "pos_R": ev["pos_recall"],
    }


def stage_attributor():
    """逐环归因器：给定每帧各环节的 track_id 存活集合与行快照，输出第一致因环节分布与消失时长分布。"""
    class _A:
        def __init__(self, stages=("history_rows", "drop_stale", "dead_ledger", "hand_band",
                                   "fp_filter", "meldzone", "bowl", "unowned")):
            self.stages = list(stages)
            self.prev_present: dict[str, set] = {}
            self.prev_rows: dict[str, dict[int, dict]] = {}
            self.first_cause = Counter()
            self.gap_hist = Counter()
            self.pending: dict[int, dict] = {}   # tid -> {cause?, absent, last_stage_rows}
            self.done: list[dict] = []
            self.permanent = Counter()

        def feed(self, t: float, stage_ids: dict[str, set], stage_rows: dict[str, dict[int, dict]]):
            for tid in sorted({x for s in stage_ids.values() for x in s} |
                              {x for s in self.prev_present.values() for x in s} |
                              set(self.pending.keys())):
                was_in_output = tid in self.prev_present.get("unowned", set())
                now_in_output = tid in stage_ids.get("unowned", set())
                if was_in_output and not now_in_output:
                    # 找第一个「上一环在、这一环不在」的环节
                    cause = "unowned_of"
                    for s in self.stages[:-1]:
                        nxt = self.stages[self.stages.index(s) + 1]
                        if tid in self.prev_present.get(s, set()) and tid not in stage_ids.get(nxt, set()):
                            cause = nxt
                            break
                    self.pending[tid] = {"cause": cause, "absent": 0, "t_dis": t,
                                         "row": dict(self.prev_rows.get("unowned", {}).get(tid, {}) or {})}
                elif (not was_in_output) and now_in_output and tid in self.pending:
                    p = self.pending.pop(tid)
                    p["absent"] += 0
                    gap = p["absent"]
                    self.first_cause[p["cause"]] += 1
                    self.gap_hist[gap] += 1
                    self.done.append({"tid": tid, "cause": p["cause"], "gap": gap,
                                      "t_dis": p["t_dis"], "t_re": t, "row": p["row"]})
                elif was_in_output and now_in_output and tid in self.pending:
                    self.pending.pop(tid)   # 同帧闪烁（理论上少见）
                if tid in self.pending and not now_in_output:
                    self.pending[tid]["absent"] += 1
                    if self.pending[tid]["absent"] > 3:
                        p = self.pending.pop(tid)
                        self.permanent[p["cause"]] += 1
            self.prev_present = {s: set(ids) for s, ids in stage_ids.items()}
            self.prev_rows = {s: dict(rows) for s, rows in stage_rows.items()}

        def summary(self) -> dict[str, Any]:
            return {
                "first_cause_reentry": dict(self.first_cause.most_common()),
                "reentry_gap_hist": dict(sorted(self.gap_hist.items())),
                "permanent_by_cause": dict(self.permanent.most_common()),
                "n_reentry": sum(self.first_cause.values()),
                "n_permanent": sum(self.permanent.values()),
                "events": self.done[:400],
            }

    return _A()
