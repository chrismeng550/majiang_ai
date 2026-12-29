# -*- coding: utf-8 -*-
"""RT 第十轮 ③：纯显示墓碑（display tombstone，默认关）。

只作用于 `table_history` 末端视图：行消失后在输出里保留 `ttl_s` 秒的灰显占位
（`display_ghost=True`，牌名/框/seq 冻结为消失前最后一帧），零 TableMemory 交互、
零牌名回填。目的是压制 `_drop_stale_occluded_history` 单帧漏检剔除造成的 blink
（tid 消失 ≥0.45s 又出现），不改变账本、归属、牌名。

判定（纯视图，与输入行无关）：
- 输入行按 track_id 匹配：命中 → 刷新墓碑 last_seen_t；
- 输入行消失 ≥0.45s（`gap_s`，与 blink 口径一致）且 < ttl_s（默认 3.0s）→ 输出灰显行；
- 超过 ttl_s → 彻底删除（不进牌河、不计牌名）。

灰显行只走显示层：`eval_frames` 的 P/R/Top1/churn 会把它当作预测行计入
（灰显行牌名/位置冻结，GT 快照若在该位置仍有牌则命中、否则算 FP）——
所以本候选的真机门禁以 blink 数下降为准，P/R 只作参考（与第九轮 churn 门禁一致）。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass
class _Ghost:
    track_id: int
    tile: str
    box: list[float]
    seq: Any
    first_t: float
    last_seen_t: float


class DisplayTombstone:
    """纯显示墓碑：只在 table_history 末端视图加灰显行。"""

    def __init__(self, *, ttl_s: float = 3.0, gap_s: float = 0.45, enabled: bool = True):
        self.ttl_s = float(ttl_s)
        self.gap_s = float(gap_s)
        self.enabled = bool(enabled)
        self._ghosts: dict[int, _Ghost] = {}
        self.ghosted_count: int = 0

    def reset(self) -> None:
        self._ghosts.clear()

    def update(self, rows: Sequence[Mapping[str, Any]], t: float) -> list[dict[str, Any]]:
        if not self.enabled:
            return [dict(r) for r in (rows or ())]
        now = float(t)
        out: list[dict[str, Any]] = []
        for r in rows or ():
            if not isinstance(r, Mapping):
                continue
            try:
                tid = int(r.get("track_id"))
            except (TypeError, ValueError):
                out.append(dict(r))
                continue
            # 出现：刷新墓碑 last_seen_t（连续出现不计 ghosted）
            g = self._ghosts.get(tid)
            if g is not None and now - g.last_seen_t >= self.gap_s:
                self.ghosted_count += 1
            self._ghosts[tid] = _Ghost(
                track_id=tid, tile=str(r.get("tile") or ""), box=list(r.get("box") or []),
                seq=r.get("seq"), first_t=float(r.get("first_t") or now),
                last_seen_t=now,
            )
            out.append(dict(r))
        # 消失行：gap_s <= age < ttl_s → 灰显；age >= ttl_s → 彻底删除
        for tid in list(self._ghosts):
            g = self._ghosts[tid]
            age = now - g.last_seen_t
            if age >= self.ttl_s:
                del self._ghosts[tid]
            elif age >= self.gap_s:
                out.append({
                    "tile": g.tile,
                    "box": list(g.box),
                    "track_id": g.track_id,
                    "seq": g.seq,
                    "first_t": g.first_t,
                    "display_ghost": True,
                })
        return out


def tombstone_enabled(env: Mapping[str, str] | None = None) -> bool:
    e = env if env is not None else os.environ
    return str(e.get("MAHJONG_DISPLAY_TOMBSTONE", "0")).strip().lower() not in (
        "0", "false", "off", "no", "")


def install_display_tombstone(record: Any, *, enabled: bool = False,
                              ttl_s: float = 3.0, gap_s: float = 0.45) -> dict:
    """在 record 上安装显示墓碑状态（默认关，幂等）。live_server 的
    `_apply_river_tail_view` 末端按开关调用 `record._display_tombstone.update`。"""
    stats = {"enabled": bool(enabled), "installed": False}
    if not enabled:
        return stats
    if getattr(record, "_display_tombstone_installed", False):
        return getattr(record, "_display_tombstone_stats", stats)
    ts = DisplayTombstone(ttl_s=ttl_s, gap_s=gap_s, enabled=True)
    record._display_tombstone = ts
    record._display_tombstone_installed = True
    record._display_tombstone_stats = stats
    stats["installed"] = True
    return stats
