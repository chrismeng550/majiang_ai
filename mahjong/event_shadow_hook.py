# -*- coding: utf-8 -*-
"""事件层影子在线钩子（默认关：MAHJONG_EVENT_LAYER_SHADOW=0）。

接线位置：live_server._auto_worker._run 的 memory.update() 之后（白名单 If 块）。
纪律：
- 只读 TableMemory 输出（rows/melds/summary）与当帧证据（stable_tiles、hs hint、
  过滤后 _hist_out），**不回写任何生产结构**，返回值丢弃；
- 开关 0 时零调用（If 门短路），生产链路逐字节等价；
- 影子异常 suppress，绝不影响实时结果；
- 证据与影子表落 record.event_shadow_log_path（默认临时目录，不写 data/）。

对比器（影子 vs 现行贪心链）不在本钩子内做判定，由离线脚本
outputs/handoff_1710/QWEN/comparator.py 读两份日志事后比对，保证在线零语义污染。
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .event_shadow import EventShadow

_ENV_FLAG = "MAHJONG_EVENT_LAYER_SHADOW"
_ENV_LOG_DIR = "MAHJONG_EVENT_SHADOW_LOG_DIR"
_ENV_STRIDE = "MAHJONG_EVENT_SHADOW_STRIDE"


def _env_stride(default: int = 1) -> int:
    """降频步长（每 N 帧落证据+喂影子一次）。非法/缺省=1（逐帧，等价第八轮）。"""
    try:
        n = int(str(os.environ.get(_ENV_STRIDE, "")).strip() or default)
    except (TypeError, ValueError):
        return default
    return max(1, n)


class EventShadowHook:
    """每帧证据 → EventShadow.apply_frame 的薄适配层 + JSONL 证据日志。

    v2（1810 轮）：内置每帧自耗时统计（perf_counter，on_frame 全 body 含证据落盘+影子推进），
    finalize 返回 avg/p50/p95/max 毫秒——供"钩子开关 1 帧耗时增量"实测（真机 0/1 两趟对比）。
    统计只读自身，零生产影响。
    """

    def __init__(self, log_dir: str | Path | None = None, session_tag: str = "") -> None:
        base = Path(log_dir) if log_dir else Path(tempfile.mkdtemp(prefix="mj_event_shadow_"))
        base.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%H%M%S")
        tag = session_tag or "sess"
        self.evidence_path = base / f"evidence_{tag}_{stamp}.jsonl"
        self.shadow_path = base / f"shadow_{tag}_{stamp}.jsonl"
        self.evidence_path.write_text("", encoding="utf-8")
        self.shadow = EventShadow(log_path=self.shadow_path)
        self.stride = _env_stride()          # R9 降频 AB（1=逐帧=第八轮逐字节等价）
        self._seen_frames = 0
        self._frames = 0
        self._error: str = ""
        self._dt_ms: list[float] = []
        self._last_t: float = 0.0
        self._evidence_fh = None   # 证据行计数（竞态断言用，O(1)）
        self._evidence_n = 0

    def on_frame(
        self,
        t: float,
        *,
        memory: Any,
        stable_tiles: Sequence[str] | None,
        hand_hint: str | None,
        hist_out: Sequence[Mapping[str, Any]],
    ) -> None:
        _dt0 = time.perf_counter()
        try:
            self._seen_frames += 1
            if self.stride > 1 and (self._seen_frames - 1) % self.stride:
                # 降频跳帧：不落证据、不喂影子、不计时（跳帧成本≈0，正是 AB 要测的省点）
                return
            self._last_t = float(t)
            tracked = memory.rows()
            melds = [dict(m) for m in (getattr(memory, "melds", None) or ())]
            turn = memory.summary()
            ev = {
                "t": round(float(t), 3),
                "tracked_rows": [
                    {k: r.get(k) for k in
                     ("track_id", "tile", "confirmed", "tentative", "predeal", "claimed",
                      "claimed_by", "meld", "meld_id", "seq", "first_t", "box")}
                    for r in tracked
                ],
                "hand_tiles": [str(x) for x in (stable_tiles or []) if str(x or "")]
                if stable_tiles is not None else None,
                "hand_hint": str(hand_hint) if hand_hint else None,
                "melds": [
                    {k: m.get(k) for k in ("id", "action", "tile", "tiles", "player",
                                           "from_player", "t", "source", "track_ids", "uncertain")}
                    for m in melds
                ],
                "turn": {"last_player": turn.get("last_player"),
                         "turn_certain": turn.get("turn_certain")},
                "greedy_history": [
                    {k: r.get(k) for k in ("track_id", "tile", "seq", "first_t")}
                    for r in hist_out
                ],
            }
            with self.evidence_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False, sort_keys=True, default=str) + "\n")
            self._evidence_n += 1
            self.shadow.apply_frame(
                float(t),
                tracked_rows=ev["tracked_rows"],
                hand_tiles=ev["hand_tiles"],
                hand_hint=ev["hand_hint"],
                melds=ev["melds"],
                turn=ev["turn"],
                greedy_history=ev["greedy_history"],
            )
            self._frames += 1
        except Exception as exc:  # 影子异常绝不影响实时
            self._error = f"{type(exc).__name__}: {exc}"
        self._dt_ms.append(round((time.perf_counter() - _dt0) * 1000.0, 3))

    @staticmethod
    def _percentile(vals: Sequence[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        return s[i]

    def timing_stats(self) -> dict[str, Any]:
        n = len(self._dt_ms)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "avg_ms": round(sum(self._dt_ms) / n, 3),
            "p50_ms": round(self._percentile(self._dt_ms, 0.50), 3),
            "p95_ms": round(self._percentile(self._dt_ms, 0.95), 3),
            "p99_ms": round(self._percentile(self._dt_ms, 0.99), 3),
            "max_ms": round(max(self._dt_ms), 3),
            "min_ms": round(min(self._dt_ms), 3),
        }

    def finalize(self) -> dict[str, Any]:
        # 收尾与离线 replay_log 同构：open 候选按门槛落 unknown/dropped 后再 dump（影子私有，零生产影响）
        self.shadow.flush_open(self._last_t)
        tables = self.shadow.dump_tables()
        return {
            "frames": self._frames,
            "seen_frames": self._seen_frames,
            "stride": self.stride,
            "error": self._error,
            "evidence_path": str(self.evidence_path),
            "shadow_path": str(self.shadow_path),
            "summary": self.shadow.summary(),
            "timing_ms": self.timing_stats(),
            "shadow_tables_sha256": EventShadow.dump_hash(tables),
        }
