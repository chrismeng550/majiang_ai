# -*- coding: utf-8 -*-
"""RT churn 抖动最小候选：`TableMemory` 内部对“瞬时漏检”做单帧不移除。

真机 churn tracer（outputs/handoff_1300/RT/churn_events.json）归因：
- 42 个 removed 事件里 12 个 track_id 重复消失（同 tid 消失 2–4 次），
  其中 31/42 无 retire_log 记录 = 轨迹本身没退役、只是视图层单帧漏检 > max_misses=8
  帧被 `_drop_stale_occluded_history` 临时剔除又恢复（单帧视图抖动）。
- `TableMemory.update` 的老化段：`misses` 达到 `remove_locked_after`（默认 45）才转 `_gone`；
  但 `_drop_stale_occluded_history(max_misses=8)` 在 misses>8 时就从 table_history 剔除，
  而 `misses` 计数在任何一帧漏检就 +1——慢速帧（lag~0.9s）里 8 帧漏检 ≈ 7 秒，
  牌仍在桌上但被遮挡时整条历史行消失又重现 = churn。

候选（只作用于该类抖动，默认关）：`MAHJONG_MISS_DECAY` 开启后，`TableMemory` 老化段
在 `state == OCCLUDED and misses > occlude_after` 时，把 misses 衰减为 `occlude_after + 1`
（保持 OCCLUDED 态但不再无界累加），使 `_drop_stale_occluded_history(max_misses=8)`
不再把单帧漏检的轨迹误剔；`remove_locked_after` 仍按帧数触发（转 _gone 逻辑不变）。
实现为实例级包装 `TableMemory.update` 的事后修复：每帧 update 后，对仍在 _tracks 且
state==OCCLUDED 的轨迹，若 misses > cap，重置为 cap（只动 misses 计数，不动 label/
seq/first_t/box）。开关关时严格空操作。

离线门禁：严格锁 + 白门 + PROD 全链，稠密+稀疏 A/B（base 预设 vs +MISS_DECAY）；
门禁以 churn removed 计数下降 + P/R/Top1 不降为准。
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Optional


DEFAULT_CAP = 8  # 与 _drop_stale_occluded_history(max_misses=8) 对齐：misses<=8 不剔除


def miss_decay_enabled(env: Mapping[str, str] | None = None) -> bool:
    e = env if env is not None else os.environ
    return str(e.get("MAHJONG_MISS_DECAY", "0")).strip().lower() not in (
        "0", "false", "off", "no", "")


def install_miss_decay(memory: Any, *, enabled: bool = False,
                       cap: int = DEFAULT_CAP) -> dict:
    """实例级包装 memory.update：OCCLUDED 轨迹 misses 封顶 cap（默认关，幂等）。"""
    stats = {"enabled": bool(enabled), "installed": False, "capped": 0}
    if not enabled:
        return stats
    if getattr(memory, "_miss_decay_installed", False):
        return memory._miss_decay_stats
    orig_update = memory.update
    cap_i = max(1, int(cap))

    def wrapped_update(t, rows=None, motion=None, *a, **kw):
        out = orig_update(t, rows, motion=motion, *a, **kw)
        try:
            for tr in list(memory._tracks.values()):
                if str(getattr(tr, "state", "")) == "occluded" \
                        and int(getattr(tr, "misses", 0) or 0) > cap_i:
                    tr.misses = cap_i
                    stats["capped"] += 1
        except Exception:
            pass
        return out

    memory.update = wrapped_update
    memory._miss_decay_installed = True
    memory._miss_decay_stats = stats
    stats["installed"] = True
    stats["cap"] = cap_i
    return stats
