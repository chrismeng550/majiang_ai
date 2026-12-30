# -*- coding: utf-8 -*-
"""RT 第十三轮候选：盲区帧状态卫生（MAHJONG_BLIND_FRAME_GUARD，默认 0）。

归因前提（主线已核对）：blink = OCCLUDED 态保持 ≥0.8s（= _drop_stale_occluded_history
的 max_misses=8 帧窗口），集中在运动模糊帧（1340 轮 86.1s 一帧 9 行全漏）；检测层静态
检出已 95.7%，不许动检测调用；视图保留家族（KEEP/MISS_DECAY/墓碑/DisplayHold/稳定器）
全线默认关不碰。

候选：worker 侧识别「盲区帧」——
  (a) 桌面检测数骤降：本帧桌面行数 ≤ 近 5 帧中位数的 30%（且近 5 帧中位数 ≥ 2 行，
      防止本来就空的牌桌误判）；
  (b) 全局位移尖峰：帧间运动矩阵的平移分量 > 25px（原图坐标）。
命中任一即认定本帧"检测不可信"，跳过 TableMemory 的 misses 累加与 TENTATIVE→OCCLUDED
迁移：实例级包装 `memory.update`，update 前对全部存活轨迹快照 (misses, state) 两字段，
update 后若命中盲区帧判定则把这两字段还原为快照值（匹配成功的行 update 内已把 misses
清零/state 置 ACTIVE，还原会把"疑似误吸收"也回退——但盲区帧上新出现的匹配本身不可信，
维持原状态更安全）。label/box/seq/退役逻辑零碰：已从 _tracks 摘除（removed）或移入
_gone 的轨迹不在还原名单里（快照只记存活轨迹），退役不会因还原复活。

盲区帧历史只保留最近 5 帧（每帧 O(轨迹数) 快照，纯实例内存，零跨会话状态）。
开关关时严格空操作（不包装、不快照、不还原）。
"""
from __future__ import annotations

import math
import os
from typing import Any, Mapping, Optional, Sequence


DROP_RATIO = 0.30      # 本帧桌面行数 ≤ 近 5 帧中位数 × 0.30 → 骤降
MEDIAN_MIN = 2         # 近 5 帧中位数低于此值不判骤降（牌桌本来就空）
SHIFT_PX = 25.0        # 帧间平移分量超此值（原图 px）→ 位移尖峰
HIST_N = 5             # 检测数历史窗口


def blind_frame_enabled(env: Mapping[str, str] | None = None) -> bool:
    e = env if env is not None else os.environ
    return str(e.get("MAHJONG_BLIND_FRAME_GUARD", "0")).strip().lower() not in (
        "0", "false", "off", "no", "")


def motion_shift_px(motion: Any) -> Optional[float]:
    """从 3×3 单应 / 2×3 仿射运动矩阵取平移分量（原图 px）；非法返回 None。

    平移分量 = 对原点 (0,0) 的映射位置（单应归一化后），即帧间全局位移的保守度量。
    """
    try:
        import numpy as np
        m = np.asarray(motion, dtype=np.float64)
    except Exception:
        return None
    if m.shape == (2, 3):
        return float(math.hypot(float(m[0, 2]), float(m[1, 2])))
    if m.shape != (3, 3):
        return None
    w = float(m[2, 0]) * 0.0 + float(m[2, 1]) * 0.0 + float(m[2, 2])
    if abs(w) < 1e-9:
        return None
    tx, ty = float(m[0, 2]) / w, float(m[1, 2]) / w
    return float(math.hypot(tx, ty))


def is_blind_frame(n_table_rows: int, row_hist: Sequence[int], shift_px: Optional[float],
                   *, drop_ratio: float = DROP_RATIO, median_min: int = MEDIAN_MIN,
                   shift_thr_px: float = SHIFT_PX) -> dict:
    """盲区帧判定纯函数：返回 {"blind": bool, "reason": str}。

    - 骤降：n ≤ median(hist) × drop_ratio 且 median(hist) ≥ median_min；
    - 尖峰：shift_px is not None 且 shift_px > shift_thr_px；
    - 两者都不命中 → 正常帧。
    """
    if shift_px is not None and float(shift_px) > float(shift_thr_px):
        return {"blind": True, "reason": "motion_spike"}
    if row_hist:
        hist = sorted(int(x) for x in list(row_hist)[-5:])
        med = hist[len(hist) // 2]
        if med >= int(median_min) and int(n_table_rows) <= med * float(drop_ratio):
            return {"blind": True, "reason": "count_drop"}
    return {"blind": False, "reason": "normal"}


def install_blind_frame_guard(memory: Any, *, enabled: bool = False,
                              drop_ratio: float = DROP_RATIO, median_min: int = MEDIAN_MIN,
                              shift_thr_px: float = SHIFT_PX) -> dict:
    """实例级包装 memory.update：盲区帧回退存活轨迹的 misses/state 两字段（默认关，幂等）。

    update 前快照 {track_id: (misses, state)}；update 后若本帧命中盲区判定，把仍在
    _tracks 里的轨迹的这两字段还原为快照值。其它字段（label/box/seq/settled/…
    及 removed/_gone 退役）零碰。
    """
    stats = {"enabled": bool(enabled), "installed": False, "blind_frames": 0,
             "restored_tracks": 0, "spike_frames": 0, "drop_frames": 0}
    if not enabled:
        return stats
    if getattr(memory, "_blind_guard_installed", False):
        return memory._blind_guard_stats
    orig_update = memory.update
    row_hist: list[int] = []

    def wrapped_update(t, rows=None, motion=None, *a, **kw):
        # 盲区判定所需信号在 update 前采集：桌面行数（过滤前原始输入）与帧间平移
        n_rows = len(rows or ())
        shift = motion_shift_px(motion)
        verdict = is_blind_frame(n_rows, row_hist, shift,
                                 drop_ratio=drop_ratio, median_min=median_min,
                                 shift_thr_px=shift_thr_px)
        row_hist.append(n_rows)
        if len(row_hist) > HIST_N:
            del row_hist[:-HIST_N]
        if not verdict["blind"]:
            return orig_update(t, rows, motion=motion, *a, **kw)
        # 盲区帧：update 前快照存活轨迹的 (misses, state)
        snap = {}
        tracks_map = getattr(memory, "_tracks", None)
        if isinstance(tracks_map, dict):
            snap = {tid: (getattr(tr, "misses", 0), str(getattr(tr, "state", "")))
                    for tid, tr in tracks_map.items()}
        out = orig_update(t, rows, motion=motion, *a, **kw)
        # update 后只回退仍存活的轨迹的两字段；被摘除/退役的不复活
        restored = 0
        tracks_map = getattr(memory, "_tracks", None)
        if isinstance(tracks_map, dict) and snap:
            for tid, tr in tracks_map.items():
                old = snap.get(tid)
                if old is None:
                    continue
                try:
                    if int(getattr(tr, "misses", 0)) != int(old[0]):
                        tr.misses = int(old[0])
                        restored += 1
                    if str(getattr(tr, "state", "")) != old[1]:
                        tr.state = old[1]
                        restored += 1
                except (TypeError, ValueError):
                    continue
        stats["blind_frames"] += 1
        if verdict["reason"] == "motion_spike":
            stats["spike_frames"] += 1
        else:
            stats["drop_frames"] += 1
        stats["restored_tracks"] += restored
        return out

    memory.update = wrapped_update
    memory._blind_guard_installed = True
    memory._blind_guard_stats = stats
    stats["installed"] = True
    return stats
