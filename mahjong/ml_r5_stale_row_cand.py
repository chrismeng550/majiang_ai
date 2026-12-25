# -*- coding: utf-8 -*-
"""陈旧框（`no_det` 桶）视图层候选修正（ML R5 任务 A，2026-12-25）。

**默认不接入生产**：本模块只是纯函数候选，主线决定是否接线、怎么接。

## 要解决的问题（主线 R4 拆桶 + 本模型取证）
生产视图输出里有一类行：那条轨迹**本帧没有匹配到任何检测**（`misses>0`），
于是它的 `box` 是漏检期的 `warp_box` 外推框、或（`motion=None` 时）退回的原位框，牌名也还是旧的。
GT 位置上真实的牌已经换走 / 或其实还在但框已偏出 45px 判定圈 → 表现为
「位置对但牌名错」与「条目消失又出现」。主线 R4 计数：`no_det` 稠密 4 / 稀疏 9；
本模型上一轮漂移归因：外推陈旧框 稠密 12 / 稀疏 15 / 留出 0。

## 本模块提供的两条候选规则（互相独立，可分别开关）
1. `fallback_settled`：对 `misses>0` 的行，当外推/原位框与**真实落定框 `settled_box`** 的中心偏离
   ≥ `settled_min_shift_tiles` 张牌时，把输出框回退到 `settled_box`（牌名不动）。
   目的：让位置回到当初真正观测到的地方，使 45px 匹配能重新命中同一张真牌。
2. `hide_after_misses`：连续漏检 ≥ N 帧的行直接从视图隐藏（比现在 `max_misses=8` 更早），
   用于「真牌已被拿走/从未存在」的陈旧条目；N 传 None 表示不启用。

红线：只改**位置/是否显示**，绝不改牌名、绝不新增条目、绝不删除用户行；
`enabled=False` 原样返回浅拷贝。参数只用帧数 / 秒 / 牌宽倍数 / 像素阈值。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

__all__ = ["adjust_stale_history_rows", "track_view_info"]


def _center(box: Any) -> tuple[float, float] | None:
    try:
        if box is None or len(box) < 4:
            return None
        return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)
    except (TypeError, ValueError):
        return None


def track_view_info(track: Any) -> dict[str, Any]:
    """从 `TileTrack` 抽本模块需要的只读字段（调用方整理后传入，本模块不接触 memory 实例）。"""
    return {
        "track_id": getattr(track, "track_id", None),
        "misses": int(getattr(track, "misses", 0) or 0),
        "hits": int(getattr(track, "hits", 0) or 0),
        "settled_box": list(getattr(track, "settled_box") or []) or None,
        "settled": bool(getattr(track, "settled", False)),
        "box": list(getattr(track, "box") or []) or None,
        "last_t": float(getattr(track, "last_t", 0.0) or 0.0),
        "first_t": float(getattr(track, "first_t", 0.0) or 0.0),
        "state": str(getattr(track, "state", "") or ""),
        "user_fixed": bool(getattr(track, "user_fixed", False)),
        "claimed": bool(getattr(track, "claimed", False)),
        "hidden": bool(getattr(track, "hidden", False)),
        "moved": bool(getattr(track, "moved", False)),
    }


def adjust_stale_history_rows(
    rows: Sequence[Mapping[str, Any]],
    track_info: Sequence[Mapping[str, Any]] | Mapping[int, Mapping[str, Any]] | None = None,
    *,
    enabled: bool = True,
    fallback_settled: bool = True,
    settled_min_shift_tiles: float = 0.35,
    tile_w: float = 88.0,
    hide_after_misses: int | None = None,
    max_unseen_s: float | None = None,
    now_t: float | None = None,
    keep_user_rows: bool = True,
) -> list[dict[str, Any]]:
    """按候选规则修正漏检期（陈旧/外推）行：回退落定框、必要时隐藏。返回新列表，输入不被修改。

    rows
        视图链输出行，元素至少含 `tile` / `box`，可含 `track_id`。
    track_info
        `track_view_info()` 产出的列表或 `{track_id: info}` 映射；缺该轨迹信息时该行原样保留。
    """
    out: list[dict[str, Any]] = [dict(r) for r in (rows or ())]
    if not enabled:
        return out
    info_by_id: dict[Any, Mapping[str, Any]] = {}
    if isinstance(track_info, Mapping):
        info_by_id = {k: v for k, v in track_info.items()}      # type: ignore[assignment]
    else:
        for it in track_info or ():
            tid = it.get("track_id")
            if tid is not None:
                info_by_id[tid] = it

    moved_px = max(0.0, float(settled_min_shift_tiles)) * max(1.0, float(tile_w))
    for r in out:
        tid = r.get("track_id")
        info = info_by_id.get(tid) if tid is not None else None
        if not info:
            continue
        if keep_user_rows and (info.get("user_fixed") or r.get("user") or str(r.get("source") or "") == "user"):
            continue                                          # 用户行永远保留、不改位置
        misses = int(info.get("misses") or 0)
        if misses <= 0:
            continue                                          # 本帧有真实观测 → 不动
        unseen = None
        if max_unseen_s is not None and now_t is not None:
            try:
                unseen = float(now_t) - float(info.get("last_t") or now_t)
            except (TypeError, ValueError):
                unseen = None
        # 1) 隐藏规则（更激进的陈旧抑制）
        if hide_after_misses is not None and misses >= int(hide_after_misses):
            r["__drop__"] = True
            continue
        if max_unseen_s is not None and unseen is not None and unseen > float(max_unseen_s):
            r["__drop__"] = True
            continue
        # 2) 回退到真实落定框（只改位置，不改牌名）
        if fallback_settled:
            sb = info.get("settled_box")
            cb = _center(sb) if sb else None
            cur = _center(r.get("box"))
            if cb is not None and cur is not None:
                if ((cb[0] - cur[0]) ** 2 + (cb[1] - cur[1]) ** 2) ** 0.5 >= moved_px:
                    r["box"] = [float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])]
                    r["box_source"] = "settled_fallback"
    return [r for r in out if not r.get("__drop__")]
