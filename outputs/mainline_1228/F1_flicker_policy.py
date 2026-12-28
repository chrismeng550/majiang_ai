# -*- coding: utf-8 -*-
"""F1 候选模块（默认关，严格空操作）。

两个入口：
1. `apply_f1_flicker_policy(memory, *, enabled=False, config=None) -> dict`
   实例级参数治理（不改类 AST、不改全局默认）：按 config 调整 TableMemory 实例上的
   准入/状态阈值（如 `occlude_after`——按秒尺度折算的遮挡确认帧数）。
   `enabled=False` 时严格空操作（返回 `{"enabled": False, "applied": {}}`，不动实例）。
2. `apply_f1_flicker_filter(kept_rows, dropped_rows, *, state, t, motion, tracks, cfg)`
   视图层纯函数（在上游 fp_filter 之后调用）：对「近期展示过、未 hidden/retracted/claimed、
   motion 补偿后位置仍 ≤`max_reinstate_px`、且本轮仅因 fp 软规则（低置信未静止/冲突错配/
   30px 去重竞争落选）落选」的行做**短窗上游准入容忍**。
   绝不补「位置凭空造出的行」；绝不复活 hidden/retracted/claimed；绝不改牌名。
   `state` 由调用方每会话持有（内部记录上一帧展示过的 track_id → 上次展示框），保证因果性
   （只读 ≤ t 的历史），跨会话不共享。

禁止：硬编码牌名/坐标/时刻；读 GT；为了降 removed_events 把大量误检留在屏上
（`reinstate` 行数与 fp 软规则子类型都会被审计返回，超阈值时调用方可自行关闭）。
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Optional, Sequence

DEFAULT_CONFIG: dict[str, Any] = {
    # —— 实例级参数治理 ——
    "occlude_after": None,        # None=不改；int=把实例 occlude_after 调整为该值（遮挡确认帧数）
    # —— 视图层短窗准入容忍 ——
    "reinstate_enabled": False,
    "reinstate_window_s": 1.2,    # 只容忍「最近该窗内展示过」的行（秒尺度，不随帧率漂移）
    "max_reinstate_px": 20.0,     # motion 补偿后与上次展示位置的最大偏移
    "reinstate_max_per_frame": 2, # 每帧最多补回行数（防误检灌屏）
    "reinstate_causes": ("low_conf_unsettled", "conflict_mismatch", "dedup30"),  # 只容忍软规则
    "require_confirmed": True,    # 只容忍已确认（上桌）轨迹——未确认轨迹的抖动不补
}


def apply_f1_flicker_policy(memory: Any, *, enabled: bool = False,
                            config: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """实例级治理入口。`enabled=False` 严格空操作；`enabled=True` 时仅按 config 白名单改实例属性。"""
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(dict(config or {}))
    if not enabled:
        return {"enabled": False, "applied": {}}
    applied: dict[str, Any] = {}
    oa = cfg.get("occlude_after")
    if oa is not None:
        try:
            memory.occlude_after = int(oa)
            applied["occlude_after"] = int(oa)
        except (AttributeError, TypeError, ValueError):
            applied["occlude_after"] = "skipped"
    return {"enabled": True, "applied": applied}


def _motion_shifted_center(box: Sequence[float], motion: Any) -> Optional[tuple[float, float]]:
    try:
        from mahjong.tm_geometry import warp_box
        wb = warp_box(list(box), motion) if motion is not None else None
        b = wb if wb is not None else list(box)
        if not b or len(b) < 4:
            return None
        return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)
    except Exception:
        return None


def _fp_drop_cause(row: Mapping[str, Any], kept_ids: set, kept_rows: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """判断 fp_filter 丢它的软规则子类型（按 apply_fp_filter 的规则顺序近似还原）。"""
    from mahjong.fp_filter_cand import _num  # 复用其数值助手（只读）

    if row.get("conflict"):
        det = str(row.get("det_tile") or "")
        if det and det != str(row.get("tile") or ""):
            return "conflict_mismatch"
    pair = (0.8, 0.7)
    dc = _num(row.get("det_conf"), 0.0)
    cc = _num(row.get("class_conf"), 0.0)
    if dc < pair[0] and cc < pair[1] and not row.get("settled"):
        return "low_conf_unsettled"
    # 其余仅剩 30px 去重竞争落选
    bx, by = ((float(row["box"][0]) + float(row["box"][2])) / 2.0, (float(row["box"][1]) + float(row["box"][3])) / 2.0)
    for k in kept_rows:
        if int(k.get("track_id", -1) or -1) in kept_ids:
            b = k.get("box") or []
            if len(b) >= 4:
                kx, ky = (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0
                if math.hypot(bx - kx, by - ky) <= 30.0:
                    return "dedup30"
    return "other"


def apply_f1_flicker_filter(
    kept_rows: Sequence[Mapping[str, Any]],
    dropped_rows: Sequence[Mapping[str, Any]],
    *,
    state: dict[str, Any],
    t: float,
    motion: Any = None,
    tracks: Iterable[Any] = (),
    cfg: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """fp 之后的短窗准入容忍（纯函数）。默认配置下 `reinstate_enabled=False` → 原样返回 kept_rows。"""
    c = dict(DEFAULT_CONFIG)
    c.update(dict(cfg or {}))
    kept = [dict(r) for r in (kept_rows or ())]
    if not c.get("reinstate_enabled"):
        # 关闭时仍维护 state（展示位置表），保证开启瞬间的因果正确
        shown = state.setdefault("shown", {})
        for r in kept:
            tid = r.get("track_id")
            if tid is not None:
                shown[int(tid)] = {"t": float(t), "box": [float(x) for x in (r.get("box") or [])]}
        return kept

    shown: dict[int, dict[str, Any]] = state.setdefault("shown", {})
    kept_ids = set()
    for r in kept:
        try:
            kept_ids.add(int(r.get("track_id", -1) or -1))
        except (TypeError, ValueError):
            pass
    kept_rows_snapshot = list(kept)

    # 清理过期展示记录（只保留 ≤ reinstate_window_s 的历史）
    win = float(c.get("reinstate_window_s", 1.2))
    for tid in list(shown.keys()):
        if float(t) - float(shown[tid]["t"]) > win + 0.05:
            shown.pop(tid)

    hard_tr = {}
    for tr in (tracks or ()):
        try:
            hard_tr[int(getattr(tr, "track_id"))] = tr
        except (TypeError, ValueError, AttributeError):
            continue

    out = kept
    budget = int(c.get("reinstate_max_per_frame", 2))
    causes_allowed = tuple(c.get("reinstate_causes", ()))
    # dropped_rows 里按「展示过 + 位置匹配 + 软规则」挑选回补行
    rein = []
    for r in (dropped_rows or ()):
        try:
            tid = int(r.get("track_id", -1) or -1)
        except (TypeError, ValueError):
            continue
        if tid in kept_ids or tid not in shown:
            continue
        if float(t) - float(shown[tid]["t"]) > win:
            continue
        tr = hard_tr.get(tid)
        if tr is not None:
            if bool(getattr(tr, "hidden", False)) or bool(getattr(tr, "retracted", False)) \
                    or bool(getattr(tr, "claimed", False)) or getattr(tr, "meld_id", None) is not None:
                continue
            if c.get("require_confirmed") and not bool(getattr(tr, "confirmed", False)):
                continue
        row_tile = str(r.get("tile") or "")
        if row_tile in ("", "?"):
            continue
        cause = _fp_drop_cause(r, kept_ids, kept_rows_snapshot)
        if cause not in causes_allowed:
            continue
        cur = _motion_shifted_center(r.get("box") or [], motion)
        last = shown[tid]["box"]
        if cur is None or not last or len(last) < 4:
            continue
        lx, ly = (float(last[0]) + float(last[2])) / 2.0, (float(last[1]) + float(last[3])) / 2.0
        if math.hypot(cur[0] - lx, cur[1] - ly) > float(c.get("max_reinstate_px", 20.0)):
            continue
        rr = dict(r)
        rr["p4_f1_reinstated"] = True
        rr["p4_f1_cause"] = cause
        rein.append(rr)
    rein.sort(key=lambda r: -float(r.get("conf") or 0.0))
    for rr in rein[:max(0, budget)]:
        out = out + [rr]
    # 更新展示表
    for r in out:
        tid = r.get("track_id")
        if tid is not None:
            try:
                shown[int(tid)] = {"t": float(t), "box": [float(x) for x in (r.get("box") or [])]}
            except (TypeError, ValueError):
                pass
    return out
