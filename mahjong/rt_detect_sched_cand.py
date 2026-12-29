# -*- coding: utf-8 -*-
"""RT 检测调度去重候选（第八轮：诊断 → 可接线候选，默认关）。

从当前生产调用点逐字抽取的决策口径：
- `vision_auto.analyze_frame`：整帧 D-FINE `_detect`（skip_full_detect 时跳过）；
- `vision_hand._hand_candidates`：D-FINE 手牌候选 ≥ HAND_YOLO_SKIP_MIN(=10) 时跳过 YOLO；
- `vision_analyze._stage_table_dets`：wide_once 一次宽 ROI / roi_only 跳过整帧桌面 /
  中央 ROI（use_roi = not fast 当 roi=None）/ meld ROI 每 4 帧追加 2 次 / roi_redetect 默认关；
- `live_worker._analyze_stage`：fast 帧叠加 wide_once + skip_hand。

本模块提供：
1. `plan_detect_calls(...)`：纯函数，输入帧状态 → 输出本帧应跑的检测清单
   （full_dfine / wide_roi / central_roi / meld_roi / hand_yolo）与跳过理由；
2. `count_calls_for_trace(...)`：对一串帧状态统计各检测的调用次数与同帧重复触发数；
3. `diag_from_cache(...)`：从离线缓存 items（只读 t/rows/hand/motion）估算各检测调用数
   （用缓存里已有的 det 行近似 D-FINE 手牌候选数，YOLO 触发按 HAND_YOLO_SKIP_MIN 门判）；
4. 去重候选（第八轮，`MAHJONG_RT_DETECT_SCHED=1` 时生效）：`plan_detect_calls(state,
   dedup=True)` —— meld 帧把中央 ROI + 两条副露带 ROI 合并为**一次宽覆盖调用**
   （`wide_roi=1`，不再单独跑 central + meld×2）；非 meld 帧中央 ROI 维持 1 次。
   效果：meld 帧 4 次 → 3 次（full + wide + yolo），普通非 fast 帧 2 次 → 2 次不变
   （整帧 + 中央 ROI 是互补覆盖，不合并）。接线见 `install_rt_detect_sched`（引擎实例级
   包装 `_stage_table_dets`，只读参数、不改其它逻辑；开关关时严格空操作）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


HAND_YOLO_SKIP_MIN = 10


@dataclass
class FrameState:
    fast: bool = False
    skip_hand: bool = False
    debug: bool = False
    table_detect_mode: str = "default"
    roi: bool | None = None
    meld_roi_enabled: bool = True
    roi_redetect_enabled: bool = False
    detector_loaded: bool = True
    roi_frame_index: int = 0            # 连续 ROI 帧计数（meld ROI 每 4 帧触发）
    dfine_hand_candidates: int = 0     # 整帧 D-FINE 判为手牌区的候选数
    table_dets_before_redetect: int = 0


@dataclass
class DetectPlan:
    full_dfine: bool = False
    wide_roi: bool = False
    central_roi: bool = False
    meld_roi: int = 0                  # 本帧追加的副露带 ROI 次数（0/1/2）
    hand_yolo: bool = False
    dedup_merged: bool = False         # dedup=True 且 meld 帧：central+meld 合并为一次宽覆盖
    reasons: dict[str, str] = field(default_factory=dict)

    def total_calls(self) -> int:
        return int(self.full_dfine) + int(self.wide_roi) + int(self.central_roi) \
            + self.meld_roi + int(self.hand_yolo)


def plan_detect_calls(state: FrameState, *, dedup: bool = False) -> DetectPlan:
    """纯函数：决定本帧跑哪几种检测。口径与生产逐字对齐。

    dedup=True（第八轮去重候选）：meld 帧把中央 ROI + 两条副露带 ROI 合并为一次宽覆盖
    调用（wide_roi=1、central_roi=0、meld_roi=0）——宽 ROI 本身已覆盖中央 + 四家副露带
    外接矩形（`_wide_table_roi_box`），同帧再跑 3 次裁切是纯重复。非 meld 帧与 dedup=False
    完全一致。
    """
    plan = DetectPlan()
    tmode = str(state.table_detect_mode or "default")
    wide_once = tmode == "wide_once"
    roi_only = tmode == "roi_only"
    # 整帧 D-FINE：wide_once/roi_only + skip_hand + 非 debug 时跳过
    skip_full = bool((wide_once or roi_only) and state.skip_hand and not state.debug)
    plan.full_dfine = not skip_full
    plan.reasons["full_dfine"] = "skip_full_detect" if skip_full else "run"
    # 手牌 YOLO：skip_hand 跳整条手牌分支；否则 D-FINE 手牌候选 ≥ SKIP_MIN 跳过
    if state.skip_hand:
        plan.hand_yolo = False
        plan.reasons["hand_yolo"] = "skip_hand"
    elif state.dfine_hand_candidates >= HAND_YOLO_SKIP_MIN:
        plan.hand_yolo = False
        plan.reasons["hand_yolo"] = f"dfine_hand_candidates={state.dfine_hand_candidates}>=SKIP_MIN"
    else:
        plan.hand_yolo = True
        plan.reasons["hand_yolo"] = "run"
    # 桌面 ROI
    if wide_once:
        plan.wide_roi = bool(state.detector_loaded)
        plan.reasons["wide_roi"] = "run" if plan.wide_roi else "no_detector"
    elif not roi_only:
        plan.reasons["wide_roi"] = "not_wide_once"
    use_roi = (not state.fast) if state.roi is None else bool(state.roi)
    meld_due = bool(state.meld_roi_enabled and state.roi_frame_index % 4 == 0)
    if (not wide_once) and use_roi and state.detector_loaded:
        if dedup and meld_due:
            # 去重：中央 + 副露带一次宽覆盖调用，省 2 次裁切
            plan.wide_roi = True
            plan.central_roi = False
            plan.meld_roi = 0
            plan.dedup_merged = True
            plan.reasons["wide_roi"] = "dedup_merge_central_and_meld"
            plan.reasons["central_roi"] = "merged_into_wide_roi"
            plan.reasons["meld_roi"] = "merged_into_wide_roi"
        else:
            plan.central_roi = True
            plan.reasons["central_roi"] = "run"
            if meld_due:
                plan.meld_roi = 2
                plan.reasons["meld_roi"] = "every_4_roi_frames"
            else:
                plan.reasons["meld_roi"] = "not_this_frame"
    else:
        plan.reasons["central_roi"] = "fast_or_roi_off"
        plan.reasons["meld_roi"] = "no_central_roi"
    # roi_redetect 默认关：开启时另跑 _parts 次分块检测（不在本计划主清单内，单独计数）
    return plan


def plan_detect_calls_dedup(state: FrameState) -> DetectPlan:
    """去重候选入口：与 `plan_detect_calls(state, dedup=True)` 等价。"""
    return plan_detect_calls(state, dedup=True)


def avg_calls_for_trace(states: Iterable[FrameState], *, dedup: bool = False) -> dict[str, Any]:
    """每帧平均检测调用数（离线门禁指标）：对帧状态序列求 plan 总调用数均值。"""
    plans = [plan_detect_calls(st, dedup=dedup) for st in states]
    n = len(plans)
    if n == 0:
        return {"frames": 0, "avg_calls_per_frame": 0.0, "total_calls": 0}
    return {
        "frames": n,
        "total_calls": sum(p.total_calls() for p in plans),
        "avg_calls_per_frame": round(sum(p.total_calls() for p in plans) / n, 4),
        "meld_frames": sum(1 for p in plans if p.meld_roi > 0 or p.dedup_merged),
        "dedup_merged_frames": sum(1 for p in plans if p.dedup_merged),
    }


def count_calls_for_trace(states: Iterable[FrameState]) -> dict[str, Any]:
    """对帧状态序列统计各检测调用次数与同帧重复（>1 次 D-FINE 家族调用的帧占比）。"""
    counts = {"full_dfine": 0, "wide_roi": 0, "central_roi": 0, "meld_roi": 0,
              "hand_yolo": 0, "frames": 0, "frames_multi_dfine": 0,
              "frames_all_dfine_kinds": 0}
    for st in states:
        plan = plan_detect_calls(st)
        counts["frames"] += 1
        for k in ("full_dfine", "wide_roi", "central_roi", "hand_yolo"):
            counts[k] += int(getattr(plan, k))
        counts["meld_roi"] += plan.meld_roi
        n_dfine = int(plan.full_dfine) + int(plan.wide_roi) + int(plan.central_roi) + plan.meld_roi
        if n_dfine > 1:
            counts["frames_multi_dfine"] += 1
        if plan.full_dfine and plan.hand_yolo:
            counts["frames_all_dfine_kinds"] += 1
    return counts


def dfine_hand_candidate_count(rows: Sequence[Mapping[str, Any]], h: float, w: float) -> int:
    """近似生产 `_hand_candidates` 的 D-FINE 手牌候选数（HAND_ZONE_Y=0.67、HAND_RATIO=(0.45,1.08)、
    HAND_MIN_CONF=0.10，取自 vision_common/vision_auto）。

    注意：离线缓存的 rows 是经生产链路（ROI 检测 + 分类复核）后的桌面行，不含手牌行
    （手牌另存 items['hand']），故缓存回放估算的 D-FINE 手牌候选数恒为 0——YOLO 触发率
    只能在真机/在线 trace 里测，本函数用于在线诊断与纯函数单测。
    """
    n = 0
    for d in rows:
        box = d.get("box") or []
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if cy < 0.67 * h:
            continue
        if bw < 0.025 * w or bw > 0.18 * w or bh < 0.10 * h or bh > 0.25 * h:
            continue
        if not (0.45 <= bw / max(1.0, bh) <= 1.08):
            continue
        if float(d.get("conf") or 0.0) < 0.10:
            continue
        n += 1
    return n


def diag_from_cache(items: Sequence[Mapping[str, Any]], *, frame_w: float = 1920.0,
                    frame_h: float = 1080.0, table_detect_mode: str = "wide_once") -> dict[str, Any]:
    """从离线缓存 items 估算检测调用次数（非 fast 帧口径：fast=False、skip_hand=False、
    roi=None → use_roi=True；wide_once 为生产 fast 帧模式，default 为非 fast 帧模式）。"""
    out = {}
    for mode in (table_detect_mode, "default"):
        states = []
        roi_idx = 0
        for it in items:
            n_hand = dfine_hand_candidate_count(it.get("rows") or [], frame_h, frame_w)
            st = FrameState(
                fast=False, skip_hand=False, debug=False,
                table_detect_mode=mode, roi=None, meld_roi_enabled=True,
                roi_redetect_enabled=False, detector_loaded=True,
                roi_frame_index=roi_idx,
                dfine_hand_candidates=n_hand,
            )
            roi_idx += 1
            states.append(st)
        out[mode] = count_calls_for_trace(states)
    return out


def sched_enabled(env: Mapping[str, str] | None = None) -> bool:
    """候选开关默认关：MAHJONG_RT_DETECT_SCHED=1 时生效去重接线。"""
    e = env if env is not None else os.environ
    return str(e.get("MAHJONG_RT_DETECT_SCHED", "0")).strip().lower() not in (
        "0", "false", "off", "no", "")


def install_rt_detect_sched(engine: Any, *, enabled: bool = False) -> dict:
    """引擎实例级去重接线（默认关，幂等）。

    开启后包装引擎的 `_stage_table_dets`：非 fast + use_roi 且本帧为 meld 帧
    （`engine._meld_roi_count % 4 == 0` 后的判定帧）时，跳过中央 ROI + 两条副露带
    ROI 的 3 次裁切，改跑一次宽覆盖 `_wide_table_roi_box` 调用（宽 ROI 已覆盖中央
    + 四家副露带外接矩形）。非 meld 帧、fast 帧、wide_once 帧与开关关时逐字不变。
    只读/写引擎 `_meld_roi_count` 与 `_stage_table_dets` 包装，绝不改其它逻辑。
    """
    stats = {"enabled": bool(enabled), "installed": False, "merged_frames": 0}
    if not enabled:
        return stats
    if getattr(engine, "_rt_detect_sched_installed", False):
        return engine._rt_detect_sched_stats
    orig_stage = getattr(engine, "_stage_table_dets", None)
    if not callable(orig_stage):
        return stats

    def _merged_wide_dets(self_engine, frame, dets, allowed, h, w, hand_band, fast, roi,
                          wide_once, roi_only):
        # 非 meld 帧 / fast / wide_once / roi 关闭：原样走生产逻辑
        use_roi = (not fast) if roi is None else bool(roi)
        if wide_once or roi_only or fast or not use_roi or getattr(self_engine, "_detector", None) is None:
            return orig_stage(frame, dets, allowed, h, w, hand_band, fast, roi, wide_once, roi_only)
        # meld 帧判定与生产一致：_meld_roi_count 在本帧 _stage_table_dets 内自增后 %4==0 才跑副露带
        if (int(getattr(self_engine, "_meld_roi_count", 0)) + 1) % 4 != 0:
            return orig_stage(frame, dets, allowed, h, w, hand_band, fast, roi, wide_once, roi_only)
        from .vision_features import _wide_table_roi_box

        wroi = _wide_table_roi_box(w, h, hand_band)
        if wroi is None:
            return orig_stage(frame, dets, allowed, h, w, hand_band, fast, roi, wide_once, roi_only)
        # 与生产同构：整帧桌面候选（dets）+ 一次宽覆盖调用；_meld_roi_count 仍自增
        # 以保持每 4 帧节奏与开关关时一致。
        table_dets: list[dict] = []
        for i, d in enumerate(dets):
            dd = dict(d)
            dd["_det_id"] = i
            dd["_roi"] = False
            table_dets.append(dd)
        rx1, ry1, rx2, ry2 = wroi
        with self_engine._lock:
            w_dets = self_engine._detect(frame[ry1:ry2, rx1:rx2])
        for d in w_dets:
            if str(d["tile"]) not in allowed:
                continue
            bx = d["box"]
            table_dets.append({
                "tile": d["tile"], "raw_name": d.get("raw_name", ""),
                "conf": float(d["conf"]),
                "box": [bx[0] + rx1, bx[1] + ry1, bx[2] + rx1, bx[3] + ry1],
                "_det_id": len(table_dets), "_roi": True, "_sched_merged": True,
            })
        self_engine._meld_roi_count = int(getattr(self_engine, "_meld_roi_count", 0)) + 1
        stats["merged_frames"] += 1
        return table_dets

    import types as _types

    engine._stage_table_dets = _types.MethodType(_merged_wide_dets, engine)
    engine._rt_detect_sched_installed = True
    engine._rt_detect_sched_stats = stats
    stats["installed"] = True
    return stats
