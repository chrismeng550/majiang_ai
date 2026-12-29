# -*- coding: utf-8 -*-
"""RT 任务四：检测调度去重诊断（纯函数 + 诊断脚本，不接入生产）。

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
   （用缓存里已有的 det 行近似 D-FINE 手牌候选数，YOLO 触发按 HAND_YOLO_SKIP_MIN 门判）。

候选开关 `MAHJONG_RT_DETECT_SCHED` 默认关：开启时只记录诊断、不改变调用。
去重建议（待主线评审，不在本轮接入）：非 fast 帧中央 ROI 与宽 ROI 重复覆盖中央牌堆——
wide_once 已只跑宽 ROI 一次（good）；剩余重复点是 meld ROI 每 4 帧与中央 ROI 同帧叠加
及手牌 YOLO 与 D-FINE 手牌候选的并行（后者已有 SKIP_MIN 门）。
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
    reasons: dict[str, str] = field(default_factory=dict)

    def total_calls(self) -> int:
        return int(self.full_dfine) + int(self.wide_roi) + int(self.central_roi) \
            + self.meld_roi + int(self.hand_yolo)


def plan_detect_calls(state: FrameState) -> DetectPlan:
    """纯函数：决定本帧跑哪几种检测。口径与生产逐字对齐。"""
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
    if (not wide_once) and use_roi and state.detector_loaded:
        plan.central_roi = True
        plan.reasons["central_roi"] = "run"
        if state.meld_roi_enabled and state.roi_frame_index % 4 == 0:
            plan.meld_roi = 2
            plan.reasons["meld_roi"] = "every_4_roi_frames"
        else:
            plan.reasons["meld_roi"] = "not_this_frame"
    else:
        plan.reasons["central_roi"] = "fast_or_roi_off"
        plan.reasons["meld_roi"] = "no_central_roi"
    # roi_redetect 默认关：开启时另跑 _parts 次分块检测（不在本计划主清单内，单独计数）
    return plan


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
    """候选开关默认关：MAHJONG_RT_DETECT_SCHED=1 时仅记录诊断，不改变调用。"""
    e = env if env is not None else os.environ
    return str(e.get("MAHJONG_RT_DETECT_SCHED", "0")).strip().lower() not in (
        "0", "false", "off", "no", "")
