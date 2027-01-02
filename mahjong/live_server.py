# -*- coding: utf-8 -*-
"""本地实时分析大屏服务（Python 标准库 + OpenCV）。

为什么需要它
------------
Streamlit 每秒 rerun 一次、每次重新打开视频 seek 一帧，长 HEVC 视频会反复初始化
解码器，表现为“一帧一帧地卡”。本模块用后台线程常驻解码、顺序读帧，通过 MJPEG
把画面推给浏览器（浏览器原生渲染，约 25~30fps 流畅播放），同时提供：

- ``GET /live/<sid>``              实时分析大屏 HTML 页面
- ``GET /stream/<sid>``            MJPEG 流（支持 start / speed 参数）
- ``GET /frame/<sid>?t=``          单帧 JPEG 快照（暂停/拖动时使用）
- ``GET /api/analysis/<sid>?t=``   当前时点四家出牌记录与实时分析 JSON
- ``GET /api/session/<sid>``       会话元信息
- ``GET /export/<sid>.csv|.json``  导出本片段全部出牌记录
- ``GET /health``                  健康检查

服务只监听 127.0.0.1，随工作台进程自动启动/退出。
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import threading
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import parse_qs, urlparse

# 开关读取原语已集中到 flags.py；此处 re-export 保证 _env_flag 等既有名字不变
from .flags import (  # noqa: F401
    FLAG_DEFAULTS, describe_flags, env_flag, env_flag_ne0, env_float, env_int, env_str,
)

# RT_arch 步骤三：无共享状态的常量/纯函数已搬至 live_helpers.py；此处 re-export，
# 保证 `from mahjong.live_server import ...` 的全部既有路径、函数名、参数、返回值不变。
from .live_helpers import (  # noqa: F401
    KEYFRAME_ROI,
    HAND_V2_MIN_CONF,
    HAND_V2_BAND_Y_FRAC,
    HAND_V2_BAND_CY_TOL,
    HAND_V2_BAND_H_RANGE,
    HAND_V2_BAND_W_RANGE,
    _compute_fast,
    _desk_small_gray,
    _desk_diff,
    _parse_box_safe,
    _q_float,
    _filter_hand_band_history,
    _drop_stale_occluded_history,
    _hand_band_ref,
    _filter_hand_rows,
    pick_hand_history_best,
)

# RT_arch 步骤四：会话记录/手牌证据层已搬至 live_records.py；此处 re-export，
# 保证所有既有 import 路径与对象同一性不变。
from .live_records import (  # noqa: F401
    HAND_V2_CONFIRM_OBS,
    HAND_V2_CONFIRM_LONG_S,
    HAND_V2_FULL_WINDOW,
    HAND_V2_REST_COUNTS,
    HAND_V2_REST_MAP,
    HAND_V2_SETTLED_OBS,
    HAND_V2_RESET_OBS,
    HAND_V2_RESET_MIN_S,
    HAND_V2_LOW_WINDOW,
    HAND_V2_LOW_RECENT,
    HAND_V2_DRAW_GRACE_S,
    HAND_V2_RECHECK_GAP_S,
    LiveSessionRecord,
    HandEvidenceTracker,
    _hand_v2_enabled,
    _hand_rest_count,
    _hand_tile_sort_key,
    _order_tiles_by_box,
    _stabilize_hand_display_order,
    _should_run_hand,
    _record_runtime_config,
)

# RT_arch R3：HTTP 路由层。live_routes 顶层反向引用本模块对象（运行时才取属性），双向 import 安全。
from . import live_routes
# RT_arch R4：实时调度阶段层（选帧/fast 判定/识别调用/结果落位，逐字搬出，运行时仍经 live_server 命名空间取模块级名）
from . import live_worker

from .capabilities import (
    RuntimeConfig,
    env_flag_live,
    env_release_hits,
    runtime_config_from_env,
)
from .dead_ledger import filter_dead_history_rows
from .dead_slots import DeadSlotLedger
from .river_ledger import (
    BowlViewGate,
    RiverHistoryStabilizer,
    apply_strict_lock_policy,
    apply_strict_lock_policy_v2,
)
from .fp_filter_cand import apply_fp_filter
from .diagnostics import DiagnosticsRecorder, diag_log_path, target_from_row
from .game_io import GameDocument
from .glasses import (
    MELD_ACTIONS,
    UNKNOWN_ZONE,
    build_event_from_payload,
    build_glasses_view,
    find_mark_issues,
    list_ruleset_options,
    load_ruleset_config,
    normalize_hand_input,
    ruleset_meta,
)
from .glasses_page import render_glasses_page, render_landing_page
from .learning import (
    AnnotationLearner,
    add_mark,
    annotations_count,
    apply_annotation_overrides,
    apply_corrections_to_auto,
    clear_corrections,
    clear_recognition_data,
    delete_annotation,
    delete_correction,
    delete_mark,
    delete_recognition_event,
    delete_recognition_events_near,
    get_recognition_event,
    latest_hand_snapshot,
    learning_summary,
    legacy_summary,
    list_annotations,
    list_corrections,
    list_recognition_events,
    load_mark_events,
    lookup_track_fix,
    mark_non_tile_rows,
    purge_legacy,
    record_annotation,
    record_hand_correction,
    record_table_correction,
    recognition_summary,
    save_hand_snapshot,
    save_recognition_rows,
    saved_max_ids,
    saved_near,
    update_recognition_event,
    update_recognition_event_player,
)
from .learning import TileLearner
from .live import (
    SIM_MODE,
    SYNC_MODE,
    LiveAnalysisSession,
    discard_records_csv_bytes,
)
from .live_page import render_live_page
from .rules import get_tile_spec
from .tile_vote import TileVoter
from .table_memory import (
    HandLock,
    HandStabilizer,
    TableMemory,
    _small_gray,
    estimate_motion,
    tile_distance,
    warp_box,
)
from .table_regions import (
    RegionLock,
    build_region_lock,
    detect_hand_origin,
    load_region_lock,
    meld_zone_of_box,
    save_region_lock,
    should_relock,
    skin_mask,
    warp_region_lock,
)
from .video import read_frame_at_time, video_info

# SERVER_arch：MJPEG 推流/OpenCV 预热与本地开关辅助已拆至单一职责模块；此处 re-export
# 保证 `from mahjong.live_server import ...` 全部既有路径与符号身份不变。
from .live_mjpeg import (  # noqa: E402,F401
    cv2, _require_cv2, _iter_mjpeg, _VIDEO_SIZE_CACHE, _VIDEO_SIZE_LOCK, _video_size_cached,
)

# 视觉预热带进程内可变全局状态（_vision_warmup_started），保留在 live_server.py 避免门面 re-export 值分歧
_vision_warmup_lock = threading.Lock()
_vision_warmup_started = False


def _ensure_vision_warmup() -> None:
    """进程内只预热一次自动识别模型（首次推理 ONNX 需要数秒）。"""
    global _vision_warmup_started
    with _vision_warmup_lock:
        if _vision_warmup_started:
            return
        _vision_warmup_started = True

    def _run() -> None:
        try:
            from .vision_auto import get_vision_engine

            get_vision_engine().warmup()
        except Exception:
            return

    threading.Thread(target=_run, daemon=True, name="glasses-vision-warmup").start()

from .live_server_flags import (  # noqa: E402,F401
    _fast_bucket_fix_enabled, _live_turn_recovery_enabled, _live_tracking_enabled,
    _lock_recheck_budget, _row_box_current, _refresh_moved_enabled,
    _strong_refresh_enabled, _tentative_min_conf, _env_flag,
    _history_preload_enabled, _owner_enabled_default, _play_dense_enabled,
    _is_new_discard_row, _has_new_discard_track, _ov_flag_tail,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
DEFAULT_GAMES_DIR = PROJECT_ROOT / "data" / "games"
VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm")

# 自动识别结果的“新鲜度”：
# - 与当前时间差 <= AUTO_FRESH_TOL 视为实时；
# - 播放时识别线程偶尔落后（视频推流与识别共用 CPU），差值 <= AUTO_STALE_TOL 仍展示，
#   由 HUD 标注“滞后约 X 秒”，避免整块面板退回“等待识别”；
# - 超过 AUTO_STALE_TOL（例如拖动进度条跳到很远的时点）才丢弃旧结果、回到等待状态。
AUTO_FRESH_TOL = 3.0
AUTO_STALE_TOL = 8.0
AUTO_FAST_LAG = 1.8   # 上一帧处理期间目标时间前进超过该值 → 本帧走快速模式（跳过桌面牌复核）




# 手牌锁定后不再逐帧重认：每隔这么久才完整识别一次手牌（发现出牌/摸牌、允许重锁），
# 其余帧跳过整条手牌分支（省 ~0.45s/帧，播放时识别更跟得上）；手牌框沿用上一帧做横带过滤。
HAND_RECHECK_GAP = 1.2   # 手牌锁定后每隔多少秒复核一次（默认由 3.5 缩短到 1.2，见 MAHJONG_HAND_RECHECK_GAP）
HAND_RECHECK_GAP_LEGACY = 3.5
# 关键帧门控（Step 3）：桌面 ROI 与上一帧几乎没变化时跳过 ROI 局部放大检测（省 ~170ms/帧），
# 变化大或超过 ROI_GAP 时立即做；检测/跟踪仍逐帧进行（整帧跳过会打断跟踪连续性，已实测否决）。
# 0.5s 采样实测：40–100s 约 27% 帧、280–320s 约 23% 帧桌面平均绝对差 < 8。
KEYFRAME_DIFF = 8.0      # 桌面 ROI 平均绝对差低于该值视为画面几乎没变（0..255）
ORIGIN_CAPTURE_MIN_CONF = 0.60  # 与 TableMemory.origin_min_conf 对齐；0.72 以上才会成为强归属
ORIGIN_CAPTURE_MIN_SAMPLES = 2
# Step 5A：播放中出牌追拍 / 手来向 v2 增强（env MAHJONG_PLAY_DENSE / MAHJONG_ORIGIN_V2 一键回退）
ORIGIN_FRESH_WINDOW = 1.2      # first_t 在此窗口内的轨迹视为“新出牌”，允许算手来向（不被 known 跳过）
PENDING_ORIGIN_TTL = 2.0       # 追拍算出的 origin 待回填有效期（秒）
PLAY_DENSE_GAPS = (-0.6, -0.3)   # DS R5：追拍帧相对本帧的时间偏移（秒，历史窗口）。出牌落定前的
# 0.3~0.6s 才是"手→桌面"过程画面（手来向证据源）；旧值 (0.3, 0.6) 是未来帧，被"禁止读未来帧"
# 铁律守卫（tt > run_t 跳过）全杀 → grabbed 恒 0（RT beat 60–160s aux 读取 0 自证），特性死置。
PLAY_DENSE_MAX_FRAMES = 2      # 每个出牌事件最多补 2 帧
PLAY_DENSE_MIN_INTERVAL = 2.0  # 两次追拍的全局最小间隔（秒）
PLAY_DENSE_MAX_LAG = 1.5       # 结果已落后目标超过该值就不再补帧（不追赶）
ORIGIN_MIN_AREA_FRAC = 0.0006  # 运动肤色块最小面积占画面比
ORIGIN_LINK_PX = 48.0          # 跨帧手部位移关联半径（640 宽尺度）
# Step 5A-R2：v2.1 校准层（env MAHJONG_ORIGIN_CALIB 一键回退）
ORIGIN_CALIB_TABLE = ((0.0, 0.0), (0.30, 0.30), (0.45, 0.45), (0.55, 0.62),
                      (0.65, 0.72), (0.80, 0.82), (1.0, 0.92))
ORIGIN_B_VETO = 0.65           # B 窗口强到该值且与 A 冲突时，整窗判歧义（否决）
ORIGIN_WINDOW_A = (-0.4, 0.4)  # A 窗口：t±0.4 全帧
ORIGIN_WINDOW_B = (-0.65, 0.0)  # DS R5：B 窗口随追拍历史化翻转：t-0.6/-0.3 追拍段（原 (0.0, 0.65) 未来段已死置）
# “回放已保存结果”是按时段混合的：只有当前时间点 ±该窗口内有保存的事件/手牌快照才回放，
# 其余时段照常实时识别并继续保存；saved_mode 只是用户手动开关（默认关）。
SAVED_NEAR_TOL = 5.0
# 手动手牌纠正只作用于保存时前后这么多秒：不能一次保存就把整段视频的手牌都锁成同一组
MANUAL_HAND_WINDOW = 3.0


class ApiError(ValueError):
    """接口拒绝请求时附带机器可读的 ``code``（前端据此决定是提示还是二次确认）。"""

    def __init__(self, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# 自动识别后台线程（每个眼镜会话一个）
# ---------------------------------------------------------------------------



# （RT_arch R7：`_boxes_near` 已逐字搬至 live_correct.py，原名由 live_correct 尾部回填到本模块 globals）


# （RT_arch R7：`_collapse_overlapping_table_rows` 已逐字搬至 live_correct.py，原名由 live_correct 尾部回填到本模块 globals）


# （RT_arch R6：`_manual_hand_active` 已逐字搬至 live_saved.py，原名由 live_saved 尾部回填到本模块 globals）


# （RT_arch R7：`_exclude_meldzone_ledger_rows` 已逐字搬至 live_correct.py，原名由 live_correct 尾部回填到本模块 globals）


# （RT_arch R7：`_find_track_for_correction` 已逐字搬至 live_correct.py，原名由 live_correct 尾部回填到本模块 globals）


# （RT_arch R7：`_patch_auto_rows_for_correction` 已逐字搬至 live_correct.py，原名由 live_correct 尾部回填到本模块 globals）


# （RT_arch R7：`_find_track_for_item` 已逐字搬至 live_correct.py，原名由 live_correct 尾部回填到本模块 globals）


# （RT_arch R7：`table_marks` 已逐字搬至 live_correct.py，原名由 live_correct 尾部回填到本模块 globals）




# （RT_arch R8：`_ensure_table_memory` 已逐字搬至 live_sync.py，原名由 live_sync 尾部回填到本模块 globals）


# （RT_arch R8：`_sync_marks` 已逐字搬至 live_sync.py，原名由 live_sync 尾部回填到本模块 globals）


# （RT_arch R8：`_sync_auto_from_memory` 已逐字搬至 live_sync.py，原名由 live_sync 尾部回填到本模块 globals）




# （RT_arch R6：`_saved_cutoff` 已逐字搬至 live_saved.py，原名由 live_saved 尾部回填到本模块 globals）


# （RT_arch R6：`_saved_effective_at` 已逐字搬至 live_saved.py，原名由 live_saved 尾部回填到本模块 globals）


# （RT_arch R6：`_build_saved_auto` 已逐字搬至 live_saved.py，原名由 live_saved 尾部回填到本模块 globals）


# （RT_arch R8：`_sync_track_events` 已逐字搬至 live_sync.py，原名由 live_sync 尾部回填到本模块 globals）


# （RT_arch R8：`_record_diag_frame` 已逐字搬至 live_sync.py，原名由 live_sync 尾部回填到本模块 globals）


# （RT_arch R5：`_origin_hint_usable` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）


# ---------------------------------------------------------------------------
# Step 5A：手来向 v2（放牌后回收窗口也能判来向）+ 播放中出牌追拍
# ---------------------------------------------------------------------------



# （RT_arch R5：`_origin_calib_enabled` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）


# （RT_arch R5：`_side_from_origin_vector` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）


_ORIGIN_SIDE_TO_PLAYER = {"bottom": "我", "left": "上家", "top": "对家", "right": "下家"}


# （RT_arch R5：`_origin_moving_skin_blobs` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）


# （RT_arch R5：`_origin_pick_samples` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）


# （RT_arch R5：`_origin_skin_blobs` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）


# （RT_arch R5：`_estimate_origin_enhanced` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）




# （RT_arch R8：`_dense_frames_tail` 已逐字搬至 live_sync.py，原名由 live_sync 尾部回填到本模块 globals）


# （RT_arch R8：`_pop_pending_origin` 已逐字搬至 live_sync.py，原名由 live_sync 尾部回填到本模块 globals）


# （RT_arch R5：`_origin_calib_conf` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）


# （RT_arch R5：`_origin_window_frames` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）


# （RT_arch R5：`_origin_blob_side_prior` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）


# （RT_arch R5：`_origin_predict_window` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）


# （RT_arch R5：`_estimate_origin_calibrated` 及其上方注释逐字搬至 live_origin.py，live_server re-export 原名）




def _apply_river_tail_view(
    record: "LiveSessionRecord",
    hist_out: Sequence[Mapping[str, Any]],
    *,
    t: float,
    motion: Any = None,
    copies: Optional[Mapping[str, int]] = None,
    all_tr: Sequence[Any] = (),
    bowl_box: Any = None,
) -> list[dict[str, Any]]:
    """`table_history` 过滤链末端的纯视图治理：骰盅内碗过滤 + 牌河顺序/墓碑稳定器（可独立开关回退）。

    不改变 `history_rows → _drop_stale_occluded_history → filter_dead_history_rows →
    _filter_hand_band_history → apply_fp_filter → _exclude_meldzone_ledger_rows` 的固定链顺序。
    """
    out = [dict(r) for r in (hist_out or ())]
    _excl: Any = None
    if bowl_box and _env_flag("MAHJONG_BOWL_VIEW_GATE", "1"):
        _bvg = getattr(record, "_bowl_view_gate", None)
        if _bvg is not None:
            out = _bvg.filter_rows(out, bowl_box)
            _excl = _bvg.exclude_circle(bowl_box)
    # 副露守卫 + 手牌顶边细条过滤（2026-12-28，MAHJONG_MELD_GUARD=0 可回退）：
    # 固定副露带多边形只覆盖早期机位；镜头移动后副露排落在多边形外会被当成“打出的牌”进未归属
    # （1x 实测 156–166s 的 1万、196–206s 的 7筒/1筒/1万/5万）。这里按用户规则（3 张一样=碰、
    # 3 张同花色连续=吃（任意顺序）、4 张一样=杠）在副露候选区域里识别副露排并把整排从牌河剔除；
    # 同时剔除屏幕下部“立着手牌顶边”被误检成的细横条（1x 实测 133s 的 9万/9条）。
    if _ov_flag_tail(record, "MAHJONG_MELD_GUARD", "1"):
        with contextlib.suppress(Exception):
            from .meld_guard import MeldGuardState, apply_meld_guard, filter_hand_edge_slivers
            _fw, _fh = _video_size_cached(record.video_path)
            _fw = int(_fw or 1920)
            _fh = int(_fh or 1080)
            if _ov_flag_tail(record, "MAHJONG_HAND_EDGE_SLIVER_GUARD", "1"):
                out = filter_hand_edge_slivers(out, _fw, _fh)
            _mg = getattr(record, "_meld_guard_state", None)
            if _mg is None:
                _mg = MeldGuardState(min_hits=2)
                record._meld_guard_state = _mg
            out, _new_melds = apply_meld_guard(
                out, all_tr, t=float(t), frame_w=_fw, frame_h=_fh,
                memory=getattr(record, "table_memory", None), state=_mg,
            )
            if _new_melds:
                record._meld_guard_added = int(getattr(record, "_meld_guard_added", 0) or 0) + len(_new_melds)
    if _ov_flag_tail(record, "MAHJONG_RIVER_STABILIZER", "1") and not _env_flag("MAHJONG_DEAD_SLOT_LEDGER", "0"):
        _rstable = getattr(record, "_river_stabilizer", None)
        if _rstable is None:
            _rstable = RiverHistoryStabilizer()
            record._river_stabilizer = _rstable
            # 每次新建稳定器递增 epoch，通知前端同步清空“本会话已播报 key”集合
            record._river_epoch = int(getattr(record, "_river_epoch", 0) or 0) + 1
        out = _rstable.update(out, float(t), motion=motion, copies=copies, tracks=all_tr, exclude_circle=_excl)
    # 非冻名短时保持 + 显示身份复用候选（MAHJONG_RIVER_DISPLAY_HOLD 默认 0 关，支持 record.flag_overrides）
    if _ov_flag_tail(record, "MAHJONG_RIVER_DISPLAY_HOLD", "0"):
        from .river_live_preset import RiverDisplayHold, ov_float as _rlf
        _hold = getattr(record, "_river_display_hold", None)
        if _hold is None:
            _hold = RiverDisplayHold(
                hold_s=_rlf(record, "MAHJONG_RIVER_HOLD_S", 1.2),
                match_px=_rlf(record, "MAHJONG_RIVER_HOLD_MATCH_PX", 26.0),
                relink_px=_rlf(record, "MAHJONG_RIVER_RELINK_PX", 26.0),
                relink_s=_rlf(record, "MAHJONG_RIVER_RELINK_S", 12.0),
            )
            record._river_display_hold = _hold
            record._river_epoch = int(getattr(record, "_river_epoch", 0) or 0) + 1
        _ep0 = _hold.epoch
        out = _hold.update(out, float(t), motion=motion, copies=copies, all_tr=all_tr, exclude_circle=_excl)
        if _hold.epoch != _ep0:
            record._river_epoch = int(getattr(record, "_river_epoch", 0) or 0) + 1
    # RT 第十轮：纯显示墓碑（默认关）。只在视图末端给消失 ≥0.45s 且 <ttl 的行加灰显占位，
    # 零 TableMemory 交互、零牌名回填；治 _drop_stale_occluded_history 单帧漏检剔除的 blink。
    if _ov_flag_tail(record, "MAHJONG_DISPLAY_TOMBSTONE", "0"):
        with contextlib.suppress(Exception):
            from .display_tombstone import DisplayTombstone
            from .river_live_preset import ov_float as _rlf_dt
            _dt = getattr(record, "_display_tombstone", None)
            if _dt is None:
                _dt = DisplayTombstone(
                    ttl_s=_rlf_dt(record, "MAHJONG_DISPLAY_TOMBSTONE_TTL", 3.0),
                    gap_s=_rlf_dt(record, "MAHJONG_DISPLAY_TOMBSTONE_GAP", 0.45),
                )
                record._display_tombstone = _dt
            out = _dt.update(out, float(t))
    # RT 第十五轮：死牌冻结显示表（默认关）。落账事件驱动：仅落账事件改变显示表，
    # 无事件帧输出上一表深拷贝（零跳动）；开关 0 时 If 门短路不 import，输出逐字节一致。
    # RT 第十六轮 v2 双轨（接口 dead_freeze_interface_v2.md）：V2=1 时 track_motion=
    # True（牌名顺序仍冻结、框位置按 motion 轻随动、同 seq 观测重现回填 dead_refill
    # 标注）；removed 仍唯一移除通道。开时产 res["dead_freeze_rows"] 增量键（glasses
    # 消费成 view["dead_freeze_v2"]→HUD renderDeadFreeze）；默认关不加键。
    # （并行披露：本块 v2 扩展首次落位后被 DS CENTRAL_REZOOM/DD MELD_SIDEBAND 块
    # 同位写入覆盖丢失一次，按 R16 留痕重放恢复——与 DD 侧披露同型事故。）
    if _ov_flag_tail(record, "MAHJONG_DEAD_FREEZE_VIEW", "0"):
        from .dead_freeze_view import DeadFreezeView
        _dfv = getattr(record, "_dead_freeze_view", None)
        if _dfv is None:
            from .river_live_preset import ov_float as _rlf_dfv
            _dfv = DeadFreezeView(
                freeze_delay_s=_rlf_dfv(record, "MAHJONG_DEAD_FREEZE_DELAY", 2.0),
                track_motion=_ov_flag_tail(record, "MAHJONG_DEAD_FREEZE_V2", "0") == "1",
            )
            record._dead_freeze_view = _dfv
            record._river_epoch = int(getattr(record, "_river_epoch", 0) or 0) + 1
        out = _dfv.update(out, float(t), motion=getattr(record, "_last_motion", None))
        res["dead_freeze_rows"] = {
            "enabled": True, "mode": "v2" if _dfv.track_motion else "v1",
            "frozen_n": len(_dfv._table) if hasattr(_dfv, "_table") else 0,
            "added_n": int(getattr(_dfv, "added_n", 0) or 0),
            "removed_n": int(getattr(_dfv, "removed_n", 0) or 0),
            "refill_n": int(getattr(_dfv, "refill_n", 0) or 0),
            "rows": list(out) if isinstance(out, list) else [],
        }
    return out


def _hs_stable_min_env() -> int:
    """DS R9#1（P1）：MAHJONG_HS_STABLE_MIN 解析（默认 ""→2 构造默认，逐字节等价）。

    非法值回退 2（保守，不抛异常）。开关语义与 flags.py FLAG_DEFAULTS 登记一致。
    """
    raw = str(os.environ.get("MAHJONG_HS_STABLE_MIN", "") or "").strip()
    if not raw:
        return 2
    try:
        v = int(raw)
    except ValueError:
        return 2
    return v if v >= 0 else 2


def _auto_worker(record: "LiveSessionRecord") -> None:
    """持续识别 ``record.target_t`` 指向的画面，把结果写入 record.auto_result。

    识别链路：模型逐帧检测/分类 → 非牌面过滤 → 负样本自动忽略（像用户忽略过的东西就不算牌）
    → 牌桌记忆（跟踪 + 证据锁定 + 按轮转规则判定归属 + 4 张规则）→ 只把结果给 HUD。
    已锁定的牌后续帧只匹配位置、不再重新分类，也不会被改牌名/改归属；只有新出现的牌才做分类
    并累加证据；一张牌要连续看到几帧、确认是真的，才会去判定“是谁打的”。
    """
    try:
        from .vision_auto import get_vision_engine, install_thread_muted_stdout
        from .video import VideoFrameReader

        # 推理库的进度输出只静音识别线程自己，不连坐 HTTP 线程 / 日志的输出
        install_thread_muted_stdout()
    except Exception as exc:  # pragma: no cover
        record.auto_status = "unavailable"
        record.auto_error = str(exc)
        return
    engine = get_vision_engine()
    if not engine.available:
        record.auto_status = "unavailable"
        record.auto_error = "自动识别模型文件缺失（models/ 下需要 3 个 ONNX 模型，见 models/README.md）"
        return
    # 会话级参数快照写入 worker 线程局部（供 engine 实例包装器与 fast 开关隔离读取）
    from .river_live_preset import set_worker_flag_overrides as _set_wfov
    _set_wfov(getattr(record, "flag_overrides", None))
    # CPU 检测提速与非 fast 检测模式覆盖候选（均默认关，不修改类 AST）
    with contextlib.suppress(Exception):
        from .river_live_preset import maybe_install_cpu_speedup, install_normal_table_mode_hook, ov_flag as _ovf_init
        install_normal_table_mode_hook(engine)
        maybe_install_cpu_speedup(engine, enabled=_ovf_init(record, "MAHJONG_CPU_SPEEDUP", "0"))
    record.auto_status = "warming"
    if not engine.warmup():
        record.auto_status = "unavailable"
        record.auto_error = engine.load_error or "模型预热失败"
        return
    record.auto_status = "running"
    reader = None
    reader_aux = None   # 辅助读帧器：补帧/探针/追拍专用，避免污染主 reader 的顺序游标

    def _aux_read(ts: float) -> Any:
        """用独立解码器读非主帧时刻（t±0.35 探针、t+0.3/0.6 补帧、出牌追拍）。

        主 reader 只按递增的目标时间读帧，保持顺序 grab（~95ms/帧）。若混用同一解码器，
        补帧/追拍把游标推到 t+0.6 后，下一主帧（t+0.4）只能重新 seek（~325ms/帧）。
        """
        nonlocal reader_aux
        if not _env_flag("MAHJONG_AUX_READER", "1"):
            return reader.read_at(ts)   # 回退旧行为：补帧/追拍与主帧共用同一解码器
        if reader_aux is None:
            reader_aux = VideoFrameReader(record.video_path)
        return reader_aux.read_at(ts)

    rules0 = record.doc.effective_rules()
    _copies_map: dict[str, int] = {}
    with contextlib.suppress(Exception):
        _copies_map = {str(k): int(v) for k, v in (get_tile_spec(rules0).copies or {}).items()}
    turn_order = tuple(rules0.get("turn_order") or ("我", "下家", "对家", "上家"))
    setup = getattr(record.doc, "setup", None) or {}
    dealer = str(setup.get("dealer") or turn_order[0])

    memory = _ensure_table_memory(record)
    record.table_memory = memory
    # 死牌锁名策略（实例级，不改类定义）：已锁定牌名不再被 refresh/reid/4张规则改写；配合 MAHJONG_LOCK_RECHECK=0 不再重认
    # v2 候选（MAHJONG_STRICT_LOCK_V2=1，默认 0）：未成熟轨迹允许小额定向复核改错，认熟后永久冻名
    if _env_flag("MAHJONG_STRICT_LOCK_V2", "0"):
        apply_strict_lock_policy_v2(
            memory,
            min_hits=int(float(os.environ.get("MAHJONG_STRICT_LOCK_V2_MIN_HITS", "6") or "6")),
            min_age_s=float(os.environ.get("MAHJONG_STRICT_LOCK_V2_AGE_S", "2.0") or "2.0"),
            min_share=float(os.environ.get("MAHJONG_STRICT_LOCK_V2_SHARE", "0.55") or "0.55"),
            recheck_budget=int(float(os.environ.get("MAHJONG_STRICT_LOCK_V2_BUDGET", "4") or "4")),
        )
    else:
        apply_strict_lock_policy(memory)
    # 视图/锁名质量默认关候选（仅显式开启或会话 flag_overrides 开启时安装到本实例，默认 0 行为不变）
    from .river_live_preset import ov_float as _rl_env_float, ov_flag as _rl_env_flag, ov_get as _rl_ov_get
    if _rl_env_flag(record, "MAHJONG_CLEAN_COPIES_FIXES", "0"):
        with contextlib.suppress(Exception):
            from .river_live_preset import install_clean_copies_fixes
            install_clean_copies_fixes(memory)
    if _rl_env_flag(record, "MAHJONG_RELEASE_DRIFTED_LOCK", "0"):
        with contextlib.suppress(Exception):
            from .locked_label_audit import install_displaced_track_release
            install_displaced_track_release(
                memory, enabled=True,
                config={
                    "release_px": _rl_env_float(record, "MAHJONG_RELEASE_DRIFT_PX", 45.0),
                    "streak_required": int(_rl_env_float(record, "MAHJONG_RELEASE_DRIFT_STREAK", 2)),
                },
                release_to_gone=_rl_env_flag(record, "MAHJONG_RELEASE_TO_GONE", "0"),
            )
    if _rl_env_flag(record, "MAHJONG_SURGICAL_REFRESH", "0"):
        with contextlib.suppress(Exception):
            from .river_live_preset import install_surgical_label_refresh
            install_surgical_label_refresh(
                memory, enabled=True,
                min_cls_conf=_rl_env_float(record, "MAHJONG_SURGICAL_MIN_CLS_CONF", 0.85),
                max_anchor_shift_px=_rl_env_float(record, "MAHJONG_SURGICAL_ANCHOR_PX", 25.0),
            )
    # 主线 r12：reid 票池时间卫生（DD R14，默认 0）。严格锁口径离线稠密 PROD +8.35/+10.61/+9.66、
    # 稀疏 +0.68/+0.96/+1.27（零改名，prune 陈旧 reid 票）。必须装在 R12 之前（内层重写票池，
    # R12 读 history_rows 时才看得到干净票池）。换绑清票默认关（离线实测有害）。
    if _rl_env_flag(record, "MAHJONG_REID_POOL_HYGIENE", "0"):
        with contextlib.suppress(Exception):
            from .ml_r14_reid_pool_hygiene_cand import install_ml_r14_reid_pool_hygiene
            install_ml_r14_reid_pool_hygiene(
                memory, enabled=True,
                config={
                    "reid_window_s": _rl_env_float(record, "MAHJONG_REID_WINDOW_S", 5.0),
                    "clear_on_rebind_jump": _rl_env_flag(record, "MAHJONG_REID_JUMP_CLEAR", "0"),
                },
            )
    # RT 第九轮：OCCLUDED 漏检计数封顶（默认关）。churn tracer 归因：42 个 removed 事件
    # 中 31 个无退役记录，系 _drop_stale_occluded_history(max_misses=8) 单帧漏检误剔的
    # 视图抖动；封顶只动 misses 计数，不动 label/seq/first_t/box 与转 _gone 逻辑。
    if _rl_env_flag(record, "MAHJONG_MISS_DECAY", "0"):
        with contextlib.suppress(Exception):
            from .rt_miss_decay_cand import install_miss_decay
            install_miss_decay(memory, enabled=True,
                               cap=int(_rl_env_float(record, "MAHJONG_MISS_DECAY_CAP", 8)))
    # RT 第十二轮：双冻结 occluded 行视图保留（默认关）。blink 主因=filter_dead_history_rows
    # 隐藏 occluded 行（46.8% 是 locked+settled 名位双冻结）；开关开时按 worker 线程 TLS 分流到
    # filter_dead_history_rows_keep（原函数 AST 守卫钉死不动），其余线程逐字原行为；零 TableMemory 交互。
    if _rl_env_flag(record, "MAHJONG_OCCLUDED_KEEP", "0"):
        with contextlib.suppress(Exception):
            from .dead_ledger_engine import _install_occluded_keep
            _install_occluded_keep(enabled=True)
    # RT 第十三轮：盲区帧状态卫生（默认关）。运动模糊/检测全盲瞬间跳过 misses 累加与
    # TENTATIVE→OCCLUDED 迁移（实例级包装 memory.update 前后快照还原 misses/state 两字段，
    # label/box/seq/退役零碰）；治 86.1s 型运动模糊帧的纯检测漏检 blink。
    if _rl_env_flag(record, "MAHJONG_BLIND_FRAME_GUARD", "0"):
        with contextlib.suppress(Exception):
            from .rt_blind_frame_cand import install_blind_frame_guard
            install_blind_frame_guard(
                memory, enabled=True,
                shift_thr_px=_rl_env_float(record, "MAHJONG_BLIND_SHIFT_PX", 25.0))
    # RT 第八轮：检测调度去重（默认关）。meld 帧把中央 ROI + 两条副露带 ROI 合并为一次宽覆盖
    # 调用（4 次 D-FINE → 3 次），非 meld 帧逐字不变。真机 corr(n_raw_frames, P)=+0.81 吞吐杠杆。
    if _rl_env_flag(record, "MAHJONG_RT_DETECT_SCHED", "0"):
        with contextlib.suppress(Exception):
            from .rt_detect_sched_cand import install_rt_detect_sched
            install_rt_detect_sched(engine, enabled=True)
    # RT 1500 轮：known 匹配探针（默认关）。1400 轮遗留：known 命中率 68-73% 与 misses==0
    # 行占比 89% 的差额卡在「locked_boxes 资格过滤」还是「_box_in_known 匹配容差」——
    # 探针在 _stage_table_refine 层对未命中行记录与 known 的 IoU/中心距画像，分
    # tolerance_miss（放宽容差即命中，K1 改容差头）与 truly_new（资格过滤/真新牌，K1 改
    # 供给头）。纯观测零判定交互；数据决定 K1（~13ms/帧）改哪头。
    if _rl_env_flag(record, "MAHJONG_KNOWN_MATCH_PROBE", "0"):
        with contextlib.suppress(Exception):
            from .rt_known_match_probe import install_known_match_probe
            install_known_match_probe(engine, enabled=True)
    # 主线 r10：陈旧错名行释放+新行接手（ML R12，默认 0，行为不变；绝不改 label，只退役+接手保 seq/first_t）
    if _rl_env_flag(record, "MAHJONG_ML_R12_RELEASE", "0"):
        with contextlib.suppress(Exception):
            from .ml_r12_stale_release_cand import install_ml_r12_release
            install_ml_r12_release(
                memory, enabled=True,
                config={
                    "reid_evidence_enabled": _rl_env_flag(record, "MAHJONG_ML_R12_REID_EVIDENCE", "1"),
                    "max_per_frame": int(_rl_env_float(record, "MAHJONG_ML_R12_MAX_PER_FRAME", 2)),
                    "handover_seq": _rl_env_flag(record, "MAHJONG_ML_R12_HANDOVER_SEQ", "1"),
                },
            )
    _sync_marks(record)   # 当前会话内的标记（历史回放默认已由铁律开关关闭）：能对上桌上已有的牌就绑上
    hand_stab = HandStabilizer(
        # DS R9#1（P1）：stable_min 数值覆盖（MAHJONG_HS_STABLE_MIN，默认 ""→构造默认 2，
        # 逐字节等价）。密集出牌段形态达标事件全被 stable_min=2 拦（r8_hs_supply_profile：
        # 连续两帧手牌完全一致不可达），设 "1"/"0" 豁免稳定门提升外源 hint 供给，
        # 假阳性由既有 MAHJONG_HAND_HINT_TILE_CHECK+F8 兜底。构造参数注入不动
        # HandStabilizer 方法体（TABLE_arch 守卫钉住整类 AST，零侵入）；
        # 本调用点关键词入 server 守卫 _DEFAULT_OFF_HOOKS 白名单（剥后与拆前逐字一致）。
        stable_min=int(_hs_stable_min_env()),
    )
    record.hand_stabilizer = hand_stab
    hand_tracker = HandEvidenceTracker()   # Step 5A-R3：手牌出牌证据 v2（MAHJONG_HAND_V2=0 时不用）
    record.hand_tracker = hand_tracker   # DS 1400 轮 F3：暴露给 POST /hand 手动改牌 reset 用
    hand_lock = HandLock()
    if record.own_hand:
        hand_lock.reset(record.own_hand, locked=True)
    record.hand_lock = hand_lock
    tile_voter = TileVoter()   # 跨帧牌名多数投票（手牌）：同一位置最近窗口内的多次识别做多数票
    record.tile_voter = tile_voter
    region_lock: Optional[RegionLock] = load_region_lock(record.video_path, record.learning_dir)
    record.region_lock = region_lock
    learner = TileLearner(record.learning_dir)   # 用户忽略过的误检外观（负样本）

    def _embed(crop: Any) -> Any:
        fn = getattr(engine, "embed_crop", None)
        if fn is None:
            return None
        try:
            return fn(crop)
        except Exception:
            return None

    ann_learner = AnnotationLearner(record.learning_dir, embed_fn=_embed)   # “我教过的牌”样本
    record.annotation_learner = ann_learner
    prev_gray: Any = None
    recent_frames: deque = deque(maxlen=10)      # 最近 2~3 秒的小图，用于判断手从哪一侧伸进来
    pending_origins: list[dict[str, Any]] = []   # Step 5A：播放追拍算好的手来向，待下一帧按框回填
    last_play_dense_t: float = -1e9              # 上次追拍时间（全局频率上限 PLAY_DENSE_MIN_INTERVAL）
    saved_keys: set[tuple] = set()
    with contextlib.suppress(Exception):
        for ev in list_recognition_events(record.video_path, learning_dir=record.learning_dir):
            saved_keys.add((round(float(ev["t"]), 1), str(ev["tile"]), str(ev["player"] or "?")))
    last_hand_sig: Optional[str] = None
    last_hand_save_t: Optional[float] = None
    last_hand_boxes: list[list[float]] = []   # 上一帧识别到的手牌框（快速帧跳过手牌识别时做横带过滤用）
    last_hand_full_t: float = -1e9            # 上一次完整识别手牌的时间（锁定后按 HAND_RECHECK_GAP 复核）
    hand_skipped_run: int = 0                # 自上次完整手牌帧以来连续跳过手牌的帧数（防低帧率/追帧下每帧都复核手牌自锁）
    last_roi_t: float = -1e9                  # 上一次做中央牌堆局部放大检测（ROI）的时间
    ROI_GAP = _rl_env_float(record, "MAHJONG_ROI_GAP", 1.0)  # 动态播放时 ROI 局部放大检测的间隔（秒），默认 1.0 不变，支持会话覆盖
    resume_reset = False   # 刚从“回放已保存结果”切回实时：下一帧先清空牌桌记忆/手牌，避免拿旧状态续上
    applied_hand_melds: set[int] = set()   # R8-P4：已同步到手牌锁定的本家副露 id（每条只应用一次）
    hand_disp_order: list[str] = []         # R8-P15：手牌 HUD 物理显示顺序（跨帧保持，避免回退成花色排序）

    def _store(res: dict[str, Any], bucket: int, fast: bool, t: Optional[float] = None,
               input_t: Optional[float] = None) -> None:
        # RT_arch R4：写回逻辑逐字搬至 live_worker._store_stage；此为薄委托（闭包 record 改为传参，调用点不变）
        live_worker._store_stage(record, res, bucket, fast, t, input_t)

    def _analyze(
        frame: Any, rules: Any, fast: bool, known_boxes: Optional[Sequence[Sequence[float]]] = None,
        skip_hand: bool = False, hand_boxes_hint: Optional[Sequence[Sequence[float]]] = None,
        roi: bool = True,
    ) -> dict[str, Any]:
        # RT_arch R4：逐字搬至 live_worker._analyze_stage（engine/record 改传参；known_boxes/ROI 门控语义不变）
        return live_worker._analyze_stage(engine, record, frame, rules, fast, known_boxes,
                                          skip_hand, hand_boxes_hint, roi)

    def _run(frame: Any, t: float, rules: Any, fast: bool, roi: bool = True) -> dict[str, Any]:
        """单帧识别 + 手牌锁定 + 牌桌记忆（区域锁定 / 手来向 / 轮转归属 / 吃碰杠 / 规则纠错）。"""
        nonlocal prev_gray, region_lock, last_hand_sig, last_hand_save_t, resume_reset, last_hand_boxes, last_hand_full_t, last_roi_t, applied_hand_melds, hand_disp_order, hand_skipped_run
        if resume_reset:
            # 中间一段是回放、没跑实时识别：牌桌记忆停在回放前，直接续上会把旧轨迹套到新画面
            with contextlib.suppress(Exception):
                memory.reset()
            _mh = list(record.own_hand) if _manual_hand_active(record, t) else []
            hand_stab.reset(_mh)
            hand_tracker.reset(_mh)
            hand_lock.reset(_mh)
            tile_voter.reset()
            applied_hand_melds.clear()
            prev_gray = None
            recent_frames.clear()
            pending_origins.clear()   # Step 5A：重置后待回填的手来向也作废（框位置已不可信）
            last_hand_boxes = []
            last_hand_full_t = -1e9
            hand_skipped_run = 0
            hand_disp_order = []
            record.dead_slot_ledger = None   # 回拖/回放切回实时：死牌账本随牌桌记忆一起清空重来
            record._river_stabilizer = None  # 牌河顺序稳定器同步清空，避免跨时间段残留槽位
            record._river_display_hold = None
            resume_reset = False
        last_t = memory.last_t
        jumped = last_t is not None and (t < last_t - 0.5 or t - last_t > memory.reset_gap)
        if jumped:
            prev_gray = None
            _mh = list(record.own_hand) if _manual_hand_active(record, t) else []
            hand_stab.reset(_mh)
            hand_tracker.reset(_mh)
            hand_lock.reset(_mh)
            tile_voter.reset()
            applied_hand_melds.clear()
            recent_frames.clear()
            last_hand_boxes = []
            last_hand_full_t = -1e9
            hand_skipped_run = 0
            hand_disp_order = []
            # 跳段（向前/向后大幅移动时点）：桌面记忆由 memory.update 自行 _reset，牌河稳定器也必须同步清空，
            # 否则旧时段的死牌槽位会被挂到新时段画面上（看起来像提前知道/残留旧牌）。
            record._river_stabilizer = None
            record._river_display_hold = None
        gray = _small_gray(frame, 640)
        motion = None
        if prev_gray is not None and gray is not None:
            with contextlib.suppress(Exception):
                motion = estimate_motion(
                    prev_gray, gray, orig_size=(frame.shape[1], frame.shape[0]),
                )
        prev_gray = gray
        frame_h, frame_w = frame.shape[:2]

        # 1) 区域锁定：开局自动找牌墙围出的范围；之后跟镜头运动；大范围转动时重新锁定
        with contextlib.suppress(Exception):
            if region_lock is None or region_lock.method == "fallback":
                candidate = build_region_lock(frame, t, video_path=record.video_path)
                if region_lock is None or candidate.method != "fallback":
                    region_lock = candidate
                    save_region_lock(record.video_path, region_lock, record.learning_dir)
                    record.region_lock = region_lock
                    record.region_locked_t = float(t)
            elif motion is not None and should_relock(region_lock, motion, frame_w, frame_h):
                region_lock = build_region_lock(frame, t, video_path=record.video_path)
                save_region_lock(record.video_path, region_lock, record.learning_dir)
                record.region_lock = region_lock
                record.region_locked_t = float(t)
            elif motion is not None:
                region_lock = warp_region_lock(region_lock, motion, frame_w, frame_h)
                record.region_lock = region_lock

        # 2) 记下最近几帧小图（手来向判定要看“新牌出现前 2~3 秒谁的手伸进来”）
        if cv2 is not None and frame is not None:
            with contextlib.suppress(Exception):
                sh, sw = frame.shape[:2]
                if sw > 0:
                    small = cv2.resize(frame, (640, max(1, int(round(sh * 640.0 / sw)))), interpolation=cv2.INTER_AREA)
                    recent_frames.append((float(t), small))
                    while recent_frames and float(t) - recent_frames[0][0] > 3.2:
                        recent_frames.popleft()

        known: list[list[float]] = []
        with contextlib.suppress(Exception):
            if _env_flag("MAHJONG_STRICT_LOCK_V2", "0") and memory is not None and hasattr(memory, "v2_pick_immature_recheck_ids"):
                recheck_ids = list(memory.v2_pick_immature_recheck_ids(t))
                known = memory.locked_boxes(motion, exclude_ids=recheck_ids)
            elif not fast:
                recheck_ids = []
                budget = _lock_recheck_budget()
                if memory is not None and budget > 0:
                    recheck_ids = memory.pick_recheck_ids(t, budget)
                known = memory.locked_boxes(motion, exclude_ids=recheck_ids)
            else:
                # fast 帧也传已锁定框：新牌做单方向分类复核时跳过这些位置（MAHJONG_FAST_NEW_CLS=0 时不影响结果）
                known = memory.locked_boxes(motion)
        # 手牌已经锁定、且不是手动纠正时段：除了每隔 HAND_RECHECK_GAP 秒（或 fast 帧之外）的复核帧，
        # 其余帧跳过整条手牌分支（省 ~0.45s/帧，播放时更跟得上）；完整识别帧仍会更新手牌、发现出牌/摸牌。
        _hgap_raw = str(_rl_ov_get(record, "MAHJONG_HAND_RECHECK_GAP") or "").strip()
        try:
            _hgap = float(_hgap_raw) if _hgap_raw else HAND_RECHECK_GAP
        except ValueError:
            _hgap = HAND_RECHECK_GAP
        # 手牌复核防自锁（MAHJONG_HAND_PACE_V2=1 默认，设 0 回退旧逻辑）：
        # 旧逻辑用播放时间 t-last_hand_full_t>=1.2s 判断，一旦追帧间隔 >1.2s 每帧都满足 → 91%~95% 帧都跑完整手牌分支
        # （单帧从 ~343ms 涨到 ~750ms，实测 _detect 274→576ms + 手牌分类 ~95ms），牌桌反而越更越慢。
        # 新逻辑：fast 追帧默认不做周期手牌复核；周期复核至少隔 2 个分析帧；手动纠错时段始终全量跑。
        _pace_v2 = _env_flag("MAHJONG_HAND_PACE_V2", "1")
        _hfallow = _env_flag("MAHJONG_HAND_FAST_RECHECK", "0" if _pace_v2 else "1")
        need_hand = _should_run_hand(
            pace_v2=_pace_v2, fast=fast, hand_locked=bool(hand_lock.locked),
            manual_active=_manual_hand_active(record, t), t=float(t),
            last_hand_full_t=float(last_hand_full_t), hgap=_hgap,
            skipped_run=int(hand_skipped_run),
            v2_pending=(_hand_v2_enabled() and hand_tracker.change_pending()),
            fast_recheck_allowed=_hfallow, v2_gap_s=_rl_env_float(record, "MAHJONG_HAND_V2_GAP_S", HAND_V2_RECHECK_GAP_S),
        )
        skip_hand = not need_hand
        hand_hint: list[list[float]] = []
        if skip_hand and last_hand_boxes:
            for _b in last_hand_boxes:
                _wb = warp_box(_b, motion) if motion is not None else None
                hand_hint.append(list(_wb or _b))
        res = _analyze(
            frame, rules, fast=fast, known_boxes=known, skip_hand=skip_hand,
            hand_boxes_hint=hand_hint or None, roi=roi,
        )
        if roi:
            last_roi_t = float(t)
        if res.get("hand"):
            with contextlib.suppress(Exception):
                last_hand_boxes = [list(r["box"]) for r in res["hand"] if r.get("box")]
            if not res.get("hand_skipped"):
                last_hand_full_t = float(t)
                hand_skipped_run = 0
            else:
                hand_skipped_run += 1
        elif skip_hand:
            hand_skipped_run += 1
        if res.get("hand_skipped"):
            # 跳过手牌识别时，把手牌状态按锁定手牌回填，保证稳定器/锁定器不会误以为“手牌消失”
            res["hand_tiles"] = list(hand_lock.tiles) if hand_lock.locked else []
        if record.auto_ignore and _history_preload_enabled("MAHJONG_TILE_LEARNER_FILTER"):
            # 历史误检外观样本过滤：默认关闭（实时识别不做提前记住的外观过滤）
            with contextlib.suppress(Exception):
                mark_non_tile_rows(res, frame, record.video_path, learner=learner)
        # “我手动框、系统学”外观样本覆盖：默认关闭，只允许当前帧真实模型输出进入记忆层
        if _history_preload_enabled("MAHJONG_ANNOTATION_OVERRIDE"):
            with contextlib.suppress(Exception):
                coll_boxes: list[list[float]] = []
                if memory is not None:
                    for row in memory.rows():
                        if not row.get("collision") or not row.get("box"):
                            continue
                        box = warp_box(row["box"], motion) if motion is not None else None
                        coll_boxes.append(box or list(row["box"]))
                apply_annotation_overrides(
                    res, frame, record.video_path, rules, learner=ann_learner,
                    collision_boxes=coll_boxes,
                )

        # 2.5) 合并几乎完全重叠的重复框（同一张牌两个检测框），避免实机牌桌记忆把它们当两条轨迹碰撞
        with contextlib.suppress(Exception):
            if isinstance(res.get("table"), list):
                res["table"] = _collapse_overlapping_table_rows(res["table"])

        # 3) 区域提示：把固定画面比例的区域猜测换成锁定的牌桌区域
        if region_lock is not None:
            for row in res.get("table") or []:
                rz = region_lock.zone_of_box(row.get("box"), frame_w, frame_h)
                if rz:
                    row["region_zone"] = rz
                    row["zone"] = rz

        # 4) 手来向：对还没锁定的新牌，回看最近几帧判断谁的手伸进来放的
        #    只有末尾有连续 >=3 帧的“密帧”（相邻间隔 <=0.45s，如暂停时 t/t+0.3/t+0.6 补帧、
        #    播放中出牌追拍帧）才用。Step 5A：
        #    - fresh_boxes：first_t 在 ORIGIN_FRESH_WINDOW 内的新轨迹即使已进 known 也允许算 origin
        #      （高置信首帧下一帧就进 known，旧逻辑轮不到它——而 origin 只在轨迹早期被采信）；
        #    - 优先 v2/校准层（放牌后回收窗口也能判来向），MAHJONG_ORIGIN_V2=0 回退旧实现；
        #    - 追拍帧算好的 pending_origins 按框回填（追拍发生在上一轮 _auto_worker 循环里）。
        table_rows = res.get("table") or []
        frames_list = _dense_frames_tail(recent_frames) if recent_frames else []
        fresh_boxes: set[tuple[int, int]] = set()
        if table_rows and memory is not None:
            with contextlib.suppress(Exception):
                for r in memory.rows():
                    if _is_new_discard_row(r, t):
                        b = r.get("box") or []
                        if len(b) >= 4:
                            fresh_boxes.add((int((float(b[0]) + float(b[2])) / 2.0),
                                             int((float(b[1]) + float(b[3])) / 2.0)))
        if table_rows and len(frames_list) >= 3:
            scale = 640.0 / float(frame_w) if frame_w else 1.0

            def _in_known(box: Sequence[float]) -> bool:
                cx = (float(box[0]) + float(box[2])) / 2.0
                cy = (float(box[1]) + float(box[3])) / 2.0
                # 新鲜出牌框：先于 known 判定，不跳过（Step 5A）
                if (int(cx), int(cy)) in fresh_boxes:
                    return False
                for kb in known:
                    if float(kb[0]) <= cx <= float(kb[2]) and float(kb[1]) <= cy <= float(kb[3]):
                        return False if (int(cx), int(cy)) in fresh_boxes else True
                return False

            use_v2 = _origin_v2_enabled()
            use_calib = use_v2 and _origin_calib_enabled()
            for row in table_rows:
                box = row.get("box")
                if not box or _in_known(box):
                    continue
                with contextlib.suppress(Exception):
                    sbox = [float(v) * scale for v in box[:4]]
                    origin = None
                    if use_calib:
                        # v2.1：A=t±0.4 全帧窗口为主，B=t→t+0.65 追拍窗口确认/否决
                        origin = _estimate_origin_calibrated(
                            _origin_window_frames(frames_list, t, *ORIGIN_WINDOW_A),
                            _origin_window_frames(frames_list, t, *ORIGIN_WINDOW_B), sbox)
                    elif use_v2:
                        origin = _estimate_origin_enhanced(frames_list, sbox)
                    else:
                        origin = detect_hand_origin(frames_list, sbox)
                    if origin is None:
                        continue
                    if _origin_hint_usable(origin):
                        row["origin_zone"] = origin["player"]
                        row["origin_conf"] = float(origin["confidence"])
                        row["origin_side"] = origin.get("side", "")
                        row["origin_samples"] = int(origin.get("samples") or 0)
                    if origin.get("ambiguous"):
                        # 多只手同时在动：记录“手来向有歧义”，归属层据此标 owner_unknown，不靠轮转硬判
                        row["origin_ambiguous"] = True
                        row["origin_conf"] = max(float(row.get("origin_conf") or 0.0),
                                                 float(origin.get("confidence") or 0.0))

        # 4.2) 追拍算好的 origin 回填（Step 5A 轻量抓拍：追拍帧没跑检测，结果先挂账，下一帧按框取用）
        if table_rows and pending_origins:
            for row in table_rows:
                box = row.get("box")
                if not box or row.get("origin_zone"):
                    continue
                got = _pop_pending_origin(pending_origins, box, t)
                if got:
                    row["origin_zone"] = got.get("origin_zone", "")
                    row["origin_conf"] = float(got.get("origin_conf") or 0.0)
                    row["origin_side"] = got.get("origin_side", "")
                    row["origin_samples"] = int(got.get("origin_samples") or 0)
                    if got.get("origin_ambiguous"):
                        row["origin_ambiguous"] = True

        # 4.5) 跨帧牌名多数投票（手牌）：把最近窗口内同一位置的多次识别做多数票，压掉单帧抖动/误判
        #      （手牌识别逐帧独立，单帧把“西风”认成“南风”很常见；多数票后更稳。原牌名留在 tile_raw）
        with contextlib.suppress(Exception):
            hand_rows = res.get("hand") or []
            if hand_rows:
                tile_voter.vote(t, hand_rows)
                res["hand_tiles"] = [str(row.get("tile") or "") for row in hand_rows]

        # 4.6) 手牌观测历史（DS 修复轮 R3，hint 牌名校验的证据源；零消费点时无行为差异）：
        #      每帧记 (t, 本帧手牌观测牌名集合)，滑动窗 3s。仅供 MAHJONG_HAND_HINT_TILE_CHECK
        #      的出现率判据查询；默认关时仍维护（几帧牌名的内存开销，无行为/输出差异）。
        with contextlib.suppress(Exception):
            if not hand_skipped:
                _hist = getattr(record, "_hand_obs_hist", None)
                if _hist is None:
                    from collections import deque as _dq
                    _hist = _dq()
                    record._hand_obs_hist = _hist
                _names = {str(r.get("tile") or "") for r in (res.get("hand") or [])
                          if str(r.get("tile") or "")}
                _hist.append((float(t), _names))
                while _hist and float(t) - _hist[0][0] > 3.0:
                    _hist.popleft()

        # 5) 手牌：未锁定时由稳定器去抖并尝试锁定；锁定后不再逐帧重认，只按事件更新
        hand_skipped = bool(res.get("hand_skipped"))
        hand_v2 = _hand_v2_enabled()
        # 跳过手牌识别的帧回填的是锁定手牌、不是新观测：必须告诉稳定器 observe=False，
        # 否则它会把上一张观测到的“少了一张”的待确认状态当成长时间不变而清掉，discard 永远不触发。
        if hand_v2:
            # Step 5A-R3：先做手牌横带过滤，再喂给顺序无关的证据跟踪器（换手容忍/摸牌抖动抑制）
            hand_rows_v2 = _filter_hand_rows(
                res.get("hand") or [], hand_tracker.band(), frame_h=frame_h,
            )[0] if not hand_skipped else []
            hs = hand_tracker.update(t, hand_rows_v2, observe=not hand_skipped, frame_h=frame_h)
            if not hand_skipped and hs.get("reason") == "state_reset":
                # 证据层接受了新的手牌基线（副露后 13→10 / 长期遮挡）：锁定手牌同步对齐，
                # 否则 HandLock 仍拿着旧的 13 张，后续 apply_draw/apply_discard 会把锁定手牌改错。
                hand_lock.reset(hs.get("tiles") or [], locked=True)
                hl = {"locked": True, "just_locked": False, "relocked": False}
            else:
                # 只把“完整手牌帧”喂给 HandLock：残缺帧（手臂遮挡/漏检）不参与锁定/重锁，
                # 否则锁定手牌会被 12 张/10 张的遮挡帧改写成残缺手牌（R8-P2：未锁定时同样要求 full）。
                # 只把"完整手牌观测"喂给 HandLock；skip_hand 帧或残缺帧传 None（无观测、保持 streak），
                # 不再传空列表——空列表会被当成"看到 0 张牌"而清掉待锁定/重锁的连续计数。
                lock_rows_v2 = hand_rows_v2 if (hs.get("full") and hand_rows_v2) else None
                hl = hand_lock.update(
                    t, lock_rows_v2, allow_relock=not _manual_hand_active(record, t),
                )
        else:
            hs = hand_stab.update(t, res.get("hand_tiles") or [], observe=not hand_skipped)
            hl = hand_lock.update(
                t, (None if hand_skipped else (res.get("hand") or [])),
                allow_relock=not _manual_hand_active(record, t),
            )
        if hand_lock.locked:
            relocked = bool(hl.get("just_locked") or hl.get("relocked"))
            if relocked:
                # 锁定/重锁时把稳定器对齐到锁定手牌，避免两边状态错位导致后续变化判定异常；
                # 这一帧的“新增/少一张”已被锁定结果吸收，不再重复 apply（否则会多补/多扣）。
                hand_stab.reset(hand_lock.tiles)
                hand_tracker.reset(hand_lock.tiles)
            elif not hand_skipped:
                _added = [str(x) for x in (hs.get("added") or [])]
                _discard = hs.get("discard")
                if hs.get("reason") == "draw_jitter":
                    # R8-P5：摸牌只被完整看到 1 帧就消失（遮挡解除后的误检/抖动）→ 证据层已把这张撤掉，
                    # 锁定手牌也要同步拿掉；否则 HandLock 会一直多挂这张（如 9筒）直到下次重锁，
                    # HUD 手牌比真实多一张（与证据层 current 不一致）。
                    for _just in [str(x) for x in (hs.get("removed") or [])]:
                        if _just in hand_lock.tiles:
                            hand_lock.apply_discard(t, _just)
                if _added and (not hs.get("removed") or _discard):
                    # 摸牌/遮挡解除（或一次 1 换 1 的前半）：把新看到的牌补进锁定手牌，
                    # 这样随后 14→13 的减少才能正确 apply_discard（否则会报“锁定手牌里没有这张”）
                    for _a in _added:
                        hand_lock.apply_draw(t, _a)
                if _discard and hand_lock.apply_discard(t, _discard):
                    hand_stab.reset(hand_lock.tiles)
                    hand_tracker.reset(hand_lock.tiles)
            stable_tiles = list(hand_lock.tiles)
        else:
            stable_tiles = [str(x) for x in (hs.get("tiles") or [])]
            if hand_v2 and not stable_tiles and not hand_tracker.current:
                # 证据层还没建立手牌状态（首帧残缺/不足 min_hand）：识别结果只用于显示，
                # 不进入出牌证据（v2 的 discard 只由完整手牌帧的集合变化产出）
                stable_tiles = [str(x) for x in (res.get("hand_tiles") or []) if str(x or "").strip()]
        # R8-P15：输出层按真实物理位置排手牌并跨帧保持（skip_hand/遮挡时不回退花色排序）
        if _env_flag("MAHJONG_HAND_ORDER_STABLE", "1"):
            _hrows_ord = (hand_rows_v2 if hand_rows_v2 else (res.get("hand") or []))
            hand_disp_order = _stabilize_hand_display_order(hand_disp_order, stable_tiles, _hrows_ord)
            stable_tiles = list(hand_disp_order)
        else:
            stable_tiles = _order_tiles_by_box(stable_tiles, hand_rows_v2 if hand_v2 else (res.get("hand") or []))
        res["hand_tiles"] = stable_tiles
        res["hand_locked"] = bool(hand_lock.locked)
        res["hand_lock"] = hand_lock.summary()
        res["hand_lock_t"] = hand_lock.locked_t
        if hand_v2:
            res["hand_evidence"] = {
                "v2": True, "reason": hs.get("reason", ""), "quality": float(hs.get("quality") or 0.0),
                "discard": hs.get("discard"), "rejected_rows": int(hs.get("rejected_rows") or 0),
                "full_n": int(hs.get("full_n") or 0), "pending": bool(hs.get("pending")),
                # 诊断：本帧过滤后实际喂给证据层的牌（排查“为什么没重锁/为什么没确认出牌”）
                "obs": sorted([str(r.get("tile") or "") for r in (hand_rows_v2 or []) if str(r.get("tile") or "")],
                              key=_hand_tile_sort_key),
            }
        if len(res.get("hand") or []) != len(stable_tiles):
            res["hand"] = []

        # 5.5) hint 牌名校验（DS 修复轮 R3，MAHJONG_HAND_HINT_TILE_CHECK 默认关）：
        # r2_hint_supply_diag 诊断：v2 discard 产出的 hint 有假（误检牌长程残留，2/3 假）。
        # 判据 V6（r3_hint_check_quant.py 两段缓存判别力：3 假全杀、1 真保留、1 未定保守杀）：
        #   a) 1换1 形态（reason=discard 且 added 非空）→ 判假：真打牌是净减，1换1 是误检牌
        #      被挤出 + 真缺口同时出现（白板@78.1 机理）；
        #   b) 产出前 2.0s 手牌观测中出现率 < 0.5 → 判假：真打的牌一直在手里（发财 4/7=57%），
        #      误检/抖动牌只闪现（9筒 3/7=43%、1筒 1/6=17%）；
        # 判假的 discard 不喂锚（hand_discard 置 None），v2 状态不动（hint 队列/锚链零影响），
        # 校验结果写 res['hand_evidence']['tile_check']（诊断面；开关关时整块跳过零字节差异）。
        _hint_feed = hs.get("discard")
        if _hint_feed and _env_flag("MAHJONG_HAND_HINT_TILE_CHECK", "0"):
            _tc_reason = ""
            if hs.get("reason") == "discard" and hs.get("added"):
                _tc_reason = "form_1v1"
            else:
                _obs_hist = getattr(record, "_hand_obs_hist", None)
                if _obs_hist is not None:
                    _seen = sum(1 for ot, names in _obs_hist
                                if t - ot <= 2.0 and _hint_feed in names)
                    _total = sum(1 for ot, _ in _obs_hist if 0.0 <= t - ot <= 2.0)
                    _rate = (_seen / _total) if _total else 0.0
                    if _total and _rate < 0.5:
                        _tc_reason = "obs_rate_low"
            if _tc_reason:
                with contextlib.suppress(Exception):
                    res.setdefault("hand_evidence", {})["tile_check"] = {
                        "tile": _hint_feed, "verdict": "rejected", "reason": _tc_reason,
                    }
                _hint_feed = None

        # 6) 牌桌记忆：跟踪 + 轮转/手来向归属 + 吃碰杠 + 规则纠错
        # 2026-12-31 归属证据解耦（DD R20，owner_shadow_design v5 方案①）：hand_discard 作为
        # 归属相位证据常开喂给 TableMemory（激活 _hand_hint→_hint_active→hand 强锚，重锚轮转）；
        # 「未翻亮先锁名」风险只来自 label 回填（table_memory._decide 里 _hand_hint[0] 写 tr.label），
        # 改由独立开关 MAHJONG_HAND_LABEL_HINT（默认 0）单独门控。旧开关 MAHJONG_HAND_DISCARD_LABEL_HINT
        # 保留语义：=1 时等价于同时打开牌名提示（向后兼容，仍默认关）。
        if memory.last_t is not None and float(t) < float(memory.last_t) - 1e-6 and not jumped:
            # 防御：非单调旧时间戳绝不喂进 TableMemory（防轨迹位置/牌名回退与误重置）
            tracked = memory.rows()
        else:
            tracked = memory.update(
                t, res.get("table") or [], motion=motion, fast=fast,
                hand_tiles=stable_tiles,
                hand_discard=_hint_feed,
            )
        # 6.1) 本家副露同步到手牌锁定：牌桌记忆识别出的本家吃/碰/杠（非待确认）→ 从锁定手牌移走
        #      相应张数（碰/吃 2 张、明杠 3 张…）。否则碰后手牌 13→11→10 张，HandLock 仍拿着
        #      旧 13 张，后续按事件减牌全部错位（实拍 100s 碰 2万 后 HUD 到 118s 仍显示旧 13 张）。
        with contextlib.suppress(Exception):
            for _m in (getattr(memory, "melds", None) or ()):
                _mid = _m.get("id")
                if _mid in applied_hand_melds:
                    continue
                _act = str(_m.get("action") or "")
                if str(_m.get("player") or "") != "我" or _act not in MELD_ACTIONS or _m.get("uncertain"):
                    continue
                applied_hand_melds.add(_mid)
                if hand_lock.locked:
                    _mt = list(_m.get("tiles") or ([_m.get("tile")] if _m.get("tile") else []))
                    hand_lock.apply_meld(float(_m.get("t") or t), _act, _mt,
                                         from_player=str(_m.get("from_player") or ""))
                    hand_stab.reset(hand_lock.tiles)
                    hand_tracker.reset(hand_lock.tiles)
                    _hrows_ord = (hand_rows_v2 if hand_rows_v2 else (res.get("hand") or []))
                    hand_disp_order = _stabilize_hand_display_order(hand_disp_order, list(hand_lock.tiles), _hrows_ord)
                    stable_tiles = list(hand_disp_order)
                    res["hand_tiles"] = stable_tiles
                    res["hand_lock"] = hand_lock.summary()
        if record.marks:
            # 刚确认上桌的牌可能正对应一条已保存的标记（上次看过的/刚点“待确认”的）：绑上，归属以标记为准
            with contextlib.suppress(Exception):
                if memory.sync_marks(record.marks):
                    tracked = memory.rows()

        # 7) 牌局事件层：一张已确认的牌只绑定一次事件；位置变化/遮挡/碰撞不改写已绑定事件。
        diag_events: dict[str, Any] = {"created": [], "updated": [], "skipped": []}
        with contextlib.suppress(Exception):
            _sync_track_events(
                record, memory, tracked, t, frame_w, frame_h, saved_keys, diag=diag_events,
            )
        # 手牌快照：只要实时识别到手牌就按秒保存（不再要求先锁定）；同签名 60 秒内去重，
        # 手牌变化立即保存。这样“回放”才有手牌可用，没有快照的时段回退实时识别手牌。
        with contextlib.suppress(Exception):
            hand_now = [str(x) for x in (stable_tiles or []) if str(x or "").strip()]
            if hand_now:
                sig = " ".join(hand_now)
                need_try = (
                    sig != last_hand_sig
                    or last_hand_save_t is None
                    or (t - last_hand_save_t) >= 60.0
                )
                if need_try:
                    snap_conf = hand_lock.lock_conf if hand_lock.locked else float(res.get("hand_conf") or 0.0)
                    save_hand_snapshot(
                        record.video_path, t, hand_now, conf=snap_conf,
                        melds=(hand_lock.melds if hand_lock.locked else None),
                        learning_dir=record.learning_dir, dedupe_window=60.0,
                    )
                    last_hand_sig = sig
                    last_hand_save_t = float(t)

        _tent_min = _tentative_min_conf()
        visible = [r for r in tracked if r.get("tile") != "?"
                   and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= _tent_min)]
        by_zone: dict[str, list[str]] = {}
        for r in visible:
            if r.get("meld") or r.get("claimed"):
                continue
            by_zone.setdefault(str(r.get("zone") or UNKNOWN_ZONE), []).append(str(r.get("tile") or ""))
        # 骰盅内碗视图误检门（MAHJONG_BOWL_VIEW_GATE=0 可回退）：仅在 NCC 模板确认骰盅裸露出时，
        # 过滤中心落在内碗框内的候选行；骰盅被真牌/手盖住时 NCC 自动跌破阈值不生效，不误伤压在骰盅上的真牌。
        _bowl_box: Optional[list[float]] = None
        if _env_flag("MAHJONG_BOWL_VIEW_GATE", "1") and frame is not None:
            with contextlib.suppress(Exception):
                _bvg = getattr(record, "_bowl_view_gate", None)
                if _bvg is None:
                    _bvg = BowlViewGate()
                    record._bowl_view_gate = _bvg
                _bowl_box = _bvg.locate(frame)
                if _bowl_box:
                    visible = _bvg.filter_rows(visible, _bowl_box)
                    by_zone = {}
                    for r in visible:
                        if r.get("meld") or r.get("claimed"):
                            continue
                        by_zone.setdefault(str(r.get("zone") or UNKNOWN_ZONE), []).append(str(r.get("tile") or ""))
        res["table"] = visible
        res["table_by_zone"] = by_zone
        # 牌河/记牌用的“上桌确认过的弃牌历史”：含当前被手挡住/已离开画面的轨迹，
        # 避免玩家打出的牌因一帧看不到就从牌河里消失（用户反馈“打了很多牌都没记住”）。
        with contextlib.suppress(Exception):
            _hist_raw = memory.history_rows()
            _all_tr = list(getattr(memory, "_tracks", {}).values()) + list(getattr(memory, "_gone", []))
            _hist_raw = _drop_stale_occluded_history(_hist_raw, _all_tr, max_misses=8)
            # 死牌视图准入（MAHJONG_DEAD_LEDGER_VIEW=0 可回退）：隐藏 occluded 态预测残留行
            # （离线三缓存 P +2.86/+5.60/+0.70pp，不动 TableMemory 内部状态，恢复观测即回来）。
            if _env_flag("MAHJONG_DEAD_LEDGER_VIEW", "1"):
                _hist_raw = filter_dead_history_rows(_hist_raw, hide_occluded=True)
            _hb = [r.get("box") for r in (res.get("hand") or []) if r.get("box")]
            _hist_out = _filter_hand_band_history(_hist_raw, _hb, frame_w, frame_h)
            # 残余位置 FP 视图过滤（MAHJONG_FP_FILTER_VIEW=0 可回退）：低置信未静止行、规则冲突且检测/锁定
            # 牌名不一致行隐藏 + 30px 近距去重（只动 table_history 视图与牌池扣除，不改 TableMemory 内部状态）。
            # 离线三缓存（叠加 DEAD_LEDGER_VIEW 后）：稠密 P +9.57pp/R +0.61pp、稀疏 P +9.23pp/R +0.31pp、
            # 留出 P +10.29pp/R -1.16pp（73→72 张），churn 大幅改善。
            if _env_flag("MAHJONG_FP_FILTER_VIEW", "1"):
                _hist_out = apply_fp_filter(_hist_out, now_t=float(t), tracks=_all_tr)
            if _env_flag("MAHJONG_EXCLUDE_MELDZONE_LEDGER", "1"):
                _hist_out = _exclude_meldzone_ledger_rows(_hist_out, frame_w, frame_h)
            # 死牌稳定账本（MAHJONG_DEAD_SLOT_LEDGER，默认 0 关闭，1 仅实验；见 dead_slots.py docstring）
            if _env_flag("MAHJONG_DEAD_SLOT_LEDGER", "0"):
                if record.dead_slot_ledger is None:
                    record.dead_slot_ledger = DeadSlotLedger()
                _hist_out = record.dead_slot_ledger.update(
                    _hist_out, float(t), turn=memory.summary(),
                    melds=[dict(m) for m in memory.melds[-6:]],
                    copies=_copies_map,
                    own_hand=list(stable_tiles) if hand_lock.locked else (),
                )
            # 末端视图治理：骰盅内碗裸露出过滤 + 牌河顺序/墓碑回原槽稳定器（只动 table_history）
            _hist_out = _apply_river_tail_view(
                record, _hist_out, t=float(t), motion=motion,
                copies=_copies_map, all_tr=_all_tr, bowl_box=_bowl_box,
            )
            # GEMMA 1600 轮（守恒 R2 牌河墓碑，默认关）：被 _exclude_meldzone_ledger_rows /
            # history_rows 排除的 claimed 弃牌（被吃/碰/明杠拿走）在牌河视图补"被 X 拿走"占位行——
            # 数据源为 TableMemory 已有的 claimed_by（tm_melds.py:505-511），行形状与现账本行同源
            # （tile/box/seq/first_t 取自轨迹本体），纯显示字段 claim_tombstone，判定零碰。
            # 开关 0 时输出与现状逐字节一致；meld_id 组不标（副露成员本来就不算打牌）。
            if _ov_flag_tail(record, "MAHJONG_CLAIM_TOMBSTONE", "0"):
                with contextlib.suppress(Exception):
                    _hist_seqs = {_r.get("seq") for _r in _hist_out}
                    for _tr in _all_tr:
                        if (getattr(_tr, "claimed", False) and getattr(_tr, "confirmed", False)
                                and _tr.meld_id is None and _tr.seq not in _hist_seqs):
                            _cb = str(getattr(_tr, "claimed_by", "") or "")
                            if _cb:
                                _hist_out.append({
                                    "tile": str(_tr.label or "?"), "conf": 0.0, "share": 0.0,
                                    "box": [float(v) for v in (_tr.box or [0, 0, 0, 0])],
                                    "zone": _cb, "zone_source": "claim_tombstone",
                                    "zone_uncertain": True, "owner_unknown": True,
                                    "owner_source": "claim_tombstone", "owner_conf": 0.0,
                                    "claimed": True, "claimed_by": _cb, "meld": False, "meld_id": None,
                                    "seq": int(_tr.seq), "first_t": round(float(_tr.first_t), 3),
                                    "track_id": int(_tr.track_id), "claim_tombstone": f"被{_cb}拿走",
                                })
            res["table_history"] = _hist_out
        # 事件层 A+D 影子（Qwen 1710 轮，MAHJONG_EVENT_LAYER_SHADOW 默认 0）：账本过滤链之后把
        # 当帧证据喂只读影子（memory.rows/melds/summary + stable_tiles + hs hint + 过滤后 _hist_out），
        # 影子不回写任何生产结构、返回值丢弃、异常 suppress；开关 0 时 If 门短路零调用，
        # 生产链路逐字节等价。影子表/证据落 record._event_shadow_hook（临时目录，不写 data/）。
        if _env_flag("MAHJONG_EVENT_LAYER_SHADOW", "0"):
            with contextlib.suppress(Exception):
                _esh = getattr(record, "_event_shadow_hook", None)
                if _esh is None:
                    from .event_shadow_hook import EventShadowHook
                    _esh = EventShadowHook(
                        log_dir=(os.environ.get("MAHJONG_EVENT_SHADOW_LOG_DIR") or None),
                        session_tag=str(getattr(record, "session_id", "sess")),
                    )
                    record._event_shadow_hook = _esh
                _esh.on_frame(
                    t, memory=memory, stable_tiles=stable_tiles,
                    hand_hint=(hs.get("discard") if isinstance(hs, dict) else None),
                    hist_out=(locals().get("_hist_out") or []),
                )
        # owner 归属显示数据层（Qwen 第十五轮，MAHJONG_OWNER_DISPLAY 默认 0）：影子转显示——
        # 只读影子钩子五表（memory 的镜像，影子本身不回写生产）构建紧凑快照塞进
        # res["owner_display_inputs"]，由 glasses 视图装配消费成 view["owner_display_v1"]（纯增量键）
        # + notes 尾行；本块不参与任何判定。开关 0 时 If 门短路零调用、res 键集合逐字节等价；
        # 开但无影子钩子（MAHJONG_EVENT_LAYER_SHADOW=0）时不增键（诚实：不造假数据）。
        # （RT 70c9b12 验收期间临时剥离，本侧按其对留痕"可由 Qwen 线重放恢复"重放。）
        if _ov_flag_tail(record, "MAHJONG_OWNER_DISPLAY", "0"):
            with contextlib.suppress(Exception):
                _esh_od = getattr(record, "_event_shadow_hook", None)
                if _esh_od is not None:
                    from .owner_display import snapshot_for_display
                    _od_snap = snapshot_for_display(_esh_od)
                    if _od_snap is not None:
                        res["owner_display_inputs"] = _od_snap
        # 中央二次识别显示层（DS 第十五/十六轮，MAHJONG_CENTRAL_REZOOM 默认 0）：对当帧
        # 中央区桌面行按行身份喂裁剪放大+多帧投票器，结果只写显示面 res["rezoom_debug"]
        # （投票史可见，验收画面/glasses 消费用），判定零碰——不改行 tile/conf、不删行、
        # 不换序。开关 0 时 If 门短路零调用、res 键集合逐字节等价；无 frame（回放态）跳过
        # （诚实：不造假数据）；DEBUG_VIEW=0 时跑识别但不落键（成本面开关分离）。会话级
        # voter 单例挂 record._rezoom_voter。
        if _ov_flag_tail(record, "MAHJONG_CENTRAL_REZOOM", "0"):
            with contextlib.suppress(Exception):
                if frame is not None:
                    _rzv = getattr(record, "_rezoom_voter", None)
                    if _rzv is None:
                        from .rezoom_vote import CentralRezoomVoter, rezoom_debug_view as _rz_debug_view
                        _rzv = CentralRezoomVoter()
                        record._rezoom_voter = _rzv
                    _rz_dbg: dict[str, Any] = {}
                    for _rz_row in visible:
                        if _rz_row.get("meld") or _rz_row.get("claimed"):
                            continue
                        _rz_box = _rz_row.get("box")
                        if not _rz_box or len(_rz_box) < 4:
                            continue
                        _rz_key = (f"{round(float(t), 3):.3f}:{round(float(_rz_box[0]))}:"
                                   f"{round(float(_rz_box[1]))}")
                        _rz_out = _rzv.update(
                            frame, _rz_box, float(t), _rz_key,
                            prior_tile=str(_rz_row.get("tile") or ""),
                            prior_conf=float(_rz_row.get("conf") or 0.0),
                        )
                        if _rz_debug_view():
                            _rz_dbg[_rz_key] = {
                                "tile": _rz_out["tile"], "n_votes": _rz_out["n_votes"],
                                "changed": _rz_out["changed"], "vote_hist": _rz_out["vote_hist"],
                            }
                    if _rz_dbg:
                        res["rezoom_debug"] = _rz_dbg
        # 副露候选显示数据层（DD 第十六轮，MAHJONG_MELD_SIDEBAND 默认 0）：旁路事件层
        # （meld_sideband.events，v1 冻结 API）→ res["meld_sideband_inputs"] 紧凑 dict，
        # 由 glasses 视图装配消费成 view["meld_candidate_display_v2"]（纯增量键）。
        # 本块只读 mem 快照、不参与判定；开关 0 时 If 门短路零调用、res 键集合逐字节
        # 等价（含 API 面）。schema 冻结于 docs/副露候选HUD显示接口_v2.md。
        # （并行披露：本块首次插入于 OWNER_DISPLAY 块后，被 DS CENTRAL_REZOOM 块
        # 同位插入覆盖丢失一次，本侧重放恢复——与 Qwen _auto_worker 块 RT 剥离重放同型。）
        if _ov_flag_tail(record, "MAHJONG_MELD_SIDEBAND", "0"):
            with contextlib.suppress(Exception):
                from .meld_sideband import events as _msb_events
                res["meld_sideband_inputs"] = _msb_events(memory)
        res["table_tracks"] = tracked
        res["auto_fixes"] = list(memory.fixes[-4:])
        res["turn"] = memory.summary()
        res["melds"] = [dict(m) for m in memory.melds[-6:]]
        res["auto_ignore"] = bool(record.auto_ignore)
        res["region"] = region_lock.summary() if region_lock is not None else None
        res["saved"] = False
        # 8) 识别诊断（仅开启时）：逐帧记录检测/分类/追踪/归属/事件的中间结果（旁路，不影响判定）
        if record.diag_enabled:
            with contextlib.suppress(Exception):
                frame_diag = _record_diag_frame(
                    record, memory, res, tracked, t, frame_w, frame_h, diag_events,
                )
                if frame_diag is not None:
                    res["diagnostics"] = frame_diag
        return res

    def _time_grid_step() -> float:
        """固定时间栅格间隔 G（秒）：env MAHJONG_TIME_GRID。默认 "0"（关闭回退旧逻辑）；设 "0.3" 启用。"""
        raw = str(os.environ.get("MAHJONG_TIME_GRID", "0") or "0").strip()
        try:
            g = float(raw)
        except ValueError:
            return 0.0
        return g if math.isfinite(g) and g > 0 else 0.0

    def _grid_floor(ts: float, g: float) -> float:
        """不超过 ts 的最近网格点（k*G，严格单调语义），消除浮点尾差到 1e-6。"""
        k = math.floor((float(ts) - 1e-4) / g)
        return round(k * g, 6)

    grid_step = _time_grid_step()
    grid_last_t: Optional[float] = None   # 主循环已处理的最新网格点（严格 G 整数倍、单调递增；探针不改它）
    grid_t_min = (round(math.ceil((float(record.start_time) - 1e-6) / grid_step) * grid_step, 6)
                  if grid_step > 0 else 0.0)

    try:
        reader = VideoFrameReader(record.video_path)
        last_key_gray: Any = None       # 上一次真正跑识别的帧的桌面 ROI 缩略灰度（关键帧门控）
        keyframe_gate = os.environ.get("MAHJONG_KEYFRAME_GATE", "1") != "0"
        last_bucket: Optional[int] = None
        last_fast = False
        last_t_seen: Optional[float] = None
        probes_left = 0   # 画面停在当前秒时，再看这一秒里相邻的两个时刻（见下面的注释）
        skipped_bucket: Optional[int] = None
        last_target_t: Optional[float] = None
        last_target_advance_wall = time.monotonic()
        while not record.auto_stop.is_set():
            # RT_arch R4：目标夹取/取桶/回拖重置逐字搬至 live_worker._pick_target_and_run_t
            # （时间栅格 grid_last_t 游标语义不变：回退位与 resume_reset 由本处补回，见该函数 docstring）
            t, bucket, last_target_advance_wall, last_target_t, _back_seek = (
                live_worker._pick_target_and_run_t(record, last_target_t, last_target_advance_wall))
            if _back_seek:
                # 回拖（往回拖进度条）：更晚时点的旧结果已在阶段函数内清掉，这里重置识别状态与网格游标
                resume_reset = True
                grid_last_t = None   # t 回退（拖动进度条）：网格游标重置，重新对齐当前 target 网格
                with record.auto_lock:
                    record.auto_history.clear()   # 未来帧手牌不得留给回拖后的时点使用
            if getattr(record, "force_reanalyze", False):
                # 开启诊断时：当前这一秒可能已经识别过并停在“休眠”状态，强制重跑一次完整识别，
                # 否则暂停时打开诊断面板会一直停在“尚未产生诊断帧”
                record.force_reanalyze = False
                last_bucket = None
                last_fast = False
                skipped_bucket = None
                probes_left = 0
            if _saved_effective_at(record, t):
                # 混合模式：这个时间桶附近有已保存的识别结果 → 该桶走回放（不重复跑模型），
                # 但识别线程保持运行；换到没有保存记录的时段、或用户关掉 saved_mode，立即恢复实时识别。
                if skipped_bucket != bucket:
                    skipped_bucket = bucket
                    resume_reset = True
                    grid_last_t = None   # 回放切换后重新对齐当前 target 网格
                    last_bucket = None
                    last_fast = False
                    last_t_seen = None
                    probes_left = 0
                time.sleep(0.15)
                continue
            skipped_bucket = None
            # 播放中目标时间持续前进：即使还在同一个整数秒内（前端每 ~0.38s 推一次时间），也要识别新画面；
            # 只有目标时间真的停住（暂停）时，才走下面的“补完整识别 / 回看 t±0.35s”分支。
            playing = last_t_seen is not None and (t - last_t_seen) >= 0.10
            if grid_step > 0:
                if resume_reset:
                    grid_last_t = None   # resume_reset 后下一帧对齐当前 target 网格
                _g_cand = min(max(_grid_floor(t, grid_step), grid_t_min),
                              round(math.floor((float(record.end_time) - 0.05) / grid_step) * grid_step, 6))
                _grid_due = grid_last_t is None or _g_cand > grid_last_t + 1e-6
                _enter_pause = (
                    (not _grid_due)
                    and time.monotonic() - last_target_advance_wall >= 0.65
                )
            else:
                _enter_pause = bucket == last_bucket and not playing
            if _enter_pause:
                # 识别比前端推时间还快（或刚启动）：目标时间在 0.65s 内刚前进过，可能只是下一次轮询还没到，
                # 稍等而不是把当前帧当“暂停”去补拍（若后续画面没动则只保持当前时点结果，不重写记忆）
                if time.monotonic() - last_target_advance_wall < 0.65 and last_t_seen is not None:
                    time.sleep(0.03)
                    continue
                # 铁律（2026-12-27 用户指令）：禁止读 t+0.35 未来帧来“补证据”再冒充当前画面 t 的结果，
                # 也禁止往回喂 t-0.35 旧帧让 TableMemory 时间倒退、轨迹框/牌名被旧帧改写。
                # 暂停时只对“当前显示时点 t 这一帧本身”做完整识别（input_t == t），且绝不倒退 memory.last_t。
                last_mem_t = getattr(memory, "last_t", None)
                if last_fast or last_mem_t is None or float(t) >= float(last_mem_t) - 1e-6:
                    time.sleep(0.05)
                    if abs(float(record.target_t) - float(t)) > 0.5:
                        continue
                    if last_mem_t is None or float(t) >= float(last_mem_t) - 1e-6:
                        try:
                            frame = reader.read_at(t)
                        except Exception:
                            frame = None
                        if frame is None:
                            time.sleep(0.1)
                            continue
                        res = _run(frame, t, record.doc.effective_rules(), False)
                        last_fast = False
                        _store(res, bucket, False, t=t, input_t=t)
                    else:
                        last_fast = False
                        time.sleep(0.1)
                else:
                    time.sleep(0.1)
                probes_left = 0
                continue
            rules = record.doc.effective_rules()
            # 播放中目标时间持续前进：每帧推理约 1 秒，等推理完客户端已把目标推过好几个整数秒。
            # 这里在推理前先按“当前”目标跳过去（最多 3 次），避免页面一直拿到过时数秒的画面。
            _chase_lag_raw = str(os.environ.get("MAHJONG_CHASE_LAG", "")).strip()
            try:
                _chase_lag = float(_chase_lag_raw) if _chase_lag_raw else 1.0
            except ValueError:
                _chase_lag = 1.0
            chase = 0
            run_t = t   # 主帧实际处理/读帧时刻：网格模式为 k*G，非网格或回退模式等于 t（target_t）
            if grid_step > 0:
                # 固定时间栅格：只取当前 target 之前最近且未处理过的网格点；卡顿后按整数格向前跳，不逐格补旧帧。
                _t_prev_grid = grid_last_t
                run_t = max(_grid_floor(float(record.target_t), grid_step), grid_t_min)
                run_t = min(run_t, round(math.floor((float(record.end_time) - 0.05) / grid_step) * grid_step, 6))
                if _t_prev_grid is not None and run_t <= _t_prev_grid + 1e-6:
                    time.sleep(0.02)
                    continue
                if _t_prev_grid is not None and (run_t - _t_prev_grid) > grid_step + 1e-4:
                    chase = 1   # 跳过中间网格点（等价旧 chase 追帧标记）
            else:
                while chase < 3:
                    now_t = float(record.target_t)
                    if now_t - t < _chase_lag:
                        break
                    t2 = min(max(now_t, record.start_time), max(record.start_time, record.end_time - 0.05))
                    if int(t2) <= bucket:
                        break
                    t = t2
                    chase += 1
                run_t = t
                if int(t) != bucket:
                    bucket = int(t)
            run_bucket = int(run_t)
            try:
                frame = reader.read_at(run_t)
            except Exception:
                frame = None
            if frame is None:
                time.sleep(0.1)
                continue
            # 关键帧门控（Step 3）：桌面 ROI 与上一帧几乎没变化（desk_diff < KEYFRAME_DIFF）时，
            # 不重复做 ROI 局部放大检测（省 ~170ms/帧）；桌面有明显变化或超过 ROI_GAP 时立即做。
            # 注意：不能整帧跳过 `_run`——那会让轨迹错过帧、身份关联断裂（实测 280–320s 重复行增多、
            # Top1 从 0.59 掉到 0.29），所以这里只门控最贵的 ROI 分支，检测/跟踪仍逐帧进行。
            key_gray = _desk_small_gray(frame)
            desk_diff = _desk_diff(last_key_gray, key_gray)
            last_key_gray = key_gray
            _afl_raw = str(os.environ.get("MAHJONG_AUTO_FAST_LAG", "")).strip()
            try:
                _afl = float(_afl_raw) if _afl_raw else AUTO_FAST_LAG
            except ValueError:
                _afl = AUTO_FAST_LAG
            fast = live_worker._fast_decision(chase, last_t_seen, last_bucket, run_t, _afl, _fast_bucket_fix_enabled())
            # 播放中按 ROI_GAP 隔一段时间做一次 ROI 局部放大检测（保留小牌召回，同时大幅降低平均帧耗时）；
            # 桌面有明显变化（desk_diff >= KEYFRAME_DIFF）时立即做一次；暂停/几乎停住时每次都做。
            # R8-P15：fast 追赶帧也允许按间隔做中央放大 ROI（否则连续播放几乎全是 fast 帧，小牌永远不做放大检测）
            try:
                _fast_roi_gap = float(str(os.environ.get("MAHJONG_FAST_ROI_GAP", "0.8") or "0.8").strip())
            except ValueError:
                _fast_roi_gap = 0.8
            roi_now = ((not fast) or _fast_roi_gap <= 0 or (run_t - last_roi_t) >= _fast_roi_gap or (run_t - last_roi_t) < 0) and (
                (not playing)
                or (keyframe_gate and desk_diff is not None and desk_diff >= KEYFRAME_DIFF)
                or (run_t - last_roi_t) >= ROI_GAP
                or (run_t - last_roi_t) < 0
            )
            res = _run(frame, run_t, rules, fast, roi=roi_now)
            last_bucket = run_bucket
            last_fast = fast
            last_t_seen = run_t
            if grid_step > 0:
                grid_last_t = run_t   # 主循环网格游标只在主帧推进
            _store(res, run_bucket, fast, t=run_t)
            did_dense = False
            # 2026-12-27 删除原 t+0.3 / t+0.6 “未来补帧”：旧逻辑先读未来帧喂进记忆、再把结果的时间戳改写成当前 t 显示，
            # 导致牌还没亮出来识别框和牌名就提前出现在当前画面上。
            # 4.6) Step 5A：播放中出牌时刻追拍（轻量抓拍，不跑检测/分类模型）
            #      新出牌轨迹出现的瞬间，手→桌面的过程只有 0.3~0.6s，~1fps 主帧拍不到 →
            #      手来向证据在播放态几乎恒为 0（Step 5A 诊断：sparse_play 可用率 0%）。
            #      DS R5：追拍帧改为历史窗口（本帧之前 0.3/0.6s）——手→桌面动作发生在
            #      出牌落定"前"，未来帧本来就不存在证据且被铁律守卫全杀（grabbed 恒 0）；
            #      这里只 read_at + 缩图进 recent_frames，并用密帧窗口就地算 origin 挂账
            #      （pending_origins），下一帧 _run 按框回填；预算：每事件 <=2 帧、
            #      全局间隔 >=PLAY_DENSE_MIN_INTERVAL、结果落后目标 >PLAY_DENSE_MAX_LAG 不追。
            if (
                playing and not fast and not record.auto_stop.is_set()
                and _play_dense_enabled() and cv2 is not None
                and run_t - last_play_dense_t >= PLAY_DENSE_MIN_INTERVAL
                and float(record.target_t) - run_t <= PLAY_DENSE_MAX_LAG
                and _has_new_discard_track(res, run_t)
            ):
                last_play_dense_t = run_t
                fw = float(res.get("frame_w") or 1920) or 1920.0
                scale640 = 640.0 / fw
                grabbed = 0
                for k in PLAY_DENSE_GAPS:
                    tt = round(t + k, 3)
                    # 严禁读当前主帧 run_t 之后的未来画面用于归属/证据判断；
                    # 历史偏移（k<0）天然 tt <= run_t，守卫只拦网格/异常组合下的越界
                    if grabbed >= PLAY_DENSE_MAX_FRAMES or tt >= record.end_time or tt > run_t + 1e-6:
                        continue
                    if tt > float(record.target_t) + 1e-6 or float(record.target_t) - t > PLAY_DENSE_MAX_LAG + 0.8:
                        break
                    try:
                        f2 = _aux_read(tt)
                    except Exception:
                        f2 = None
                    if f2 is None:
                        break
                    try:
                        sh, sw = f2.shape[:2]
                        small2 = cv2.resize(f2, (640, max(1, int(round(sh * 640.0 / sw)))),
                                           interpolation=cv2.INTER_AREA)
                    except Exception:
                        continue
                    recent_frames.append((tt, small2))
                    grabbed += 1
                # 就地用密帧窗口给本帧新出牌轨迹算 origin（失败也没关系：下一帧主路径还会算）
                with contextlib.suppress(Exception):
                    win = _dense_frames_tail(list(recent_frames))
                    if len(win) >= 3 and _origin_v2_enabled():
                        use_calib = _origin_calib_enabled()
                        for r in res.get("table_tracks") or []:
                            if not _is_new_discard_row(r, t):
                                continue
                            box = r.get("box") or []
                            if len(box) < 4:
                                continue
                            sbox = [float(v) * scale640 for v in box[:4]]
                            if use_calib:
                                o = _estimate_origin_calibrated(
                                    _origin_window_frames(win, t, *ORIGIN_WINDOW_A),
                                    _origin_window_frames(win, t, *ORIGIN_WINDOW_B), sbox)
                            else:
                                o = _estimate_origin_enhanced(win, sbox)
                            if not (o.get("player") or o.get("ambiguous")):
                                continue
                            pending_origins.append({
                                "t": t, "box": [float(v) for v in box[:4]],
                                "origin_zone": str(o.get("player") or ""),
                                "origin_conf": float(o.get("confidence") or 0.0),
                                "origin_side": str(o.get("side") or ""),
                                "origin_samples": int(o.get("samples") or 0),
                                "origin_ambiguous": bool(o.get("ambiguous")),
                            })
                        del pending_origins[:-8]
            # 已经补过加密帧的秒、或播放中目标持续前进时，不再回看 t±0.35s
            # （那会回到过去的时间，触发整桌重置，也白白拖慢播放时的识别节奏）
            probes_left = 0 if (fast or did_dense or playing) else 2
    except Exception as exc:  # pragma: no cover - 取决于视频/模型
        record.auto_status = "error"
        record.auto_error = str(exc)
    finally:
        if reader is not None:
            with contextlib.suppress(Exception):
                reader.close()
        if reader_aux is not None:
            with contextlib.suppress(Exception):
                reader_aux.close()


# （RT_arch R7：`discard_conflict` 已逐字搬至 live_correct.py，原名由 live_correct 尾部回填到本模块 globals）


# ---------------------------------------------------------------------------
# 本地 HTTP 服务
# ---------------------------------------------------------------------------

class LiveServer:
    """线程化的本地实时分析服务。"""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        uploads_dir: Optional[str | Path] = None,
        games_dir: Optional[str | Path] = None,
        learning_dir: Optional[str | Path] = None,
    ) -> None:
        self.host = str(host)
        self.sessions: dict[str, LiveSessionRecord] = {}
        self._lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port = int(port)
        self.uploads_dir = Path(uploads_dir) if uploads_dir is not None else DEFAULT_UPLOADS_DIR
        self.games_dir = Path(games_dir) if games_dir is not None else DEFAULT_GAMES_DIR
        # 学习库目录：默认与 games 同级的 data/learning（测试传临时 games_dir 时自动隔离）
        self.learning_dir = (
            Path(learning_dir) if learning_dir is not None else (self.games_dir.parent / "learning")
        )
        self._start()

    def _start(self) -> None:
        handler = _make_handler(self)
        last_error: Optional[Exception] = None
        candidates = [self.port + offset for offset in range(0, 20)] + [0]
        for candidate in candidates:
            try:
                httpd = ThreadingHTTPServer((self.host, candidate), handler)
            except OSError as exc:
                last_error = exc
                continue
            httpd.daemon_threads = True
            self._httpd = httpd
            self.port = int(httpd.server_address[1])
            break
        if self._httpd is None:
            raise RuntimeError(f"无法启动实时分析大屏本地服务：{last_error}")
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            daemon=True,
            name="mahjong-live-server",
        )
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def is_alive(self) -> bool:
        return (
            self._httpd is not None
            and self._thread is not None
            and self._thread.is_alive()
        )

    def stop(self) -> None:
        httpd, self._httpd = self._httpd, None
        if httpd is not None:
            with contextlib.suppress(Exception):
                httpd.shutdown()
            with contextlib.suppress(Exception):
                httpd.server_close()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def register_session(
        self,
        video_path: str | Path,
        doc: Any,
        start_time: float,
        end_time: float,
        mode: str = SIM_MODE,
        video_name: str = "",
        rule_set_id: Optional[str] = None,
        rule_name: Optional[str] = None,
        own_hand: Optional[Sequence[str]] = None,
        doc_path: Optional[str] = None,
        auto_enabled: bool = True,
        flag_overrides: Optional[Mapping[str, Any]] = None,
    ) -> str:
        session_id = uuid.uuid4().hex[:12]
        name = video_name or Path(video_path).name
        # 真实同步会话：历史标记回放默认关闭（严禁把旧标记预写进当前实时牌局，避免“到秒就蹦出某玩家打某牌”）
        if mode == SYNC_MODE and _history_preload_enabled("MAHJONG_REPLAY_HISTORY_MARKS"):
            with contextlib.suppress(Exception):
                rules = doc.effective_rules()
                existing = {
                    (round(float(e.timestamp), 2), e.player, e.action, e.tile or "")
                    for e in doc.events
                }
                for ev in load_mark_events(video_path, rules, learning_dir=self.learning_dir):
                    key = (round(float(ev.timestamp), 2), ev.player, ev.action, ev.tile or "")
                    if key in existing:
                        continue
                    doc.add_event(ev)
                    existing.add(key)
        analysis = LiveAnalysisSession(
            doc,
            start_time=float(start_time),
            end_time=float(end_time),
            mode=mode,
            video_name=name,
        )
        _cfg_new = runtime_config_from_env()
        record = LiveSessionRecord(
            session_id=session_id,
            video_path=str(video_path),
            start_time=float(start_time),
            end_time=float(end_time),
            doc=doc,
            mode=mode,
            video_name=name,
            analysis=analysis,
            rule_set_id=rule_set_id or "hainan_mahjong",
            rule_name=rule_name or "海南麻将",
            own_hand=list(own_hand or []),
            doc_path=doc_path,
            learning_dir=str(self.learning_dir),
            auto_enabled=bool(auto_enabled),
            auto_status="warming" if auto_enabled else "off",
            target_t=float(start_time),
            owner_enabled=bool(_cfg_new.hud_owner_enabled()),
            runtime_config=_cfg_new,
        )
        # 注意：saved_mode 只是用户手动开关（默认关）。会话创建不再因为库里有保存记录就切成回放；
        # 默认始终实时识别并继续保存，用户主动开启后才在“保存记录附近时段”回放。
        with contextlib.suppress(Exception):
            record.legacy_learning = legacy_summary(video_path, learning_dir=self.learning_dir)
            record.region_lock = load_region_lock(video_path, self.learning_dir)
            if record.region_lock is not None:
                record.region_locked_t = float(record.region_lock.reference_t)
        if flag_overrides:
            record.flag_overrides = {str(k): v for k, v in flag_overrides.items()}
        with self._lock:
            self.sessions[session_id] = record
        if auto_enabled:
            self._start_auto_worker(record)
        return session_id

    def _start_auto_worker(self, record: LiveSessionRecord) -> None:
        """为会话启动后台自动识别线程（幂等：线程已在运行时直接返回）。

        ``unavailable``（模型文件缺失/依赖未装）会在后续重试：一旦模型补齐，
        打开 HUD 或拉起自动识别时即可从该状态恢复，无需关闭会话重开。
        """
        if record.auto_thread is not None and record.auto_thread.is_alive():
            return
        _ensure_vision_warmup()
        record.auto_stop.clear()
        record.auto_enabled = True
        if record.auto_status in ("off", "", None) or record.auto_status in ("error", "unavailable"):
            # 模型此前缺失时线程会直接退出；此时 auto_error 保留现场，等待重试成功再清除
            record.auto_status = "warming"
        thread = threading.Thread(
            target=_auto_worker, args=(record,), daemon=True,
            name=f"glasses-auto-{record.session_id}",
        )
        record.auto_thread = thread
        thread.start()

    def enable_auto(self, session_id: str) -> bool:
        """在会话运行期间补开自动识别（例如入口创建时未开启，或旧会话需要恢复）。"""
        record = self.get_session(session_id)
        if record is None:
            return False
        self._start_auto_worker(record)
        return True

    def list_available_videos(self) -> list[Path]:
        """返回 uploads 目录下的视频文件（按文件名排序）。"""
        directory = Path(self.uploads_dir)
        if not directory.exists():
            return []
        return sorted(
            p for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith(".")
        )

    def create_glasses_session(
        self,
        rule_set_id: str,
        video_name: Optional[str] = None,
        start: float = 0.0,
        end: float = 300.0,
        auto_enabled: bool = True,
        flag_overrides: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """为“智能眼镜模拟”创建真实事件同步会话（不生成任何模拟牌面）。"""
        cfg = load_ruleset_config(rule_set_id)
        meta = ruleset_meta(cfg, rule_set_id=rule_set_id)
        videos = self.list_available_videos()
        if not videos:
            raise ValueError("data/uploads/ 下暂无视频，请先上传或复制视频文件")
        video_path: Optional[Path] = None
        if video_name:
            for candidate in videos:
                if candidate.name == video_name:
                    video_path = candidate
                    break
        if video_path is None:
            video_path = videos[0]
        try:
            info = video_info(video_path)
            duration = float(info.get("duration_seconds") or 0.0)
        except Exception:
            duration = 0.0
        start_t = max(0.0, float(start))
        end_t = max(start_t + 1.0, float(end))
        if duration > 0:
            start_t = min(start_t, max(0.0, duration - 1.0))
            end_t = min(end_t, duration)
            if end_t <= start_t:
                end_t = min(duration, start_t + 1.0)
        doc = GameDocument.create_new(
            cfg,
            video={"path": str(video_path), "name": video_path.name},
            game_id=f"glasses_{uuid.uuid4().hex[:8]}",
            notes="智能眼镜模拟：真实事件同步（只使用手动录入/已标注事件，不生成模拟牌面）。",
        )
        doc.metadata = {
            "synthetic": False,
            "mode": SYNC_MODE,
            "rule_set_id": rule_set_id,
            "purpose": "智能眼镜模拟（真实事件同步）",
        }
        short_name = str(meta["name"]).split("（")[0]
        session_id = self.register_session(
            video_path, doc, start_t, end_t, mode=SYNC_MODE,
            video_name=video_path.name, rule_set_id=rule_set_id,
            rule_name=short_name, own_hand=[], auto_enabled=bool(auto_enabled),
            flag_overrides=flag_overrides,
        )
        record = self.get_session(session_id)
        if record is not None:
            self.games_dir.mkdir(parents=True, exist_ok=True)
            record.doc_path = str(self.games_dir / f"glasses_{session_id}.json")
            with contextlib.suppress(Exception):
                doc.save(record.doc_path)
        return session_id

    def get_session(self, session_id: str) -> Optional[LiveSessionRecord]:
        with self._lock:
            return self.sessions.get(session_id)

    def unregister_session(self, session_id: Optional[str]) -> None:
        if not session_id:
            return
        with self._lock:
            record = self.sessions.pop(session_id, None)
        if record is not None:
            record.auto_stop.set()
            thread = record.auto_thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=1.5)
            rec_obj = getattr(record, "diag_recorder", None)
            record.diag_enabled = False
            record.diag_recorder = None
            if rec_obj is not None:
                with contextlib.suppress(Exception):
                    rec_obj.close()


def _make_handler(server: LiveServer):
    class LiveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        server_version = "MahjongLive/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:  # 静默日志，避免刷终端
            return

        # ------------------------------------------------------------------ 响应工具
        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = 200,
            extra_headers: Optional[dict[str, str]] = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Access-Control-Allow-Origin", "*")
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                # 浏览器切换画面/拖动进度条时会主动断开旧请求，属于正常现象
                return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status=status)

        def _send_html(self, html: str, status: int = 200) -> None:
            self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8", status=status)

        def _send_jpeg(self, jpeg: bytes) -> None:
            self._send_bytes(jpeg, "image/jpeg")

        # ------------------------------------------------------------------ 路由
        def do_GET(self) -> None:
            # RT_arch R3：按路径分派逻辑已逐字搬至 live_routes.dispatch_get（路由表+顺序不变）
            live_routes.dispatch_get(self, server)

        def _send_index(self) -> None:
            with server._lock:
                items = list(server.sessions.values())
            sessions = [rec.meta() for rec in items]
            try:
                options = list_ruleset_options()
            except Exception:
                options = []
            landing_options = [
                {k: v for k, v in item.items() if k != "config"} for item in options
            ]
            videos = [p.name for p in server.list_available_videos()]
            self._send_html(render_landing_page(landing_options, videos, sessions))

        # ------------------------------------------------------------------ 智能眼镜模拟
        def _create_glasses_and_redirect(self, qs: dict[str, list[str]]) -> None:
            rule = (qs.get("rule") or ["hainan_mahjong"])[0]
            video = (qs.get("video") or [None])[0]
            start = _q_float(qs, "start", 0.0)
            end = _q_float(qs, "end", start + 300.0)
            auto_flag = (qs.get("auto") or ["1"])[0].lower() not in ("0", "false", "off", "no")
            try:
                session_id = server.create_glasses_session(
                    rule, video, start, end, auto_enabled=auto_flag
                )
            except Exception as exc:
                html = (
                    "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'></head>"
                    "<body style='background:#070b16;color:#eaf1ff;font-family:sans-serif;padding:40px'>"
                    "<h2>无法进入智能眼镜模拟</h2>"
                    f"<p>{exc}</p><p><a style='color:#5eead4' href='/'>← 返回选择玩法</a></p></body></html>"
                )
                self._send_html(html, status=400)
                return
            autoplay = (qs.get("autoplay") or [""])[0]
            location = f"/glasses/{session_id}" + ("?autoplay=1" if autoplay in ("1", "true") else "")
            self.send_response(302)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _serve_glasses_page(self, session_id: str) -> None:
            record = server.get_session(session_id)
            if record is None:
                self._send_html(
                    "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'></head>"
                    "<body style='background:#05080f;color:#eaf3ff;font-family:sans-serif;padding:40px'>"
                    "<h2>会话不存在或已结束</h2><p><a style='color:#5eead4' href='/'>← 返回选择玩法</a></p>"
                    "</body></html>",
                    status=404,
                )
                return
            if not record.auto_enabled:
                # 从 Streamlit/旧入口创建的会话可能没开自动识别；打开眼镜页时自动补开，避免空白“等待识别”
                server.enable_auto(session_id)
            self._send_html(render_glasses_page(session_id, record.meta()))

        def _glasses_payload(self, record: LiveSessionRecord, t: float) -> dict[str, Any]:
            analysis = record.analysis.analysis_at(t)
            rules = record.doc.effective_rules()
            auto: Optional[dict[str, Any]] = None
            with record.auto_lock:
                res = dict(record.auto_result) if record.auto_result else None
                history = [dict(h) for h in record.auto_history]
                status = record.auto_status
                manual_override = _manual_hand_active(record, t)
            manual_hand = list(record.own_hand) if manual_override else []
            saved_summary: dict[str, Any] = {}
            legacy: dict[str, int] = {}
            with contextlib.suppress(Exception):
                saved_summary = recognition_summary(record.video_path, learning_dir=record.learning_dir)
                legacy = legacy_summary(record.video_path, learning_dir=record.learning_dir)
            def _realtime_hand() -> dict[str, Any]:
                """从最近一次实时识别结果里取手牌（只允许 input_t/res_t <= 当前画面 t，绝不拿未来帧手牌）。"""
                if not isinstance(res, dict):
                    return {}
                res_t = float(res.get("t", -99.0))
                res_in_t = float(res.get("input_t", res_t))
                if (res_t - float(t)) > 0.15 or (res_in_t - float(t)) > 0.15 or (float(t) - res_t) > AUTO_STALE_TOL:
                    return {}
                stale = abs(float(t) - res_t)
                tiles = list(res.get("hand_tiles") or [])
                rows = list(res.get("hand") or [])
                conf = float(res.get("hand_conf") or 0.0)
                from_t = res.get("t")
                best = pick_hand_history_best(history, min(float(t), res_t))
                if best and len(best.get("hand_tiles") or []) > len(tiles):
                    tiles = list(best.get("hand_tiles") or [])
                    rows = list(best.get("hand") or [])
                    conf = float(best.get("hand_conf") or 0.0)
                    from_t = best.get("t")
                if not tiles:
                    return {}
                lock = res.get("hand_lock") if isinstance(res.get("hand_lock"), dict) else None
                return {
                    "hand_tiles": tiles,
                    "hand": rows,
                    "hand_conf": conf,
                    "hand_from_t": from_t,
                    "hand_locked": bool(res.get("hand_locked")),
                    "hand_lock": dict(lock) if lock else {
                        "locked": bool(res.get("hand_locked")), "tiles": tiles,
                        "locked_t": res.get("hand_lock_t"), "conf": conf, "melds": [], "warnings": [],
                    },
                    "hand_lock_t": res.get("hand_lock_t"),
                }

            # 混合模式：saved_mode 手动开启后，只有当前时间点 ±SAVED_NEAR_TOL 内有保存的记录、
            # 且当前时点之前已有保存数据时才用保存结果回放；其余时段照常实时识别。
            use_saved = _saved_effective_at(record, t)
            if use_saved:
                ev_max, hs_max = _saved_cutoff(record)
                auto = _build_saved_auto(record, t, rules, cutoff=(ev_max, hs_max))
                if auto.get("saved_empty"):
                    use_saved = False
                    auto = None
            if use_saved and auto is not None:
                auto["legacy_learning"] = dict(legacy)
                auto["saved_summary"] = dict(saved_summary)
                auto["saved_mode_enabled"] = bool(record.saved_mode)
                auto["status"] = "saved"
                if manual_override:
                    auto["hand_tiles"] = []
                    auto["hand"] = []
                    # 手动纠正的手牌：用户确认过，置信度记 1.0；锁定时刻用保存时刻，
                    # 不再显示“平均置信度 0.00 / 已锁定 t=0.0s”
                    auto["hand_conf"] = 1.0
                    auto["hand_locked"] = True
                    auto["hand_lock_t"] = record.manual_override_t
                elif not auto.get("hand_tiles"):
                    # 回放取 t_max 最近一条手牌快照；没有快照就退回实时识别手牌
                    fb = _realtime_hand()
                    if fb:
                        auto.update(fb)
                        auto["hand_from_realtime"] = True
                status = "saved"
            elif record.auto_enabled or isinstance(res, dict):
                res_t = float(res.get("t", -99.0)) if res is not None else -99.0
                res_in_t = float(res.get("input_t", res_t)) if res is not None else -99.0
                # 因果对齐铁律：展示在视频时刻 t 画面上的识别框/牌名/手牌，必须来自 <= t 的输入帧（不允许 abs() 把 t 之后的结果提前贴上来）。
                # 允许多 0.15s 轮询时间差容差，且结果不得陈旧超过 AUTO_STALE_TOL。
                causal_ok = (
                    res is not None
                    and (res_t - float(t)) <= 0.15
                    and (res_in_t - float(t)) <= 0.15
                    and (float(t) - res_t) <= AUTO_STALE_TOL
                )
                stale_s = abs(float(t) - res_t) if res is not None else 99.0
                if causal_ok:
                    auto = dict(res)
                    auto["stale_s"] = round(stale_s, 2)
                    auto["fresh"] = (float(t) - res_t) <= AUTO_FRESH_TOL
                    auto["source_input_t"] = res_in_t
                    # 当前帧手牌被遮挡时，沿用最近 6 秒内更完整的一次手牌识别（严格限定 h['t'] <= 当前画面 t）
                    best = pick_hand_history_best(history, min(float(t), res_t))
                    hl = getattr(record, "hand_lock", None)
                    hand_locked = bool(hl is not None and getattr(hl, "locked", False))
                    if (not hand_locked) and best and len(best.get("hand_tiles") or []) > len(auto.get("hand_tiles") or []):
                        auto["hand_tiles"] = list(best.get("hand_tiles") or [])
                        auto["hand"] = list(best.get("hand") or [])
                        auto["hand_conf"] = float(best.get("hand_conf") or 0.0)
                        auto["hand_from_t"] = best.get("t")
                    # 用户纠正记忆：手牌已锁定后不再用旧的时间窗纠正覆盖；桌面牌由牌桌记忆接管
                    if not hand_locked and _history_preload_enabled("MAHJONG_LIVE_CORRECTIONS"):
                        # 历史纠错时间窗覆盖：默认关闭（严禁把过去某秒的整手/单牌真值套到当前帧）
                        with contextlib.suppress(Exception):
                            auto, _corr = apply_corrections_to_auto(
                                record.video_path, t, auto, rules, learning_dir=record.learning_dir,
                                include_table=(record.table_memory is None),
                            )
                            auto["stale_s"] = round(stale_s, 2)
                            auto["fresh"] = stale_s <= AUTO_FRESH_TOL
                    with contextlib.suppress(Exception):
                        summary = learning_summary(record.video_path, learning_dir=record.learning_dir)
                        auto["learning_total"] = summary.get("corrections", 0)
                        auto["learning_samples"] = summary.get("samples", 0)
                        auto["learning_marks"] = summary.get("marks", 0)
                        auto["annotations_total"] = summary.get("annotations", 0)
                    auto["legacy_learning"] = dict(legacy)
                    auto["saved_summary"] = dict(saved_summary)
                    auto["saved_mode_enabled"] = bool(record.saved_mode)
                    if manual_override:
                        auto["hand_tiles"] = []
                        auto["hand"] = []
                        auto["hand_conf"] = 1.0
                        auto["hand_locked"] = True
                        auto["hand_lock_t"] = record.manual_override_t
                    auto["status"] = status
                else:
                    auto = {
                        "ok": False,
                        "status": status,
                        "warming": status == "warming",
                        "t": None,
                        "last_t": res.get("t") if res is not None else None,
                        "n_dets": res.get("n_dets") if res is not None else None,
                        "error": record.auto_error,
                        "legacy_learning": dict(legacy),
                        "saved_summary": dict(saved_summary),
                        "saved_mode_enabled": bool(record.saved_mode),
                    }
            if auto is not None and not auto.get("region") and record.region_lock is not None:
                with contextlib.suppress(Exception):
                    auto["region"] = record.region_lock.summary()
            _cfg_v = _record_runtime_config(record)
            _owner_on = bool(getattr(record, "owner_enabled", False)) and _cfg_v.owner_toggle_allowed()
            view = build_glasses_view(
                record.doc, rules, analysis, manual_hand, t, record.meta(),
                auto_result=auto,
                owner_enabled=_owner_on,
            )
            view["auto_status"] = status
            view["river_epoch"] = int(getattr(record, "_river_epoch", 0) or 0)
            view["auto_ignore"] = bool(record.auto_ignore)   # 自动忽略开关的状态不依赖识别结果是否新鲜
            view["owner_enabled"] = _owner_on
            view["owner_toggle_allowed"] = bool(_cfg_v.owner_toggle_allowed())
            view["user_tier"] = _cfg_v.tier.value
            view["user_tier_label"] = _cfg_v.tier.label_cn
            if not view["owner_enabled"] and isinstance(view.get("diagnostics"), dict):
                # 归属关闭时诊断叠加层也不显示谁打的（底层日志仍按原样记录，仅隐藏界面归属）
                for _t in (view["diagnostics"].get("targets") or []):
                    if not isinstance(_t, dict):
                        continue
                    _t["owner"] = "unknown"
                    _t["owner_source"] = ""
                    _t["owner_source_raw"] = ""
                    _t["owner_conf"] = 0.0
                    _t["owner_zone_uncertain"] = False
                    _t["origin_zone"] = ""
                    _t["event_zone"] = ""
            with contextlib.suppress(Exception):
                view["annotations_total"] = annotations_count(record.video_path, record.learning_dir)
            view["saved_mode"] = bool(use_saved)
            view["saved_mode_enabled"] = bool(record.saved_mode)
            view["saved_summary"] = dict(saved_summary)
            view["legacy_learning"] = dict(legacy)
            if auto and isinstance(auto.get("region"), dict):
                view["region"] = dict(auto["region"])
            elif record.region_lock is not None:
                view["region"] = record.region_lock.summary()
            if isinstance(view.get("recognition"), dict):
                view["recognition"]["region_locked"] = bool(
                    view.get("region") and view["region"].get("locked")
                )
            if record.auto_error and not use_saved:
                view["auto_error"] = record.auto_error
            # 识别诊断模式：只把识别线程已经记录好的诊断帧带给 HUD（关闭时不附带任何诊断数据）
            view["diag_enabled"] = bool(getattr(record, "diag_enabled", False))
            if view["diag_enabled"]:
                diag_payload = None
                if isinstance(auto, dict) and isinstance(auto.get("diagnostics"), dict):
                    diag_payload = dict(auto["diagnostics"])
                elif use_saved and auto is not None:
                    diag_payload = {
                        "t": round(float(t), 3), "targets": [
                            target_from_row(r) for r in (auto.get("table") or [])
                            if isinstance(r, dict)
                        ],
                        "raw_dets": [], "transitions": [], "events": {}, "turn": {},
                        "note": "回放模式没有逐帧诊断（点“恢复实时识别”或关闭已保存结果开关后实时识别才记录）",
                    }
                else:
                    diag_payload = {
                        "t": round(float(t), 3), "targets": [], "raw_dets": [],
                        "transitions": [], "events": {}, "turn": {},
                        "note": "识别线程尚未产生诊断帧（模型预热/等待识别/识别结果滞后）",
                    }
                diag_payload["source_t"] = (auto or {}).get("t") if isinstance(auto, dict) else None
                diag_payload["saved"] = bool(use_saved)
                view["diagnostics"] = diag_payload
                rec_obj = getattr(record, "diag_recorder", None)
                view["diag_summary"] = rec_obj.summary() if rec_obj is not None else {
                    "enabled": True, "frames": 0, "path": record.diag_log_path or "",
                }
            return view

        def _serve_glasses_api(self, session_id: str, qs: dict[str, list[str]]) -> None:
            record = server.get_session(session_id)
            if record is None:
                self._send_json({"error": "会话不存在"}, status=404)
                return
            t = _q_float(qs, "t", record.start_time)
            if record.auto_enabled:
                record.target_t = float(t)
            try:
                payload = self._glasses_payload(record, t)
            except Exception as exc:
                self._send_json({"error": f"分析失败：{exc}"}, status=500)
                return
            self._send_json(payload)

        def _save_record(self, record: LiveSessionRecord) -> None:
            if record.doc_path:
                with contextlib.suppress(Exception):
                    record.doc.save(record.doc_path)

        # ------------------------------------------------------------------ POST：智能眼镜手动录入
        def do_POST(self) -> None:
            # RT_arch R3：请求解析/action 分派已逐字搬至 live_routes.dispatch_post（前后处理与异常语义不变）
            live_routes.dispatch_post(self, server)

        def _serve_live_page(self, session_id: str) -> None:
            record = server.get_session(session_id)
            if record is None:
                self._send_html(
                    "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'></head>"
                    "<body style='background:#0b1020;color:#e8eefc;font-family:sans-serif;padding:40px'>"
                    "<h2>会话不存在或已结束</h2><p>请回到工作台重新点击“开始实时模拟”。</p></body></html>",
                    status=404,
                )
                return
            self._send_html(render_live_page(session_id, record.meta()))

        def _serve_analysis(self, session_id: str, qs: dict[str, list[str]]) -> None:
            record = server.get_session(session_id)
            if record is None:
                self._send_json({"error": "会话不存在"}, status=404)
                return
            t = _q_float(qs, "t", record.start_time)
            try:
                data = record.analysis.analysis_at(t)
            except Exception as exc:
                self._send_json({"error": f"分析失败：{exc}"}, status=500)
                return
            payload = dict(data)
            payload.update(record.meta())
            self._send_json(payload)

        def _serve_frame(self, session_id: str, qs: dict[str, list[str]]) -> None:
            record = server.get_session(session_id)
            if record is None:
                self._send_json({"error": "会话不存在"}, status=404)
                return
            cv = _require_cv2()
            t = _q_float(qs, "t", record.start_time)
            t = min(max(t, record.start_time), max(record.start_time, record.end_time - 0.05))
            width = int(min(max(_q_float(qs, "w", 960.0), 160.0), 1920.0))
            frame = None
            last_error: Optional[Exception] = None
            for attempt in (t, max(record.start_time, t - 0.25), record.start_time):
                try:
                    frame = read_frame_at_time(record.video_path, attempt)
                    break
                except Exception as exc:
                    last_error = exc
            if frame is None:
                self._send_json({"error": f"读取画面失败：{last_error}"}, status=500)
                return
            height, frame_width = frame.shape[:2]
            if frame_width > width:
                frame = cv.resize(
                    frame,
                    (width, int(height * width / frame_width)),
                    interpolation=cv.INTER_AREA,
                )
            ok, buffer = cv.imencode(".jpg", frame, [int(cv.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                self._send_json({"error": "画面编码失败"}, status=500)
                return
            self._send_jpeg(buffer.tobytes())

        def _serve_stream(self, session_id: str, qs: dict[str, list[str]]) -> None:
            record = server.get_session(session_id)
            if record is None:
                self._send_json({"error": "会话不存在"}, status=404)
                return
            start = _q_float(qs, "start", record.start_time)
            start = min(max(start, record.start_time), record.end_time)
            speed = _q_float(qs, "speed", 1.0)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            generator = _iter_mjpeg(record.video_path, start, record.end_time, speed=speed)
            try:
                for jpeg in generator:
                    header = (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode("ascii")
                        + b"\r\n\r\n"
                    )
                    self.wfile.write(header)
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return
            finally:
                with contextlib.suppress(Exception):
                    generator.close()

        def _serve_export(self, filename: str) -> None:
            target = Path(filename)
            session_id = target.stem
            fmt = target.suffix.lower().lstrip(".")
            record = server.get_session(session_id)
            if record is None:
                self._send_json({"error": "会话不存在"}, status=404)
                return
            rows = record.analysis.full_records()
            if fmt == "csv":
                body = discard_records_csv_bytes(rows)
                self._send_bytes(
                    body,
                    "text/csv; charset=utf-8",
                    extra_headers={
                        "Content-Disposition": f'attachment; filename="mahjong_live_{session_id}.csv"',
                    },
                )
                return
            if fmt == "json":
                payload = {
                    "meta": record.meta(),
                    "records": rows,
                }
                body = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                self._send_bytes(
                    body,
                    "application/json; charset=utf-8",
                    extra_headers={
                        "Content-Disposition": f'attachment; filename="mahjong_live_{session_id}.json"',
                    },
                )
                return
            self._send_json({"error": "仅支持 csv / json 导出"}, status=400)

    return LiveHandler


# ---------------------------------------------------------------------------
# 进程内单例
# ---------------------------------------------------------------------------

_server_lock = threading.Lock()
_server_instance: Optional[LiveServer] = None


def get_live_server(host: str = "127.0.0.1", port: int = 8765) -> LiveServer:
    """获取（必要时启动）进程内唯一的本地实时分析服务。"""
    global _server_instance
    with _server_lock:
        if _server_instance is not None and _server_instance.is_alive():
            return _server_instance
        _server_instance = LiveServer(host=host, port=port)
        return _server_instance


def get_existing_live_server() -> Optional[LiveServer]:
    """返回已经启动的服务实例（不会新建）。"""
    with _server_lock:
        if _server_instance is not None and _server_instance.is_alive():
            return _server_instance
        return None


def shutdown_live_server() -> None:
    """停止进程内服务（主要供测试与退出清理使用）。"""
    global _server_instance
    with _server_lock:
        server, _server_instance = _server_instance, None
    if server is not None:
        server.stop()

# RT_arch R5：手来向估计/归属侧别纯函数簇已逐字搬至 live_origin（本簇函数 def 的默认参数需在 live_server
# 常量定义之后求值，且双向 import 安全要求只按模块 import；原名由 live_origin 模块尾回填到本模块 globals，
# 调用点与 monkeypatch 语义零改动）。
from . import live_origin as _live_origin  # noqa: E402  (re-export 见 live_origin 尾部回填)

# RT_arch R6：saved_mode 回放函数簇已逐字搬至 live_saved（原名由该模块尾部回填到本模块 globals，
# 调用点与 monkeypatch 语义零改动；本簇默认参数无名字求值，双向 import 顺序均安全）。
from . import live_saved as _live_saved  # noqa: E402  (re-export 见 live_saved 尾部回填)

# RT_arch R7：识别结果纠正/表格行修补函数簇已逐字搬至 live_correct（原名由该模块尾部回填到
# 本模块 globals，调用点与 monkeypatch 语义零改动；本簇默认参数均为字面量，无 def 期名字求值）。
from . import live_correct as _live_correct  # noqa: E402  (re-export 见 live_correct 尾部回填)

# RT_arch R8：实时结果与账本/事件同步函数簇已逐字搬至 live_sync（原名由该模块尾部回填到
# 本模块 globals，调用点与 monkeypatch 语义零改动；本簇默认参数均为字面量，无 def 期名字求值）。
from . import live_sync as _live_sync  # noqa: E402  (re-export 见 live_sync 尾部回填)
