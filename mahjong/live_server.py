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
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import parse_qs, urlparse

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
    warp_region_lock,
)
from .video import read_frame_at_time, video_info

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
HAND_RECHECK_GAP = 3.5   # 手牌锁定后每隔多少秒复核一次（复核帧会顺带跑 ROI 与桌面牌完整分类）
# 关键帧门控（Step 3）：桌面 ROI 与上一帧几乎没变化时跳过 ROI 局部放大检测（省 ~170ms/帧），
# 变化大或超过 ROI_GAP 时立即做；检测/跟踪仍逐帧进行（整帧跳过会打断跟踪连续性，已实测否决）。
# 0.5s 采样实测：40–100s 约 27% 帧、280–320s 约 23% 帧桌面平均绝对差 < 8。
KEYFRAME_DIFF = 8.0      # 桌面 ROI 平均绝对差低于该值视为画面几乎没变（0..255）
KEYFRAME_ROI = (0.27, 0.20, 0.80, 0.58)   # 与 TABLE_ROI 一致：桌面牌区域
ORIGIN_CAPTURE_MIN_CONF = 0.60  # 与 TableMemory.origin_min_conf 对齐；0.72 以上才会成为强归属
ORIGIN_CAPTURE_MIN_SAMPLES = 2
# “回放已保存结果”是按时段混合的：只有当前时间点 ±该窗口内有保存的事件/手牌快照才回放，
# 其余时段照常实时识别并继续保存；saved_mode 只是用户手动开关（默认关）。
SAVED_NEAR_TOL = 5.0
# 手动手牌纠正只作用于保存时前后这么多秒：不能一次保存就把整段视频的手牌都锁成同一组
MANUAL_HAND_WINDOW = 3.0

try:  # 与 video.py 一致：OpenCV 延迟/可选导入
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 取决于本机环境
    cv2 = None  # type: ignore


class ApiError(ValueError):
    """接口拒绝请求时附带机器可读的 ``code``（前端据此决定是提示还是二次确认）。"""

    def __init__(self, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.code = code


def _require_cv2() -> Any:
    if cv2 is None:
        raise RuntimeError(
            "未安装 OpenCV。请执行：pip install opencv-python-headless "
            "（或 opencv-python），然后重新运行。"
        )
    return cv2


def _desk_small_gray(frame: Any) -> Any:
    """桌面 ROI 缩略灰度（关键帧门控用，<2ms）。cv2 不可用/帧无效返回 None。"""
    if cv2 is None or frame is None or getattr(frame, "size", 0) == 0:
        return None
    try:
        h, w = frame.shape[:2]
        x1 = max(0, int(KEYFRAME_ROI[0] * w))
        y1 = max(0, int(KEYFRAME_ROI[1] * h))
        x2 = min(w, int(KEYFRAME_ROI[2] * w))
        y2 = min(h, int(KEYFRAME_ROI[3] * h))
        if x2 <= x1 or y2 <= y1:
            return None
        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        return cv2.resize(gray, (240, 110), interpolation=cv2.INTER_AREA)
    except Exception:
        return None


def _desk_diff(prev: Any, cur: Any) -> Optional[float]:
    """两帧桌面 ROI 缩略灰度的平均绝对差（0..255）；无法比较返回 None。"""
    if prev is None or cur is None or getattr(prev, "shape", None) != getattr(cur, "shape", None):
        return None
    try:
        return float(cv2.mean(cv2.absdiff(prev, cur))[0])
    except Exception:
        return None


def _parse_box_safe(value: Any) -> Optional[list[float]]:
    """把前端传来的 bbox 解析成 [x1,y1,x2,y2]；无效返回 None。"""
    if not value or not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        box = [float(v) for v in value[:4]]
    except (TypeError, ValueError):
        return None
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def _q_float(qs: dict[str, list[str]], key: str, default: float) -> float:
    values = qs.get(key)
    if not values:
        return float(default)
    try:
        value = float(values[0])
    except (TypeError, ValueError):
        return float(default)
    if value != value or value in (float("inf"), float("-inf")):
        return float(default)
    return value


# ---------------------------------------------------------------------------
# 会话记录
# ---------------------------------------------------------------------------

@dataclass
class LiveSessionRecord:
    session_id: str
    video_path: str
    start_time: float
    end_time: float
    doc: Any
    mode: str
    video_name: str
    analysis: LiveAnalysisSession
    created_at: float = field(default_factory=time.time)
    rule_set_id: str = "hainan_mahjong"
    rule_name: str = "海南麻将"
    own_hand: list[str] = field(default_factory=list)
    doc_path: Optional[str] = None
    learning_dir: Optional[str] = None
    auto_enabled: bool = False
    auto_result: Optional[dict[str, Any]] = None
    auto_history: list[dict[str, Any]] = field(default_factory=list)
    auto_status: str = "off"
    auto_error: Optional[str] = None
    manual_override: bool = False
    manual_override_t: Optional[float] = None   # 手动纠正手牌保存时的时间（只在该时刻 ±MANUAL_HAND_WINDOW 内生效）
    target_t: float = 0.0
    auto_lock: threading.Lock = field(default_factory=threading.Lock)
    auto_stop: threading.Event = field(default_factory=threading.Event)
    auto_thread: Optional[threading.Thread] = None
    table_memory: Any = None
    live_turn_recovery: Optional[bool] = None   # 动态轮转链自洽恢复开关（MAHJONG_LIVE_TURN_RECOVERY，默认开；=0 回退 P0）
    live_tracking: Optional[bool] = None        # 动态抗重复框/自动解除假碰撞/长期副露扫描开关（MAHJONG_LIVE_TRACKING，默认开；=0 回退）
    hand_stabilizer: Any = None
    hand_lock: Any = None
    tile_voter: Any = None      # 跨帧牌名多数投票器（手牌；见 mahjong/tile_vote.py）
    region_lock: Any = None
    region_locked_t: float = 0.0
    saved_mode: bool = False   # 用户手动开关（默认关）：仅在已保存记录附近时段回放，其余时段实时识别
    saved_cutoff_ids: tuple[int, int] = (-1, -1)   # 开启回放时的保存数据截止线（事件 max id, 快照 max id）
    legacy_learning: dict = field(default_factory=dict)
    auto_ignore: bool = True   # 自动忽略与用户之前忽略过的误检长得像的检测
    marks: tuple = ()          # 用户标记的出牌 (event_id, 玩家, 牌名, 时间)，牌桌记忆按它对齐轮转
    annotation_learner: Any = None   # “我手动框、系统学”的样本匹配器（annotations 表）
    # ---- 识别诊断模式（默认关；开启后逐帧把中间结果写 JSONL，关闭不影响正常识别/播放）----
    diag_enabled: bool = False
    diag_recorder: Any = None
    diag_log_path: Optional[str] = None
    diag_lock: threading.Lock = field(default_factory=threading.Lock)
    force_reanalyze: bool = False   # 要求识别线程对当前画面重新跑一次完整识别（开启诊断时用）

    @property
    def is_simulated(self) -> bool:
        return self.mode == SIM_MODE

    def meta(self) -> dict[str, Any]:
        rules: dict[str, Any] = {}
        try:
            rules = self.doc.effective_rules()
        except Exception:
            rules = {}
        tile_count, tile_set, tiles = 0, "", []
        try:
            spec = get_tile_spec(rules)
            tile_count, tile_set, tiles = spec.total, spec.set_id, list(spec.tiles)
        except Exception:
            pass
        return {
            "session_id": self.session_id,
            "video_name": self.video_name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "mode": self.mode,
            "is_simulated": self.is_simulated,
            "rule_set_id": self.rule_set_id,
            "rule_name": self.rule_name,
            "rule": {
                "id": self.rule_set_id,
                "name": self.rule_name,
                "tile_count": tile_count,
                "tile_set": tile_set,
                "tiles": tiles,
            },
            "own_hand": list(self.own_hand),
            "auto_enabled": bool(self.auto_enabled),
            "saved_mode": bool(self.saved_mode),
        }


# ---------------------------------------------------------------------------
# MJPEG 推流（顺序解码 + 按倍速节流/跳帧）
# ---------------------------------------------------------------------------

def _iter_mjpeg(
    video_path: str,
    start_time: float,
    end_time: float,
    speed: float = 1.0,
    max_width: int = 960,
    quality: int = 78,
    max_output_fps: float = 25.0,
):
    """顺序解码视频并按实时节奏产出 JPEG 字节；客户端断开时由调用方关闭生成器。"""
    cv = _require_cv2()
    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return
    try:
        fps = float(cap.get(cv.CAP_PROP_FPS) or 0.0)
        if not (1.0 <= fps <= 240.0):
            fps = 25.0
        cap.set(cv.CAP_PROP_POS_MSEC, max(0.0, float(start_time)) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            return
        speed = min(max(float(speed), 0.25), 8.0)
        frame_dt = 1.0 / fps
        wall_start = time.monotonic()
        content_t = float(start_time)
        last_out_wall = -1e9
        out_min_gap = 1.0 / max(1.0, float(max_output_fps))
        height, width = frame.shape[:2]
        scale = (float(max_width) / float(width)) if width > int(max_width) else 1.0
        target_size = (int(width * scale), int(height * scale)) if scale < 1.0 else None

        while True:
            if content_t > end_time + 1e-6:
                break
            target_wall = (content_t - start_time) / speed
            now_rel = time.monotonic() - wall_start
            if target_wall > now_rel:
                wait = target_wall - now_rel
                if wait > 0.002:
                    time.sleep(min(wait, 0.5))
                now_rel = time.monotonic() - wall_start
            behind = now_rel - target_wall
            # 高倍速或系统卡顿时跳帧，保证画面跟得上虚拟时间
            skip_for_pace = behind > max(0.08, frame_dt * 2.5)
            skip_for_rate = speed > 1.01 and (now_rel - last_out_wall) < out_min_gap * 0.75
            if skip_for_pace or skip_for_rate:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                content_t += frame_dt
                continue

            img = frame
            if target_size is not None:
                img = cv.resize(frame, target_size, interpolation=cv.INTER_AREA)
            ok_enc, buffer = cv.imencode(
                ".jpg", img, [int(cv.IMWRITE_JPEG_QUALITY), int(quality)],
            )
            if ok_enc:
                last_out_wall = time.monotonic() - wall_start
                yield buffer.tobytes()
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            content_t += frame_dt
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# 自动识别后台线程（每个眼镜会话一个）
# ---------------------------------------------------------------------------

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


def _boxes_near(a: Any, b: Any) -> bool:
    """两个框中心是否几乎重合（按较大框的 0.65 倍宽高判定）。"""
    pa, pb = _parse_box_safe(a), _parse_box_safe(b)
    if pa is None or pb is None:
        return False
    acx, acy = (pa[0] + pa[2]) / 2.0, (pa[1] + pa[3]) / 2.0
    bcx, bcy = (pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0
    aw, ah = max(1.0, pa[2] - pa[0]), max(1.0, pa[3] - pa[1])
    bw, bh = max(1.0, pb[2] - pb[0]), max(1.0, pb[3] - pb[1])
    return abs(acx - bcx) <= 0.65 * max(aw, bw) and abs(acy - bcy) <= 0.65 * max(ah, bh)


def _collapse_overlapping_table_rows(rows: Any) -> Any:
    """合并几乎完全重叠的桌面检测行（同一张牌被检出两个框，标签可能不同）。

    评测里多出来的重复行不影响最近邻配对，但实机牌桌记忆会把它们当成两条轨迹 → 碰撞/待确认，
    HUD 的框也会叠在一起。这里只在交集占较小框面积 > 85% 时合并（保留置信度高的一行）；
    相邻牌在斜视角下的重叠通常远低于这个比例（实测约 0.25~0.45），不会被并掉。
    用户已纠正/已固定的行不参与合并。
    """
    if not isinstance(rows, list) or len(rows) < 2:
        return rows
    ordered = sorted(range(len(rows)), key=lambda i: -float((rows[i] or {}).get("conf") or 0.0))
    kept: list[int] = []
    kept_boxes: list[tuple[list[float], float, bool]] = []
    for i in ordered:
        row = rows[i] or {}
        box = row.get("box")
        fixed = bool(row.get("user_fixed") or row.get("corrected") or row.get("marked"))
        dup = False
        if box and len(box) >= 4 and not fixed:
            a1 = max(1.0, (float(box[2]) - float(box[0])) * (float(box[3]) - float(box[1])))
            for kb, a2, kfixed in kept_boxes:
                if kfixed:
                    continue
                ix1, iy1 = max(float(box[0]), kb[0]), max(float(box[1]), kb[1])
                ix2, iy2 = min(float(box[2]), kb[2]), min(float(box[3]), kb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter / min(a1, a2) > 0.85:
                    dup = True
                    break
        if dup:
            continue
        kept.append(i)
        if box and len(box) >= 4:
            kept_boxes.append(([float(v) for v in box[:4]],
                               max(1.0, (float(box[2]) - float(box[0])) * (float(box[3]) - float(box[1]))), fixed))
    return [rows[i] for i in kept]


def _manual_hand_active(record: "LiveSessionRecord", t: float) -> bool:
    """用户手动纠正的手牌在当前时刻是否生效（只作用于保存时刻附近，不锁死整段视频）。

    ``manual_override_t`` 为空时按旧语义视为一直生效（兼容旧会话与直接设置 ``manual_override`` 的测试）。
    """
    if not getattr(record, "manual_override", False) or not getattr(record, "own_hand", None):
        return False
    mt = getattr(record, "manual_override_t", None)
    if mt is None:
        return True
    try:
        return abs(float(t) - float(mt)) <= MANUAL_HAND_WINDOW
    except (TypeError, ValueError):
        return True


def _find_track_for_correction(
    memory: Any, box: Any, tile: str = "", t: float = 0.0,
    *, max_dist_tiles: float = 2.5, max_age: float = 15.0,
) -> Optional[dict[str, Any]]:
    """纠正时的兜底：按框位置找不到轨迹时，按“同牌名 + 时间接近 + 附近唯一”找最可能的那条。

    只在候选唯一且明显优于第二名时返回，避免把纠正改到相邻的另一张牌上。
    """
    if memory is None:
        return None
    try:
        b = [float(v) for v in (box or [])[:4]]
    except (TypeError, ValueError):
        return None
    if len(b) < 4 or b[2] <= b[0] or b[3] <= b[1]:
        return None
    scored: list[tuple[float, dict[str, Any]]] = []
    for row in memory.rows():
        if row.get("hidden") or row.get("meld") or row.get("claimed"):
            continue
        if tile and str(row.get("tile") or "") != tile:
            continue
        try:
            first_t = float(row.get("first_t") or 0.0)
        except (TypeError, ValueError):
            first_t = 0.0
        if t and abs(first_t - float(t)) > max_age:
            continue
        try:
            dist = tile_distance(b, [float(v) for v in (row.get("box") or [])[:4]])
        except Exception:
            continue
        if dist <= max_dist_tiles:
            scored.append((dist, row))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0])
    if len(scored) >= 2 and scored[1][0] - scored[0][0] < 0.45:
        return None   # 两张牌都像：宁可不改，也不改错
    return scored[0][1]


def _patch_auto_rows_for_correction(
    record: "LiveSessionRecord", box: Any, pred: str, tile: str, zone: str,
    set_zone: bool, hide: bool, correction_id: Any = None,
) -> bool:
    """兜底：轨迹没找到时也把纠正立刻反映到当前 auto_result（下一帧由牌桌记忆/学习库接管）。"""
    with record.auto_lock:
        auto = record.auto_result
        if not isinstance(auto, dict):
            return False
        changed = False
        for key in ("table", "table_tracks"):
            rows = auto.get(key)
            if not isinstance(rows, list):
                continue
            kept: list[Any] = []
            for row in rows:
                if not isinstance(row, dict):
                    kept.append(row)
                    continue
                same_box = _boxes_near(box, row.get("box")) if box else False
                same_tile = pred and str(row.get("tile") or "") == pred
                if not (same_box or same_tile):
                    kept.append(row)
                    continue
                if hide:
                    changed = True
                    continue
                row = dict(row)
                if tile:
                    row["tile"] = tile
                    row["corrected"] = True
                if set_zone and zone:
                    row["zone"] = zone
                    row["zone_source"] = "user"
                    row["zone_uncertain"] = False
                    row["owner_unknown"] = False
                    row["collision"] = False
                    row["pending_association"] = False
                    row["decided"] = True
                row["user"] = True
                row["user_fixed"] = True
                if correction_id is not None:
                    row["correction_id"] = correction_id
                kept.append(row)
                changed = True
            auto[key] = kept
        if changed and isinstance(auto.get("table"), list):
            by_zone: dict[str, list[str]] = {}
            for row in auto["table"]:
                if not isinstance(row, dict) or row.get("tentative") or row.get("tile") == "?":
                    continue
                by_zone.setdefault(str(row.get("zone") or UNKNOWN_ZONE), []).append(str(row.get("tile") or ""))
            auto["table_by_zone"] = by_zone
        return changed


def _find_track_for_item(memory: Any, box: Any, tile: str = "", zone: str = "") -> Optional[dict[str, Any]]:
    """按框位置在牌桌记忆里找对应的轨迹行（用于把手动纠错落到整条轨迹上）。"""
    if memory is None:
        return None
    try:
        b = [float(v) for v in (box or [])[:4]]
    except (TypeError, ValueError):
        return None
    if len(b) < 4 or b[2] <= b[0] or b[3] <= b[1]:
        return None
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    bw, bh = b[2] - b[0], b[3] - b[1]
    best: Optional[dict[str, Any]] = None
    best_d = 1e9
    for row in memory.rows():
        rb = row.get("box")
        if not rb or len(rb) < 4:
            continue
        rcx, rcy = (float(rb[0]) + float(rb[2])) / 2.0, (float(rb[1]) + float(rb[3])) / 2.0
        if abs(rcx - bcx) <= 0.8 * bw and abs(rcy - bcy) <= 0.8 * bh:
            d = abs(rcx - bcx) / bw + abs(rcy - bcy) / bh
            if tile and str(row.get("tile") or "") == tile:
                d -= 0.25
            if zone and str(row.get("zone") or "") == zone:
                d -= 0.10
            if d < best_d:
                best, best_d = row, d
    return best


def table_marks(record: "LiveSessionRecord") -> tuple:
    """牌局文档里的出牌标记 → ``(event_id, 玩家, 牌名, 时间)``，供牌桌记忆绑定（``sync_marks``）。"""
    out: list[tuple] = []
    for e in list(getattr(record.doc, "events", None) or []):
        if (
            getattr(e, "action", "") == "discard" and getattr(e, "confirmed", True)
            and getattr(e, "player", "") and getattr(e, "tile", "")
        ):
            out.append((str(e.event_id), str(e.player), str(e.tile), float(e.timestamp)))
    return tuple(out)


def _live_turn_recovery_enabled() -> bool:
    """动态/实时链路是否启用轮转链自洽恢复（默认开；MAHJONG_LIVE_TURN_RECOVERY=0 一键回退 P0 语义）。"""
    raw = str(os.environ.get("MAHJONG_LIVE_TURN_RECOVERY", "1")).strip().lower()
    return raw not in ("0", "false", "off", "no", "")


def _live_tracking_enabled() -> bool:
    """动态/实时链路是否启用抗重复框 / 自动解除假碰撞 / 长期副露扫描（默认开；MAHJONG_LIVE_TRACKING=0 回退）。"""
    raw = str(os.environ.get("MAHJONG_LIVE_TRACKING", "1")).strip().lower()
    return raw not in ("0", "false", "off", "no", "")


def _ensure_table_memory(record: "LiveSessionRecord") -> TableMemory:
    """取会话的牌桌记忆；没有就按当前玩法建一份（自动识别关闭时手动标注/纠正也要能落到记忆里）。"""
    memory = getattr(record, "table_memory", None)
    if memory is not None:
        return memory
    rules0 = record.doc.effective_rules()
    spec0 = get_tile_spec(rules0)
    copies = {str(tile): int(spec0.copies.get(tile, 4)) for tile in spec0.tiles}
    turn_order = tuple(rules0.get("turn_order") or ("我", "下家", "对家", "上家"))
    setup = getattr(record.doc, "setup", None) or {}
    dealer = str(setup.get("dealer") or turn_order[0])

    def _lookup(first_t: float, box: Any, **kw: Any) -> Optional[dict[str, Any]]:
        return lookup_track_fix(record.video_path, first_t, box, record.learning_dir, **kw)

    def _meld_zone(box: Any) -> str:
        fw, fh = _video_size_cached(record.video_path)
        return meld_zone_of_box(box, fw, fh)

    # lock_min_hits=3：新牌至少看 3 帧（跨帧票数）才锁定牌名，避免最早两帧的误判把牌名定死；
    # 配合密集采样（新牌出现后 +0.3s/+0.6s 补帧）与手牌 TileVoter，整体牌名 Top1 见 outputs/temporal_vote/。
    # 快速帧（只有检测牌名、没有分类复核）的票权重调低到 0.25：需要 6 帧快速票或 2 帧完整票
    # 才能锁定牌名，避免“检测模型把 西风 认成 南风”在追赶帧里被抢先锁定（动态回放实测）。
    # allow_stable_refresh=True：动态播放时首帧锁错、后续每帧都认对却被票池挡住的“锁死不改”，
    # 靠连续 refresh_frames 帧高置信一致证据刷新（静态语义/单测仍默认关，零回归）。
    # live_turn_recovery：动态播放 ~1s/帧时没有手牌/标记锚点，轮转链从第一张起全部待确认且永不恢复；
    # 开启后连续 3 张干净轮转弃牌即可自洽恢复（zone_source="turn_recovered"、zone_conf=0.75，低于强锚点），
    # 真实歧义/冲突/碰撞仍保持待确认。MAHJONG_LIVE_TURN_RECOVERY=0 一键回退 P0 语义。
    live_recovery = _live_turn_recovery_enabled()
    live_tracking = _live_tracking_enabled()
    # quality_weighting：按裁片质量（清晰度/亮度）加权投票，低质量帧只追踪不作牌名证据，
    # 连续帧同牌名打折（不把连续重复帧当独立证据）；MAHJONG_QUALITY_WEIGHTING=0 一键回退。
    quality_weighting = os.environ.get("MAHJONG_QUALITY_WEIGHTING", "1") != "0"
    record.live_turn_recovery = live_recovery
    record.live_tracking = live_tracking
    memory = TableMemory(copies, turn_order=turn_order, start_player=dealer, memory_lookup=_lookup,
                          meld_zone_lookup=_meld_zone, lock_min_hits=2, fast_weight=0.25,
                          allow_stable_refresh=True, quality_weighting=quality_weighting,
                          live_turn_recovery=live_recovery,
                          turn_recover_streak=2,
                          live_tracking=live_tracking, assoc_margin=0.20 if live_tracking else 0.40)
    record.table_memory = memory
    return memory


def _sync_marks(record: "LiveSessionRecord") -> None:
    """标记变了（新增/删除/回放）之后：让牌桌记忆把标记绑到桌上对应的牌上，后面的轮转跟着对齐。"""
    memory = getattr(record, "table_memory", None)
    marks = table_marks(record)
    record.marks = marks
    if memory is None:
        return
    with contextlib.suppress(Exception):
        if memory.sync_marks(marks):
            _sync_auto_from_memory(record)


def _sync_auto_from_memory(record: "LiveSessionRecord") -> None:
    """把手动纠正后的牌桌记忆同步回 record.auto_result，下一次轮询立即生效。"""
    memory = getattr(record, "table_memory", None)
    if memory is None:
        return
    with contextlib.suppress(Exception):
        rows = memory.rows()
        visible = [r for r in rows if not r.get("tentative") and r.get("tile") != "?"]
        by_zone: dict[str, list[str]] = {}
        for r in visible:
            by_zone.setdefault(str(r.get("zone") or UNKNOWN_ZONE), []).append(str(r.get("tile") or ""))
        with record.auto_lock:
            if isinstance(record.auto_result, dict):
                record.auto_result["table"] = visible
                record.auto_result["table_by_zone"] = by_zone
                record.auto_result["table_tracks"] = rows
                record.auto_result["auto_fixes"] = list(memory.fixes[-4:])
                record.auto_result["turn"] = memory.summary()
                record.auto_result["melds"] = [dict(m) for m in memory.melds[-6:]]
                record.auto_result["auto_ignore"] = bool(record.auto_ignore)


_VIDEO_SIZE_CACHE: dict[str, tuple[int, int]] = {}
_VIDEO_SIZE_LOCK = threading.Lock()


def _video_size_cached(video_path: str) -> tuple[int, int]:
    """读视频原始宽高（带缓存；仅当保存事件里没有 frame_w/frame_h 时兜底）。"""
    key = str(video_path)
    try:
        st = Path(video_path).stat()
        key = f"{video_path}|{st.st_mtime_ns}|{st.st_size}"
    except Exception:
        pass
    with _VIDEO_SIZE_LOCK:
        hit = _VIDEO_SIZE_CACHE.get(key)
    if hit is not None:
        return hit
    try:
        info = video_info(video_path)
        size = (int(info.get("width") or 0), int(info.get("height") or 0))
    except Exception:
        size = (0, 0)
    with _VIDEO_SIZE_LOCK:
        if len(_VIDEO_SIZE_CACHE) > 64:
            _VIDEO_SIZE_CACHE.clear()
        _VIDEO_SIZE_CACHE[key] = size
    return size


def _saved_cutoff(record: "LiveSessionRecord") -> tuple[int, int]:
    """开启回放时的保存数据截止线（首次用到时捕获，之后固定）。

    之后实时识别新写入的事件/快照 id 更大，不会反过来把当前时段切成回放。
    """
    ids = getattr(record, "saved_cutoff_ids", (-1, -1))
    if ids and int(ids[0]) >= 0:
        return (int(ids[0]), int(ids[1]))
    try:
        ids = saved_max_ids(record.video_path, learning_dir=record.learning_dir)
    except Exception:
        ids = (0, 0)
    record.saved_cutoff_ids = (int(ids[0]), int(ids[1]))
    return record.saved_cutoff_ids


def _saved_effective_at(record: "LiveSessionRecord", t: float) -> bool:
    """当前时点是否该用已保存的识别结果（回放）。

    条件：用户手动开了 saved_mode；当前时间 ±SAVED_NEAR_TOL 内有保存的事件/手牌快照；
    且当前时点之前已经有保存的数据（回放是因果的，避免附近只有未来记录时当前时点空白）。
    """
    if not bool(getattr(record, "saved_mode", False)):
        return False
    ev_max, hs_max = _saved_cutoff(record)
    try:
        info = saved_near(
            record.video_path, float(t), tol=SAVED_NEAR_TOL, learning_dir=record.learning_dir,
            event_max_id=ev_max, hand_max_id=hs_max,
        )
    except Exception:
        return False
    return bool(info.get("any") and info.get("has_before"))


def _build_saved_auto(
    record: "LiveSessionRecord", t: float, rules: Any,
    cutoff: Optional[tuple[int, int]] = None,
) -> dict[str, Any]:
    """用已保存的识别结果（事件 + 手牌快照）构造一份与实时识别同构的 auto 结果。

    这样 HUD / 牌河 / 记牌器 / 手牌分析都不用重新跑模型，直接按保存的数据分析；
    归属未知的牌 ``player="?"`` 会进入 ``pending``，用户点一下即可补上（写回同一条记录）。
    ``cutoff`` = (事件 max id, 快照 max id)：只回放截止线之前保存的数据。
    """
    ev_max = int(cutoff[0]) if cutoff and cutoff[0] >= 0 else None
    hs_max = int(cutoff[1]) if cutoff and len(cutoff) > 1 and cutoff[1] >= 0 else None
    events = list_recognition_events(
        record.video_path, t_max=t, learning_dir=record.learning_dir, max_id=ev_max,
    )
    snap = latest_hand_snapshot(
        record.video_path, t_max=t, learning_dir=record.learning_dir, max_id=hs_max,
    )
    frame_w, frame_h = 0, 0
    for ev in reversed(events):
        fw, fh = int(ev.get("frame_w") or 0), int(ev.get("frame_h") or 0)
        if fw > 0 and fh > 0:
            frame_w, frame_h = fw, fh
            break
    if not (frame_w and frame_h):
        frame_w, frame_h = _video_size_cached(record.video_path)
    order = [str(x) for x in (rules.get("turn_order") or ("我", "下家", "对家", "上家"))]
    rows: list[dict[str, Any]] = []
    last_known: Optional[str] = None
    last_source = ""
    last_row: Optional[dict[str, Any]] = None
    unknown = 0
    for idx, ev in enumerate(events):
        player = str(ev.get("player") or "?")
        known = player in order
        if known:
            last_known, last_source, last_row = player, str(ev.get("source") or ""), ev
        else:
            unknown += 1
        zone = player if known else ""
        source = str(ev.get("source") or "auto")
        row = {
            "tile": str(ev.get("tile") or "?"),
            "conf": round(float(ev.get("confidence") or 0.0), 3),
            "share": 1.0,
            "uncertain": False,
            "box": ev.get("box"),
            "zone": zone,
            "zone_source": source,
            "zone_uncertain": not known,
            "confirmed": True,
            # 保存的识别事件不是牌局文档里的“标记”（标记另算），始终作为自动识别的牌河显示
            "marked": False,
            "predeal": False,
            "origin_zone": player if (known and source == "origin") else "",
            "origin_conf": round(float(ev.get("confidence") or 0.0), 3) if source == "origin" else 0.0,
            "origin_side": "",
            "claimed": False,
            "claimed_by": "",
            "meld": False,
            "meld_id": None,
            "track_id": f"saved-{int(ev.get('id') or 0)}",
            "saved_id": int(ev.get("id") or 0),
            "seq": idx + 1,
            "first_t": round(float(ev.get("t") or 0.0), 3),
            "locked": True,
            "settled": True,
            "tentative": False,
            "occluded": False,
            "user": source in ("user", "mark"),
            "corrected": source == "user",
            "correction_id": None,
            "source": source,
            "conflict": False,
            "hits": 1,
            "candidates": [],
            "saved": True,
        }
        rows.append(row)
    next_player = None
    if last_known in order:
        next_player = order[(order.index(last_known) + 1) % len(order)]
    turn_certain = bool(last_known) and last_source in ("user", "mark", "hand", "origin", "turn")
    last_placed = None
    if last_row is not None:
        last_placed = {
            "player": last_known, "tile": str(last_row.get("tile") or "?"),
            "t": round(float(last_row.get("t") or 0.0), 3),
            "source": last_source, "certain": turn_certain,
        }
    turn = {
        "saved": True,
        "tracks": len(rows),
        "locked": len(rows),
        "uncertain": unknown,
        "tentative": 0,
        "occluded": 0,
        "conflict": 0,
        "fix_seq": 0,
        "fixes": [],
        "next_player": next_player,
        "last_player": last_known,
        "turn_certain": turn_certain,
        "pending_claim": False,
        "pending_decision": unknown,
        "chain_broken": False,
        "last_placed": last_placed,
        "hand_seen": bool(snap),
        "deal_seen": bool(snap or rows),
        "deal_t": None,
        "predeal_sticky": 6.0,
        "predeal": 0,
        "hidden_restored": 0,
        "auto_ignored": 0,
        "auto_ignores": [],
        "melds": [],
        "meld_count": 0,
    }
    hand_tiles = list(snap["tiles"]) if snap else []
    hand_lock = {
        "locked": bool(snap), "tiles": hand_tiles,
        "locked_t": float(snap["t"]) if snap else None,
        "conf": float(snap["conf"]) if snap else 0.0,
        "melds": list(snap.get("melds") or []) if snap else [],
        "warnings": [],
    }
    return {
        "ok": True,
        "t": round(float(t), 3),
        "stale_s": 0.0,
        "fresh": True,
        "saved": True,
        "status": "saved",
        "fast": False,
        "n_dets": len(rows),
        "frame_w": frame_w or None,
        "frame_h": frame_h or None,
        "hand": [],
        "hand_tiles": hand_tiles,
        "hand_conf": float(snap["conf"]) if snap else 0.0,
        "hand_locked": bool(snap),
        "hand_lock": hand_lock,
        "hand_lock_t": hand_lock["locked_t"],
        "hand_from_t": float(snap["t"]) if snap else None,
        "hand_snapshot_t": float(snap["t"]) if snap else None,
        "table": rows,
        "table_tracks": rows,
        "table_by_zone": {},
        "turn": turn,
        "melds": [],
        "auto_fixes": [],
        "saved_count": len(rows),
        "saved_unknown": unknown,
        # 当前时点之前还没有任何保存的数据（只有附近的未来记录）：调用方应回退实时识别
        "saved_empty": not rows and snap is None,
    }


def _sync_track_events(
    record: "LiveSessionRecord",
    memory: Any,
    tracked: Sequence[dict[str, Any]],
    t: float,
    frame_w: int,
    frame_h: int,
    saved_keys: set[tuple],
    diag: Optional[dict[str, Any]] = None,
) -> int:
    """牌局事件层：把牌桌记忆里的已确认牌同步成“牌局事件”。

    - 一条物理轨迹最多绑定一条牌局事件（``recognition_events.id``）；绑定后位置变化、遮挡、
      碰撞都不再改写事件的牌名/归属/发生时间；
    - 碰撞 / 身份关联待确认的牌不自动生成事件；
    - 牌名未锁定不写事件（避免之后多帧改判时同一条轨迹写出两条事件）；
    - 已绑定事件完全不可变；新事件必须有本家手牌变化 / 可靠手来向 / 用户确认等动作证据，且归属可信。
    ``diag``（识别诊断，可选）：记录本次新建/补归属/跳过的事件及跳过原因。
    返回本次新绑定的事件数。
    """
    bound = 0
    # 学习库按“同视频 + 同牌 + 0.9 秒内”去重：两张不同轨迹可能被返回同一个事件 id。
    # 一条事件只能绑定一条物理轨迹，否则同一条牌局事件会被重复计入牌河/重复记牌。
    bound_ids: set[int] = set()
    with contextlib.suppress(Exception):
        for r in list(tracked) + list(memory.rows()):
            if r.get("event_id"):
                bound_ids.add(int(r["event_id"]))

    def _skip(row: Mapping[str, Any], reason: str) -> None:
        if diag is not None:
            diag.setdefault("skipped", []).append({
                "track_id": row.get("track_id"), "tile": str(row.get("tile") or ""),
                "zone": str(row.get("zone") or ""), "reason": reason, "t": round(float(t), 3),
            })

    for row in tracked:
        if row.get("tentative"):
            _skip(row, "tentative")
            continue
        if row.get("predeal"):
            _skip(row, "predeal")
            continue
        if row.get("meld"):
            _skip(row, "meld")
            continue
        if row.get("claimed"):
            _skip(row, "claimed")
            continue
        tile = str(row.get("tile") or "")
        if not tile or tile == "?":
            _skip(row, "tile_unknown")
            continue
        if not row.get("confirmed"):
            _skip(row, "not_confirmed")
            continue
        zone = str(row.get("zone") or "")
        player = zone if (zone in ("我", "下家", "对家", "上家") and not row.get("zone_uncertain")) else "?"
        witnessed = bool(row.get("ev_hand") or row.get("ev_origin") or row.get("user") or row.get("user_fixed"))
        trusted_owner = str(row.get("zone_source") or "") in ("hand", "origin", "user", "mark")
        ev_id = row.get("event_id")
        if ev_id:
            # 已绑定事件是不可变历史；自动帧无论静止、移动或重现都不能改牌名/归属/时间。
            if diag is not None:
                _skip(row, "already_bound")
            continue
        if row.get("marked"):
            _skip(row, "manual_marked")
            continue
        if not witnessed:
            _skip(row, "action_unverified")
            continue   # 静态确认/遮挡重现不是出牌事件
        if player == "?" or not trusted_owner:
            _skip(row, "owner_unverified")
            continue   # 不因轮转推断强行指定玩家
        if row.get("collision"):
            _skip(row, "collision")
            continue   # 碰撞 / 身份关联待确认：不自动生成牌局事件
        if row.get("pending_association"):
            _skip(row, "pending_association")
            continue
        if not (row.get("locked") or row.get("user")):
            _skip(row, "label_not_locked")
            continue   # 牌名还没锁定：先不写事件
        key = (round(float(row.get("first_t") or 0.0), 1), tile, player)
        if key in saved_keys:
            _skip(row, "already_saved")
            continue
        saved_ids = save_recognition_rows(
            record.video_path, [row], frame_size=(frame_w, frame_h),
            learning_dir=record.learning_dir,
        )
        if saved_ids:
            eid = int(saved_ids[0])
            saved_keys.add(key)
            if eid in bound_ids:
                # 学习库去重把这张（同牌、时间相近的）并返回了已绑定的事件 id：
                # 不把同一事件绑到第二条轨迹，否则就是“同一条牌局事件重复计数”。
                _skip(row, "event_id_already_bound")
                continue
            bound_ids.add(eid)
            memory.bind_event(int(row.get("track_id") or 0), eid, tile, player, t)
            row["event_id"] = eid
            row["event_frozen"] = True
            row["event_tile"] = tile
            row["event_zone"] = player
            bound += 1
            if diag is not None:
                diag.setdefault("created", []).append({
                    "event_id": eid, "track_id": row.get("track_id"),
                    "tile": tile, "player": player, "t": round(float(t), 3),
                    "owner_source": str(row.get("zone_source") or ""),
                })
        elif diag is not None:
            _skip(row, "save_failed")
    return bound


def _record_diag_frame(
    record: "LiveSessionRecord",
    memory: Any,
    res: dict[str, Any],
    tracked: Sequence[dict[str, Any]],
    t: float,
    frame_w: int,
    frame_h: int,
    events_diag: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """识别诊断：把这一帧的检测/分类/追踪/归属/事件中间结果写进 JSONL，并返回帧记录给 HUD。

    只在会话开启诊断且已创建记录器时调用；任何异常都由调用方吞掉，不影响识别结果。
    """
    recorder = getattr(record, "diag_recorder", None)
    if recorder is None:
        return None
    turn_summary: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        s = memory.summary()
        turn_summary = {
            "last_player": s.get("last_player"),
            "next_player": s.get("next_player"),
            "turn_certain": s.get("turn_certain"),
            "conflict": s.get("conflict"),
            "collision": s.get("collision"),
            "moving": s.get("moving"),
            "pending_association": s.get("pending_association"),
            "owner_unknown": s.get("owner_unknown"),
            "pending_decision": s.get("pending_decision"),
            "deal_seen": s.get("deal_seen"),
            "events_bound": s.get("events_bound"),
        }
    extra = {
        "fast": bool(res.get("fast")),
        "n_dets": res.get("n_dets"),
        "hand_tiles": list(res.get("hand_tiles") or []),
        "hand_locked": bool(res.get("hand_locked")),
        "table_rejected": dict(res.get("table_rejected") or {}),
        "table_by_zone": dict(res.get("table_by_zone") or {}),
    }
    return recorder.log_frame(
        t, frame_w, frame_h, tracked,
        raw_dets=res.get("det_diag") or [],
        turn=turn_summary, events=events_diag or {}, extra=extra,
    )


def _origin_hint_usable(origin: Any) -> bool:
    """手来向证据达到记忆层的最低采信门限；强弱归属仍由 TableMemory 再判定。"""
    try:
        return bool(
            origin.get("player")
            and int(origin.get("samples") or 0) >= ORIGIN_CAPTURE_MIN_SAMPLES
            and float(origin.get("confidence") or 0.0) >= ORIGIN_CAPTURE_MIN_CONF
            and not origin.get("ambiguous")
        )
    except Exception:
        return False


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
    record.auto_status = "warming"
    if not engine.warmup():
        record.auto_status = "unavailable"
        record.auto_error = engine.load_error or "模型预热失败"
        return
    record.auto_status = "running"
    reader = None

    rules0 = record.doc.effective_rules()
    turn_order = tuple(rules0.get("turn_order") or ("我", "下家", "对家", "上家"))
    setup = getattr(record.doc, "setup", None) or {}
    dealer = str(setup.get("dealer") or turn_order[0])

    memory = _ensure_table_memory(record)
    record.table_memory = memory
    _sync_marks(record)   # 开会话时回放进来的历史标记：能对上桌上已有的牌就绑上
    hand_stab = HandStabilizer()
    record.hand_stabilizer = hand_stab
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
    saved_keys: set[tuple] = set()
    with contextlib.suppress(Exception):
        for ev in list_recognition_events(record.video_path, learning_dir=record.learning_dir):
            saved_keys.add((round(float(ev["t"]), 1), str(ev["tile"]), str(ev["player"] or "?")))
    last_hand_sig: Optional[str] = None
    last_hand_save_t: Optional[float] = None
    last_hand_boxes: list[list[float]] = []   # 上一帧识别到的手牌框（快速帧跳过手牌识别时做横带过滤用）
    last_hand_full_t: float = -1e9            # 上一次完整识别手牌的时间（锁定后按 HAND_RECHECK_GAP 复核）
    last_roi_t: float = -1e9                  # 上一次做中央牌堆局部放大检测（ROI）的时间
    ROI_GAP = 1.0                             # 动态播放时 ROI 局部放大检测的间隔（秒）：既保留召回又省 ~200ms/帧
    resume_reset = False   # 刚从“回放已保存结果”切回实时：下一帧先清空牌桌记忆/手牌，避免拿旧状态续上

    def _store(res: dict[str, Any], bucket: int, fast: bool, t: Optional[float] = None) -> None:
        res["ok"] = True
        res["bucket"] = bucket
        res["fast"] = bool(fast)
        if t is not None:
            res["t"] = round(float(t), 3)
        with record.auto_lock:
            # 播放中追赶旧目标时，不要让过时结果覆盖已经更新到更晚时间点的结果
            prev = record.auto_result
            if prev is not None and float(res.get("t", 0.0)) < float(prev.get("t", 0.0)):
                return
            record.auto_result = res
            record.auto_history.append({
                "t": res["t"],
                "hand_tiles": list(res.get("hand_tiles") or []),
                "hand": list(res.get("hand") or []),
                "hand_conf": float(res.get("hand_conf") or 0.0),
            })
            record.auto_history = record.auto_history[-40:]

    def _analyze(
        frame: Any, rules: Any, fast: bool, known_boxes: Optional[Sequence[Sequence[float]]] = None,
        skip_hand: bool = False, hand_boxes_hint: Optional[Sequence[Sequence[float]]] = None,
        roi: bool = True,
    ) -> dict[str, Any]:
        # 已关闭 40×40 像素模板的“样本自动覆盖”：它分不清牌，会把本来正确的牌改错
        # （如 7万→8万）。用户纠错改由牌桌记忆按整条轨迹生效（/correct → memory.confirm）。
        # known_boxes：已锁定的桌面牌框，跳过这些牌的分类复核（只用于位置匹配）。
        # skip_hand：手牌已锁定时的快速帧跳过整条手牌分支（YOLO 手牌检测 + 聚类 + 分类）。
        # debug：识别诊断开启时让引擎对所有桌面牌记录分类 Top3 与原始检测（关闭时不传，零额外开销）。
        debug = bool(getattr(record, "diag_enabled", False))
        extra: dict[str, Any] = {}
        if skip_hand:
            extra["skip_hand"] = True
            if hand_boxes_hint:
                extra["hand_boxes_hint"] = hand_boxes_hint
        if not roi:
            extra["roi"] = False
        if known_boxes:
            try:
                return engine.analyze_frame(
                    frame, rules, fast=fast, known_boxes=known_boxes, debug=debug, **extra,
                )
            except TypeError:  # 兼容不接受 known_boxes/debug/skip_hand 的旧引擎/测试替身
                try:
                    return engine.analyze_frame(frame, rules, fast=fast, known_boxes=known_boxes)
                except TypeError:
                    return engine.analyze_frame(frame, rules, fast=fast)
        try:
            return engine.analyze_frame(frame, rules, fast=fast, debug=debug, **extra)
        except TypeError:
            try:
                return engine.analyze_frame(frame, rules, fast=fast, skip_hand=skip_hand)
            except TypeError:
                return engine.analyze_frame(frame, rules, fast=fast)

    def _run(frame: Any, t: float, rules: Any, fast: bool, roi: bool = True) -> dict[str, Any]:
        """单帧识别 + 手牌锁定 + 牌桌记忆（区域锁定 / 手来向 / 轮转归属 / 吃碰杠 / 规则纠错）。"""
        nonlocal prev_gray, region_lock, last_hand_sig, last_hand_save_t, resume_reset, last_hand_boxes, last_hand_full_t, last_roi_t
        if resume_reset:
            # 中间一段是回放、没跑实时识别：牌桌记忆停在回放前，直接续上会把旧轨迹套到新画面
            with contextlib.suppress(Exception):
                memory.reset()
            _mh = list(record.own_hand) if _manual_hand_active(record, t) else []
            hand_stab.reset(_mh)
            hand_lock.reset(_mh)
            tile_voter.reset()
            prev_gray = None
            recent_frames.clear()
            last_hand_boxes = []
            last_hand_full_t = -1e9
            resume_reset = False
        last_t = memory.last_t
        jumped = last_t is not None and (t < last_t - 0.5 or t - last_t > memory.reset_gap)
        if jumped:
            prev_gray = None
            _mh = list(record.own_hand) if _manual_hand_active(record, t) else []
            hand_stab.reset(_mh)
            hand_lock.reset(_mh)
            tile_voter.reset()
            recent_frames.clear()
            last_hand_boxes = []
            last_hand_full_t = -1e9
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
        if not fast:
            with contextlib.suppress(Exception):
                known = memory.locked_boxes(motion)
        # 手牌已经锁定、且不是手动纠正时段：除了每隔 HAND_RECHECK_GAP 秒（或 fast 帧之外）的复核帧，
        # 其余帧跳过整条手牌分支（省 ~0.45s/帧，播放时更跟得上）；完整识别帧仍会更新手牌、发现出牌/摸牌。
        need_hand = (
            (not hand_lock.locked)
            or _manual_hand_active(record, t)
            or (not fast and (t - last_hand_full_t) >= HAND_RECHECK_GAP)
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
        if roi and not fast:
            last_roi_t = float(t)
        if res.get("hand"):
            with contextlib.suppress(Exception):
                last_hand_boxes = [list(r["box"]) for r in res["hand"] if r.get("box")]
            if not res.get("hand_skipped"):
                last_hand_full_t = float(t)
        if res.get("hand_skipped"):
            # 跳过手牌识别时，把手牌状态按锁定手牌回填，保证稳定器/锁定器不会误以为“手牌消失”
            res["hand_tiles"] = list(hand_lock.tiles) if hand_lock.locked else []
        if record.auto_ignore:
            # 与用户之前忽略过的误检（筹码堆、牌背…）长得像的检测直接标成 non_tile，不进牌桌记忆
            with contextlib.suppress(Exception):
                mark_non_tile_rows(res, frame, record.video_path, learner=learner)
        # “我手动框、系统学”：对低置信度 / 碰撞区 / 教过的位置附近的桌面行用样本复核（只改牌名，不改归属）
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
        #    只有末尾有连续 >=3 帧的“密帧”（相邻间隔 <=0.45s，如暂停时 t/t+0.3/t+0.6 补帧）
        #    才用：动态播放时帧间隔 ~1 秒，多只手同时在动会被误判成“手来向有歧义”，
        #    把轮转链一路带成待确认。稀疏帧直接不用手来向，交给轮转规则 + 手牌证据。
        table_rows = res.get("table") or []
        frames_list: list[Any] = []
        if table_rows and recent_frames:
            frames_list = [recent_frames[-1]]
            for _item in reversed(list(recent_frames)[:-1]):
                if float(frames_list[0][0]) - float(_item[0]) <= 0.45:
                    frames_list.insert(0, _item)
                else:
                    break
        if table_rows and len(frames_list) >= 3:
            scale = 640.0 / float(frame_w) if frame_w else 1.0

            def _in_known(box: Sequence[float]) -> bool:
                cx = (float(box[0]) + float(box[2])) / 2.0
                cy = (float(box[1]) + float(box[3])) / 2.0
                for kb in known:
                    if float(kb[0]) <= cx <= float(kb[2]) and float(kb[1]) <= cy <= float(kb[3]):
                        return True
                return False

            for row in table_rows:
                box = row.get("box")
                if not box or _in_known(box):
                    continue
                with contextlib.suppress(Exception):
                    sbox = [float(v) * scale for v in box[:4]]
                    origin = detect_hand_origin(frames_list, sbox)
                    if _origin_hint_usable(origin):
                        row["origin_zone"] = origin["player"]
                        row["origin_conf"] = float(origin["confidence"])
                        row["origin_side"] = origin.get("side", "")
                    if origin.get("ambiguous"):
                        # 多只手同时在动：记录“手来向有歧义”，归属层据此标 owner_unknown，不靠轮转硬判
                        row["origin_ambiguous"] = True
                        row["origin_conf"] = max(float(row.get("origin_conf") or 0.0),
                                                 float(origin.get("confidence") or 0.0))

        # 4.5) 跨帧牌名多数投票（手牌）：把最近窗口内同一位置的多次识别做多数票，压掉单帧抖动/误判
        #      （手牌识别逐帧独立，单帧把“西风”认成“南风”很常见；多数票后更稳。原牌名留在 tile_raw）
        with contextlib.suppress(Exception):
            hand_rows = res.get("hand") or []
            if hand_rows:
                tile_voter.vote(t, hand_rows)
                res["hand_tiles"] = [str(row.get("tile") or "") for row in hand_rows]

        # 5) 手牌：未锁定时由稳定器去抖并尝试锁定；锁定后不再逐帧重认，只按事件更新
        hand_skipped = bool(res.get("hand_skipped"))
        # 跳过手牌识别的帧回填的是锁定手牌、不是新观测：必须告诉稳定器 observe=False，
        # 否则它会把上一张观测到的“少了一张”的待确认状态当成长时间不变而清掉，discard 永远不触发。
        hs = hand_stab.update(t, res.get("hand_tiles") or [], observe=not hand_skipped)
        hl = hand_lock.update(
            t, res.get("hand") or [], allow_relock=not _manual_hand_active(record, t),
        )
        if hand_lock.locked:
            relocked = bool(hl.get("just_locked") or hl.get("relocked"))
            if relocked:
                # 锁定/重锁时把稳定器对齐到锁定手牌，避免两边状态错位导致后续变化判定异常；
                # 这一帧的“新增/少一张”已被锁定结果吸收，不再重复 apply（否则会多补/多扣）。
                hand_stab.reset(hand_lock.tiles)
            elif not hand_skipped:
                _added = [str(x) for x in (hs.get("added") or [])]
                _discard = hs.get("discard")
                if _added and (not hs.get("removed") or _discard):
                    # 摸牌/遮挡解除（或一次 1 换 1 的前半）：把新看到的牌补进锁定手牌，
                    # 这样随后 14→13 的减少才能正确 apply_discard（否则会报“锁定手牌里没有这张”）
                    for _a in _added:
                        hand_lock.apply_draw(t, _a)
                if _discard and hand_lock.apply_discard(t, _discard):
                    hand_stab.reset(hand_lock.tiles)
            stable_tiles = list(hand_lock.tiles)
        else:
            stable_tiles = [str(x) for x in (hs.get("tiles") or [])]
        res["hand_tiles"] = stable_tiles
        res["hand_locked"] = bool(hand_lock.locked)
        res["hand_lock"] = hand_lock.summary()
        res["hand_lock_t"] = hand_lock.locked_t
        if len(res.get("hand") or []) != len(stable_tiles):
            res["hand"] = []

        # 6) 牌桌记忆：跟踪 + 轮转/手来向归属 + 吃碰杠 + 规则纠错
        tracked = memory.update(
            t, res.get("table") or [], motion=motion, fast=fast,
            hand_tiles=stable_tiles, hand_discard=hs.get("discard"),
        )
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

        visible = [r for r in tracked if not r.get("tentative") and r.get("tile") != "?"]
        by_zone: dict[str, list[str]] = {}
        for r in visible:
            if r.get("meld") or r.get("claimed"):
                continue
            by_zone.setdefault(str(r.get("zone") or UNKNOWN_ZONE), []).append(str(r.get("tile") or ""))
        res["table"] = visible
        res["table_by_zone"] = by_zone
        # 牌河/记牌用的“上桌确认过的弃牌历史”：含当前被手挡住/已离开画面的轨迹，
        # 避免玩家打出的牌因一帧看不到就从牌河里消失（用户反馈“打了很多牌都没记住”）。
        with contextlib.suppress(Exception):
            res["table_history"] = memory.history_rows()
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
            t = float(record.target_t)
            t = min(max(t, record.start_time), max(record.start_time, record.end_time - 0.05))
            bucket = int(t)
            if last_target_t is not None and t > last_target_t + 1e-3:
                last_target_advance_wall = time.monotonic()
            if last_target_t is not None and t < last_target_t - 0.5:
                # 往回拖进度条：更晚时点的旧结果不能再用（否则 _store 的“防过时结果覆盖”会把
                # 新时点的结果一直挡掉）；清掉后重新识别，并重置牌桌记忆/手牌避免拿旧状态续上。
                with record.auto_lock:
                    if record.auto_result is not None and float(record.auto_result.get("t", 0.0)) > t + 0.5:
                        record.auto_result = None
                resume_reset = True
            last_target_t = t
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
            if bucket == last_bucket and not playing:
                # 识别比前端推时间还快（或刚启动）：目标时间在 0.65s 内刚前进过，可能只是下一次轮询还没到，
                # 稍等而不是把当前帧当“暂停”去补拍 t±0.35s（那会白做几帧、拖慢节奏、产出重复时间点）。
                if time.monotonic() - last_target_advance_wall < 0.65 and last_t_seen is not None:
                    time.sleep(0.03)
                    continue
                if last_fast:
                    # 画面停在当前秒：把刚才的快速结果补成完整识别（含桌面牌分类复核）
                    time.sleep(0.2)
                    if int(float(record.target_t)) != bucket:
                        continue
                    try:
                        frame = reader.read_at(t)
                    except Exception:
                        frame = None
                    if frame is None:
                        time.sleep(0.1)
                        continue
                    res = _run(frame, t, record.doc.effective_rules(), False)
                    last_fast = False
                    _store(res, bucket, False, t=t)
                    probes_left = 2
                elif probes_left > 0:
                    # 一张牌要连续看到两帧才算数。画面停住时同一帧不会重复出结果，刚落地不到 1 秒的牌
                    # 就一直是“待定”、不提示。所以停住时再看这一秒里前后各差 0.35 秒的画面：
                    # 用户一暂停，刚上桌的牌就能凑够两帧、马上出现“待确认”，不用先播放一下再回来。
                    time.sleep(0.4)
                    if int(float(record.target_t)) != bucket:
                        continue
                    alt = round(t - 0.35, 3) if probes_left == 2 else round(t + 0.35, 3)
                    if alt < record.start_time or int(alt) != bucket:
                        probes_left -= 1
                        continue
                    try:
                        frame = reader.read_at(alt)
                    except Exception:
                        frame = None
                    if frame is None:
                        probes_left = 0
                        continue
                    res = _run(frame, alt, record.doc.effective_rules(), False)
                    probes_left -= 1
                    _store(res, bucket, False, t=t)   # 结果仍对应画面当前显示的时刻
                else:
                    time.sleep(0.05)
                continue
            rules = record.doc.effective_rules()
            # 播放中目标时间持续前进：每帧推理约 1 秒，等推理完客户端已把目标推过好几个整数秒。
            # 这里在推理前先按“当前”目标跳过去（最多 3 次），避免页面一直拿到过时数秒的画面。
            chase = 0
            while chase < 3:
                now_t = float(record.target_t)
                if now_t - t < 1.0:
                    break
                t2 = min(max(now_t, record.start_time), max(record.start_time, record.end_time - 0.05))
                if int(t2) <= bucket:
                    break
                t = t2
                chase += 1
            if int(t) != bucket:
                bucket = int(t)
            try:
                frame = reader.read_at(t)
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
            fast = (chase > 0) or (
                last_t_seen is not None and (t - last_t_seen) >= AUTO_FAST_LAG
            ) or (last_bucket is not None and (t - float(last_bucket)) >= AUTO_FAST_LAG)
            # 播放中按 ROI_GAP 隔一段时间做一次 ROI 局部放大检测（保留小牌召回，同时大幅降低平均帧耗时）；
            # 桌面有明显变化（desk_diff >= KEYFRAME_DIFF）时立即做一次；暂停/几乎停住时每次都做。
            roi_now = (not fast) and (
                (not playing)
                or (keyframe_gate and desk_diff is not None and desk_diff >= KEYFRAME_DIFF)
                or (t - last_roi_t) >= ROI_GAP
                or (t - last_roi_t) < 0
            )
            res = _run(frame, t, rules, fast, roi=roi_now)
            last_bucket = bucket
            last_fast = fast
            last_t_seen = t
            _store(res, bucket, fast, t=t)
            did_dense = False
            if memory.last_change and not fast and not record.auto_stop.is_set() and not playing:
                # 有轨迹消失 / 新框出现 / 被推走 / 碰撞：这一秒内再补 1~2 帧（约 0.3 秒间隔）拍下滑动过程，
                # 用来验证“身份转移”（同一张牌被推走）而不是把一次出牌拆成“消失 + 新牌”。
                # 只在暂停/几乎停住时补：播放中补未来时刻的帧只会让结果更滞后。
                extra = 0
                for k in (0.3, 0.6):
                    tt = round(t + k, 3)
                    if extra >= 2 or int(tt) != bucket or tt >= record.end_time:
                        continue
                    try:
                        f2 = reader.read_at(tt)
                    except Exception:
                        f2 = None
                    if f2 is None:
                        break
                    r2 = _run(f2, tt, rules, False)
                    last_t_seen = tt
                    extra += 1
                    did_dense = True
                    _store(r2, bucket, False, t=t)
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


def discard_conflict(
    events: Sequence[Any], player: str, tile: str, t: float,
) -> Optional[tuple[str, str]]:
    """再记一条“``player`` 在 ``t`` 打出 ``tile``”是否违反规则。返回 ``(code, 说明)``，没问题返回 None。

    - ``duplicate``：同一个人 1 秒内打了同一张牌——只可能是重复点击/重复采纳；
    - ``turn_violation``：同一个人连着出了两张，中间没人吃/碰/杠——麻将里不存在。
      （如果中间确实有人吃碰了，先标记那个动作，再记出牌。）
    """
    at = float(t)
    prior = sorted(
        (e for e in events if getattr(e, "confirmed", True) and float(e.timestamp) <= at + 1e-6),
        key=lambda e: (float(e.timestamp), int(getattr(e, "seq", 0) or 0)),
    )
    for e in prior:
        if (
            e.action == "discard" and e.player == player and str(e.tile or "") == tile
            and at - float(e.timestamp) < 1.0
        ):
            return "duplicate", f"{player} 刚刚已经记过打出 {tile}，这是重复记录，已忽略。"
    for e in reversed(prior):
        if e.action != "discard":
            continue
        if e.player != player:
            return None
        between = [
            x for x in prior
            if x.action in MELD_ACTIONS and float(e.timestamp) < float(x.timestamp) <= at + 1e-6
        ]
        if between:
            return None
        return (
            "turn_violation",
            f"{player} 上一张牌（{e.tile or ''}）刚打出，还没有别人出牌，同一个人不可能连出两张。"
            "如果中间有人吃/碰/杠，请先在【录入】里标记那个动作；如果上一条记错了，请先撤销或改正它。",
        )
    return None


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
    ) -> str:
        session_id = uuid.uuid4().hex[:12]
        name = video_name or Path(video_path).name
        # 真实同步会话：把学习库里记住的用户动作标记（出牌/吃/碰/杠/胡）回放进牌局文档
        if mode == SYNC_MODE:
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
        )
        # 注意：saved_mode 只是用户手动开关（默认关）。会话创建不再因为库里有保存记录就切成回放；
        # 默认始终实时识别并继续保存，用户主动开启后才在“保存记录附近时段”回放。
        with contextlib.suppress(Exception):
            record.legacy_learning = legacy_summary(video_path, learning_dir=self.learning_dir)
            record.region_lock = load_region_lock(video_path, self.learning_dir)
            if record.region_lock is not None:
                record.region_locked_t = float(record.region_lock.reference_t)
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
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            qs = parse_qs(parsed.query)

            if parts == ["health"]:
                self._send_bytes(b"ok", "text/plain; charset=utf-8")
                return
            if not parts:
                self._send_index()
                return
            if parts == ["glasses"]:
                self._create_glasses_and_redirect(qs)
                return
            if parts[0] == "glasses" and len(parts) >= 2:
                self._serve_glasses_page(parts[1])
                return
            if parts == ["api", "rulesets"]:
                options = [
                    {k: v for k, v in item.items() if k != "config"}
                    for item in list_ruleset_options()
                ]
                self._send_json({"rulesets": options})
                return
            if parts[0] == "api" and len(parts) >= 3 and parts[1] == "glasses":
                if len(parts) >= 4 and parts[3] == "corrections":
                    record = server.get_session(parts[2])
                    if record is None:
                        self._send_json({"error": "会话不存在"}, status=404)
                    else:
                        self._send_json({
                            "ok": True,
                            "corrections": list_corrections(
                                record.video_path, learning_dir=record.learning_dir
                            ),
                        })
                    return
                if len(parts) >= 4 and parts[3] == "annotations":
                    record = server.get_session(parts[2])
                    if record is None:
                        self._send_json({"error": "会话不存在"}, status=404)
                    else:
                        self._send_json({
                            "ok": True,
                            "annotations": list_annotations(
                                record.video_path, learning_dir=record.learning_dir
                            ),
                        })
                    return
                if len(parts) >= 4 and parts[3] == "diag":
                    record = server.get_session(parts[2])
                    if record is None:
                        self._send_json({"error": "会话不存在"}, status=404)
                    else:
                        try:
                            n = int(_q_float(qs, "n", 5))
                        except (TypeError, ValueError):
                            n = 5
                        rec_obj = getattr(record, "diag_recorder", None)
                        summary = rec_obj.summary() if rec_obj is not None else {
                            "enabled": bool(record.diag_enabled),
                            "path": record.diag_log_path or "", "frames": 0,
                            "video": record.video_name, "session": record.session_id,
                        }
                        self._send_json({
                            "ok": True,
                            "enabled": bool(record.diag_enabled),
                            "log_path": record.diag_log_path,
                            "summary": summary,
                            "frames": rec_obj.recent(max(1, min(50, n))) if rec_obj is not None else [],
                        })
                    return
                self._serve_glasses_api(parts[2], qs)
                return
            if parts[0] == "live" and len(parts) >= 2:
                self._serve_live_page(parts[1])
                return
            if parts[0] == "stream" and len(parts) >= 2:
                self._serve_stream(parts[1], qs)
                return
            if parts[0] == "frame" and len(parts) >= 2:
                self._serve_frame(parts[1], qs)
                return
            if parts[0] == "api" and len(parts) >= 3 and parts[1] == "analysis":
                self._serve_analysis(parts[2], qs)
                return
            if parts[0] == "api" and len(parts) >= 3 and parts[1] == "session":
                record = server.get_session(parts[2])
                if record is None:
                    self._send_json({"error": "会话不存在"}, status=404)
                else:
                    self._send_json(record.meta())
                return
            if parts[0] == "export" and len(parts) >= 2:
                self._serve_export(parts[1])
                return
            self._send_json({"error": "not found", "path": parsed.path}, status=404)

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
                """从最近一次实时识别结果里取手牌（回放没有手牌快照时的兜底）。"""
                if not isinstance(res, dict):
                    return {}
                stale = abs(float(t) - float(res.get("t", -99.0)))
                if stale > AUTO_STALE_TOL:
                    return {}
                tiles = list(res.get("hand_tiles") or [])
                rows = list(res.get("hand") or [])
                conf = float(res.get("hand_conf") or 0.0)
                from_t = res.get("t")
                best = None
                for h in history:
                    if abs(float(h.get("t", -99.0)) - float(res.get("t", 0.0))) <= 6.0:
                        if best is None or (len(h.get("hand_tiles") or []), h.get("hand_conf", 0.0)) > (
                            len(best.get("hand_tiles") or []), best.get("hand_conf", 0.0)
                        ):
                            best = h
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
                stale_s = abs(float(t) - float(res.get("t", -99.0))) if res is not None else 99.0
                if res is not None and stale_s <= AUTO_STALE_TOL:
                    auto = res
                    auto["stale_s"] = round(stale_s, 2)
                    auto["fresh"] = stale_s <= AUTO_FRESH_TOL
                    # 当前帧手牌被遮挡时，沿用最近 6 秒内更完整的一次手牌识别
                    best = None
                    for h in history:
                        if abs(float(h.get("t", -99.0)) - float(res.get("t", 0.0))) <= 6.0:
                            if best is None or (len(h.get("hand_tiles") or []), h.get("hand_conf", 0.0)) > (
                                len(best.get("hand_tiles") or []), best.get("hand_conf", 0.0)
                            ):
                                best = h
                    hl = getattr(record, "hand_lock", None)
                    hand_locked = bool(hl is not None and getattr(hl, "locked", False))
                    if (not hand_locked) and best and len(best.get("hand_tiles") or []) > len(auto.get("hand_tiles") or []):
                        auto["hand_tiles"] = list(best.get("hand_tiles") or [])
                        auto["hand"] = list(best.get("hand") or [])
                        auto["hand_conf"] = float(best.get("hand_conf") or 0.0)
                        auto["hand_from_t"] = best.get("t")
                    # 用户纠正记忆：手牌已锁定后不再用旧的时间窗纠正覆盖；桌面牌由牌桌记忆接管
                    if not hand_locked:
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
            view = build_glasses_view(
                record.doc, rules, analysis, manual_hand, t, record.meta(),
                auto_result=auto,
            )
            view["auto_status"] = status
            view["auto_ignore"] = bool(record.auto_ignore)   # 自动忽略开关的状态不依赖识别结果是否新鲜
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
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except (TypeError, ValueError):
                length = 0
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
                if not isinstance(payload, dict):
                    raise ValueError("请求体必须是 JSON 对象")
            except Exception as exc:
                self._send_json({"error": f"请求 JSON 无效：{exc}"}, status=400)
                return

            if not (parts[:2] == ["api", "glasses"] and len(parts) >= 4):
                self._send_json({"error": "not found", "path": parsed.path}, status=404)
                return
            session_id, action = parts[2], parts[3]
            record = server.get_session(session_id)
            if record is None:
                self._send_json({"error": "会话不存在"}, status=404)
                return
            # 画面时间优先取 URL 上的 ?t=：“待确认”条提交的事件时间是牌落地的时刻，可能早于当前画面
            t = _q_float(
                parse_qs(parsed.query), "t",
                _q_float({"t": [str(payload.get("t", record.start_time))]}, "t", record.start_time),
            )
            try:
                rules = record.doc.effective_rules()
                message = ""
                if action == "hand":
                    tiles = normalize_hand_input(payload.get("tiles", ""), rules)
                    remember = bool(payload.get("remember"))
                    learned_msg = ""
                    if remember and tiles:
                        raw_auto: Optional[dict[str, Any]] = None
                        with record.auto_lock:
                            raw_auto = dict(record.auto_result) if record.auto_result else None
                        if raw_auto and abs(float(raw_auto.get("t", -99.0)) - t) <= 8.0:
                            predicted = [str(x) for x in (raw_auto.get("hand_tiles") or [])]
                            if predicted != tiles:
                                boxes = [r.get("box") for r in (raw_auto.get("hand") or [])]
                                frame = None
                                with contextlib.suppress(Exception):
                                    frame = read_frame_at_time(record.video_path, t)
                                saved = record_hand_correction(
                                    record.video_path, t, predicted, tiles,
                                    frame=frame, boxes=boxes, learning_dir=record.learning_dir,
                                )
                                learned_msg = (
                                    f"；已写入学习库（纠正 {saved['saved']} 条、样本 {saved['samples']} 张）"
                                )
                        else:
                            saved = record_hand_correction(
                                record.video_path, t, [], tiles, learning_dir=record.learning_dir,
                            )
                            learned_msg = f"；已写入学习库（纠正 {saved['saved']} 条）"
                    record.own_hand = tiles
                    record.manual_override = bool(tiles)
                    # 手动纠正只在保存时刻附近生效：否则在 90 秒处保存一次，整段视频的手牌都被锁成这一组
                    record.manual_override_t = float(t) if tiles else None
                    if record.hand_stabilizer is not None:
                        with contextlib.suppress(Exception):
                            record.hand_stabilizer.reset(tiles)
                    if record.hand_lock is not None:
                        with contextlib.suppress(Exception):
                            record.hand_lock.reset(
                                tiles, locked=bool(tiles), locked_t=float(t) if tiles else None,
                            )
                    message = (
                        f"本家手牌已保存（{len(tiles)} 张，手动覆盖自动识别，仅作用于当前时间 ±{MANUAL_HAND_WINDOW:.0f} 秒）" if tiles
                        else "本家手牌已清空（恢复自动识别）"
                    ) + learned_msg
                elif action == "correct":
                    items = payload.get("table") or []
                    if not isinstance(items, list) or not items:
                        raise ValueError("没有需要保存的桌面牌纠正")
                    allowed_tiles = set(get_tile_spec(rules).tiles)
                    allowed_zones = {"我", "下家", "对家", "上家"}
                    with record.auto_lock:
                        raw_auto = dict(record.auto_result) if record.auto_result else None
                    raw_rows = list((raw_auto or {}).get("table") or [])

                    def _find_raw_row(box: Any) -> Optional[dict[str, Any]]:
                        parsed = _parse_box_safe(box)
                        if parsed is None or not raw_rows:
                            return None
                        bcx, bcy = (parsed[0] + parsed[2]) / 2.0, (parsed[1] + parsed[3]) / 2.0
                        bw = max(1.0, parsed[2] - parsed[0])
                        bh = max(1.0, parsed[3] - parsed[1])
                        for row in raw_rows:
                            rb = _parse_box_safe(row.get("box"))
                            if rb is None:
                                continue
                            rcx, rcy = (rb[0] + rb[2]) / 2.0, (rb[1] + rb[3]) / 2.0
                            if abs(rcx - bcx) <= 0.65 * bw and abs(rcy - bcy) <= 0.65 * bh:
                                return row
                        return None

                    def _box_near(a: Any, b: Any) -> bool:
                        pa, pb = _parse_box_safe(a), _parse_box_safe(b)
                        if pa is None or pb is None:
                            return False
                        acx, acy = (pa[0] + pa[2]) / 2.0, (pa[1] + pa[3]) / 2.0
                        bcx, bcy = (pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0
                        aw, ah = max(1.0, pa[2] - pa[0]), max(1.0, pa[3] - pa[1])
                        bw, bh = max(1.0, pb[2] - pb[0]), max(1.0, pb[3] - pb[1])
                        return abs(acx - bcx) <= 0.65 * max(aw, bw) and abs(acy - bcy) <= 0.65 * max(ah, bh)

                    prepared: list[dict[str, Any]] = []
                    track_rows: list[Optional[dict[str, Any]]] = []
                    memory = record.table_memory
                    need_frame = False
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        box = item.get("box")
                        try:
                            saved_id = int(item.get("saved_id") or 0)
                        except (TypeError, ValueError):
                            saved_id = 0
                        saved_ev = (
                            get_recognition_event(saved_id, learning_dir=record.learning_dir)
                            if saved_id else None
                        )
                        raw_row = _find_raw_row(box) if saved_ev is None else None
                        raw_uncertain = False
                        if saved_ev is not None:
                            # 回放出来的已保存行：按保存记录本身的牌名/归属判定是否改动
                            pred = str(saved_ev.get("tile") or "")
                            raw_zone = str(saved_ev.get("player") or "")
                            if raw_zone in ("?", ""):
                                raw_zone = ""
                                raw_uncertain = True
                        elif raw_row is not None:
                            pred = str(raw_row.get("tile") or "")
                            raw_zone = str(raw_row.get("zone") or "")
                            # 待确认的牌内部带着“画面区域猜测”（如 我/下家），不能当成已确认归属
                            raw_uncertain = bool(raw_row.get("zone_uncertain")) or raw_zone in ("", "?")
                            if raw_zone == "?":
                                raw_zone = ""
                        else:
                            # 兼容 HUD 旧字段（prev_tile）与学习卡片字段（predicted）
                            pred = str(item.get("prev_tile") or item.get("predicted") or "")
                            raw_zone = str(item.get("prev_zone") or "")
                            raw_uncertain = bool(item.get("prev_zone_uncertain")) or raw_zone in ("", "?")
                        delete = bool(item.get("delete"))
                        tile = "" if delete else str(item.get("tile") or "").strip()
                        chosen = str(item.get("zone") or "").strip()
                        if delete:
                            zone, set_zone = "我", False      # 忽略误检不需要归属
                        elif chosen:
                            zone, set_zone = chosen, True     # 用户明确选了是谁打的
                        else:
                            zone, set_zone = raw_zone, False  # 没选归属（只改牌名）：保持原来的判定，可能是“待确认”
                        if set_zone and zone not in allowed_zones:
                            raise ValueError(f"归属玩家无效：{zone}（可选：我/下家/对家/上家）")
                        if not delete:
                            if tile not in allowed_tiles:
                                raise ValueError(f"牌 {tile} 不在当前玩法牌池中")
                            # 待确认的牌：哪怕选的归属正好等于隐藏的区域猜测，也必须算作改动（把归属坐实）
                            if tile == pred and (not set_zone or (zone == raw_zone and not raw_uncertain)):
                                continue
                        tr_now = _find_track_for_item(memory, box, tile=pred, zone=raw_zone) if memory is not None else None
                        if tr_now is None and memory is not None and not delete:
                            tr_now = _find_track_for_correction(memory, box, pred, t)
                        prepared.append({
                            "box": box, "predicted": pred, "prev_zone": "" if raw_uncertain else raw_zone,
                            "zone_uncertain": raw_uncertain,
                            "tile": tile, "zone": zone, "set_zone": set_zone, "delete": delete,
                            "saved_id": saved_id,
                            # 被推走/碰撞过的轨迹：纠正记录标“移动后纠正”，回放时不再按旧 bbox 套用
                            "moved": bool(tr_now and (tr_now.get("moved") or tr_now.get("collision"))),
                        })
                        track_rows.append(tr_now)
                        if delete or tile != pred:
                            need_frame = True   # 改牌名存正样本；忽略误检存负样本
                    if not prepared:
                        message = "桌面牌没有改动"
                    else:
                        frame = None
                        if need_frame:
                            with contextlib.suppress(Exception):
                                frame = read_frame_at_time(record.video_path, t)
                        saved = record_table_correction(
                            record.video_path, t, prepared,
                            frame=frame, learning_dir=record.learning_dir,
                        )
                        # 把手动纠正落到整条牌桌轨迹上：之后同一张牌一直有效，不再“过几秒又犯”；
                        # 回放出来的已保存行（带 saved_id）直接用 update_recognition_event 写回原记录；
                        # 没有对应轨迹时再按时间/牌名/位置找保存的识别记录。
                        ids = list(saved.get("ids") or [])
                        for idx, item in enumerate(prepared):
                            hide = bool(item.get("delete"))
                            tr = track_rows[idx] if idx < len(track_rows) else None
                            saved_done = False
                            sid_saved = int(item.get("saved_id") or 0)
                            if sid_saved:
                                if hide:
                                    saved_done = delete_recognition_event(
                                        sid_saved, learning_dir=record.learning_dir,
                                    ) > 0
                                else:
                                    saved_done = update_recognition_event(
                                        sid_saved,
                                        tile=str(item.get("tile") or "") if item.get("tile") else None,
                                        player=str(item.get("zone") or "") if item.get("set_zone") else None,
                                        source="user", learning_dir=record.learning_dir,
                                    )
                            if tr is not None:
                                info = memory.confirm(
                                    int(tr["track_id"]),
                                    tile=None if hide else str(item.get("tile") or ""),
                                    zone=(str(item.get("zone") or "") if item.get("set_zone") else None),
                                    hide=hide,
                                    frame=frame,
                                )
                                if info is not None and idx < len(ids):
                                    track_obj = memory.get(int(tr["track_id"]))
                                    if track_obj is not None:
                                        track_obj.fix_id = int(ids[idx])
                                # 同时更新已保存的识别记录，下次直接回放时也是纠正后的牌名/归属
                                if not saved_done:
                                    with contextlib.suppress(Exception):
                                        first_t = float(tr.get("first_t") or t)
                                        cands = list_recognition_events(
                                            record.video_path, t_min=first_t - 2.0, t_max=first_t + 2.0,
                                            learning_dir=record.learning_dir,
                                        )
                                        if cands:
                                            target_ev = min(cands, key=lambda ev: abs(float(ev["t"]) - first_t))
                                            if hide:
                                                delete_recognition_event(int(target_ev["id"]), learning_dir=record.learning_dir)
                                            else:
                                                update_recognition_event(
                                                    int(target_ev["id"]),
                                                    tile=str(item.get("tile") or "") if item.get("tile") else None,
                                                    player=str(item.get("zone") or "") if item.get("set_zone") else None,
                                                    source="user", learning_dir=record.learning_dir,
                                                )
                                continue
                            if saved_done:
                                continue
                            with contextlib.suppress(Exception):
                                saved_evs = list_recognition_events(
                                    record.video_path, t_min=float(t) - 8.0, t_max=float(t) + 8.0,
                                    learning_dir=record.learning_dir,
                                )
                                want_tile = str(item.get("predicted") or "")
                                box_i = item.get("box")
                                matches: list[tuple[float, dict[str, Any]]] = []
                                for ev in saved_evs:
                                    by_tile = bool(want_tile) and str(ev.get("tile") or "") == want_tile
                                    by_box = _box_near(box_i, ev.get("box"))
                                    if not (by_tile or by_box):
                                        continue
                                    # 位置对上的优先，其次时间最近的
                                    score = abs(float(ev.get("t") or 0.0) - float(t)) - (2.0 if by_box else 0.0)
                                    matches.append((score, ev))
                                target_ev = min(matches, key=lambda x: x[0])[1] if matches else None
                                if target_ev is not None:
                                    if hide:
                                        delete_recognition_event(int(target_ev["id"]), learning_dir=record.learning_dir)
                                    else:
                                        update_recognition_event(
                                            int(target_ev["id"]),
                                            tile=str(item.get("tile") or "") if item.get("tile") else None,
                                            player=str(item.get("zone") or "") if item.get("set_zone") else None,
                                            source="user", learning_dir=record.learning_dir,
                                        )
                        if memory is not None:
                            _sync_auto_from_memory(record)
                        # 牌桌记忆里没找到对应轨迹的纠正：直接补到当前 auto_result，保证界面立刻生效
                        # （下一帧新轨迹会由学习库 lookup_track_fix 按位置/时间恢复这条纠正）
                        for idx, item in enumerate(prepared):
                            if idx < len(track_rows) and track_rows[idx] is not None:
                                continue
                            with contextlib.suppress(Exception):
                                _patch_auto_rows_for_correction(
                                    record, item.get("box"), str(item.get("predicted") or ""),
                                    str(item.get("tile") or ""), str(item.get("zone") or ""),
                                    bool(item.get("set_zone")), bool(item.get("delete")),
                                    correction_id=(ids[idx] if idx < len(ids) else None),
                                )
                        message = f"已保存桌面牌纠正 {saved['saved']} 条"
                        if saved["samples"]:
                            message += f"、学习样本 {saved['samples']} 张"
                        message += "（立即生效并写入学习库）"
                elif action == "hand_draw":
                    # 本家摸牌（可以不知道摸到什么：先记 “?”，手牌张数 +1）
                    hl = record.hand_lock
                    if hl is None or not hl.locked:
                        raise ValueError("本家手牌尚未锁定，无法按事件更新")
                    tile_raw = payload.get("tile")
                    tile = str(tile_raw).strip() if tile_raw not in (None, "") else "?"
                    if tile != "?" and tile not in set(get_tile_spec(rules).tiles):
                        raise ValueError(f"牌 {tile} 不在当前玩法牌池中")
                    hl.apply_draw(float(t), tile)
                    if record.hand_stabilizer is not None:
                        with contextlib.suppress(Exception):
                            record.hand_stabilizer.reset(hl.tiles)
                    message = f"本家摸牌已记入手牌锁定：{tile}（共 {len(hl.tiles)} 张）"
                elif action == "annotate":
                    # 学习模式手动框选：把用户框住的牌/误检落到牌桌记忆 + 写 annotations 学习库
                    allowed_tiles = set(get_tile_spec(rules).tiles)
                    allowed_zones = {"我", "下家", "对家", "上家"}
                    box = _parse_box_safe(payload.get("box"))
                    if box is None:
                        raise ValueError("缺少有效的标注框（box 应为 [x1,y1,x2,y2]）")
                    kind = "non_tile" if str(payload.get("kind") or "") == "non_tile" else "tile"
                    tile = "" if kind == "non_tile" else str(payload.get("tile") or "").strip()
                    zone = str(payload.get("zone") or "").strip()
                    if zone and zone not in allowed_zones:
                        raise ValueError(f"归属玩家无效：{zone}（可选：我/下家/对家/上家）")
                    if kind == "tile" and tile not in allowed_tiles:
                        raise ValueError(f"牌 {tile} 不在当前玩法牌池中")
                    context = str(payload.get("context") or "normal")
                    frame = None
                    with contextlib.suppress(Exception):
                        frame = read_frame_at_time(record.video_path, t)
                    saved = record_annotation(
                        record.video_path, t, box, tile=tile, zone=zone, kind=kind,
                        context=context, frame=frame, learning_dir=record.learning_dir,
                    )
                    was_none = record.table_memory is None
                    memory = _ensure_table_memory(record)
                    if was_none and isinstance(record.auto_result, dict):
                        # 自动识别还没建记忆（或会话没开自动识别）：先把当前识别行灌进记忆，
                        # 免得同步时把 HUD 上已有的牌清空
                        with contextlib.suppress(Exception):
                            memory.update(
                                float(t), record.auto_result.get("table") or [], fast=False,
                                hand_tiles=record.auto_result.get("hand_tiles") or [],
                            )
                    info = None
                    if memory is not None:
                        info = memory.annotate_tile(
                            float(t), box, tile=(tile or None), zone=(zone or None),
                            hidden=(kind == "non_tile"), fix_id=saved.get("id"),
                            force_new=bool(payload.get("force_new")),
                        )
                        with record.auto_lock:
                            if not isinstance(record.auto_result, dict):
                                # 自动识别还没出结果时也要让标注当场出现在 HUD（牌桌记忆为准）
                                record.auto_result = {
                                    "ok": True, "t": float(t),
                                    "status": record.auto_status or "running",
                                    "hand_tiles": [], "hand": [], "hand_conf": 0.0,
                                    "table": [], "table_by_zone": {}, "n_dets": 0,
                                    "frame_w": 0, "frame_h": 0,
                                }
                        _sync_auto_from_memory(record)
                    n_annot = annotations_count(record.video_path, record.learning_dir)
                    if kind == "non_tile":
                        message = f"已标注：不是牌（以后类似的会自动忽略），已教 {n_annot} 张"
                    else:
                        message = f"已标注：{tile}" + (f"（{zone} 打的）" if zone else "（归属待确认）") + f"，已教 {n_annot} 张"
                elif action == "annotate_delete":
                    try:
                        aid = int(payload.get("id"))
                    except (TypeError, ValueError):
                        raise ValueError("缺少有效的标注 id")
                    if not delete_annotation(aid, learning_dir=record.learning_dir):
                        raise ValueError("未找到该标注（可能已被撤销）")
                    memory = _ensure_table_memory(record)
                    if memory is not None:
                        with contextlib.suppress(Exception):
                            memory.revert(aid)
                            _sync_auto_from_memory(record)
                    message = f"已撤销标注 #{aid}（恢复为自动识别）"
                elif action == "event":
                    event = build_event_from_payload(payload, rules)
                    source = str(payload.get("source") or "manual")
                    memory = record.table_memory
                    track_id = payload.get("track_id")
                    # 已保存识别结果里“待确认（?）”的牌：点一下是谁打的 → 写回保存的识别记录
                    if source == "suggest" and isinstance(track_id, str) and track_id.startswith("saved-"):
                        try:
                            sid = int(track_id.split("-", 1)[1])
                        except (TypeError, ValueError):
                            raise ApiError("待确认的牌记录无效", "stale")
                        if not update_recognition_event_player(
                            sid, str(event.player), source="user", learning_dir=record.learning_dir,
                        ):
                            raise ApiError("这条保存的识别记录不存在（可能已被清空）", "stale")
                        message = f"已确认：{event.player} 打 {event.tile or ''}（已写入保存的识别记录）"
                    else:
                        if source == "suggest" and memory is not None and track_id is not None:
                            # “待确认”里点的牌指定了是哪一张：那张牌还在桌上才记得上
                            target = memory.get(int(track_id))
                            if target is None or not target.live:
                                raise ApiError("这张牌已经不在画面里了（画面变了），请刷新后重试", "stale")
                        if event.action == "discard" and not payload.get("force"):
                            conflict = discard_conflict(record.doc.events, event.player, event.tile or "", event.timestamp)
                            if conflict:
                                # duplicate 一律拒绝（重复点击）；turn_violation 由 HUD 二次确认后带 force 重发
                                raise ApiError(conflict[1], conflict[0])
                        record.doc.add_event(event)
                        if event.action == "discard" and memory is not None:
                            # 用户记了一条出牌 = 已经发牌了：手牌可能一直识别不到，不能因此一直不记牌
                            memory.user_marked_discard(float(event.timestamp))
                        # 用户标记为准：删掉同一张牌附近已保存的自动识别记录，避免牌河/记牌重复
                        with contextlib.suppress(Exception):
                            delete_recognition_events_near(
                                record.video_path, float(event.timestamp),
                                tile=event.tile if event.action == "discard" else None,
                                tol=3.0, learning_dir=record.learning_dir,
                            )
                        # 本家事件同步到“手牌锁定”：出牌减一张、摸牌加一张、吃碰杠移到副露
                        hl = record.hand_lock
                        if hl is not None and event.player == "我":
                            with contextlib.suppress(Exception):
                                if event.action == "discard" and event.tile:
                                    hl.apply_discard(float(event.timestamp), str(event.tile))
                                elif event.action == "draw":
                                    hl.apply_draw(float(event.timestamp), str(event.tile or "?"))
                                elif event.action in MELD_ACTIONS:
                                    meld_tiles = list(event.tiles) if event.tiles else ([event.tile] if event.tile else [])
                                    hl.apply_meld(float(event.timestamp), event.action, meld_tiles,
                                                  from_player=str(event.from_player or ""))
                                if record.hand_stabilizer is not None and hl.locked:
                                    record.hand_stabilizer.reset(hl.tiles)
                        with contextlib.suppress(Exception):
                            mark_tiles = list(event.tiles) if event.tiles else ([event.tile] if event.tile else [])
                            add_mark(
                                record.video_path, event.timestamp, event.player, event.action,
                                tile=event.tile, tiles=mark_tiles, from_player=event.from_player,
                                note="HUD 录入", learning_dir=record.learning_dir,
                            )
                        if event.action == "discard":
                            _sync_marks(record)   # 这条标记是轮转的锚点：后面的牌按它重排
                        message = f"已记录并记住：{event.player} {event.action_label} {event.tile or ''}".strip()
                elif action == "undo":
                    ordered = sorted(record.doc.events, key=lambda e: (e.timestamp, e.seq or 0))
                    if not ordered:
                        raise ValueError("没有可撤销的事件")
                    last = ordered[-1]
                    record.doc.remove_event(last.event_id)
                    with contextlib.suppress(Exception):
                        delete_mark(
                            record.video_path, last.timestamp, last.player, last.action,
                            last.tile, learning_dir=record.learning_dir,
                        )
                    _sync_marks(record)   # 标记没了：它锚定的那张牌恢复自动判定，后面的牌重排
                    message = f"已撤销并同步学习库：{last.player} {last.action_label} {last.tile or ''}".strip()
                elif action == "event_delete":
                    ts = float(payload.get("timestamp", -1.0))
                    player = str(payload.get("player") or "")
                    act = str(payload.get("action") or "")
                    tile = str(payload.get("tile") or "")
                    target = None
                    for ev in record.doc.events:
                        if (
                            abs(float(ev.timestamp) - ts) < 0.02
                            and ev.player == player
                            and ev.action == act
                            and str(ev.tile or "") == tile
                        ):
                            target = ev
                            break
                    if target is None:
                        raise ValueError("未找到要删除的标记（可能已被删除）")
                    record.doc.remove_event(target.event_id)
                    with contextlib.suppress(Exception):
                        delete_mark(
                            record.video_path, target.timestamp, target.player, target.action,
                            target.tile, learning_dir=record.learning_dir,
                        )
                    _sync_marks(record)
                    message = f"已删除标记并同步学习库：{target.player} {target.action_label} {target.tile or ''}".strip()
                elif action == "correction_delete":
                    # 撤销单条纠正（含样本图）：清掉脏数据，立即从后续识别结果中消失
                    try:
                        cid = int(payload.get("id"))
                    except (TypeError, ValueError):
                        raise ValueError("缺少有效的纠正记录 id")
                    removed = delete_correction(cid, learning_dir=record.learning_dir)
                    if not removed:
                        raise ValueError("未找到该纠正记录（可能已被删除）")
                    if record.table_memory is not None:
                        with contextlib.suppress(Exception):
                            record.table_memory.revert(cid)
                            _sync_auto_from_memory(record)
                    message = f"已撤销纠正记录 #{cid}（含样本），后续识别不再应用"
                elif action == "correction_clear":
                    # 清空纠正记录：kinds 可指定只清某几类（如 table/table_hide），None 为全部
                    kinds_raw = payload.get("kinds")
                    kinds = None
                    if kinds_raw is not None:
                        if not isinstance(kinds_raw, list):
                            raise ValueError("kinds 必须是列表")
                        kinds = [str(k) for k in kinds_raw]
                    allowed_kinds = {"hand", "hand_tile", "table", "table_hide"}
                    if kinds and any(k not in allowed_kinds for k in kinds):
                        raise ValueError("kinds 含未知类型")
                    removed = clear_corrections(
                        record.video_path, learning_dir=record.learning_dir, kinds=kinds
                    )
                    if record.table_memory is not None and (
                        not kinds or any(k in ("table", "table_hide") for k in kinds)
                    ):
                        with contextlib.suppress(Exception):
                            record.table_memory.revert(None)
                            _sync_auto_from_memory(record)
                    message = f"已清空 {removed} 条纠正记录（含样本），后续识别不再应用"
                    if not kinds:
                        record.manual_override = False
                        record.manual_override_t = None
                elif action == "diag":
                    # 识别诊断模式：只旁路记录逐帧中间结果（独立 JSONL 目录），不改识别/追踪/事件判定
                    on = bool(payload.get("on", True))
                    with record.diag_lock:
                        if on:
                            if record.diag_recorder is None:
                                path = diag_log_path(
                                    record.learning_dir, record.video_path, record.session_id,
                                )
                                record.diag_recorder = DiagnosticsRecorder(
                                    path, video_name=record.video_name, session_id=record.session_id,
                                )
                                record.diag_log_path = str(path)
                            record.diag_enabled = True
                            record.force_reanalyze = True
                            message = f"识别诊断已开启：逐帧日志写入 {record.diag_log_path}"
                        else:
                            record.diag_enabled = False
                            rec_obj = record.diag_recorder
                            record.diag_recorder = None
                            if rec_obj is not None:
                                with contextlib.suppress(Exception):
                                    rec_obj.close()
                            message = "识别诊断已关闭（已写入的日志保留）"
                elif action == "saved_mode":
                    record.saved_mode = bool(payload.get("on", True))
                    if record.saved_mode:
                        # 以此刻已有的保存数据为截止线：之后实时识别新写入的记录不会反过来切成回放
                        record.saved_cutoff_ids = (-1, -1)
                        _saved_cutoff(record)
                        message = "已开启：保存记录附近时段回放，其余时段仍实时识别并继续保存"
                    else:
                        message = "已关闭：立即恢复实时自动识别（新识别结果会继续保存）"
                        if record.auto_enabled:
                            server._start_auto_worker(record)
                elif action == "saved_clear":
                    removed = clear_recognition_data(record.video_path, learning_dir=record.learning_dir)
                    record.saved_mode = False
                    record.saved_cutoff_ids = (-1, -1)
                    if record.table_memory is not None:
                        with contextlib.suppress(Exception):
                            record.table_memory.reset()
                    if record.hand_lock is not None:
                        with contextlib.suppress(Exception):
                            _mh_saved = list(record.own_hand) if _manual_hand_active(record, t) else []
                            record.hand_lock.reset(_mh_saved if _mh_saved else None)
                    message = (
                        f"已清空本视频保存的识别记录（{removed['events']} 条事件、"
                        f"{removed['hand_snapshots']} 条手牌快照），将重新识别"
                    )
                elif action == "legacy_purge":
                    res = purge_legacy(record.video_path, learning_dir=record.learning_dir, backup=True)
                    record.legacy_learning = legacy_summary(record.video_path, learning_dir=record.learning_dir)
                    message = (
                        f"已清理旧版学习数据：纠正 {res['corrections']} 条、标记 {res['marks']} 条"
                        + ("（已先备份数据库）" if res.get("backup") else "")
                    )
                elif action == "auto_ignore":
                    record.auto_ignore = bool(payload.get("on", True))
                    message = "已开启：与忽略过的误检相似的检测会自动忽略" if record.auto_ignore else "已关闭自动忽略"
                elif action == "marks_dedupe":
                    # 删掉“同一人 1 秒内重复记了同一张牌”的标记（重复点击/重复采纳造成的）
                    dup_ids = [i["event_id"] for i in find_mark_issues(record.doc.events) if i["type"] == "duplicate"]
                    removed = 0
                    for ev in list(record.doc.events):
                        if ev.event_id not in dup_ids:
                            continue
                        record.doc.remove_event(ev.event_id)
                        with contextlib.suppress(Exception):
                            delete_mark(
                                record.video_path, ev.timestamp, ev.player, ev.action,
                                ev.tile, learning_dir=record.learning_dir,
                            )
                        removed += 1
                    _sync_marks(record)
                    message = f"已删除 {removed} 条重复标记" if removed else "没有重复标记"
                elif action == "marks_clear":
                    # 删除本视频的全部标记（旧版本归属出错时留下的脏数据，一键清掉重新来）；
                    # 桌面牌的改名/忽略纠正不动，那些是用户逐张确认过的
                    removed = 0
                    for ev in list(record.doc.events):
                        record.doc.remove_event(ev.event_id)
                        with contextlib.suppress(Exception):
                            delete_mark(
                                record.video_path, ev.timestamp, ev.player, ev.action,
                                ev.tile, learning_dir=record.learning_dir,
                            )
                        removed += 1
                    _sync_marks(record)
                    message = f"已清空本视频的 {removed} 条标记（纠正记录保留）" if removed else "本视频没有标记"
                elif action == "auto":
                    if not server.enable_auto(session_id):
                        self._send_json({"error": "会话不存在"}, status=404)
                        return
                    message = "已开启自动识别"
                else:
                    self._send_json({"error": f"未知操作：{action}"}, status=404)
                    return
                self._save_record(record)
                view = self._glasses_payload(record, t)
            except ApiError as exc:
                self._send_json({"error": str(exc), "code": exc.code}, status=400)
                return
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            except Exception as exc:
                self._send_json({"error": f"操作失败：{exc}"}, status=500)
                return
            self._send_json({"ok": True, "message": message, "view": view})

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
