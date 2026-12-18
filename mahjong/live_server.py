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
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import parse_qs, urlparse

from .game_io import GameDocument
from .glasses import (
    build_event_from_payload,
    build_glasses_view,
    list_ruleset_options,
    load_ruleset_config,
    normalize_hand_input,
    ruleset_meta,
)
from .glasses_page import render_glasses_page, render_landing_page
from .learning import (
    add_mark,
    apply_corrections_to_auto,
    clear_corrections,
    delete_correction,
    delete_mark,
    learning_summary,
    list_corrections,
    load_mark_events,
    lookup_track_fix,
    record_hand_correction,
    record_table_correction,
)
from .live import (
    SIM_MODE,
    SYNC_MODE,
    LiveAnalysisSession,
    discard_records_csv_bytes,
)
from .live_page import render_live_page
from .rules import get_tile_spec
from .table_memory import HandStabilizer, TableMemory, _small_gray, estimate_motion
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

try:  # 与 video.py 一致：OpenCV 延迟/可选导入
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 取决于本机环境
    cv2 = None  # type: ignore


def _require_cv2() -> Any:
    if cv2 is None:
        raise RuntimeError(
            "未安装 OpenCV。请执行：pip install opencv-python-headless "
            "（或 opencv-python），然后重新运行。"
        )
    return cv2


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
    target_t: float = 0.0
    auto_lock: threading.Lock = field(default_factory=threading.Lock)
    auto_stop: threading.Event = field(default_factory=threading.Event)
    auto_thread: Optional[threading.Thread] = None
    table_memory: Any = None
    hand_stabilizer: Any = None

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
            by_zone.setdefault(str(r.get("zone") or "我"), []).append(str(r.get("tile") or ""))
        with record.auto_lock:
            if isinstance(record.auto_result, dict):
                record.auto_result["table"] = visible
                record.auto_result["table_by_zone"] = by_zone
                record.auto_result["table_tracks"] = rows
                record.auto_result["auto_fixes"] = list(memory.fixes[-4:])


def _auto_worker(record: "LiveSessionRecord") -> None:
    """持续识别 ``record.target_t`` 指向的画面，把结果写入 record.auto_result。

    识别链路：模型逐帧检测/分类 → 牌桌记忆（跟踪 + 证据锁定 + 轮转归属 + 4 张规则）
    → 只把结果给 HUD。已锁定的牌后续帧只匹配位置、不再重新分类，也不会被改牌名/改归属；
    只有新出现的牌才做分类并累加证据。
    """
    try:
        from .vision_auto import get_vision_engine
        from .video import VideoFrameReader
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
    spec0 = get_tile_spec(rules0)
    copies = {str(tile): int(spec0.copies.get(tile, 4)) for tile in spec0.tiles}
    turn_order = tuple(rules0.get("turn_order") or ("我", "下家", "对家", "上家"))
    setup = getattr(record.doc, "setup", None) or {}
    dealer = str(setup.get("dealer") or turn_order[0])

    def _lookup(first_t: float, box: Any) -> Optional[dict[str, Any]]:
        return lookup_track_fix(record.video_path, first_t, box, record.learning_dir)

    memory = TableMemory(
        copies, turn_order=turn_order, start_player=dealer, memory_lookup=_lookup,
    )
    record.table_memory = memory
    hand_stab = HandStabilizer()
    record.hand_stabilizer = hand_stab
    prev_gray: Any = None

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
    ) -> dict[str, Any]:
        # 已关闭 40×40 像素模板的“样本自动覆盖”：它分不清牌，会把本来正确的牌改错
        # （如 7万→8万）。用户纠错改由牌桌记忆按整条轨迹生效（/correct → memory.confirm）。
        # known_boxes：已锁定的桌面牌框，跳过这些牌的分类复核（只用于位置匹配）。
        if known_boxes:
            try:
                return engine.analyze_frame(frame, rules, fast=fast, known_boxes=known_boxes)
            except TypeError:  # 兼容不接受 known_boxes 的旧引擎/测试替身
                return engine.analyze_frame(frame, rules, fast=fast)
        return engine.analyze_frame(frame, rules, fast=fast)

    def _run(frame: Any, t: float, rules: Any, fast: bool) -> dict[str, Any]:
        """单帧识别 + 手牌稳定器 + 牌桌记忆（跟踪/锁定/轮转归属/规则纠错）。"""
        nonlocal prev_gray
        last_t = memory.last_t
        if last_t is not None and (t < last_t - 0.5 or t - last_t > memory.reset_gap):
            prev_gray = None
            hand_stab.reset()
        gray = _small_gray(frame, 640)
        motion = None
        if prev_gray is not None and gray is not None:
            with contextlib.suppress(Exception):
                motion = estimate_motion(
                    prev_gray, gray, orig_size=(frame.shape[1], frame.shape[0]),
                )
        prev_gray = gray
        known: list[list[float]] = []
        if not fast:
            with contextlib.suppress(Exception):
                known = memory.locked_boxes(motion)
        res = _analyze(frame, rules, fast=fast, known_boxes=known)
        hs = hand_stab.update(t, res.get("hand_tiles") or [])
        stable_tiles = [str(x) for x in (hs.get("tiles") or [])]
        res["hand_tiles"] = stable_tiles
        if len(res.get("hand") or []) != len(stable_tiles):
            res["hand"] = []
        removed = [str(x) for x in (hs.get("removed") or [])]
        hand_discard = removed[0] if len(removed) == 1 else None
        tracked = memory.update(
            t, res.get("table") or [], motion=motion, fast=fast,
            hand_tiles=stable_tiles, hand_discard=hand_discard,
        )
        visible = [r for r in tracked if not r.get("tentative") and r.get("tile") != "?"]
        by_zone: dict[str, list[str]] = {}
        for r in visible:
            by_zone.setdefault(str(r.get("zone") or "我"), []).append(str(r.get("tile") or ""))
        res["table"] = visible
        res["table_by_zone"] = by_zone
        res["table_tracks"] = tracked
        res["auto_fixes"] = list(memory.fixes[-4:])
        return res

    try:
        reader = VideoFrameReader(record.video_path)
        last_bucket: Optional[int] = None
        last_fast = False
        last_t_seen: Optional[float] = None
        while not record.auto_stop.is_set():
            t = float(record.target_t)
            t = min(max(t, record.start_time), max(record.start_time, record.end_time - 0.05))
            bucket = int(t)
            if bucket == last_bucket:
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
            fast = (chase > 0) or (
                last_t_seen is not None and (t - last_t_seen) >= AUTO_FAST_LAG
            ) or (last_bucket is not None and (t - float(last_bucket)) >= AUTO_FAST_LAG)
            res = _run(frame, t, rules, fast)
            last_bucket = bucket
            last_fast = fast
            last_t_seen = t
            _store(res, bucket, fast, t=t)
    except Exception as exc:  # pragma: no cover - 取决于视频/模型
        record.auto_status = "error"
        record.auto_error = str(exc)
    finally:
        if reader is not None:
            with contextlib.suppress(Exception):
                reader.close()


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
                manual_override = record.manual_override
            if record.auto_enabled:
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
                    if best and len(best.get("hand_tiles") or []) > len(auto.get("hand_tiles") or []):
                        auto["hand_tiles"] = list(best.get("hand_tiles") or [])
                        auto["hand"] = list(best.get("hand") or [])
                        auto["hand_conf"] = float(best.get("hand_conf") or 0.0)
                        auto["hand_from_t"] = best.get("t")
                    # 用户纠正记忆：桌面牌由牌桌记忆（轨迹级）接管，这里只叠加手牌纠正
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
                    if manual_override:
                        auto["hand_tiles"] = []
                        auto["hand"] = []
                        auto["hand_conf"] = 0.0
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
                    }
            view = build_glasses_view(
                record.doc, rules, analysis, record.own_hand, t, record.meta(),
                auto_result=auto,
            )
            view["auto_status"] = status
            if record.auto_error:
                view["auto_error"] = record.auto_error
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
            t = _q_float({"t": [str(payload.get("t", record.start_time))]}, "t", record.start_time)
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
                    if record.hand_stabilizer is not None:
                        with contextlib.suppress(Exception):
                            record.hand_stabilizer.reset(tiles)
                    message = (
                        f"本家手牌已保存（{len(tiles)} 张，手动覆盖自动识别）" if tiles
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

                    prepared: list[dict[str, Any]] = []
                    need_frame = False
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        box = item.get("box")
                        raw_row = _find_raw_row(box)
                        pred = str(raw_row.get("tile")) if raw_row else str(item.get("prev_tile") or "")
                        raw_zone = str(raw_row.get("zone")) if raw_row else str(item.get("prev_zone") or "")
                        delete = bool(item.get("delete"))
                        tile = "" if delete else str(item.get("tile") or "").strip()
                        zone = str(item.get("zone") or raw_zone).strip() or raw_zone
                        if zone not in allowed_zones:
                            raise ValueError(f"归属玩家无效：{zone}（可选：我/下家/对家/上家）")
                        if not delete:
                            if tile not in allowed_tiles:
                                raise ValueError(f"牌 {tile} 不在当前玩法牌池中")
                            if tile == pred and zone == raw_zone:
                                continue
                        prepared.append({
                            "box": box, "predicted": pred, "prev_zone": raw_zone,
                            "tile": tile, "zone": zone, "delete": delete,
                        })
                        if tile != pred and not delete:
                            need_frame = True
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
                        # 把手动纠正落到整条牌桌轨迹上：之后同一张牌一直有效，不再“过几秒又犯”
                        memory = record.table_memory
                        if memory is not None:
                            ids = list(saved.get("ids") or [])
                            for idx, item in enumerate(prepared):
                                tr = _find_track_for_item(
                                    memory, item.get("box"),
                                    tile=str(item.get("predicted") or ""),
                                    zone=str(item.get("prev_zone") or ""),
                                )
                                if tr is None:
                                    continue
                                hide = bool(item.get("delete"))
                                info = memory.confirm(
                                    int(tr["track_id"]),
                                    tile=None if hide else str(item.get("tile") or ""),
                                    zone=str(item.get("zone") or ""),
                                    hide=hide,
                                    frame=frame,
                                )
                                if info is not None and idx < len(ids):
                                    track_obj = memory.get(int(tr["track_id"]))
                                    if track_obj is not None:
                                        track_obj.fix_id = int(ids[idx])
                            _sync_auto_from_memory(record)
                        message = f"已保存桌面牌纠正 {saved['saved']} 条"
                        if saved["samples"]:
                            message += f"、学习样本 {saved['samples']} 张"
                        message += "（立即生效并写入学习库）"
                elif action == "event":
                    event = build_event_from_payload(payload, rules)
                    record.doc.add_event(event)
                    with contextlib.suppress(Exception):
                        mark_tiles = list(event.tiles) if event.tiles else ([event.tile] if event.tile else [])
                        add_mark(
                            record.video_path, event.timestamp, event.player, event.action,
                            tile=event.tile, tiles=mark_tiles, from_player=event.from_player,
                            note="HUD 录入", learning_dir=record.learning_dir,
                        )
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
