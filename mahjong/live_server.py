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
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from .live import (
    SIM_MODE,
    LiveAnalysisSession,
    discard_records_csv_bytes,
)
from .live_page import render_live_page
from .video import read_frame_at_time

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

    @property
    def is_simulated(self) -> bool:
        return self.mode == SIM_MODE

    def meta(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "video_name": self.video_name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "mode": self.mode,
            "is_simulated": self.is_simulated,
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
# 本地 HTTP 服务
# ---------------------------------------------------------------------------

class LiveServer:
    """线程化的本地实时分析服务。"""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = str(host)
        self.sessions: dict[str, LiveSessionRecord] = {}
        self._lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port = int(port)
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
    ) -> str:
        session_id = uuid.uuid4().hex[:12]
        name = video_name or Path(video_path).name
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
        )
        with self._lock:
            self.sessions[session_id] = record
        return session_id

    def get_session(self, session_id: str) -> Optional[LiveSessionRecord]:
        with self._lock:
            return self.sessions.get(session_id)

    def unregister_session(self, session_id: Optional[str]) -> None:
        if not session_id:
            return
        with self._lock:
            self.sessions.pop(session_id, None)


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
            rows = "".join(
                f'<li><a href="/live/{rec.session_id}">{rec.video_name}</a> '
                f'（{rec.start_time:.0f}s ~ {rec.end_time:.0f}s，{"模拟推演" if rec.is_simulated else "当前牌局事件"}）</li>'
                for rec in items
            )
            html = (
                "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
                "<title>Mahjong AI Live</title></head><body>"
                "<h2>Mahjong AI 实时分析大屏</h2>"
                f"<ul>{rows or '<li>暂无活动会话，请先在 Streamlit 工作台点击“开始实时模拟”。</li>'}</ul>"
                "</body></html>"
            )
            self._send_html(html)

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
