# -*- coding: utf-8 -*-
"""实时帧源与单槽位最新帧缓冲：只处理最新帧，绝不积压过期帧。"""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable


class LatestFrameBuffer:
    """线程安全单槽位覆盖缓冲：写入更小/相等 seq 丢弃并计 stale_dropped；覆盖未消费帧计 overwrite_dropped。"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: tuple[int, Any, float, float | None] | None = None
        self._has_unconsumed = False
        self._last_consumed_seq = -1
        self._captured = 0
        self._consumed = 0
        self._overwrite_dropped = 0
        self._stale_dropped = 0

    def put(self, frame: Any, seq: int, capture_t: float, media_t: float | None = None) -> bool:
        with self._cond:
            seq_i = int(seq)
            if self._latest is not None and seq_i <= self._latest[0]:
                self._stale_dropped += 1
                return False
            if self._latest is not None and self._has_unconsumed:
                self._overwrite_dropped += 1
            self._latest = (seq_i, frame, float(capture_t), None if media_t is None else float(media_t))
            self._has_unconsumed = True
            self._captured += 1
            self._cond.notify_all()
            return True

    def get_latest(self, after_seq: int = -1, timeout: float = 0.2) -> tuple[int, Any, float, float | None] | None:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while self._latest is None or self._latest[0] <= int(after_seq):
                remain = deadline - time.monotonic()
                if remain <= 0:
                    return None
                self._cond.wait(remain)
            item = self._latest
            if self._has_unconsumed and item[0] != self._last_consumed_seq:
                self._consumed += 1
            self._has_unconsumed = False
            self._last_consumed_seq = item[0]
            return item

    def peek_latest(self) -> tuple[int, float] | None:
        """非消费式查看最新 (seq, capture_t)，供判断推理结果是否已过期。"""
        with self._cond:
            if self._latest is None:
                return None
            return self._latest[0], self._latest[2]

    def stats(self) -> dict:
        with self._cond:
            return {
                "captured": self._captured,
                "consumed": self._consumed,
                "overwrite_dropped": self._overwrite_dropped,
                "stale_dropped": self._stale_dropped,
                "latest_seq": self._latest[0] if self._latest is not None else -1,
            }


class FrameSource(ABC):
    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def read(self) -> tuple[Any, float, float] | None:
        """返回 (frame_bgr, capture_t_monotonic, media_t)，流结束返回 None。"""

    @abstractmethod
    def close(self) -> None: ...


class VideoFileSource(FrameSource):
    """视频文件顺序解码源（延迟 import cv2）：按 fps/speed 墙钟节流，落后太多跳帧追赶不积压。"""

    def __init__(self, path: str, speed: float = 1.0, loop: bool = False, start_s: float = 0.0, end_s: float | None = None) -> None:
        self.path = str(path)
        self.speed = max(0.05, float(speed))
        self.loop = bool(loop)
        self.start_s = float(start_s)
        self.end_s = None if end_s is None else float(end_s)
        self._cap = None
        self._fps = 25.0
        self._t0_wall = 0.0
        self._next_media_t = self.start_s
        self._closed = False

    def open(self) -> None:
        import cv2  # 延迟导入
        self._cv2 = cv2
        self._cap = cv2.VideoCapture(self.path)
        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._fps = fps if fps > 1e-3 else 25.0
        if self.start_s > 0:
            self._cap.set(cv2.CAP_PROP_POS_MSEC, self.start_s * 1000.0)
        self._next_media_t = self.start_s
        self._t0_wall = time.monotonic()
        self._closed = False

    def read(self) -> tuple[Any, float, float] | None:
        if self._cap is None or self._closed:
            return None
        interval_media = 1.0 / self._fps
        # 墙钟目标播放时刻（落后 >2 帧间隔则跳帧追赶）
        while True:
            target_wall = self._t0_wall + (self._next_media_t - self.start_s) / self.speed
            now = time.monotonic()
            if target_wall - now > 0.003:
                time.sleep(min(0.02, target_wall - now))
                continue
            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self.loop:
                    self._cap.set(self._cv2.CAP_PROP_POS_MSEC, self.start_s * 1000.0)
                    self._next_media_t = self.start_s
                    self._t0_wall = time.monotonic()
                    continue
                return None
            media_t = self._next_media_t
            self._next_media_t += interval_media
            if self.end_s is not None and media_t > self.end_s + 1e-6:
                return None
            # 若墙钟已经落后超过 2 个播放帧，连续 grab 跳帧（不解码中间帧，省 CPU）
            lag_wall = time.monotonic() - (self._t0_wall + (self._next_media_t - self.start_s) / self.speed)
            if lag_wall > 2.0 * interval_media / self.speed:
                skips = min(10, int(lag_wall * self.speed / interval_media))
                for _ in range(skips):
                    if self.end_s is not None and self._next_media_t > self.end_s:
                        break
                    self._cap.grab()
                    self._next_media_t += interval_media
            return frame, time.monotonic(), media_t

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None


class CameraSource(FrameSource):
    """摄像头或网络流（RTSP/HTTP URL 字符串）帧源；尽量把采集缓冲压到最小。"""

    def __init__(self, device: int | str = 0, width: int | None = None, height: int | None = None) -> None:
        self.device = device
        self.width = width
        self.height = height
        self._cap = None
        self._t0 = time.monotonic()
        self._closed = False

    def open(self) -> None:
        import cv2
        self._cv2 = cv2
        self._cap = cv2.VideoCapture(self.device)
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if self.width:
            try:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
            except Exception:
                pass
        if self.height:
            try:
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))
            except Exception:
                pass
        self._t0 = time.monotonic()
        self._closed = False

    def read(self) -> tuple[Any, float, float] | None:
        if self._cap is None or self._closed:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        now = time.monotonic()
        return frame, now, now - self._t0

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None


class IterableSource(FrameSource):
    """测试/模拟源：元素为 frame 或 (frame, dt)；media_t 为累积时间，capture_t 取真实 monotonic。"""

    def __init__(self, frames: Iterable[Any], default_dt: float = 0.05) -> None:
        self._frames = list(frames)
        self.default_dt = float(default_dt)
        self._idx = 0
        self._media_t = 0.0
        self._closed = False

    def open(self) -> None:
        self._idx = 0
        self._media_t = 0.0
        self._closed = False

    def read(self) -> tuple[Any, float, float] | None:
        if self._closed or self._idx >= len(self._frames):
            return None
        item = self._frames[self._idx]
        self._idx += 1
        if isinstance(item, tuple) and len(item) == 2:
            frame, dt = item
            dt_f = float(dt)
        else:
            frame, dt_f = item, self.default_dt
        mt = self._media_t
        self._media_t += max(0.0, dt_f)
        return frame, time.monotonic(), mt

    def close(self) -> None:
        self._closed = True


class SourcePump:
    """后台线程：从 FrameSource 持续 read() 推入 LatestFrameBuffer，支持幂等 close 与 1 秒内干净停止。"""

    def __init__(self, source: FrameSource, buffer: LatestFrameBuffer | None = None) -> None:
        self.source = source
        self.buffer = buffer if buffer is not None else LatestFrameBuffer()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = 0
        self._close_lock = threading.Lock()
        self._closed = False

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="edge-source-pump", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self.source.open()
        except Exception:
            return
        try:
            while not self._stop.is_set():
                try:
                    got = self.source.read()
                except Exception:
                    break
                if got is None:
                    break
                frame, cap_t, media_t = got
                self._seq += 1
                self.buffer.put(frame, self._seq, cap_t, media_t)
        finally:
            try:
                self.source.close()
            except Exception:
                pass

    def stop(self, timeout: float = 1.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=max(0.05, float(timeout)))
        self.close()

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        try:
            self.source.close()
        except Exception:
            pass
