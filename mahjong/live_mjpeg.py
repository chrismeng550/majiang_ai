# -*- coding: utf-8 -*-
"""实时服务 MJPEG 推流、OpenCV 延迟加载、预热与视频尺寸缓存（SERVER_arch 等价拆分）。"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from .video import video_info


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
