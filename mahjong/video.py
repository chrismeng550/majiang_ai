# -*- coding: utf-8 -*-
"""视频读取、变换与抽帧。

本模块只负责“把视频变成带时间戳的图片和清单”，不做麻将牌面识别。
OpenCV 采用延迟导入：即使当前环境未安装 OpenCV，项目的规则/事件/状态/概率模块仍可运行和测试。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

try:  # 延迟导入，避免核心模块强依赖 OpenCV
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 取决于本机环境
    cv2 = None  # type: ignore

FRAME_MANIFEST_SCHEMA = "mahjong_frames/v1"


def _require_cv2() -> Any:
    if cv2 is None:
        raise RuntimeError(
            "未安装 OpenCV。请执行：pip install opencv-python-headless "
            "（或 opencv-python），然后重新运行。"
        )
    return cv2


@dataclass
class FrameRecord:
    """一张抽取帧的元信息。"""

    frame_index: int
    timestamp: float
    timestamp_ms: int
    filename: str
    path: str
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_number(value: Any, default: float = 0.0) -> float:
    """把 OpenCV 可能返回的 NaN/None 转成有限浮点数。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def video_info(video_path: str | Path) -> dict[str, Any]:
    """读取视频元信息。

    返回字段：fps、frames、width、height、duration_seconds、codec。
    """
    cv = _require_cv2()
    path = Path(video_path)
    if not path.exists():
        raise RuntimeError(f"视频文件不存在：{path}")
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("无法打开视频。建议将视频转码为 H.264 编码的 MP4 文件。")
    try:
        fps = _clean_number(cap.get(cv.CAP_PROP_FPS))
        frames = int(_clean_number(cap.get(cv.CAP_PROP_FRAME_COUNT)))
        width = int(_clean_number(cap.get(cv.CAP_PROP_FRAME_WIDTH)))
        height = int(_clean_number(cap.get(cv.CAP_PROP_FRAME_HEIGHT)))
        fourcc_int = int(_clean_number(cap.get(cv.CAP_PROP_FOURCC)))
    finally:
        cap.release()
    codec = ""
    if fourcc_int:
        try:
            codec = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
        except Exception:
            codec = ""
    duration = (frames / fps) if fps > 0 and frames > 0 else 0.0
    return {
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration_seconds": duration,
        "codec": codec,
    }


def apply_transform(
    frame: Any,
    rotation: int = 0,
    crop: Optional[Sequence[int]] = None,
    resize: Optional[Sequence[int]] = None,
) -> Any:
    """对单帧图像执行旋转、裁剪和缩放。

    参数:
        frame: OpenCV BGR 图像数组。
        rotation: 顺时针旋转角度，仅支持 0 / 90 / 180 / 270。
        crop: ``(x, y, w, h)`` 像素裁剪框。
        resize: ``(width, height)`` 目标尺寸。
    """
    cv = _require_cv2()
    if frame is None:
        raise ValueError("frame 不能为空")
    if rotation not in (0, 90, 180, 270):
        raise ValueError("rotation 仅支持 0 / 90 / 180 / 270")
    if rotation == 90:
        frame = cv.rotate(frame, cv.ROTATE_90_CLOCKWISE)
    elif rotation == 180:
        frame = cv.rotate(frame, cv.ROTATE_180)
    elif rotation == 270:
        frame = cv.rotate(frame, cv.ROTATE_90_COUNTERCLOCKWISE)

    if crop is not None:
        if len(crop) != 4:
            raise ValueError("crop 必须是 (x, y, w, h) 四个整数")
        x, y, w, h = (int(v) for v in crop)
        height, width = frame.shape[:2]
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
            raise ValueError(
                f"裁剪框 ({x}, {y}, {w}, {h}) 超出当前画面 {width}×{height}"
            )
        frame = frame[y:y + h, x:x + w]

    if resize is not None:
        if len(resize) != 2:
            raise ValueError("resize 必须是 (width, height) 两个整数")
        rw, rh = (int(v) for v in resize)
        if rw <= 0 or rh <= 0:
            raise ValueError("resize 的宽高必须为正整数")
        height, width = frame.shape[:2]
        interpolation = cv.INTER_AREA if rw * rh < width * height else cv.INTER_LINEAR
        frame = cv.resize(frame, (rw, rh), interpolation=interpolation)
    return frame


def save_frame_image(path: str | Path, frame: Any, quality: int = 92) -> Path:
    """保存 JPG 帧图像；使用 imencode + tofile 兼容 Windows 中文路径。"""
    cv = _require_cv2()
    if not 1 <= int(quality) <= 100:
        raise ValueError("quality 必须在 1~100 之间")
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv.imencode(".jpg", frame, [int(cv.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError(f"图像编码失败：{file_path}")
    buffer.tofile(str(file_path))
    return file_path


def _extract_core(
    video_path: str | Path,
    output_dir: str | Path,
    interval_seconds: float = 2.0,
    max_frames: Optional[int] = None,
    rotation: int = 0,
    crop: Optional[Sequence[int]] = None,
    resize: Optional[Sequence[int]] = None,
    quality: int = 92,
    prefix: str = "frame",
) -> tuple[list[FrameRecord], dict[str, Any], dict[str, Any]]:
    """顺序解码视频并按时间间隔抽帧，返回帧记录、视频信息与抽帧参数。"""
    cv = _require_cv2()
    try:
        interval = float(interval_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("interval_seconds 必须是正数") from exc
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("interval_seconds 必须是正数")
    if max_frames is not None and (not isinstance(max_frames, int) or max_frames < 1):
        raise ValueError("max_frames 必须是正整数或 None")
    if not 1 <= int(quality) <= 100:
        raise ValueError("quality 必须在 1~100 之间")
    if not prefix or any(ch in prefix for ch in '/\\:*?"<>|'):
        raise ValueError("prefix 不能为空或包含路径非法字符")

    video_path = Path(video_path)
    info = video_info(video_path)
    fps = info["fps"]
    if fps <= 0:
        raise RuntimeError("视频帧率无效，无法按时间抽帧。")
    step_frames = max(1, int(round(interval * fps)))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("无法打开视频。建议将视频转码为 H.264 编码的 MP4 文件。")
    records: list[FrameRecord] = []
    idx = 0
    try:
        while True:
            if max_frames is not None and len(records) >= max_frames:
                break
            if idx % step_frames == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                timestamp = idx / fps
                timestamp_ms = int(round(timestamp * 1000))
                transformed = apply_transform(frame, rotation=rotation, crop=crop, resize=resize)
                height, width = transformed.shape[:2]
                filename = f"{prefix}_{idx:06d}_{timestamp_ms:09d}ms.jpg"
                path = out_dir / filename
                save_frame_image(path, transformed, quality=quality)
                records.append(FrameRecord(
                    frame_index=idx,
                    timestamp=round(timestamp, 6),
                    timestamp_ms=timestamp_ms,
                    filename=filename,
                    path=str(path),
                    width=int(width),
                    height=int(height),
                ))
            else:
                if not cap.grab():
                    break
            idx += 1
    finally:
        cap.release()

    params = {
        "interval_seconds": interval,
        "step_frames": step_frames,
        "max_frames": max_frames,
        "rotation": rotation,
        "crop": list(crop) if crop is not None else None,
        "resize": list(resize) if resize is not None else None,
        "quality": int(quality),
        "prefix": prefix,
    }
    return records, info, params


def extract_frames_detailed(
    video_path: str | Path,
    output_dir: str | Path,
    interval_seconds: float = 2.0,
    *,
    max_frames: Optional[int] = None,
    rotation: int = 0,
    crop: Optional[Sequence[int]] = None,
    resize: Optional[Sequence[int]] = None,
    quality: int = 92,
    save_manifest: bool = True,
    manifest_name: str = "frames_manifest.json",
    prefix: str = "frame",
) -> dict[str, Any]:
    """抽帧并返回完整结果：帧路径、帧记录、视频信息、抽帧参数和清单路径。"""
    records, info, params = _extract_core(
        video_path, output_dir, interval_seconds,
        max_frames=max_frames, rotation=rotation, crop=crop, resize=resize,
        quality=quality, prefix=prefix,
    )
    manifest: dict[str, Any] = {
        "schema": FRAME_MANIFEST_SCHEMA,
        "video_path": str(Path(video_path)),
        "video": info,
        "extract": params,
        "frames": [record.to_dict() for record in records],
    }
    manifest_path: Optional[Path] = None
    if save_manifest:
        out_dir = Path(output_dir)
        manifest_path = out_dir / manifest_name
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return {
        "paths": [Path(record.path) for record in records],
        "records": records,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "video_info": info,
        "params": params,
    }


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    interval_seconds: float = 2.0,
    **kwargs: Any,
) -> list[Path]:
    """按时间间隔抽取关键帧，返回图片路径列表（兼容 v1.0 接口）。

    额外关键字参数见 :func:`extract_frames_detailed`；默认同时写出
    ``frames_manifest.json`` 帧清单，供人工标注与后续视觉模块使用。
    """
    result = extract_frames_detailed(video_path, output_dir, interval_seconds, **kwargs)
    return result["paths"]


def load_frame_manifest(path: str | Path) -> dict[str, Any]:
    """读取抽帧清单（可传入清单文件路径或其所在目录）。"""
    target = Path(path)
    if target.is_dir():
        target = target / "frames_manifest.json"
    if not target.exists():
        raise FileNotFoundError(f"帧清单不存在：{target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != FRAME_MANIFEST_SCHEMA:
        raise ValueError(f"不支持的帧清单格式：{target}")
    return data


def read_frame_at_time(
    video_path: str | Path,
    timestamp_seconds: float,
    rotation: int = 0,
    crop: Optional[Sequence[int]] = None,
    resize: Optional[Sequence[int]] = None,
) -> Any:
    """读取视频指定时间点的一帧，并应用可选变换。"""
    cv = _require_cv2()
    try:
        timestamp = float(timestamp_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("timestamp_seconds 必须是数字") from exc
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("timestamp_seconds 必须是非负有限数字")
    path = Path(video_path)
    if not path.exists():
        raise RuntimeError(f"视频文件不存在：{path}")
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("无法打开视频。")
    try:
        cap.set(cv.CAP_PROP_POS_MSEC, timestamp * 1000.0)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"无法读取 {timestamp:.3f} 秒处的视频帧（可能超出视频时长）")
    return apply_transform(frame, rotation=rotation, crop=crop, resize=resize)


class VideoFrameReader:
    """常开解码器的读帧器，避免反复打开/定位大视频造成卡顿。

    旧实现每次读帧都新建 ``VideoCapture`` 并 seek，长 HEVC 视频每次要重新初始化
    解码器（实测 0.4~0.8 秒/帧），在界面上表现为“一帧一帧地卡”。本类保持
    ``VideoCapture`` 常开，顺序读帧与按时间定位都复用同一个解码器。
    """

    def __init__(self, video_path: str | Path) -> None:
        cv = _require_cv2()
        self._cv = cv
        path = Path(video_path)
        if not path.exists():
            raise RuntimeError(f"视频文件不存在：{path}")
        self.path = str(path)
        self._cap = cv.VideoCapture(self.path)
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError("无法打开视频。建议将视频转码为 H.264 编码的 MP4 文件。")
        self._fps = _clean_number(self._cap.get(cv.CAP_PROP_FPS), 25.0) or 25.0
        self._last_timestamp: Optional[float] = None
        self._max_forward_s = 4.0  # 向前顺序 grab 的最大跨度（秒），超过则重新 seek

    @property
    def fps(self) -> float:
        return self._fps

    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def close(self) -> None:
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                cap = None

    def read_at(
        self,
        timestamp_seconds: float,
        rotation: int = 0,
        crop: Optional[Sequence[int]] = None,
        resize: Optional[Sequence[int]] = None,
    ) -> Any:
        """定位到指定时间并读取一帧（复用常开解码器）。"""
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("视频读取器已关闭")
        try:
            timestamp = float(timestamp_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError("timestamp_seconds 必须是数字") from exc
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("timestamp_seconds 必须是非负有限数字")
        cv = self._cv
        frame = None
        # 目标时间在当前位置之后、且跨度不大时，用顺序 grab 前进：HEVC 重新 seek 每次约 0.2~0.5 秒，
        # 而顺序 grab 约 30 帧/秒只要 0.06 秒（识别线程按秒推进时明显更快）。
        if self._last_timestamp is not None and timestamp >= self._last_timestamp:
            delta = int(round((timestamp - self._last_timestamp) * self._fps))
            max_delta = int(round(self._max_forward_s * self._fps))
            if 0 <= delta <= max_delta:
                for _ in range(max(0, delta - 1)):
                    if not self._cap.grab():
                        break
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    frame = None
        if frame is None:
            self._cap.set(cv.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = self._cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"无法读取 {timestamp:.3f} 秒处的视频帧（可能超出视频时长）")
        self._last_timestamp = timestamp
        return apply_transform(frame, rotation=rotation, crop=crop, resize=resize)

    def read_next(
        self,
        rotation: int = 0,
        crop: Optional[Sequence[int]] = None,
        resize: Optional[Sequence[int]] = None,
    ) -> Any:
        """顺序读取下一帧；到达结尾返回 None。"""
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("视频读取器已关闭")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        if self._last_timestamp is not None:
            self._last_timestamp += 1.0 / self._fps
        return apply_transform(frame, rotation=rotation, crop=crop, resize=resize)

    def __del__(self) -> None:  # pragma: no cover - 解释器退出时的清理
        try:
            self.close()
        except Exception:
            self._cap = None
