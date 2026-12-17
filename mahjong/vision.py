# -*- coding: utf-8 -*-
"""计算机视觉识别的数据接口与多帧稳定器（尚未包含训练好的识牌模型）。

当前版本提供：
1. ``BBox`` / ``Detection`` / ``FrameObservation``：视觉识别结果的统一数据契约；
2. ``VisionRecognizer`` 抽象接口：未来 YOLO/ONNX 模型只需实现 ``recognize``；
3. ``TemporalEventStabilizer``：真正的多帧确认逻辑——同一张牌/同一位置在时间窗口内
   被高置信度检测到至少 ``min_hits`` 次，才生成待人工复核的候选事件；
4. 低置信度检测永远不会直接生成事件，更不会进入牌局状态；
5. 候选事件默认 ``confirmed=False``，必须人工确认后才可进入状态机。
"""
from __future__ import annotations

import json
import math
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from .events import ACTIONS, Event, MELD_ACTIONS, PLAYERS
from .tiles import ALL_TILE_NAMES, normalize_tile_name


# ---------------------------------------------------------------------------
# 基础数据结构
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BBox:
    """检测框，采用像素坐标 ``(x, y, w, h)``，原点在左上角。"""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        for name in ("x", "y", "w", "h"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"bbox.{name} 必须是有限数字")
        if self.w < 0 or self.h < 0:
            raise ValueError("bbox 的宽高不能为负数")

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def iou(self, other: "BBox") -> float:
        """计算两个检测框的交并比 IoU。"""
        if not isinstance(other, BBox):
            raise TypeError("iou 需要另一个 BBox")
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x + self.w, other.x + other.w)
        y2 = min(self.y + self.h, other.y + other.h)
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def to_list(self) -> list[float]:
        return [float(self.x), float(self.y), float(self.w), float(self.h)]

    @classmethod
    def from_list(cls, values: Sequence[float]) -> "BBox":
        if len(values) != 4:
            raise ValueError("bbox 必须是 4 个数字")
        return cls(float(values[0]), float(values[1]), float(values[2]), float(values[3]))


@dataclass
class Detection:
    """单帧中的单个检测结果（一张牌 + 置信度 + 位置）。"""

    tile: str
    confidence: float
    bbox: BBox
    frame_index: int
    timestamp: float
    player: Optional[str] = None
    action_hint: str = "discard"
    source: str = "vision"

    def __post_init__(self) -> None:
        self.tile = normalize_tile_name(self.tile)
        if self.tile not in ALL_TILE_NAMES:
            raise ValueError(f"未知牌名：{self.tile}")
        try:
            self.confidence = float(self.confidence)
        except (TypeError, ValueError) as exc:
            raise ValueError("置信度必须是数字") from exc
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("置信度必须在 0~1 之间")
        if not isinstance(self.bbox, BBox):
            raise ValueError("bbox 必须是 BBox 对象")
        if not isinstance(self.frame_index, int) or isinstance(self.frame_index, bool) or self.frame_index < 0:
            raise ValueError("frame_index 必须是非负整数")
        try:
            self.timestamp = float(self.timestamp)
        except (TypeError, ValueError) as exc:
            raise ValueError("timestamp 必须是数字") from exc
        if not math.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("timestamp 必须是非负有限数字")
        if self.player is not None and self.player not in PLAYERS:
            raise ValueError(f"未知玩家：{self.player!r}")
        if self.action_hint not in ACTIONS:
            raise ValueError(f"未知动作提示：{self.action_hint!r}")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source 必须是非空字符串")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile": self.tile,
            "confidence": self.confidence,
            "bbox": self.bbox.to_list(),
            "frame_index": self.frame_index,
            "timestamp": self.timestamp,
            "player": self.player,
            "action_hint": self.action_hint,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Detection":
        return cls(
            tile=data["tile"],
            confidence=data["confidence"],
            bbox=BBox.from_list(data["bbox"]),
            frame_index=int(data["frame_index"]),
            timestamp=float(data["timestamp"]),
            player=data.get("player"),
            action_hint=data.get("action_hint", "discard"),
            source=data.get("source", "vision"),
        )


@dataclass
class FrameObservation:
    """一帧图像的识别输出。"""

    frame_index: int
    timestamp: float
    detections: list[Detection] = field(default_factory=list)
    frame_path: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.frame_index, int) or isinstance(self.frame_index, bool) or self.frame_index < 0:
            raise ValueError("frame_index 必须是非负整数")
        try:
            self.timestamp = float(self.timestamp)
        except (TypeError, ValueError) as exc:
            raise ValueError("timestamp 必须是数字") from exc
        if not math.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("timestamp 必须是非负有限数字")
        if self.detections is None:
            self.detections = []
        if not isinstance(self.detections, list):
            raise TypeError("detections 必须是 Detection 列表")
        for det in self.detections:
            if not isinstance(det, Detection):
                raise TypeError("detections 只能包含 Detection 对象")
            if det.frame_index != self.frame_index:
                raise ValueError("检测结果的 frame_index 与所属帧不一致")
            if abs(det.timestamp - self.timestamp) > 1e-6:
                raise ValueError("检测结果的 timestamp 与所属帧不一致")
        self.frame_path = str(self.frame_path or "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp": self.timestamp,
            "frame_path": self.frame_path,
            "detections": [d.to_dict() for d in self.detections],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FrameObservation":
        detections = [Detection.from_dict(item) for item in data.get("detections", [])]
        return cls(
            frame_index=int(data["frame_index"]),
            timestamp=float(data["timestamp"]),
            detections=detections,
            frame_path=data.get("frame_path", ""),
        )


# ---------------------------------------------------------------------------
# 识别器接口
# ---------------------------------------------------------------------------

class VisionRecognizer(ABC):
    """视觉识别器抽象接口。

    实现者输入一帧 OpenCV BGR 图像，输出该帧的牌面检测结果。
    识别器不得直接修改 GameState，也不得把未确认结果写入事件日志。
    """

    @abstractmethod
    def recognize(
        self,
        frame: Any,
        frame_index: int,
        timestamp: float,
        frame_path: str = "",
    ) -> FrameObservation:
        raise NotImplementedError


class NullVisionRecognizer(VisionRecognizer):
    """占位识别器：明确提示模型尚未训练，避免调用方误以为已有自动识牌能力。"""

    def recognize(self, frame: Any, frame_index: int, timestamp: float, frame_path: str = "") -> FrameObservation:
        raise NotImplementedError(
            "自动识牌模型尚未训练/加载。请先完成牌面数据集标注与模型训练，"
            "或使用人工标注流程录入事件。"
        )


# ---------------------------------------------------------------------------
# 多帧稳定器与候选事件
# ---------------------------------------------------------------------------

@dataclass
class RecognitionCandidate:
    """多帧确认后的候选事件，必须人工复核后才能进入状态机。"""

    tile: str
    player: Optional[str]
    action_hint: str
    confidence: float
    hits: int
    first_timestamp: float
    last_timestamp: float
    frame_indices: list[int]
    bbox: BBox
    frame_path: str = ""
    tiles: list[str] = field(default_factory=list)
    candidate_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "pending_review"   # pending_review / confirmed / rejected
    source: str = "vision"

    def to_event(self, confirmed: bool = False, note: str = "") -> Event:
        """转换为 Event；未确认时 ``confirmed=False``，默认不会进入牌局状态。"""
        if self.player is None:
            raise ValueError("候选事件缺少玩家座位，无法生成 Event")
        full_note = (
            f"多帧识别：命中 {self.hits} 帧，时间 {self.first_timestamp:.3f}~{self.last_timestamp:.3f}s"
        )
        if note:
            full_note += f"；{note}"
        event_tiles = list(self.tiles) if self.tiles else None
        return Event(
            timestamp=self.last_timestamp,
            player=self.player,
            action=self.action_hint,
            tile=self.tile,
            confidence=self.confidence,
            note=full_note,
            tiles=event_tiles,
            frame_index=self.frame_indices[-1] if self.frame_indices else None,
            frame_path=self.frame_path,
            bbox=self.bbox.to_list(),
            source="vision",
            confirmed=confirmed,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "tile": self.tile,
            "player": self.player,
            "action_hint": self.action_hint,
            "confidence": round(self.confidence, 6),
            "hits": self.hits,
            "first_timestamp": self.first_timestamp,
            "last_timestamp": self.last_timestamp,
            "frame_indices": list(self.frame_indices),
            "bbox": self.bbox.to_list(),
            "frame_path": self.frame_path,
            "tiles": list(self.tiles),
            "status": self.status,
            "source": self.source,
        }


class TemporalEventStabilizer:
    """多帧时序稳定器：把逐帧检测聚合成稳定的候选事件。

    匹配规则:
    - 相同牌面、相同玩家（含 None）、相同动作提示；
    - 检测框 IoU >= ``iou_threshold``；
    - 相邻命中时间间隔 <= ``max_gap_seconds``；
    - 单帧置信度 >= ``min_confidence``；
    - 累计命中次数 >= ``min_hits`` 才输出候选。

    低置信度检测会被记录到 ``low_confidence_detections``，但不会参与候选生成。
    """

    def __init__(
        self,
        min_hits: int = 2,
        max_gap_seconds: float = 1.5,
        min_confidence: float = 0.75,
        iou_threshold: float = 0.3,
    ) -> None:
        if not isinstance(min_hits, int) or isinstance(min_hits, bool) or min_hits < 1:
            raise ValueError("min_hits 必须是正整数")
        if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds 必须是正数")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence 必须在 0~1 之间")
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold 必须在 0~1 之间")
        self.min_hits = min_hits
        self.max_gap_seconds = float(max_gap_seconds)
        self.min_confidence = float(min_confidence)
        self.iou_threshold = float(iou_threshold)
        self._tracks: list[dict[str, Any]] = []
        self.candidates: list[RecognitionCandidate] = []
        self.low_confidence_detections: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ 内部
    def _expire_tracks(self, timestamp: float) -> None:
        self._tracks = [
            track for track in self._tracks
            if timestamp - track["last_timestamp"] <= self.max_gap_seconds
        ]

    def _find_track(self, detection: Detection) -> Optional[dict[str, Any]]:
        best_track = None
        best_iou = -1.0
        for track in self._tracks:
            if track["emitted"]:
                continue
            if track["tile"] != detection.tile:
                continue
            if track["player"] != detection.player:
                continue
            if track["action_hint"] != detection.action_hint:
                continue
            # 同一帧内的重复检测不能算作多帧命中
            if detection.frame_index in track["frame_indices"]:
                continue
            iou = track["bbox"].iou(detection.bbox)
            if iou + 1e-12 >= self.iou_threshold and iou > best_iou:
                best_track = track
                best_iou = iou
        return best_track

    def _emit_if_ready(self, track: dict[str, Any]) -> Optional[RecognitionCandidate]:
        if track["emitted"] or track["hits"] < self.min_hits:
            return None
        track["emitted"] = True
        confidence = sum(track["confidences"]) / len(track["confidences"])
        candidate = RecognitionCandidate(
            tile=track["tile"],
            player=track["player"],
            action_hint=track["action_hint"],
            confidence=confidence,
            hits=track["hits"],
            first_timestamp=track["first_timestamp"],
            last_timestamp=track["last_timestamp"],
            frame_indices=list(track["frame_indices"]),
            bbox=track["bbox"],
            frame_path=track["frame_path"],
            tiles=list(track["tiles"]),
        )
        self.candidates.append(candidate)
        return candidate

    # ------------------------------------------------------------------ 公共接口
    def update(self, observation: FrameObservation) -> list[RecognitionCandidate]:
        """输入一帧识别结果，返回本帧新确认的候选事件列表。"""
        if not isinstance(observation, FrameObservation):
            raise TypeError("update 只接受 FrameObservation")
        self._expire_tracks(observation.timestamp)
        emitted_now: list[RecognitionCandidate] = []
        accepted_in_frame: list[Detection] = []

        for detection in observation.detections:
            if detection.confidence < self.min_confidence:
                item = detection.to_dict()
                item["reason"] = (
                    f"置信度 {detection.confidence:.3f} 低于阈值 {self.min_confidence:.3f}，"
                    "进入人工复核列表，不生成候选事件"
                )
                item["frame_path"] = observation.frame_path
                self.low_confidence_detections.append(item)
                continue

            # 同一帧内同牌面/同玩家/同动作且高度重叠的检测视为重复输出，只保留一次
            duplicate = any(
                kept.tile == detection.tile
                and kept.player == detection.player
                and kept.action_hint == detection.action_hint
                and kept.bbox.iou(detection.bbox) + 1e-12 >= self.iou_threshold
                for kept in accepted_in_frame
            )
            if duplicate:
                continue
            accepted_in_frame.append(detection)

            track = self._find_track(detection)
            if track is None:
                track = {
                    "tile": detection.tile,
                    "player": detection.player,
                    "action_hint": detection.action_hint,
                    "bbox": detection.bbox,
                    "hits": 0,
                    "frame_indices": [],
                    "confidences": [],
                    "first_timestamp": detection.timestamp,
                    "last_timestamp": detection.timestamp,
                    "frame_path": observation.frame_path,
                    "tiles": [],
                    "emitted": False,
                }
                self._tracks.append(track)
            # 更新轨迹（保留最新检测框与时间）
            track["bbox"] = detection.bbox
            track["hits"] += 1
            track["frame_indices"].append(detection.frame_index)
            track["confidences"].append(detection.confidence)
            track["last_timestamp"] = detection.timestamp
            track["frame_path"] = observation.frame_path or track["frame_path"]
            candidate = self._emit_if_ready(track)
            if candidate is not None:
                emitted_now.append(candidate)
        return emitted_now

    def pending_candidates(self) -> list[RecognitionCandidate]:
        """返回等待人工复核的候选事件。"""
        return [c for c in self.candidates if c.status == "pending_review"]

    def confirm(self, candidate: RecognitionCandidate, reviewer_note: str = "") -> Event:
        """人工确认候选事件，返回 ``confirmed=True`` 的 Event。"""
        if candidate.status != "pending_review":
            raise ValueError(f"候选事件状态为 {candidate.status}，不能重复确认或已拒绝")
        candidate.status = "confirmed"
        return candidate.to_event(confirmed=True, note=reviewer_note)

    def reject(self, candidate: RecognitionCandidate) -> None:
        """人工拒绝候选事件。"""
        if candidate.status != "pending_review":
            raise ValueError(f"候选事件状态为 {candidate.status}，不能拒绝")
        candidate.status = "rejected"

    def reset(self) -> None:
        self._tracks.clear()
        self.candidates.clear()
        self.low_confidence_detections.clear()


# ---------------------------------------------------------------------------
# 识别观测导出（为数据集与回放准备）
# ---------------------------------------------------------------------------

def save_observations_jsonl(observations: Iterable[FrameObservation], path: str | Path) -> Path:
    """把逐帧识别结果保存为 JSONL，便于后续回放、标注与误差分析。"""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for observation in observations:
            if not isinstance(observation, FrameObservation):
                raise TypeError("observations 只能包含 FrameObservation")
            f.write(json.dumps(observation.to_dict(), ensure_ascii=False) + "\n")
    return file_path


def load_observations_jsonl(path: str | Path) -> list[FrameObservation]:
    """读取 JSONL 格式的逐帧识别结果。"""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"观测文件不存在：{file_path}")
    observations: list[FrameObservation] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                observations.append(FrameObservation.from_dict(json.loads(text)))
            except Exception as exc:
                raise ValueError(f"第 {line_no} 行观测数据无效：{exc}") from exc
    return observations
