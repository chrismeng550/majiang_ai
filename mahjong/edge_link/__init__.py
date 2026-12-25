# -*- coding: utf-8 -*-
"""路线 A 端边协同传输包（智能眼镜只采集 JPEG 与显示文字 HUD，盒子/随身设备负责推理与账本）。"""
from __future__ import annotations

from .protocol import HudVersionLog, build_hud_message, normalize_row
from .frame_source import CameraSource, FrameSource, IterableSource, LatestFrameBuffer, SourcePump, VideoFileSource
from .server import BoxWorker, EdgeBoxHTTPServer, FilteredHistoryLedgerAdapter, FrameGate, LedgerHistoryAdapter
from .client import EdgeBoxClient, EdgeLinkError, HudMirror, encode_jpeg_bgr

__all__ = [
    "HudVersionLog", "build_hud_message", "normalize_row",
    "FrameSource", "LatestFrameBuffer", "VideoFileSource", "CameraSource", "IterableSource", "SourcePump",
    "FrameGate", "BoxWorker", "LedgerHistoryAdapter", "FilteredHistoryLedgerAdapter", "EdgeBoxHTTPServer",
    "HudMirror", "EdgeBoxClient", "EdgeLinkError", "encode_jpeg_bgr",
]
