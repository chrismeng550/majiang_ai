# -*- coding: utf-8 -*-
"""人工标注流程辅助函数：把抽帧清单与事件录入连接起来。

典型流程：
1. 用 ``mahjong.video.extract_frames_detailed`` 抽帧并得到 ``frames_manifest.json``；
2. 在界面中选择一帧作为参考帧；
3. 用 :func:`build_manual_event` 把“参考帧时间戳/帧号/路径”自动带入事件，
   避免人工抄写时间导致事件与画面对不上；
4. 事件先经 :func:`mahjong.rules.validate_event_errors` 校验，再写入 EventLog / GameDocument。
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from .events import Event
from .rules import _as_config, event_warnings, validate_event_errors


def nearest_frame(manifest: Mapping[str, Any], timestamp: float) -> Optional[dict[str, Any]]:
    """在帧清单中查找时间戳最接近的一帧；清单为空返回 None。"""
    frames = manifest.get("frames") or []
    if not frames:
        return None
    try:
        target = float(timestamp)
    except (TypeError, ValueError) as exc:
        raise ValueError("timestamp 必须是数字") from exc
    return min(frames, key=lambda item: abs(float(item.get("timestamp", 0.0)) - target))


def frames_in_range(
    manifest: Mapping[str, Any],
    start_seconds: float,
    end_seconds: float,
) -> list[dict[str, Any]]:
    """返回时间戳落在 [start_seconds, end_seconds] 内的帧记录。"""
    if end_seconds < start_seconds:
        raise ValueError("end_seconds 不能小于 start_seconds")
    return [
        item for item in (manifest.get("frames") or [])
        if start_seconds <= float(item.get("timestamp", -1.0)) <= end_seconds
    ]


def frame_event_fields(frame: Mapping[str, Any]) -> dict[str, Any]:
    """从帧记录提取可直接填入 Event 的字段。"""
    return {
        "timestamp": float(frame.get("timestamp", 0.0)),
        "frame_index": frame.get("frame_index"),
        "frame_path": str(frame.get("path") or ""),
    }


def build_manual_event(
    *,
    player: str,
    action: str,
    timestamp: Optional[float] = None,
    tile: Optional[str] = None,
    tiles: Optional[Iterable[str]] = None,
    from_player: Optional[str] = None,
    confidence: float = 1.0,
    confirmed: bool = True,
    note: str = "",
    frame: Optional[Mapping[str, Any]] = None,
    source: str = "manual",
) -> Event:
    """构造一条人工标注事件。

    参数:
        frame: 可选的帧记录（来自 ``frames_manifest.json``）。若提供且 ``timestamp`` 为 None，
               自动使用该帧时间戳，并填入 frame_index / frame_path。
    """
    frame_fields: dict[str, Any] = {}
    if frame is not None:
        frame_fields = frame_event_fields(frame)
    if timestamp is None:
        timestamp = frame_fields.get("timestamp", 0.0)
    return Event(
        timestamp=float(timestamp),
        player=player,
        action=action,
        tile=tile,
        confidence=confidence,
        note=note,
        tiles=list(tiles) if tiles is not None else [],
        from_player=from_player,
        confirmed=confirmed,
        source=source,
        frame_index=frame_fields.get("frame_index"),
        frame_path=frame_fields.get("frame_path", ""),
    )


def check_event_draft(event: Event, rules: Any) -> dict[str, Any]:
    """返回事件草稿的校验结果：是否合法、错误列表、提醒列表。"""
    errors = validate_event_errors(event, rules)
    warnings = event_warnings(event, rules)
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def annotation_checklist() -> list[str]:
    """人工标注时的操作清单（供界面和文档展示）。"""
    return [
        "先确认视频时间戳与画面内容一致，再把参考帧时间戳带入事件。",
        "看不清的牌不要强行录入；把置信度调低并取消“已确认”，留待复核。",
        "吃/碰/明杠/暗杠/补杠必须填写完整副露牌张，不能只记一张代表牌。",
        "吃/碰/明杠要尽量填写来源玩家；吃牌的关键牌 tile 必须是所吃的那张弃牌。",
        "暗杠牌面如果无法从画面确认，请不要编造；可以只记录事件并在备注说明待复核。",
        "每录入一批事件后查看“牌张守恒”报告，出现超限或负手牌时先排查漏记/错记。",
        "自动识牌结果必须经过多帧确认与人工复核后才能进入牌局状态。",
    ]
