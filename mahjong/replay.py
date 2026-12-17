# -*- coding: utf-8 -*-
"""实时模拟回放：把第一视角视频当作智能眼镜的实时输入。

核心思想
--------
- 视频时间是“虚拟时钟”，可以播放、暂停、单步前进、跳到任意时刻；
- 任意虚拟时刻 t 的分析**只能看到 timestamp <= t 的事件**，未来事件全部隐藏，
  从机制上避免“偷看未来”造成的数据泄漏；
- 人工发现分析错误后，可以在任意时刻修改/删除事件并记录纠错日志；
  虚拟时钟继续推进时，后续状态与概率分析自动基于纠正后的历史重新计算。

本模块只负责时间线与状态切片，不依赖 OpenCV 或 Streamlit；
画面读取由界面/视频模块负责。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .events import Event
from .game_io import GameDocument
from .state import GameState


@dataclass
class ReplaySession:
    """一次“模拟实时”回放会话。"""

    doc: GameDocument
    start_time: float = 0.0
    end_time: float = 300.0
    current_time: float = 0.0
    speed: float = 1.0
    step_seconds: float = 1.0
    playing: bool = False
    _last_tick: Optional[float] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("start_time", "end_time", "current_time", "speed", "step_seconds"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} 必须是有限数字")
            setattr(self, name, value)
        if self.start_time < 0:
            raise ValueError("start_time 不能为负数")
        if self.end_time < self.start_time:
            raise ValueError("end_time 不能小于 start_time")
        if self.speed <= 0:
            raise ValueError("speed 必须大于 0")
        if self.step_seconds <= 0:
            raise ValueError("step_seconds 必须大于 0")
        self.current_time = min(max(self.current_time, self.start_time), self.end_time)
        self.playing = False
        self._last_tick = None

    # ------------------------------------------------------------------ 基本属性
    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    @property
    def progress(self) -> float:
        """当前进度 0~1。"""
        if self.duration <= 0:
            return 1.0
        return min(1.0, max(0.0, (self.current_time - self.start_time) / self.duration))

    @property
    def at_end(self) -> bool:
        return self.current_time >= self.end_time

    # ------------------------------------------------------------------ 时钟控制
    def seek(self, timestamp: float) -> float:
        """跳到指定虚拟时间并暂停。"""
        try:
            value = float(timestamp)
        except (TypeError, ValueError) as exc:
            raise ValueError("timestamp 必须是数字") from exc
        if not math.isfinite(value):
            raise ValueError("timestamp 必须是有限数字")
        self.current_time = min(max(value, self.start_time), self.end_time)
        self.playing = False
        self._last_tick = None
        return self.current_time

    def step(self, seconds: Optional[float] = None) -> float:
        """向前（或向后）步进指定秒数并暂停。"""
        delta = self.step_seconds if seconds is None else float(seconds)
        return self.seek(self.current_time + delta)

    def play(self) -> None:
        """开始/继续播放；若已到结尾则从头开始。"""
        if self.current_time >= self.end_time:
            self.current_time = self.start_time
        self.playing = True
        self._last_tick = time.monotonic()

    def pause(self) -> None:
        """暂停播放。"""
        self.playing = False
        self._last_tick = None

    def toggle(self) -> None:
        """切换播放/暂停。"""
        if self.playing:
            self.pause()
        else:
            self.play()

    def reset(self) -> None:
        """回到片段起点并暂停。"""
        self.current_time = self.start_time
        self.playing = False
        self._last_tick = None

    def advance(self, real_seconds: Optional[float] = None) -> float:
        """按真实经过时间推进虚拟时钟。

        参数:
            real_seconds: 显式传入真实经过秒数（便于测试/确定性步进）；
                          为 None 时使用 ``time.monotonic()`` 计算距上次 tick 的真实间隔。
        """
        if not self.playing:
            return self.current_time
        if real_seconds is None:
            now = time.monotonic()
            if self._last_tick is None:
                self._last_tick = now
                return self.current_time
            delta = now - self._last_tick
            self._last_tick = now
        else:
            delta = max(0.0, float(real_seconds))
            self._last_tick = time.monotonic()
        # 防止界面卡顿后一次跳跃过大（单次最多推进 5 秒真实时间）
        delta = min(delta, 5.0)
        self.current_time = min(self.end_time, self.current_time + delta * self.speed)
        if self.current_time >= self.end_time:
            self.playing = False
            self._last_tick = None
        return self.current_time

    # ------------------------------------------------------------------ 时间切片（防未来泄漏）
    def events_up_to(self, timestamp: Optional[float] = None) -> list[Event]:
        """返回时间戳 <= timestamp 的全部事件（默认当前虚拟时间），按时间线排序。"""
        limit = self.current_time if timestamp is None else float(timestamp)
        visible = [
            event for event in self.doc.events
            if event.timestamp <= limit + 1e-9
        ]
        visible.sort(key=lambda e: (e.timestamp, e.seq if e.seq is not None else 0))
        return visible

    def future_events_count(self, timestamp: Optional[float] = None) -> int:
        """返回当前时点之后尚未发生（被隐藏）的事件数量。"""
        limit = self.current_time if timestamp is None else float(timestamp)
        return sum(1 for event in self.doc.events if event.timestamp > limit + 1e-9)

    def state_at(
        self,
        timestamp: Optional[float] = None,
        include_unconfirmed: bool = False,
        strict: bool = False,
        check_turn_order: bool = False,
    ) -> GameState:
        """仅用当前时点及之前的事件重放公开牌局状态。"""
        cfg = self.doc.effective_rules()
        setup = self.doc.setup or {}
        state = GameState(
            cfg,
            dealer=setup.get("dealer"),
            round_wind=setup.get("round_wind", "东风"),
            observer=setup.get("observer", "我"),
            initial_hand_size=setup.get("initial_hand_size"),
            strict=strict,
            check_turn_order=check_turn_order,
        )
        if "dealer_initial_extra_tile" in setup:
            state.dealer_initial_extra_tile = bool(setup["dealer_initial_extra_tile"])
            state.reset()
        state.apply_events(self.events_up_to(timestamp), include_unconfirmed=include_unconfirmed)
        return state

    def state_at_current(self, include_unconfirmed: bool = False) -> GameState:
        """当前虚拟时刻的牌局状态。"""
        return self.state_at(self.current_time, include_unconfirmed=include_unconfirmed)

    # ------------------------------------------------------------------ 纠错
    def correct_event(self, event_id: str, reason: str = "", **changes: Any) -> Event:
        """修改事件并记录纠错；后续 state_at_current() 会自动使用纠正后的历史。"""
        return self.doc.correct_event(event_id, reason=reason, **changes)

    def delete_event(self, event_id: str, reason: str = "") -> bool:
        """删除事件并记录纠错。"""
        return self.doc.delete_event(event_id, reason=reason)

    def corrections_up_to(self, timestamp: Optional[float] = None) -> list[dict[str, Any]]:
        """返回与当前时点相关（纠错后事件时间 <= 当前时间）的纠错记录。"""
        limit = self.current_time if timestamp is None else float(timestamp)
        result = []
        for record in self.doc.corrections:
            after = record.get("after") or {}
            before = record.get("before") or {}
            event_time = after.get("timestamp", before.get("timestamp"))
            if event_time is None or float(event_time) <= limit + 1e-9:
                result.append(record)
        return result

    # ------------------------------------------------------------------ 摘要
    def summary(self) -> dict[str, Any]:
        visible = self.events_up_to()
        state = self.state_at_current()
        return {
            "start_time": self.start_time,
            "end_time": self.end_time,
            "current_time": self.current_time,
            "speed": self.speed,
            "playing": self.playing,
            "progress": self.progress,
            "visible_events": len(visible),
            "future_events_hidden": self.future_events_count(),
            "corrections_total": len(self.doc.corrections),
            "state": state.snapshot(),
        }
