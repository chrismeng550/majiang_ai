# -*- coding: utf-8 -*-
"""标准牌局 JSON 文档格式（mahjong_game/v1）的读写与校验。

一份标准牌局文档包含：
- 牌局元信息（game_id、创建/更新时间、备注）；
- 规则 ID 与规则快照（保证以后打开旧牌局时规则上下文不丢失）；
- 视频信息与抽帧清单；
- 对局设置（庄家、场风、观察者、起手张数）；
- 按时间排序的事件列表；
- 可选的标注/元数据。

该格式是人工标注、自动识牌结果、状态回放与概率回测之间的统一数据契约。
"""
from __future__ import annotations

import csv
import io
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .errors import GameFormatError
from .events import Event, EventLog, PLAYERS
from .rules import _as_config, validate_event_errors, validate_rules_config
from .state import GameState

GAME_SCHEMA = "mahjong_game/v1"
FORMAT_VERSION = "1.1"


def _now_iso() -> str:
    """返回带本地时区的 ISO 8601 时间字符串。"""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _default_video() -> dict[str, Any]:
    return {
        "path": "",
        "duration_seconds": None,
        "fps": None,
        "width": None,
        "height": None,
        "rotation": 0,
        "crop": None,
        "resize": None,
    }


def _default_setup(rules: Mapping[str, Any]) -> dict[str, Any]:
    seats = list(rules.get("seats") or PLAYERS)
    return {
        "dealer": seats[0],
        "round_wind": "东风",
        "observer": seats[0],
        "initial_hand_size": int(rules.get("initial_hand_size", 13)),
        "dealer_initial_extra_tile": bool(
            (rules.get("dealer") or {}).get("initial_extra_tile", False)
        ) if isinstance(rules.get("dealer"), Mapping) else False,
    }


@dataclass
class GameDocument:
    """一份标准牌局文档。"""

    game_id: str
    created_at: str
    updated_at: str
    rules_id: str
    rules_snapshot: dict[str, Any]
    video: dict[str, Any]
    setup: dict[str, Any]
    events: list[Event] = field(default_factory=list)
    frame_manifest: Optional[dict[str, Any]] = None
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    corrections: list[dict[str, Any]] = field(default_factory=list)
    schema: str = GAME_SCHEMA

    # ------------------------------------------------------------------ 构造
    @classmethod
    def create_new(
        cls,
        rules: Any,
        video: Optional[Mapping[str, Any]] = None,
        setup: Optional[Mapping[str, Any]] = None,
        game_id: Optional[str] = None,
        notes: str = "",
    ) -> "GameDocument":
        """根据规则配置创建一份空白牌局。"""
        cfg = _as_config(rules)
        now = _now_iso()
        base_setup = _default_setup(cfg)
        if setup:
            base_setup.update(dict(setup))
        video_data = _default_video()
        if video:
            video_data.update(dict(video))
        return cls(
            game_id=game_id or uuid.uuid4().hex[:12],
            created_at=now,
            updated_at=now,
            rules_id=str(cfg.get("rule_id", "unnamed")),
            rules_snapshot=json.loads(json.dumps(cfg, ensure_ascii=False)),
            video=video_data,
            setup=base_setup,
            events=[],
            frame_manifest=None,
            notes=str(notes or ""),
            metadata={},
            corrections=[],
        )

    # ------------------------------------------------------------------ 事件管理
    def _sort_events(self) -> None:
        self.events.sort(key=lambda e: (e.timestamp, e.seq if e.seq is not None else 0))

    def add_event(self, event: Event) -> Event:
        """添加事件并保持时间/序号有序；重复 event_id 会报错。"""
        if not isinstance(event, Event):
            raise TypeError("add_event 只接受 Event 对象")
        if any(e.event_id == event.event_id for e in self.events):
            raise ValueError(f"事件 ID 重复：{event.event_id}")
        if event.seq is None:
            event.seq = max((e.seq or 0 for e in self.events), default=0) + 1
        self.events.append(event)
        self._sort_events()
        return event

    def get_event(self, event_id: str) -> Optional[Event]:
        for event in self.events:
            if event.event_id == event_id:
                return event
        return None

    def remove_event(self, event_id: str) -> bool:
        before = len(self.events)
        self.events = [e for e in self.events if e.event_id != event_id]
        return len(self.events) != before

    def update_event(self, event_id: str, **changes: Any) -> Event:
        old = self.get_event(event_id)
        if old is None:
            raise KeyError(f"未找到事件：{event_id}")
        new_event = old.with_updates(**changes)
        index = self.events.index(old)
        self.events[index] = new_event
        self._sort_events()
        return new_event

    def undo_last_added(self) -> Optional[Event]:
        """撤销最近录入的事件（seq 最大）。"""
        if not self.events:
            return None
        last = max(self.events, key=lambda e: (e.seq if e.seq is not None else 0))
        self.remove_event(last.event_id)
        return last

    # ------------------------------------------------------------------ 纠错留痕
    def record_correction(
        self,
        event_id: str,
        before: Optional[Event | Mapping[str, Any]],
        after: Optional[Event | Mapping[str, Any]],
        reason: str = "",
        frame_index: Optional[int] = None,
        frame_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """记录一次纠错（原事件 -> 新事件；删除时 after=None）。

        纠错日志会写入标准牌局 JSON，并可作为后续模型重训的“人工纠正样本”。
        """
        before_dict = before.to_dict() if isinstance(before, Event) else (dict(before) if before is not None else None)
        after_dict = after.to_dict() if isinstance(after, Event) else (dict(after) if after is not None else None)
        if before_dict is not None:
            before_dict.pop("action_label", None)
        if after_dict is not None:
            after_dict.pop("action_label", None)
        if frame_index is None:
            source = before_dict or after_dict or {}
            frame_index = source.get("frame_index")
        if frame_path is None:
            source = before_dict or after_dict or {}
            frame_path = source.get("frame_path", "")
        record = {
            "correction_id": uuid.uuid4().hex[:12],
            "created_at": _now_iso(),
            "event_id": event_id,
            "action": "update" if after_dict is not None else "delete",
            "reason": str(reason or ""),
            "frame_index": frame_index,
            "frame_path": str(frame_path or ""),
            "before": before_dict,
            "after": after_dict,
        }
        self.corrections.append(record)
        return record

    def correct_event(self, event_id: str, reason: str = "", **changes: Any) -> Event:
        """修改事件并记录纠错日志，返回修改后的 Event。"""
        old = self.get_event(event_id)
        if old is None:
            raise KeyError(f"未找到事件：{event_id}")
        frame_index = changes.get("frame_index", old.frame_index)
        frame_path = changes.get("frame_path", old.frame_path)
        new_event = self.update_event(event_id, **changes)
        self.record_correction(event_id, old, new_event, reason=reason,
                               frame_index=frame_index, frame_path=frame_path)
        return new_event

    def delete_event(self, event_id: str, reason: str = "") -> bool:
        """删除事件并记录纠错日志（after=None）。"""
        old = self.get_event(event_id)
        if old is None:
            return False
        self.remove_event(event_id)
        self.record_correction(event_id, old, None, reason=reason,
                               frame_index=old.frame_index, frame_path=old.frame_path)
        return True

    # ------------------------------------------------------------------ 规则与回放
    def effective_rules(self, rules: Optional[Any] = None) -> dict[str, Any]:
        """优先使用外部传入规则，否则使用文档内的规则快照。"""
        if rules is not None:
            return json.loads(json.dumps(_as_config(rules), ensure_ascii=False))
        return json.loads(json.dumps(self.rules_snapshot, ensure_ascii=False))

    def replay_state(
        self,
        rules: Optional[Any] = None,
        include_unconfirmed: bool = False,
        strict: bool = False,
        check_turn_order: bool = False,
    ) -> GameState:
        """按文档设置与事件重放公开牌局状态。"""
        cfg = self.effective_rules(rules)
        setup = self.setup or {}
        state = GameState(
            cfg,
            dealer=setup.get("dealer"),
            round_wind=setup.get("round_wind", "东风"),
            observer=setup.get("observer", "我"),
            initial_hand_size=setup.get("initial_hand_size"),
            strict=strict,
            check_turn_order=check_turn_order,
        )
        # 文档里的 dealer_initial_extra_tile 允许覆盖规则快照中的工作假设
        if "dealer_initial_extra_tile" in setup:
            state.dealer_initial_extra_tile = bool(setup["dealer_initial_extra_tile"])
            state.reset()
        state.apply_events(self.events, include_unconfirmed=include_unconfirmed)
        return state

    def validate(self, rules: Optional[Any] = None) -> list[str]:
        """校验文档结构、事件规则与牌张守恒，返回全部错误（空列表表示通过）。"""
        errors: list[str] = []
        cfg = self.effective_rules(rules)
        errors.extend(f"规则配置：{e}" for e in validate_rules_config(cfg))
        if errors:
            return errors

        if not isinstance(self.events, list):
            return ["events 必须是数组"]

        seen_ids: set[str] = set()
        seen_seq: set[int] = set()
        for idx, event in enumerate(self.events):
            if not isinstance(event, Event):
                errors.append(f"events[{idx}] 不是 Event 对象")
                continue
            if event.event_id in seen_ids:
                errors.append(f"事件 ID 重复：{event.event_id}")
            seen_ids.add(event.event_id)
            if event.seq is not None:
                if event.seq in seen_seq:
                    errors.append(f"事件 seq 重复：{event.seq}（event_id={event.event_id}）")
                seen_seq.add(event.seq)
            for err in validate_event_errors(event, cfg):
                errors.append(f"事件 {event.event_id}（第 {idx + 1} 条）：{err}")

        if not errors:
            state = self.replay_state(rules=cfg)
            report = state.conservation_report()
            if not report["ok"]:
                errors.append(
                    "牌张数量不守恒："
                    f"牌墙={report['wall_remaining']}，"
                    f"手牌={report['hand_counts']}，"
                    f"超限牌={report['tile_overflows']}，"
                    f"负手牌={report['hand_negative']}，"
                    f"手牌超上限={report['hand_over']}"
                )
        return errors

    def diagnostics(self, rules: Optional[Any] = None) -> dict[str, Any]:
        """返回完整诊断信息：错误、状态机警告、守恒报告和状态快照。"""
        cfg = self.effective_rules(rules)
        errors = self.validate(rules=cfg)
        state = self.replay_state(rules=cfg)
        return {
            "errors": errors,
            "state": state,
            "state_snapshot": state.snapshot(),
            "conservation": state.conservation_report(),
            "state_warnings": [w["message"] for w in state.warnings],
            "skipped_events": list(state.skipped_events),
            "skipped_unconfirmed": state.skipped_unconfirmed,
        }

    # ------------------------------------------------------------------ 序列化
    def to_dict(self) -> dict[str, Any]:
        """转换为标准 JSON 字典。"""
        ordered_events = sorted(
            self.events,
            key=lambda e: (e.timestamp, e.seq if e.seq is not None else 0),
        )
        return {
            "schema": GAME_SCHEMA,
            "format_version": FORMAT_VERSION,
            "game_id": self.game_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "rules_id": self.rules_id,
            "rules_snapshot": self.rules_snapshot,
            "video": self.video,
            "setup": self.setup,
            "frame_manifest": self.frame_manifest,
            "events": [e.to_dict() for e in ordered_events],
            "corrections": list(self.corrections),
            "notes": self.notes,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GameDocument":
        """从标准 JSON 字典恢复文档；格式不符抛出 GameFormatError。"""
        if not isinstance(data, Mapping):
            raise GameFormatError("牌局 JSON 顶层必须是对象")
        schema = data.get("schema")
        if schema != GAME_SCHEMA:
            raise GameFormatError(
                f"不支持的牌局格式：{schema!r}（当前仅支持 {GAME_SCHEMA}）"
            )
        rules_snapshot = data.get("rules_snapshot")
        if not isinstance(rules_snapshot, Mapping):
            raise GameFormatError("牌局文档缺少 rules_snapshot 对象")
        raw_events = data.get("events", [])
        if not isinstance(raw_events, list):
            raise GameFormatError("events 必须是数组")
        try:
            events = EventLog.from_dicts(raw_events).events
        except (ValueError, TypeError) as exc:
            raise GameFormatError(f"事件数据格式错误：{exc}") from exc
        rule_errors = validate_rules_config(rules_snapshot)
        if rule_errors:
            raise GameFormatError("rules_snapshot 无效：" + "；".join(rule_errors))
        raw_corrections = data.get("corrections", [])
        if not isinstance(raw_corrections, list):
            raise GameFormatError("corrections 必须是数组")
        corrections: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_corrections):
            if not isinstance(item, Mapping):
                raise GameFormatError(f"corrections[{idx}] 必须是对象")
            corrections.append(json.loads(json.dumps(dict(item), ensure_ascii=False)))
        video = data.get("video") if isinstance(data.get("video"), Mapping) else {}
        setup = data.get("setup") if isinstance(data.get("setup"), Mapping) else {}
        metadata = data.get("metadata") if isinstance(data.get("metadata"), Mapping) else {}
        now = _now_iso()
        return cls(
            game_id=str(data.get("game_id") or uuid.uuid4().hex[:12]),
            created_at=str(data.get("created_at") or now),
            updated_at=str(data.get("updated_at") or now),
            rules_id=str(data.get("rules_id") or rules_snapshot.get("rule_id", "unnamed")),
            rules_snapshot=json.loads(json.dumps(dict(rules_snapshot), ensure_ascii=False)),
            video=dict(video),
            setup=dict(setup),
            events=events,
            frame_manifest=dict(data["frame_manifest"]) if isinstance(data.get("frame_manifest"), Mapping) else None,
            notes=str(data.get("notes") or ""),
            metadata=dict(metadata),
            corrections=corrections,
        )

    def to_json(self, indent: int = 2) -> str:
        """导出为标准 JSON 文本。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "GameDocument":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise GameFormatError(f"牌局 JSON 解析失败：{exc}") from exc
        return cls.from_dict(data)

    def save(self, path: str | Path, touch: bool = True) -> Path:
        """保存为 UTF-8 JSON 文件。"""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        if touch:
            self.updated_at = _now_iso()
        file_path.write_text(self.to_json() + "\n", encoding="utf-8")
        return file_path

    @classmethod
    def load(cls, path: str | Path) -> "GameDocument":
        """读取标准牌局 JSON 文件。"""
        file_path = Path(path)
        if not file_path.exists():
            raise GameFormatError(f"牌局文件不存在：{file_path}")
        try:
            text = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise GameFormatError(f"无法读取牌局文件：{exc}") from exc
        return cls.from_json(text)

    # ------------------------------------------------------------------ 导出
    def to_csv_text(self) -> str:
        """导出事件表 CSV 文本（不含 BOM）。"""
        buffer = io.StringIO()
        fieldnames = [
            "event_id", "seq", "timestamp", "player", "action", "action_label",
            "tile", "tiles", "from_player", "confidence", "confirmed", "source",
            "frame_index", "frame_path", "bbox", "hand_index", "note",
        ]
        writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for event in sorted(self.events, key=lambda e: (e.timestamp, e.seq or 0)):
            writer.writerow({
                "event_id": event.event_id,
                "seq": event.seq,
                "timestamp": event.timestamp,
                "player": event.player,
                "action": event.action,
                "action_label": event.action_label,
                "tile": event.tile or "",
                "tiles": " ".join(event.tiles),
                "from_player": event.from_player or "",
                "confidence": event.confidence,
                "confirmed": event.confirmed,
                "source": event.source,
                "frame_index": "" if event.frame_index is None else event.frame_index,
                "frame_path": event.frame_path,
                "bbox": json.dumps(event.bbox) if event.bbox is not None else "",
                "hand_index": event.hand_index,
                "note": event.note,
            })
        return buffer.getvalue()

    def to_csv_bytes(self, with_bom: bool = True) -> bytes:
        """导出 CSV 字节串；默认带 UTF-8 BOM，便于 Windows Excel 直接打开。"""
        text = self.to_csv_text()
        return (text.encode("utf-8-sig") if with_bom else text.encode("utf-8"))

    def summary(self, rules: Optional[Any] = None) -> dict[str, Any]:
        """返回牌局摘要（事件数、状态、守恒结果、校验错误）。"""
        diag = self.diagnostics(rules)
        state: GameState = diag["state"]
        return {
            "game_id": self.game_id,
            "rules_id": self.rules_id,
            "events_total": len(self.events),
            "events_applied": len(state.applied_event_ids),
            "events_unconfirmed": state.skipped_unconfirmed,
            "corrections_total": len(self.corrections),
            "status": state.status,
            "result": state.result,
            "wall_remaining": state.wall_remaining,
            "hand_counts": state.hand_counts,
            "conservation_ok": state.conservation_report()["ok"],
            "errors": diag["errors"],
            "state_warning_count": len(state.warnings),
        }
