# -*- coding: utf-8 -*-
"""实时会话记录数据结构（RECORDS_arch：由 live_records.py 逐字搬移）。"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .live import LiveAnalysisSession, SIM_MODE
from .rules import get_tile_spec

from .live_hand_helpers import _record_runtime_config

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
    manual_override_t: Optional[float] = None   # 手动纠正手牌保存时的时间（只在该时刻 ±MANUAL_HAND_WINDOW 内生效）
    target_t: float = 0.0
    auto_lock: threading.Lock = field(default_factory=threading.Lock)
    auto_stop: threading.Event = field(default_factory=threading.Event)
    auto_thread: Optional[threading.Thread] = None
    table_memory: Any = None
    dead_slot_ledger: Any = None   # 牌河死牌稳定账本（待判定牌→死牌永久锁定；见 dead_slots.py）
    live_turn_recovery: Optional[bool] = None   # 动态轮转链自洽恢复开关（MAHJONG_LIVE_TURN_RECOVERY，默认开；=0 回退 P0）
    live_tracking: Optional[bool] = None        # 动态抗重复框/自动解除假碰撞/长期副露扫描开关（MAHJONG_LIVE_TRACKING，默认开；=0 回退）
    hand_stabilizer: Any = None
    hand_lock: Any = None
    hand_tracker: Any = None   # DS 1400 轮 F3：手牌出牌证据 v2（HandEvidenceTracker）暴露到 record，route 手动改牌时同步 reset
    tile_voter: Any = None      # 跨帧牌名多数投票器（手牌；见 mahjong/tile_vote.py）
    region_lock: Any = None
    region_locked_t: float = 0.0
    saved_mode: bool = False   # 用户手动开关（默认关）：仅在已保存记录附近时段回放，其余时段实时识别
    saved_cutoff_ids: tuple[int, int] = (-1, -1)   # 开启回放时的保存数据截止线（事件 max id, 快照 max id）
    legacy_learning: dict = field(default_factory=dict)
    auto_ignore: bool = False  # 默认关：不用历史误检外观样本过滤当前识别（MAHJONG_TILE_LEARNER_FILTER=1 + 总闸才可开）
    owner_enabled: bool = False   # 归属（谁打的）功能：默认关；仅中级及以上档位且用户/产品请求开启时才为 True（见 capabilities.py）
    runtime_config: Any = None    # 阶段 1：本会话的权限/档位快照（mahjong.capabilities.RuntimeConfig）；None 时按当前环境懒解析
    marks: tuple = ()          # 用户标记的出牌 (event_id, 玩家, 牌名, 时间)，牌桌记忆按它对齐轮转
    annotation_learner: Any = None   # “我手动框、系统学”的样本匹配器（annotations 表）
    # ---- 识别诊断模式（默认关；开启后逐帧把中间结果写 JSONL，关闭不影响正常识别/播放）----
    diag_enabled: bool = False
    diag_recorder: Any = None
    diag_log_path: Optional[str] = None
    diag_lock: threading.Lock = field(default_factory=threading.Lock)
    force_reanalyze: bool = False   # 要求识别线程对当前画面重新跑一次完整识别（开启诊断时用）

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
        cfg = _record_runtime_config(self)
        owner_on = bool(self.owner_enabled) and cfg.owner_toggle_allowed()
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
            "saved_mode": bool(self.saved_mode),
            "owner_enabled": owner_on,
            "owner_toggle_allowed": cfg.owner_toggle_allowed(),
            "user_tier": cfg.tier.value,
            "user_tier_label": cfg.tier.label_cn,
        }
