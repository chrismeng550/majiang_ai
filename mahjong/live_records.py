# -*- coding: utf-8 -*-
"""mahjong 运行时解耦（RT_arch 步骤四 / R2）：会话记录与手牌证据层。

本模块只做“搬家”：以下符号原样来自 mahjong/live_server.py（逐字未改），
mahjong/live_server.py 通过 ``from .live_records import ...`` 显式 re-export，
保证 ``from mahjong.live_server import ...``（含 tests/test_live.py、test_tile_vote.py、
test_live_time_grid.py 与 outputs 大量脚本的直接导入路径）零变化。

包含：HAND_V2_* 常量 12 个、_hand_v2_enabled/_hand_rest_count/_hand_tile_sort_key/
_order_tiles_by_box/_stabilize_hand_display_order/_should_run_hand、
_record_runtime_config、LiveSessionRecord、HandEvidenceTracker。
"""
from __future__ import annotations

import contextlib
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .capabilities import RuntimeConfig, runtime_config_from_env
from .flags import env_flag as _env_flag  # live_server._env_flag 即此函数的直通包装（步骤二已证逐字等价）
from .live import LiveAnalysisSession, SIM_MODE
from .live_helpers import _filter_hand_rows
from .rules import get_tile_spec



# ---------------------------------------------------------------------------
# Step 5A-R3：手牌出牌证据 v2（更稳的手牌行集合 + 换手容忍 + 摸牌抖动抑制）
# ---------------------------------------------------------------------------
# 背景：旧 HandStabilizer 直接吃逐帧手牌列表，存在三个问题：
#   1) 手牌行里混入桌面牌/越界框/低置信误检时，张数抖动被当成“少了一张”；
#   2) 列表顺序敏感（换手/重排被当成变化），一次重排就可能凑出 1 换 1 假出牌；
#   3) 遮挡/摸牌瞬间（13→8→13、13→14→13 同牌）也会触发/打断稳定计数。
# v2 只改“手牌证据层”（不改归属判定）：先做手牌横带过滤，再用顺序无关的牌集合 +
# 完整手牌帧门槛 + 变化持续确认产出 discard，并给出证据质量；MAHJONG_HAND_V2=0 回退旧链路。
HAND_V2_CONFIRM_OBS = 3          # 手牌状态变化需连续观测的帧数（0.3s 采样≈0.9s，压掉瞬时误读/遮挡）
HAND_V2_CONFIRM_LONG_S = 1.0     # 或只需 2 次观测但已持续至少该秒数（线上 3.5s 复核节奏）
HAND_V2_FULL_WINDOW = 60.0       # 统计“完整手牌张数”的最近窗口（秒）
HAND_V2_REST_COUNTS = (1, 4, 7, 10, 13)   # 静息手牌张数：13 - 3×副露数
HAND_V2_REST_MAP = {14: 13, 11: 10, 8: 7, 5: 4, 2: 1}   # 摸牌后多一张 → 还原静息张数
HAND_V2_SETTLED_OBS = 2          # 出牌前“旧手牌”至少稳定观测过的帧数（防止在噪声态上直接判出牌）
HAND_V2_RESET_OBS = 4            # 多张缺失/整体换手持续这么多帧 → 接受为新手牌（不产出出牌）
HAND_V2_RESET_MIN_S = 1.2        # 且持续至少该秒数
HAND_V2_LOW_WINDOW = 4.0         # 残缺帧候选窗口（秒）：取窗口内最完整的一组作为候选，旧候选会过期
HAND_V2_LOW_RECENT = 2.0         # 候选“最完整一组”只看最近这么多秒（更早的残缺大集合会滑出，不压住新基线）
HAND_V2_DRAW_GRACE_S = 0.75      # 兼容旧参数（摸切判定已改为看摸牌持续观测帧数）
HAND_V2_RECHECK_GAP_S = 0.6      # 待确认变化/摸牌待打期间提前复核手牌的最小间隔（秒）


def _hand_v2_enabled() -> bool:
    """手牌出牌证据 v2 开关（默认开；MAHJONG_HAND_V2=0 回退旧 HandStabilizer 链路）。"""
    return _env_flag("MAHJONG_HAND_V2")


def _hand_rest_count(n: int) -> int:
    """把观测到的张数还原成静息手牌张数（13/10/7/4/1）。

    观测张数 = 静息张数（13-3k）或 摸牌后 +1；遮挡只会更少。
    取“不小于 n-1 的最小静息张数”：14→13、13→13、12→13（13 被挡 1 张）、
    11→10、10→10、9→10、8→7、7→7、6→7、5→4、4→4、3→4、2→1、1→1。
    """
    n = int(n or 0)
    if n <= 0:
        return 0
    for r in HAND_V2_REST_COUNTS:
        if r >= n - 1:
            return r
    return HAND_V2_REST_COUNTS[-1]


def _hand_tile_sort_key(tile: str) -> tuple:
    """手牌规范排序键（万→筒→条→风→箭），使比较与顺序无关（换手/重排不产生变化）。"""
    s = str(tile or "")
    groups = {"万": 0, "筒": 1, "条": 2}
    winds = {"东": 0, "南": 1, "西": 2, "北": 3}
    dragons = {"红中": 0, "中": 0, "发财": 1, "发": 1, "白板": 2, "白": 2}
    if len(s) >= 2 and s[-1] in groups and s[:-1].isdigit():
        return (groups[s[-1]], int(s[:-1]), 0, s)
    if s in dragons:
        return (4, dragons[s], 0, s)
    if s and s[0] in winds:
        return (3, winds[s[0]], 0, s)
    if s and s[0] in dragons:
        return (4, dragons[s[0]], 0, s)
    return (9, 0, 0, s)


def _order_tiles_by_box(tiles: Sequence[str], hand_rows: Sequence[Any]) -> list[str]:
    """R8-P12：手牌**显示**顺序按真实物理位置（手牌框中心 x 从左到右），不按花色点数重排。

    用户反馈（1:15 截图）：HUD 手牌栏是 2万 2万 4万 … 按花色排好的，但画面里手牌是混着摆的，看着像排错。
    内部逻辑（HandLock / HandEvidenceTracker.current / hand_stab）继续用点数排序（顺序无关，方便比集合），
    只在输出层把 `hand_tiles` 重排成物理顺序：当前手牌框的牌名多重集与锁定手牌**完全一致**时才重排，
    否则（遮挡/残缺/牌名不一致）保持原顺序，避免重排出错。
    """
    tl = [str(x) for x in (tiles or [])]
    rows: list[tuple[float, str]] = []
    for r in (hand_rows or []):
        if not hasattr(r, "get"):
            continue
        b = r.get("box")
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            rows.append(((float(b[0]) + float(b[2])) / 2.0, str(r.get("tile") or "")))
    if not tl or len(rows) != len(tl):
        return tl
    rows.sort(key=lambda x: x[0])
    order = [t for _x, t in rows]
    return order if Counter(order) == Counter(tl) else tl


def _stabilize_hand_display_order(
    prev_order: Sequence[str], stable_tiles: Sequence[str], hand_rows: Sequence[Any],
) -> list[str]:
    """手牌 HUD 显示的物理顺序稳定器（R8-P15，替代单帧 ``_order_tiles_by_box`` 回退逻辑）。

    旧逻辑问题：只在“当前帧手牌框数量与牌名多重集都和锁定手牌完全一致”时按框排序，
    一旦遇到 skip_hand 帧（rows=[]）、手指遮挡（少 1~2 张）或摸牌瞬间，就回退成
    ``hand_lock.tiles``（按花色点数排序）——用户看到手牌顺序忽而物理、忽而按花色排。

    本函数保证：
      1. 当前框完全匹配时：按框中心 x 从左到右返回真实物理顺序；
      2. 不完全匹配时：优先保留上一次物理顺序（剔除已不在 ``stable_tiles`` 中的牌），
         新增牌（摸牌等）尽量按本帧框位置插入对应槽位，找不到对应框时追加在末尾；
      3. 输出的多重集与 ``stable_tiles`` 恒等，不再跳回花色排序。
    """
    tl = [str(x) for x in (stable_tiles or [])]
    if not tl:
        return []
    rows: list[tuple[float, str]] = []
    for r in (hand_rows or []):
        if not hasattr(r, "get"):
            continue
        b = r.get("box")
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            rows.append(((float(b[0]) + float(b[2])) / 2.0, str(r.get("tile") or "")))
    rows.sort(key=lambda x: x[0])
    order = [t for _x, t in rows]
    if len(order) == len(tl) and Counter(order) == Counter(tl):
        return order

    # 保留上一次物理顺序里仍存在于稳定手牌中的牌（多重集计数保护同名）
    rem_tl = Counter(tl)
    kept: list[str] = []
    for t in (prev_order or []):
        if rem_tl.get(t, 0) > 0:
            kept.append(t)
            rem_tl[t] -= 1
    # 新增牌（摸牌/遮挡解除新出现的牌）追加在右端（摸牌物理上多在手牌右端），保证多重集与稳定手牌一致
    leftover: list[str] = []
    for t in tl:
        if rem_tl.get(t, 0) > 0:
            leftover.append(t)
            rem_tl[t] -= 1
    result = kept + leftover
    # 多重集兜底：确保严格等于 tl 的 Counter 与长度
    if len(result) != len(tl) or Counter(result) != Counter(tl):
        return tl
    return result


def _should_run_hand(
    *, pace_v2: bool, fast: bool, hand_locked: bool, manual_active: bool, t: float,
    last_hand_full_t: float, hgap: float, skipped_run: int, v2_pending: bool,
    fast_recheck_allowed: bool, v2_gap_s: float,
) -> bool:
    """手牌是否在本帧做完整识别/复核（纯函数，便于精确单测）。

    pace_v2=True（MAHJONG_HAND_PACE_V2 默认）：
      - 手动纠错时段始终跑；
      - 手牌未锁定：非 fast 帧立即尝试；fast 追帧至少隔 1 帧再试，避免每帧都跑整条手牌；
      - 周期复核：fast 帧仅当 fast_recheck_allowed=True（MAHJONG_HAND_FAST_RECHECK=1）才参与，
        且要求已跳过 ≥2 帧（或距上次 ≥max(hgap,3.0)s），防止追帧间隔 >hgap 时每帧都复核手牌；
      - v2 待确认提前复核只在非 fast 帧触发且至少隔 1 帧。
    pace_v2=False 时保持旧逻辑逐字等价。
    """
    if not pace_v2:
        return bool(
            (not hand_locked)
            or manual_active
            or ((not fast or fast_recheck_allowed) and (t - last_hand_full_t) >= hgap)
            or (v2_pending and (t - last_hand_full_t) >= v2_gap_s)
        )
    if manual_active:
        return True
    if not hand_locked and (not fast or skipped_run >= 1):
        return True
    if (not fast or fast_recheck_allowed) and (t - last_hand_full_t) >= hgap:
        if skipped_run >= 2 or (t - last_hand_full_t) >= max(hgap, 3.0):
            return True
    if v2_pending and not fast and (t - last_hand_full_t) >= v2_gap_s and skipped_run >= 1:
        return True
    return False


def _record_runtime_config(record: Any) -> RuntimeConfig:
    """取会话的权限/档位快照；旧会话对象没有该字段时按当前环境懒解析（默认档位 BASIC）。"""
    cfg = getattr(record, "runtime_config", None)
    if isinstance(cfg, RuntimeConfig):
        return cfg
    owner_req = bool(getattr(record, "owner_enabled", False))
    cfg = runtime_config_from_env(owner_requested=owner_req)
    with contextlib.suppress(Exception):
        record.runtime_config = cfg
    return cfg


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


class HandEvidenceTracker:
    """手牌出牌证据跟踪器（Step 5A-R3 v2）。

    与旧 ``HandStabilizer`` 的差异（接口兼容：``update`` 返回同名字段并额外带 ``quality``/``reason``）：
    - 输入为**已过滤的手牌行**，内部按牌名规范排序后比较，换手/重排不产生变化；
    - 只在“完整手牌帧”（张数 ≥ 静息张数 13/10/7/4/1）上判状态变化；残缺帧（手臂遮挡/漏检）
      只记为遮挡，不参与变化判定、也不清掉已挂起的待确认；
    - 完整帧上的变化（1 换 1 / 净少 1）必须持续确认（3 帧或 2 帧且持续 ≥1s）才确认；
      且旧状态本身必须已稳定（1 换 1 需 ≥3 帧、14→13 需 ≥2 帧），避免在噪声态上直接判出牌；
    - 摸牌（纯增加）立即采用；摸牌只被看到 1 帧后消失 → 抖动（不产出）；持续看到再消失 → 摸切；
    - 多张缺失/整体换手持续 ≥4 帧且 ≥1.2s → 接受为新手牌基线（不产出出牌）；
      副露后手牌变少（13→10）且连续完整看到 ≥3 次、持续 ≥1.2s → 也接受为新基线（不产出出牌）；
    - 13→12 这种“满手牌少一张但没有摸牌过程”视为遮挡（不产出出牌），避免误报。
    """

    def __init__(
        self, empty_after: int = 8, min_hand: int = 10,
        confirm_obs: int = HAND_V2_CONFIRM_OBS, confirm_min_s: float = HAND_V2_CONFIRM_LONG_S,
    ) -> None:
        self.empty_after = int(empty_after)
        self.min_hand = int(min_hand)
        self.confirm_obs = max(1, int(confirm_obs))
        self.confirm_min_s = float(confirm_min_s)
        self.current: list[str] = []
        self._pending: Optional[list[str]] = None
        # R8-P5：待确认候选的“核心变化”——相对 current 少了哪几张（_pending_rem）/ 多了哪几张（_pending_add）。
        # 一帧里多出来的牌（误检/摸牌）或个别被挡住的牌只算噪声，不重置确认计数（见 update 第 4 步）。
        self._pending_rem: list[str] = []
        self._pending_add: list[str] = []
        self._pending_obs = 0
        self._pending_t = 0.0
        self._stable_obs = 0
        self._empty = 0
        self._ref: Optional[dict[str, float]] = None
        self._full_hist: deque = deque()   # (t, n)
        self._full_n = 0
        self._draw: Optional[dict[str, Any]] = None
        self._low: Optional[list[str]] = None   # 持续不完整帧（副露/长期遮挡）
        self._low_obs = 0
        self._low_full = 0
        self._low_t = 0.0
        self._low_hist: deque = deque()   # R8-P4：最近窗口内的残缺观测 (t, tiles)，候选随窗口滑动更新
        self._init_cand: Optional[list[str]] = None   # 首次建立基线前的候选（10/7/4/1 张需稳定确认）
        self._init_obs = 0
        self._init_t = 0.0
        self.last_reason = ""
        self.last_quality = 0.0
        self.last_rejected = 0

    def band(self) -> Optional[dict[str, float]]:
        return dict(self._ref) if self._ref else None

    def _clear_pending(self) -> None:
        """清空待确认的变化候选（含 R8-P5 的核心增减）。"""
        self._pending = None
        self._pending_rem, self._pending_add = [], []
        self._pending_obs = 0
        self._pending_t = 0.0

    def reset(self, tiles: Optional[Sequence[str]] = None) -> None:
        self.current = sorted([str(x) for x in (tiles or []) if str(x or "").strip()], key=_hand_tile_sort_key)
        self._clear_pending()
        self._stable_obs = 0
        self._empty = 0
        self._full_hist.clear()
        self._full_n = _hand_rest_count(len(self.current)) if self.current else 0
        self._draw = None
        self._low = None
        self._low_obs = 0
        self._low_full = 0
        self._low_t = 0.0
        self._low_hist.clear()
        self._init_cand = None
        self._init_obs = 0
        self._init_t = 0.0
        self.last_reason = ""
        self.last_quality = 0.0

    def _trim_full(self, t: float) -> None:
        while self._full_hist and t - self._full_hist[0][0] > HAND_V2_FULL_WINDOW:
            self._full_hist.popleft()

    def _record_full(self, t: float, n: int) -> None:
        if n < self.min_hand:
            return
        self._full_hist.append((float(t), int(n)))
        self._trim_full(t)
        # “完整手牌张数”= 最近窗口内看到过的最大张数还原成静息张数（14→13、11→10…）：
        # 遮挡只会让张数变少、摸牌只是短暂多一张，所以最大值能稳定代表本手牌应有的张数。
        mx = max((k for _, k in self._full_hist), default=int(n))
        self._full_n = _hand_rest_count(mx)

    def _result(
        self, held: bool, removed: Sequence[str] = (), added: Sequence[str] = (),
        discard: Optional[str] = None, *, changed: bool = False, reason: str = "",
        quality: float = 0.0, pending: bool = False, rejected: int = 0,
        full: bool = False,
    ) -> dict[str, Any]:
        if reason:
            self.last_reason = reason
        self.last_rejected = int(rejected)
        return {
            "tiles": list(self.current), "held": bool(held),
            "removed": list(removed), "added": list(added),
            "discard": discard, "changed": bool(changed or removed or added),
            "quality": round(float(quality), 3), "reason": reason or self.last_reason,
            "pending": bool(pending), "rejected_rows": int(rejected),
            "full_n": int(self._full_n), "stable_obs": int(self._stable_obs),
            "full": bool(full),
        }

    def change_pending(self) -> bool:
        """是否处于“需要尽快再看一眼手牌”的窗口。

        包括：完整手牌帧上的待确认变化（``_pending``），以及刚看到摸牌、还没看到打牌
        （``_draw`` 有效）——供线上决定是否提前做下一次手牌复核。
        """
        return bool((self._pending is not None and self._pending_obs > 0)
                    or self._draw is not None)

    def update(
        self, t: float, rows: Sequence[Any], *, observe: bool = True,
        frame_h: Optional[float] = None,
    ) -> dict[str, Any]:
        t = float(t)
        if not observe:
            if self.current:
                self._stable_obs += 1
            return self._result(bool(self.current))
        kept, rejected, ref = _filter_hand_rows(rows, self._ref, frame_h=frame_h)
        if ref is not None:
            self._ref = ref
        tiles = sorted([str(r.get("tile") or "") for r in kept if str(r.get("tile") or "")],
                       key=_hand_tile_sort_key)
        if not tiles:
            self._empty += 1
            if self.current and self._empty >= self.empty_after:
                removed = list(self.current)
                self.current = []
                self._pending = None
                self._pending_obs = 0
                self._draw = None
                self._low = None
                self._low_obs = 0
                self._low_full = 0
                self._low_hist.clear()
                self._stable_obs = 0
                return self._result(False, removed, reason="empty", rejected=rejected)
            return self._result(bool(self.current), reason="empty_obs", rejected=rejected)
        self._empty = 0
        n = len(tiles)
        # 0) 首次建立手牌状态：只在张数达到 min_hand 时初始化（残缺帧不当基线）
        #    R8-P2：13/14 张（无副露完整手牌）立即初始化；10/7/4/1 张（可能是副露后手牌，
        #    也可能只是第一帧被手臂挡住的残缺手牌）必须连续稳定观测 >=2 次且持续 >=1.2s 才
        #    建立基线——否则首帧只认出 10 张时会把基线锁成 10 张，之后看到 13 张也被当成
        #    “整手换牌/遮挡”拖 20 多秒才纠正（实拍 47s 首帧 10 张 → 71s 才恢复 13 张）。
        if not self.current:
            if n < self.min_hand:
                self._init_cand = None
                self._init_obs = 0
                return self._result(False, reason="init_wait", rejected=rejected)
            if n < 13:
                if self._init_cand == tiles:
                    self._init_obs += 1
                else:
                    self._init_cand = list(tiles)
                    self._init_obs = 1
                    self._init_t = t
                if not (self._init_obs >= 2 and (t - self._init_t) >= HAND_V2_RESET_MIN_S):
                    return self._result(False, reason="init_wait", rejected=rejected)
            self.current = tiles
            self._pending = None
            self._pending_obs = 0
            self._pending_t = 0.0
            self._stable_obs = 0
            self._draw = None
            self._low = None
            self._low_obs = 0
            self._low_full = 0
            self._low_hist.clear()
            self._init_cand = None
            self._init_obs = 0
            self._full_hist.clear()
            self._record_full(t, n)
            return self._result(False, changed=False, reason="init", rejected=rejected,
                                full=(n >= self._full_n))
        full_n = self._full_n or _hand_rest_count(n)
        # 1) 不完整帧（张数 < 静息张数）：手臂遮挡/漏检，不参与状态变化判定，也不清掉待确认；
        #    只有同一残缺状态长期稳定（如副露后手牌真的变少/长期固定遮挡）才接受为新手牌基线。
        if n < full_n:
            ccur, cnew = Counter(self.current), Counter(tiles)
            removed = sorted((ccur - cnew).elements(), key=_hand_tile_sort_key)
            added = sorted((cnew - ccur).elements(), key=_hand_tile_sort_key)
            # R8-P4：残缺帧候选改为“最近窗口内观测到的最完整一组牌”，候选随窗口滑动过期。
            # 旧逻辑把候选锁死在第一组残缺集合上（如 12 张），之后 8~11 张都是它的子集 → 候选
            # 永远不重置；而 12 不是静息张数 → 永远不接受副露后真正稳定的 10 张基线，HandLock
            # 一直停在旧的 13 张（实拍 100s 碰 2万+打 4万 后手牌 10 张，HUD 到 118s 仍是旧 13 张）。
            self._low_hist.append((float(t), list(tiles)))
            while self._low_hist and float(t) - float(self._low_hist[0][0]) > HAND_V2_LOW_WINDOW:
                self._low_hist.popleft()
            # 候选 = 最近 HAND_V2_LOW_RECENT 秒内观测到的最完整一组牌（张数最多；同张数取最新），
            # 这样更早的残缺大集合（如 12 张）会随时间滑出“最近”，不会一直压住后来稳定的 10 张。
            recent = [x for x in self._low_hist if float(t) - float(x[0]) <= HAND_V2_LOW_RECENT]
            base = list(tiles)
            for _tt, _tiles in recent:
                if len(_tiles) > len(base) or (len(_tiles) == len(base) and _tt > t - 1e-9):
                    base = list(_tiles)
            base_n = len(base)
            full_times = [float(tt) for tt, tts in self._low_hist if tts == base]
            low_persist = (float(t) - full_times[0]) if full_times else 0.0
            self._low = list(base)
            self._low_obs = len(self._low_hist)
            self._low_full = len(full_times)
            self._low_t = full_times[0] if full_times else float(t)
            # 只接受“静息张数”作为新基线（13/10/7/4/1）；14/11/8/5/2 是摸牌态，
            # 12/9/8… 是遮挡态，都不能当基线（否则会把后面的遮挡解除当成摸牌）。
            # 候选本身必须完整看到 ≥3 次，或线上稀采样下 ≥2 次且持续 ≥2s（且总持续 ≥1.2s）；
            # 只在遮挡缝隙里闪一下的 10 张残缺帧（如 40-100s 手被挡时）不会被当成副露基线。
            valid_base = base_n in HAND_V2_REST_COUNTS
            full_enough = (len(full_times) >= 3
                           or (len(full_times) >= 2 and low_persist >= 2.0))
            if (valid_base and full_enough and len(self._low_hist) >= 2
                    and low_persist >= HAND_V2_RESET_MIN_S):
                # 接受为新手牌基线（副露后 13→10，或长期固定遮挡）：不产出出牌
                self.current = list(base)
                self._pending = None
                self._pending_obs = 0
                self._pending_t = 0.0
                self._stable_obs = self.confirm_obs   # 已持续观测过，视为稳定态
                self._draw = None
                self._low = None
                self._low_obs = 0
                self._low_full = 0
                self._low_hist.clear()
                self._full_hist.clear()
                self._full_n = _hand_rest_count(base_n)
                self._record_full(t, base_n)
                return self._result(False, removed=removed, added=added, changed=True,
                                    reason="state_reset", rejected=rejected,
                                    full=(base_n >= self._full_n))
            return self._result(bool(self.current), removed=removed, added=added,
                                reason="occlusion", pending=True, rejected=rejected)
        self._low = None
        self._low_obs = 0
        self._low_full = 0
        self._low_hist.clear()
        cur = self.current
        # 2) 与当前状态一致：稳定
        if tiles == cur:
            self._pending = None
            self._pending_rem, self._pending_add = [], []
            self._pending_obs = 0
            self._stable_obs += 1
            if self._draw is not None:
                self._draw["obs"] = int(self._draw.get("obs") or 0) + 1
            self._record_full(t, n)
            return self._result(False, reason="stable", rejected=rejected, full=True)
        ccur, cnew = Counter(cur), Counter(tiles)
        removed = sorted((ccur - cnew).elements(), key=_hand_tile_sort_key)
        added = sorted((cnew - ccur).elements(), key=_hand_tile_sort_key)
        # 3) 纯增加（摸牌 / 遮挡解除）：立即采用；只有单张增加才算“摸到一张”
        if added and not removed:
            self.current = tiles
            self._pending = None
            self._pending_rem, self._pending_add = [], []
            self._pending_obs = 0
            self._pending_t = 0.0
            self._stable_obs = 1   # 本帧本身即新状态的一次观测
            self._draw = {"tile": added[0] if len(added) == 1 else "", "t": t, "obs": 1,
                          "n_before": n - len(added)}
            self._record_full(t, n)
            return self._result(False, added=added, changed=True, reason="draw",
                                rejected=rejected, full=True)
        # 4) 变化候选：完整帧上必须持续确认（去抖/抑制瞬时遮挡与误检）。
        #    R8-P5：候选按“相对当前手牌的核心增减”累计，而不是要求每一帧看到的整手牌完全一致：
        #    实拍 76.2–84.3s 白板→3条 之间夹着 12 张遮挡帧，以及多出 1~2 张误检牌（9筒/7筒）的帧，
        #    整手集合每帧都被噪声改写 → 旧逻辑每次都把确认计数清零，出牌确认被拖到 8s 后。
        #    现在：新一帧的增减只要“包含”当前候选核心（多出来的是噪声/摸牌）就继续累计；新一帧
        #    若是更小的核心（噪声牌不再出现）则收窄核心、保留起始时间；互不相容才重新开始。
        def _covers(big: Sequence[str], small: Sequence[str]) -> bool:
            return not (Counter(small) - Counter(big))

        def _compose(rem: Sequence[str], add: Sequence[str]) -> list[str]:
            cc = Counter(cur)
            cc.subtract(Counter(rem))
            cc.update(Counter(add))
            return sorted([k for k, c in cc.items() for _ in range(max(0, c))], key=_hand_tile_sort_key)

        if self._pending is None or not (self._pending_rem or self._pending_add):
            self._pending_rem, self._pending_add = list(removed), list(added)
            self._pending_obs = 1
            self._pending_t = t
        elif _covers(removed, self._pending_rem) and _covers(added, self._pending_add):
            self._pending_obs += 1            # 同一核心变化（含多出的噪声牌/摸到的牌）
        elif _covers(self._pending_rem, removed) and _covers(self._pending_add, added):
            self._pending_rem, self._pending_add = list(removed), list(added)   # 核心收窄
            self._pending_obs += 1
        else:
            self._pending_rem, self._pending_add = list(removed), list(added)
            self._pending_obs = 1
            self._pending_t = t
        self._pending = _compose(self._pending_rem, self._pending_add)
        # 3.5) 摸牌只被看到 1 帧（抖动/误检）就消失：核心变化正好是“刚摸到的那张没了” → 直接撤回，
        #      不等确认。下一帧已经回到静息张数，说明那张牌的观测只有 1 帧、不可信（实拍 80.7s
        #      多认出的 9筒，下一帧就没了；等 3 帧确认会让 HandLock 多挂 2~4 秒才同步拿掉）。
        draw = self._draw or {}
        draw_tile = str(draw.get("tile") or "")
        if (
            draw_tile and int(draw.get("obs") or 0) <= 1 and not self._pending_add
            and self._pending_rem == [draw_tile] and len(cur) > full_n
            and len(self._pending) == len(cur) - 1
        ):
            self.current = list(self._pending)
            self._clear_pending()
            self._stable_obs = 1
            self._draw = None
            return self._result(False, removed=removed, changed=True, reason="draw_jitter",
                                rejected=rejected, full=True)
        persist = t - self._pending_t
        confirmed = (
            self._pending_obs >= self.confirm_obs
            or (self._pending_obs >= 2 and persist >= self.confirm_min_s - 1e-9)
        )
        if not confirmed:
            return self._result(True, removed=removed, added=added, reason="confirming",
                                pending=True, rejected=rejected)
        # 确认后按“核心变化”得出新手牌：噪声多出来的牌/摸牌不带进新状态
        removed = list(self._pending_rem)
        added = list(self._pending_add)
        tiles = _compose(removed, added)
        n = len(tiles)
        n_cur, n_new = len(cur), n
        full_ok = (n_cur >= full_n and n_new >= full_n)
        one_swap = (n_cur == n_new and len(removed) == 1 and len(added) == 1)
        one_less = (n_new == n_cur - 1 and len(removed) == 1 and not added)
        draw = self._draw or {}
        draw_tile = str(draw.get("tile") or "")
        draw_obs = int(draw.get("obs") or 0)
        # 1 换 1 要求旧状态稳定更久（≥3 帧）：遮挡期里刚被重置出来的状态容易把下一帧的
        # 单张抖动当成换牌；14→13 净少一张有“旧状态是 14 张（摸牌态）”这一额外约束，≥2 帧即可。
        settled_swap = self._stable_obs >= max(HAND_V2_SETTLED_OBS, 3)
        settled_less = self._stable_obs >= HAND_V2_SETTLED_OBS
        # 5) 摸牌后同一张牌消失：摸牌只被完整看到 1 帧 → 抖动（不产出）；持续看到 → 摸切
        if one_less and draw_tile and removed[0] == draw_tile and full_ok:
            self.current = tiles
            self._clear_pending()
            self._stable_obs = 1
            self._draw = None
            if draw_obs <= 1:
                return self._result(False, removed=removed, changed=True,
                                    reason="draw_jitter", rejected=rejected, full=True)
            q = 0.72 + 0.10 * min(1.0, persist / 0.6)
            return self._result(False, removed=removed, changed=True, discard=removed[0],
                                reason="discard_tsumogiri", quality=min(0.92, q),
                                rejected=rejected, full=True)
        # 6) 可确认的出牌：旧状态必须已稳定（不是噪声态），且 1 换 1 或 14→13 净少一张
        is_discard = False
        if one_swap and full_ok and settled_swap:
            is_discard = True
        elif one_less and full_ok and n_cur > full_n and settled_less:
            is_discard = True
        if is_discard:
            obs_before = self._pending_obs
            self.current = tiles
            self._clear_pending()
            self._stable_obs = 1
            self._draw = None
            self._record_full(t, n)
            q = 0.55 + 0.15 * min(3, obs_before) + 0.10 * min(1.0, persist / 0.6)
            if one_less:
                q += 0.05
            if full_n >= 13:
                q += 0.05
            q = min(0.95, q)
            return self._result(False, removed=removed, added=added, changed=True,
                                discard=removed[0], reason="discard", quality=q,
                                rejected=rejected, full=True)
        # 7) 遮挡/多张缺失/整体换手：不当作状态变化；持续很久才接受为新手牌（不产出出牌）
        if self._pending_obs >= HAND_V2_RESET_OBS and persist >= HAND_V2_RESET_MIN_S:
            self.current = tiles
            self._clear_pending()
            self._stable_obs = self.confirm_obs
            self._draw = None
            self._record_full(t, n)
            return self._result(False, removed=removed, added=added, changed=True,
                                reason="state_reset", rejected=rejected, full=True)
        reason = "occlusion" if n_new < n_cur else "reshuffle"
        return self._result(True, removed=removed, added=added, reason=reason,
                            pending=True, rejected=rejected)
