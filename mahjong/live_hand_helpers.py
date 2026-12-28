# -*- coding: utf-8 -*-
"""手牌证据 v2 常量与 7 个纯函数（RECORDS_arch：由 live_records.py 逐字搬移）。

本模块不含状态与类定义；7 个函数由 live_records.py 门面 re-export，
其 co_code / co_names / co_varnames / co_flags / co_consts / __doc__ 与拆前逐位一致。
"""
from __future__ import annotations

import contextlib
from collections import Counter
from typing import Any, Sequence

from .capabilities import RuntimeConfig, runtime_config_from_env
from .flags import env_flag as _env_flag  # live_server._env_flag 即此函数的直通包装（步骤二已证逐字等价）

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
