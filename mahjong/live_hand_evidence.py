# -*- coding: utf-8 -*-
"""手牌出牌证据跟踪器（RECORDS_arch：由 live_records.py 逐字搬移）。"""
from __future__ import annotations

from collections import Counter, deque
from typing import Any, Optional, Sequence

from .live_helpers import _filter_hand_rows

# 7 个 helper 导入到本模块命名空间，保证 update 等方法的裸名解析与拆前完全一致（字节码不变）
from .live_hand_helpers import (
    HAND_V2_CONFIRM_LONG_S,
    HAND_V2_CONFIRM_OBS,
    HAND_V2_FULL_WINDOW,
    HAND_V2_LOW_RECENT,
    HAND_V2_LOW_WINDOW,
    HAND_V2_RESET_MIN_S,
    HAND_V2_RESET_OBS,
    HAND_V2_REST_COUNTS,
    HAND_V2_SETTLED_OBS,
    _hand_rest_count,
    _hand_tile_sort_key,
    _hand_v2_enabled,
    _order_tiles_by_box,
    _record_runtime_config,
    _should_run_hand,
    _stabilize_hand_display_order,
)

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
