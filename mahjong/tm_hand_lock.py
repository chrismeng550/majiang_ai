# -*- coding: utf-8 -*-
"""本家手牌稳定器与手牌锁定（从 table_memory.py 逐字抽出）。"""
from __future__ import annotations

import threading
from collections import Counter
from typing import Any, Mapping, Optional, Sequence


# ---------------------------------------------------------------------------
# 本家手牌稳定器
# ---------------------------------------------------------------------------

class HandStabilizer:
    """让本家手牌不闪烁，并从手牌增减得出“我打了什么”。

    - 变长（摸牌）立即采用：多看到一张牌只可能是遮挡解除；
    - 变短或换牌需要连续两帧一致才采用：单帧的少牌/换牌多半是手指遮挡或一帧误识别；
    - “打出一张 + 摸进一张”夹在一帧里时（14→13→14），按链式变化一次确认，算作打出了一张；
    - 只有在手牌已经稳定过之后出现的 **净少 1 张** 或 **1 换 1** 才算一次出牌（``discard``）：
      拿牌、理牌、手牌识别抖动时手牌每帧都在变，那些变化不是出牌。
    """

    def __init__(self, empty_after: int = 8, stable_min: int = 2, min_hand: int = 10) -> None:
        self.empty_after = int(empty_after)
        self.stable_min = int(stable_min)     # 变化之前手牌至少要连续稳定几帧
        self.min_hand = int(min_hand)         # 手牌至少要有这么多张才相信“少了一张”是出牌
        self._lock = threading.RLock()
        self.current: list[str] = []
        self._pending: Optional[list[str]] = None
        self._empty = 0
        self._stable = 0

    def reset(self, tiles: Optional[Sequence[str]] = None) -> None:
        """清空或以一组牌为起点（用户手动纠正手牌后从这里继续跟）。"""
        with self._lock:
            self.current = [str(x) for x in (tiles or [])]
            self._pending = None
            self._empty = 0
            self._stable = 0

    def _result(
        self, held: bool, removed: Sequence[str] = (), added: Sequence[str] = (), discard: Optional[str] = None,
    ) -> dict[str, Any]:
        return {
            "tiles": list(self.current), "held": bool(held),
            "removed": list(removed), "added": list(added),
            "discard": discard,
            "changed": bool(removed or added),
        }

    def _accept(self, tiles: Sequence[str], stable_before: int) -> dict[str, Any]:
        old = Counter(self.current)
        new = Counter(tiles)
        removed = sorted((old - new).elements())
        added = sorted((new - old).elements())
        size_before = len(self.current)
        self.current = [str(x) for x in tiles]
        self._pending = None
        self._stable = 0
        discard = None
        net = len(tiles) - size_before
        one_swap = net == 0 and len(removed) == 1 and len(added) == 1      # 打出一张 + 摸进一张
        one_less = net == -1 and len(removed) == 1 and not added           # 打出一张，还没摸
        if (one_swap or one_less) and stable_before >= self.stable_min and size_before >= self.min_hand:
            discard = removed[0]
        return self._result(False, removed, added, discard)

    def update(self, t: float, tiles: Sequence[str], *, observe: bool = True) -> dict[str, Any]:
        """喂入一帧识别出的手牌，返回稳定后的手牌与相对上一稳定状态的变化。

        ``discard``：这一帧确认“我打出了一张牌”时是那张牌的牌名；其它变化为 None。
        ``observe=False``：手牌已锁定、这一帧跳过手牌识别（skip_hand），回填的是锁定手牌而不是
        新观测——只维持“稳定”计数，绝不能清掉已观测到的待确认变化（否则下一次复核永远凑不齐
        “连续两帧一致”，``discard`` 永远不触发）。
        """
        tiles = [str(x) for x in (tiles or [])]
        with self._lock:
            if not observe:
                if self.current:
                    self._stable += 1
                return self._result(bool(self.current))
            if not tiles:
                self._empty += 1
                self._stable = 0
                if self.current and self._empty >= self.empty_after:
                    removed = list(self.current)
                    self.current = []
                    self._pending = None
                    return self._result(False, removed, [])
                return self._result(bool(self.current))
            self._empty = 0
            stable_before = self._stable
            if not self.current:
                return self._accept(tiles, stable_before=0)
            if tiles == self.current:
                self._pending = None
                self._stable += 1
                return self._result(False)
            if len(tiles) > len(self.current):
                return self._accept(tiles, stable_before)
            if self._pending == tiles:
                return self._accept(tiles, stable_before)
            pending = self._pending
            if pending is not None and len(tiles) == len(pending) + 1 and not (Counter(pending) - Counter(tiles)):
                return self._accept(tiles, stable_before)
            self._pending = tiles
            return self._result(True)


# ---------------------------------------------------------------------------
# 本家手牌锁定（认准一次就锁定，之后按事件更新）
# ---------------------------------------------------------------------------

class HandLock:
    """本家手牌“认一次就锁定”，不再逐帧重新识别。

    用户要求：自己的牌不用实时识别，无大范围遮挡、清晰的时候识别一次即可；之后按事件更新：
    出一张减一张、摸一张加一张（不知道摸到什么先记 ``?``）、吃/碰/杠把相应牌移到副露。

    锁定条件（避免把遮挡/抖动时的残缺手牌锁死）：
    - 一帧里至少认到 ``min_tiles`` 张（默认 10 张；副露后手牌变少时可调用 ``reset`` 直接锁定）；
    - 平均置信度 ≥ ``min_conf``（默认 0.55），且单张置信度不能太低（≥0.20）；
    - 连续 ``lock_frames`` 帧（默认 2 帧）识别结果完全一致（忽略顺序）。
    """

    def __init__(
        self, lock_frames: int = 2, min_tiles: int = 10, min_conf: float = 0.55,
        recheck_frames: int = 3, recheck_conf: float = 0.60, recheck_min_conf: float = 0.18,
    ) -> None:
        self.lock_frames = int(lock_frames)
        self.min_tiles = int(min_tiles)
        self.min_conf = float(min_conf)
        # 锁定后不是永远不看手牌：如果连续几帧都清晰稳定地看到“另一组”手牌（张数不同，
        # 或至少两张牌不同），允许重新锁定——否则一旦在残缺帧（如只认出 10 张）上锁死，
        # 后面再清晰也不会恢复。
        self.recheck_frames = max(1, int(recheck_frames))
        self.recheck_conf = float(recheck_conf)
        self.recheck_min_conf = float(recheck_min_conf)
        self._lock = threading.RLock()
        self.locked = False
        self.tiles: list[str] = []
        self.locked_t: Optional[float] = None
        self.lock_conf = 0.0
        self.melds: list[dict[str, Any]] = []
        self.warnings: list[str] = []
        self._pending: Optional[list[str]] = None
        self._streak = 0
        self._ignored_frames = 0
        self._recheck_key: Optional[tuple[str, ...]] = None
        self._recheck_streak = 0

    def reset(
        self, tiles: Optional[Sequence[str]] = None, *, locked: Optional[bool] = None,
        locked_t: Optional[float] = None,
    ) -> None:
        """清空；或直接以一组牌为起点（用户手动纠正 / 回放保存的手牌）。"""
        with self._lock:
            clean = [str(x) for x in (tiles or []) if str(x or "").strip()]
            if clean:
                self.tiles = clean
                self.locked = True if locked is None else bool(locked)
                self.lock_conf = 1.0
                self.locked_t = None if locked_t is None else float(locked_t)
            else:
                self.tiles = []
                self.locked = False
                self.lock_conf = 0.0
                self.locked_t = None
                self.melds = []
            self.warnings = []
            self._pending = None
            self._streak = 0
            self._ignored_frames = 0
            self._recheck_key = None
            self._recheck_streak = 0

    def _locked_result(self, just_locked: bool = False, relocked: bool = False) -> dict[str, Any]:
        return {
            "locked": True, "just_locked": bool(just_locked), "relocked": bool(relocked),
            "tiles": list(self.tiles), "conf": self.lock_conf, "locked_t": self.locked_t,
            "warnings": list(self.warnings),
        }

    @staticmethod
    def _contradicts(locked: Sequence[str], observed: Sequence[str]) -> bool:
        """新手牌是否足以推翻锁定手牌：张数不同，或至少一张牌不同。

        Step 5B-R4：原来是“至少两张不同”（怕单帧认错），但“锁定牌里 1 张错、观测里换成
        1 张对”的 1换1 差异集合差恰好=1，永远触发不了重锁——实拍 7筒 被跨牌框错认成
        发财后，连续 4 帧正确观测也救不回锁定。单帧误翻的保护交给 recheck_frames
        （连续 3 帧同一组新牌才重锁），不在这里加门槛。"""
        if len(locked) != len(observed):
            return True
        diff = Counter(locked) - Counter(observed)
        return sum(diff.values()) >= 1

    def update(
        self, t: float, rows: Optional[Sequence[Mapping[str, Any]]], *, allow_relock: bool = True,
    ) -> dict[str, Any]:
        """喂入一帧手牌识别行；未锁定时尝试锁定，锁定后忽略逐帧噪声（连续稳定矛盾时重锁）。

        ``rows=None``：本帧没有新手牌观测（例如实时链路跳过手牌识别的 ``skip_hand`` 帧）——
        直接保持当前锁定/待确认状态返回，不改动 ``_streak``/``_recheck_streak``。
        （注：锁定态下传空列表 ``[]`` 原本就不清重锁计数；``None`` 的额外作用是未锁定态也不清
        ``_pending/_streak``，同时让调用方"无观测"的意图更明确。）
        """
        with self._lock:
            if rows is None:
                return self._locked_result() if self.locked else {
                    "locked": False, "just_locked": False, "tiles": list(self.tiles), "conf": 0.0,
                    "locked_t": self.locked_t, "warnings": list(self.warnings),
                }
            clean_rows = [
                r for r in (rows or ())
                if isinstance(r, Mapping) and str(r.get("tile") or "").strip()
                and str(r.get("tile")) != "?"
            ]
            tiles = [str(r["tile"]) for r in clean_rows]
            confs = [float(r.get("conf") or 0.0) for r in clean_rows]
            avg = sum(confs) / len(confs) if confs else 0.0
            if self.locked:
                self._ignored_frames += 1
                if allow_relock and clean_rows:
                    # 重锁的张数门槛随锁定张数自适应：副露后手牌只有 7~10 张时，若仍要求 >=10 张
                    # 就永远不可能重锁。取 min(min_tiles, 锁定张数的60%)，下限 6 张。
                    min_n = max(6, min(self.min_tiles, int(round(len(self.tiles) * 0.6))))
                    clear = (
                        len(tiles) >= min_n
                        and avg >= max(self.min_conf, self.recheck_conf)
                        and min(confs) >= self.recheck_min_conf
                    )
                    if clear and self._contradicts(self.tiles, tiles):
                        key = tuple(sorted(tiles))
                        if self._recheck_key == key:
                            self._recheck_streak += 1
                        else:
                            self._recheck_key, self._recheck_streak = key, 1
                        if self._recheck_streak >= self.recheck_frames:
                            self.tiles = tiles
                            self.locked_t = float(t)
                            self.lock_conf = round(avg, 3)
                            self._recheck_key = None
                            self._recheck_streak = 0
                            self._pending, self._streak = None, 0
                            return self._locked_result(just_locked=True, relocked=True)
                    else:
                        self._recheck_key = None
                        self._recheck_streak = 0
                return self._locked_result()
            if not clean_rows:
                self._pending, self._streak = None, 0
                return {"locked": False, "just_locked": False, "tiles": [], "conf": 0.0,
                        "locked_t": None, "warnings": list(self.warnings)}
            clear = (
                len(tiles) >= self.min_tiles and avg >= self.min_conf and min(confs) >= 0.20
            )
            if not clear:
                self._pending, self._streak = None, 0
                return {"locked": False, "just_locked": False, "tiles": [], "conf": round(avg, 3),
                        "locked_t": None, "warnings": list(self.warnings)}
            key = sorted(tiles)
            if self._pending == key:
                self._streak += 1
            else:
                self._pending, self._streak = key, 1
            if self._streak >= self.lock_frames:
                self.locked = True
                self.tiles = tiles
                self.locked_t = float(t)
                self.lock_conf = round(avg, 3)
                self._pending, self._streak = None, 0
                self._ignored_frames = 0
                self._recheck_key, self._recheck_streak = None, 0
                return self._locked_result(just_locked=True)
            return {"locked": False, "just_locked": False, "tiles": [], "conf": round(avg, 3),
                    "locked_t": None, "warnings": list(self.warnings)}

    def apply_discard(self, t: float, tile: Optional[str]) -> bool:
        """本家打出一张：从锁定手牌里减掉一张（找不到时记一条提醒，不乱删）。"""
        with self._lock:
            if not self.locked or not tile:
                return False
            if tile in self.tiles:
                self.tiles.remove(tile)
                return True
            self.warnings.append(f"t={float(t):.1f}s 记我打出 {tile}，但锁定手牌里没有这张（可能手牌识别有误）")
            self.warnings = self.warnings[-10:]
            return False

    def apply_draw(self, t: float, tile: str = "?") -> bool:
        """本家摸牌：手牌加一张；不知道摸到什么时先记 ``?``。"""
        with self._lock:
            if not self.locked:
                return False
            self.tiles.append(str(tile or "?"))
            return True

    def apply_meld(
        self, t: float, action: str, tiles: Sequence[str], from_player: str = "",
    ) -> dict[str, Any]:
        """本家吃/碰/杠：把相应数量的牌从锁定手牌移到副露。返回 ``{"removed": [...], "missing": [...]}``。"""
        with self._lock:
            result: dict[str, Any] = {"removed": [], "missing": []}
            if not self.locked:
                return result
            need = {
                "chi": 2, "peng": 2, "ming_gang": 3, "an_gang": 4, "bu_gang": 1, "gang": 4,
            }.get(str(action), 2)
            counts = Counter(str(x) for x in (tiles or []) if str(x or "").strip())
            removed: list[str] = []
            missing: list[str] = []
            for tile, count in counts.items():
                take = min(count, need - len(removed))
                for _ in range(take):
                    if tile in self.tiles:
                        self.tiles.remove(tile)
                        removed.append(tile)
                    else:
                        missing.append(tile)
                if len(removed) >= need:
                    break
            self.melds.append({
                "t": round(float(t), 3), "action": str(action), "tiles": [str(x) for x in (tiles or [])],
                "from_player": str(from_player or ""),
            })
            result["removed"], result["missing"] = removed, missing
            if missing:
                self.warnings.append(
                    f"t={float(t):.1f}s 记本家{action}，但锁定手牌里缺少：{' '.join(missing)}"
                )
                self.warnings = self.warnings[-10:]
            return result

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "locked": self.locked, "tiles": list(self.tiles), "locked_t": self.locked_t,
                "conf": self.lock_conf, "melds": [dict(m) for m in self.melds],
                "warnings": list(self.warnings[-4:]),
            }
