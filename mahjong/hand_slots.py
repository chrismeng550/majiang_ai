# -*- coding: utf-8 -*-
"""手牌槽位恢复（纯函数 + 轻量跨帧状态机；不修改 live_server / HandEvidenceTracker）。

问题（见 outputs/pkg_live/report_model_b.md 与 model_b_hand_diag.csv）：
  本家手牌单帧识别常出现 ① 遮挡/重叠漏 1~3 张（张数 13→10~12）② 单帧误分类
  （如 7筒/7条 条筒混淆）。手牌在画面下方按 x 排开、单张牌有稳定"槽位"（中心 x
  随手臂/相机小幅漂移但相对顺序稳定），因此用最近若干帧的槽位证据做两件事：
    - 补回：某槽位前几帧都在、本帧缺行（被遮挡/漏检）且本帧仍有足够多已观测行、
      且两侧槽位都在 → 用该槽位历史多数票补回（单帧最多补 max_fill 张）；
    - 纠错：本帧某槽位牌名与历史多数票不一致、但历史票数足够且新牌名未连续确认
      → 用历史多数票输出；连续 change_confirm 帧都是新牌名 → 认定真实换牌，接受新值。
  槽位数一次变化 ≥3 张且连续 jump_reset 帧成立（碰/吃/杠后 13→10）→ 重置槽位，
  不把旧 13 张的槽位串到新 10 张上。

槽位匹配用"最近中心贪心 + 每槽位独立 cx（EMA 漂移）"，不强制均匀网格：实拍手牌
相邻中心距 109~135px 并不均匀（牌宽中位 ~137px），均匀网格会把相邻两行压进同一槽。

不读视频/模型，只吃单帧手牌行（``[{'tile','conf','box'}]``）与时间戳 t（秒）。
不修改入参；返回新行列表（含 ``slot`` 槽位号，补回行带 ``slot_fill=True``，
投票纠错行带 ``slot_vote=True``，换牌行带 ``slot_changed=True``）。

建议接入点（本任务不改生产）：
  ``mahjong/live_server.py::_auto_worker`` 手牌段，在 ``_filter_hand_rows(...)`` 之后、
  送 ``HandEvidenceTracker.update(...)`` 之前，实例化一个 ``HandSlotTracker`` 并调用
  ``rows, info = tracker.update(kept_rows, t)``；仅用其输出参与证据/展示，锁定的手牌
  仍由 ``HandLock`` 负责。重置时（resume/seek）调用 ``tracker.reset()``。
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Optional, Sequence


@dataclass(frozen=True)
class SlotConfig:
    """槽位恢复参数。"""

    tol_ratio: float = 0.38          # 行中心与槽位中心的最大匹配距离（× 间距）
    window_s: float = 3.0            # 历史投票窗口（秒）
    min_fill_votes: int = 2          # 补回所需的最少历史出现次数
    min_observed_for_fill: int = 4   # 本帧至少观测这么多行才允许补回（整手抬起时不补）
    max_fill: int = 3                # 单帧最多补回张数
    min_fill_conf: float = 0.45      # 补回牌名的历史中位置信度下限
    vote_min_share: float = 0.70     # 多数票占比下限
    change_confirm: int = 2          # 新牌名连续出现多少帧才认定换牌
    shift_reset: float = 0.60        # 整体平移超过该比例（× 间距）则重锚
    jump_reset: int = 2              # 张数突变（|Δn|>=3）连续多少帧则重置槽位
    forget_after_s: float = 3.0      # 槽位多久没出现就遗忘
    edge_fill: bool = False          # 端部连续缺失（可能是碰/吃/杠搬走）是否补回


def _median(vals: Sequence[float]) -> float:
    v = sorted(float(x) for x in vals)
    if not v:
        return 0.0
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def _center_x(box: Sequence[float]) -> float:
    return (float(box[0]) + float(box[2])) / 2.0


def _valid_rows(rows: Sequence[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows or ():
        if not isinstance(r, dict):
            continue
        b = r.get("box")
        tile = str(r.get("tile") or "").strip()
        if not b or len(b) < 4 or not tile or tile == "?":
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in b[:4])
            conf = float(r.get("conf") or 0.0)
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        out.append({"tile": tile, "conf": conf, "box": [x1, y1, x2, y2]})
    out.sort(key=lambda r: _center_x(r["box"]))
    return out


def majority_tile(hist: Sequence[tuple[float, str, float]], now: float, window_s: float,
                  min_share: float, min_votes: int) -> tuple[str, float, int]:
    """窗口内多数票 → ``(tile, share, votes)``；票数不足返回 ``("", 0.0, 0)``。"""
    cnt: Counter = Counter()
    total = 0
    for et, tile, conf in hist:
        if now - float(et) > window_s:
            continue
        cnt[tile] += 1
        total += 1
    if not cnt:
        return "", 0.0, 0
    tile, n = cnt.most_common(1)[0]
    share = n / max(1, total)
    if n < min_votes or share < min_share:
        return "", share, n
    return tile, share, n


class HandSlotTracker:
    """手牌槽位跨帧状态机：``update(rows, t) -> (rows_out, info)``。"""

    def __init__(self, cfg: Optional[SlotConfig] = None) -> None:
        self.cfg = cfg or SlotConfig()
        self.reset()

    def reset(self) -> None:
        self._pitch: float = 0.0
        self._slots: dict[int, dict[str, Any]] = {}
        self._next_idx: int = 0
        self._n_stable: int = 0
        self._jump: int = 0
        self._miss_frames: int = 0

    # ------------------------------------------------------------------ 内部
    def _slot(self, idx: int, cx: float, box: Optional[Sequence[float]] = None) -> dict[str, Any]:
        st = self._slots.get(idx)
        if st is None:
            st = {"cx": float(cx), "hist": deque(maxlen=8), "box": list(box) if box else None,
                  "miss": 0, "pending": ["", 0]}
            self._slots[idx] = st
        return st

    def _estimate_pitch(self, rows: Sequence[dict[str, Any]]) -> float:
        """相邻行中心距的中位数（更贴近真实手牌间距，而非牌宽）。"""
        cxs = [_center_x(r["box"]) for r in rows]
        gaps = [cxs[i + 1] - cxs[i] for i in range(len(cxs) - 1) if 0 < cxs[i + 1] - cxs[i] < 220]
        g = _median(gaps) if gaps else 0.0
        if g > 0:
            return g
        ws = [r["box"][2] - r["box"][0] for r in rows]
        return _median(ws) if ws else 120.0

    def _anchor(self, rows: Sequence[dict[str, Any]], t: float) -> None:
        """按当前帧重新锚定槽位（清空历史）。"""
        self._slots = {}
        self._next_idx = 0
        for r in rows:
            idx = self._next_idx
            self._next_idx += 1
            st = self._slot(idx, _center_x(r["box"]), r["box"])
            st["hist"].append((float(t), r["tile"], r["conf"]))
        self._n_stable = len(rows)
        self._jump = 0

    def _assign(self, rows: Sequence[dict[str, Any]]) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
        """按中心 x 最近的槽位贪心匹配（不强制均匀网格）。"""
        tol = self.cfg.tol_ratio * max(1.0, self._pitch)
        pairs: list[tuple[float, int, dict[str, Any]]] = []
        for idx, st in self._slots.items():
            for r in rows:
                d = abs(_center_x(r["box"]) - float(st["cx"]))
                if d <= tol:
                    pairs.append((d, idx, r))
        pairs.sort(key=lambda x: x[0])
        assigned: dict[int, dict[str, Any]] = {}
        used: set[int] = set()
        for _d, idx, r in pairs:
            rid = id(r)
            if idx in assigned or rid in used:
                continue
            assigned[idx] = r
            used.add(rid)
        unmatched = [r for r in rows if id(r) not in used]
        return assigned, unmatched

    def _record(self, st: dict[str, Any], t: float, tile: str, conf: float) -> None:
        st["hist"].append((float(t), str(tile), float(conf)))

    # ------------------------------------------------------------------ 对外
    def update(self, rows: Sequence[Any], t: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        cfg = self.cfg
        t = float(t)
        info: dict[str, Any] = {"filled": [], "corrected": [], "changed": [], "reset": False,
                                "n_in": 0, "n_out": 0}
        valid = _valid_rows(rows)
        info["n_in"] = len(valid)
        if not valid:
            self._miss_frames += 1
            if self._miss_frames >= cfg.jump_reset:
                self.reset()
            return [], info
        self._miss_frames = 0
        self._pitch = self._estimate_pitch(valid)

        if not self._slots:
            self._anchor(valid, t)
            info["reset"] = True
        else:
            n_now = len(valid)
            if abs(n_now - self._n_stable) >= 3:
                self._jump += 1
                if self._jump >= cfg.jump_reset:
                    self._anchor(valid, t)
                    info["reset"] = True
            else:
                self._jump = 0
                self._n_stable = n_now

        assigned, unmatched = self._assign(valid)
        if not info["reset"] and self._slots:
            # 整体平移检测（不依赖 tol 内是否匹配成功）：行中心相对最近槽位的中位残差
            resid = []
            for r in valid:
                cx = _center_x(r["box"])
                near = min((float(st["cx"]) for st in self._slots.values()), key=lambda v: abs(cx - v))
                d = cx - near
                if abs(d) <= cfg.shift_reset * self._pitch:
                    resid.append(d)
            shift = _median(resid)
            if abs(shift) > 0.20 * self._pitch:
                for st in self._slots.values():
                    st["cx"] = float(st["cx"]) + shift
                assigned, unmatched = self._assign(valid)

        # 新出现的行 → 开新槽（不复用旧槽，避免串位）
        for r in unmatched:
            idx = self._next_idx
            self._next_idx += 1
            st = self._slot(idx, _center_x(r["box"]), r["box"])
            assigned[idx] = r

        out: list[dict[str, Any]] = []
        # 1) 本帧观测到的槽位
        for idx in sorted(assigned):
            r = assigned[idx]
            st = self._slot(idx, _center_x(r["box"]))
            st["box"] = list(r["box"])
            st["cx"] = 0.7 * float(st["cx"]) + 0.3 * _center_x(r["box"])
            st["miss"] = 0
            tile, conf = r["tile"], r["conf"]
            hist = list(st["hist"])
            maj, share, votes = majority_tile(hist, t, cfg.window_s, cfg.vote_min_share, cfg.min_fill_votes)
            row_out = {"tile": tile, "conf": round(float(conf), 3),
                       "box": [round(float(v), 1) for v in r["box"]], "slot": idx}
            residual = abs(_center_x(r["box"]) - float(st["cx"]))
            if (maj and tile != maj and residual <= 0.25 * self._pitch
                    and votes >= 3 and share >= cfg.vote_min_share):
                pend = st["pending"]
                if pend[0] == tile:
                    pend[1] += 1
                else:
                    st["pending"] = [tile, 1]
                if st["pending"][1] >= cfg.change_confirm:
                    st["hist"].clear()
                    st["pending"] = ["", 0]
                    row_out["slot_changed"] = True
                    info["changed"].append(idx)
                else:
                    row_out["tile"] = maj
                    row_out["conf"] = round(min(float(conf), max(0.3, float(hist[-1][2]))), 3)
                    row_out["slot_vote"] = True
                    info["corrected"].append(idx)
            elif maj:
                st["pending"] = ["", 0]
            self._record(st, t, row_out["tile"], row_out["conf"])
            out.append(row_out)

        # 2) 缺失槽位（遮挡/漏检）→ 有证据才补
        ordered = sorted(self._slots, key=lambda i: float(self._slots[i]["cx"]))
        missing = [i for i in ordered if i not in assigned]
        if missing and len(assigned) >= cfg.min_observed_for_fill:
            mpos = [ordered.index(i) for i in missing]
            contiguous_high = mpos == list(range(mpos[0], len(ordered)))
            contiguous_low = mpos == list(range(0, mpos[-1] + 1))
            edge_block = (contiguous_high or contiguous_low)
            fills = 0
            for idx in missing:
                st = self._slots.get(idx)
                if st is None:
                    continue
                hist = list(st["hist"])
                if hist and t - float(hist[-1][0]) > cfg.forget_after_s:
                    del self._slots[idx]
                    continue
                st["miss"] = int(st.get("miss", 0)) + 1
                if edge_block and not cfg.edge_fill:
                    if st["miss"] >= cfg.jump_reset:
                        self._slots.pop(idx, None)
                    continue
                if fills >= cfg.max_fill or st["box"] is None:
                    if st["miss"] >= cfg.jump_reset:
                        self._slots.pop(idx, None)
                    continue
                maj, share, votes = majority_tile(hist, t, cfg.window_s, cfg.vote_min_share, cfg.min_fill_votes)
                recent = [c for et, _, c in hist if t - float(et) <= cfg.window_s]
                conf_med = _median(recent) if recent else 0.0
                prev_seen = bool(hist) and (t - float(hist[-1][0]) <= 1.8)
                p = ordered.index(idx)
                left_ok = p > 0 and ordered[p - 1] in assigned
                right_ok = p < len(ordered) - 1 and ordered[p + 1] in assigned
                if maj and conf_med >= cfg.min_fill_conf and (prev_seen or (left_ok and right_ok)):
                    out.append({"tile": maj, "conf": round(float(conf_med) * 0.8, 3),
                                "box": [round(float(v), 1) for v in st["box"]],
                                "slot": idx, "slot_fill": True})
                    info["filled"].append(idx)
                    fills += 1
                elif st["miss"] >= cfg.jump_reset:
                    self._slots.pop(idx, None)

        out.sort(key=lambda r: _center_x(r["box"]))
        info["n_out"] = len(out)
        return out, info
