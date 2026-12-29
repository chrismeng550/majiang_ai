# -*- coding: utf-8 -*-
"""ML R14 候选：reid 票池时间卫生（改票池构成，不改释放门、不改 label）。

主线新事实（ab_r12_1x_summary 真机四臂）：整族关 reid（reid_evidence_enabled=0）dP −6.17 / dTop1 −8.49、
dR 持平 → **reid 票池在真机上是正贡献，不能整族关**；R13 的释放端收紧又误杀稠密正当 reid。
正确的仗 = 修 reid 票池**本身的构成**：生产 `track.reid_votes`（`table_memory.py:1196` 累加）**无时间
衰减**，邻牌 9.9s 前的错名会永久占着 top1 → 污染 `reid_candidates` → R12 误放。本候选给票加时间戳，
只累计近 `reid_window_s` 的票；换绑/大跳（`_transfer`/`_rebind_occluded`/`_revive_gone` 之后 box 突变）
时清空继承票池。**票龄正是 R13 抓不到、而能区分"被污染稀疏长行 vs 正当稠密长行"的特征。**

设计边界：
- 严格锁下 `_maybe_reid` 被 `_frozen_reid` 替换（`river_ledger.py:56-63`），reid 票池**不改 label**，
  只喂 `reid_candidates` 给 R12 当释放证据 → 本候选只影响证据池，天然零改名。
- 纯函数只吃"生产该帧真实可见"的量（reid_votes 快照、box），绝不偷看未剥离原始行、不看 GT/未来帧。
- `enabled=False`（默认，对应 `MAHJONG_REID_POOL_HYGIENE=0`）时 `install_*` 严格空操作，与现状逐位一致。
- 绝不写死牌名/帧号/tid/坐标；只用秒、牌宽倍数。生产不接入，接线由主线决定。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional

REID_POOL_HYGIENE_CONFIG: dict = {
    "enabled": False,
    "reid_window_s": 5.0,        # T_s：只累计近这么多秒的 reid 票（候选 3/5/8）
    "clear_on_rebind_jump": False,  # 换绑/大跳清票：离线实测会误杀稠密正当 reid（PROD −1.8pp），默认关
    "jump_tiles": 0.9,           # （仅当 clear_on_rebind_jump=True 时生效）box 中心跳超过此牌宽 → 视为换绑
    "min_weight": 1e-6,
}

_EPS = 1e-9


def _center(box) -> Optional[tuple[float, float]]:
    if box is None or len(box) < 4:
        return None
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


def jump_tiles(a, b) -> float:
    """两框中心距按较小框宽归一（牌宽倍数）。无有效框返回 0。"""
    ca, cb = _center(a), _center(b)
    if ca is None or cb is None:
        return 0.0
    wa = max(1.0, float(a[2]) - float(a[0]))
    wb = max(1.0, float(b[2]) - float(b[0]))
    tw = min(wa, wb)
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / tw


def windowed_reid_votes(log: Mapping[str, list], now_t: float, T_s: float,
                        min_weight: float = 1e-6) -> dict:
    """纯函数：把 {tile: [(t, w), ...]} 的票时刻账本折算成"只累计近 T_s 的票"的票池。"""
    out: dict[str, float] = {}
    if T_s is None or float(T_s) <= 0.0:
        return out
    for tile, entries in (log or {}).items():
        s = 0.0
        for (tt, w) in entries:
            if (float(now_t) - float(tt)) <= float(T_s):
                s += float(w)
        if s > float(min_weight):
            out[tile] = s
    return out


def update_reid_log(log: Mapping[str, list], prev_votes: Mapping[str, float],
                    cur_votes: Mapping[str, float], now_t: float) -> dict:
    """纯函数：对比生产 reid_votes 的前后快照，把本帧新增票 (now_t, Δw) 记入账本；
    生产侧被重置/衰减（v<pv 或键消失）的票 → 账本清空该 tile。返回新账本（不改动入参）。"""
    new: dict[str, list] = {}
    prev_votes = prev_votes or {}
    cur_votes = cur_votes or {}
    for tile, v in cur_votes.items():
        pv = float(prev_votes.get(tile, 0.0))
        entries = list((log or {}).get(tile, []))
        if float(v) > pv + _EPS:
            entries.append((float(now_t), float(v) - pv))
        elif float(v) < pv - _EPS:
            entries = []   # 生产重置/衰减该票 → 丢弃历史
        new[tile] = entries
    for tile in (log or {}):
        if tile not in cur_votes:
            new[tile] = []   # 键消失 = 被清 → 账本作废
    return new


def seed_log(cur_votes: Mapping[str, float], now_t: float) -> dict:
    """首次见到某轨迹时，把其当前票池按"本帧新鲜"播种，避免误删既有正当票。"""
    out: dict[str, list] = {}
    for tile, v in (cur_votes or {}).items():
        if float(v) > _EPS:
            out[tile] = [(float(now_t), float(v))]
    return out


def is_protected(tr: Any) -> bool:
    """卫生只作用于普通轨迹；保护名单轨迹的票池不被动（且它们本就不会进 R12 释放）。"""
    return bool(
        getattr(tr, "user_fixed", False) or getattr(tr, "event_frozen", False)
        or getattr(tr, "mark_key", None) is not None or getattr(tr, "claimed", False)
        or getattr(tr, "meld_id", None) is not None
    )


def new_pool_state() -> dict:
    return {"log": {}, "prev": {}, "lastbox": {}, "seen": set(), "last_t": None}


def install_ml_r14_reid_pool_hygiene(memory: Any, *, enabled: bool = False,
                                     config: Optional[Mapping[str, Any]] = None) -> dict:
    """实例级包装（幂等、不改文件、enabled=False 严格空操作）：每帧 update 后按票龄窗口重写
    `track.reid_votes`，并在换绑大跳时清空继承票池。返回统计 dict。

    接线顺序：先装本候选（内层，重写票池），再装 R12（外层，读 history_rows 时即见干净票池）。
    """
    stats = {"enabled": bool(enabled), "installed": False, "pruned_tracks": 0,
             "pruned_weight": 0.0, "cleared_on_jump": 0, "errors": 0}
    if not enabled:
        return stats
    if getattr(memory, "_ml_r14_pool_state", None) is not None:
        return memory._ml_r14_stats  # type: ignore[attr-defined]

    cfg = dict(REID_POOL_HYGIENE_CONFIG)
    if config:
        cfg.update({k: v for k, v in config.items() if k in cfg})
    st = new_pool_state()
    orig_update = memory.update

    def wrapped_update(t, rows=None, motion=None, *a, **kw):
        tt = float(t)
        # 1) 记账前快照（本帧 update 之前的 reid_votes）
        prev_snap: dict[int, dict] = {}
        for tid, tr in memory._tracks.items():
            prev_snap[int(tid)] = {k: float(v) for k, v in (getattr(tr, "reid_votes", {}) or {}).items()}
        out = orig_update(t, rows, motion=motion, *a, **kw)
        try:
            if st["last_t"] is not None and tt < st["last_t"] - 0.5:
                st.clear(); st.update(new_pool_state())
            st["last_t"] = tt
            for tid, tr in list(memory._tracks.items()):
                tid = int(tid)
                if is_protected(tr):
                    continue
                cur = {k: float(v) for k, v in (getattr(tr, "reid_votes", {}) or {}).items()}
                prev = prev_snap.get(tid, {})
                if tid not in st["seen"]:
                    st["log"][tid] = seed_log(cur, tt)
                    st["seen"].add(tid)
                else:
                    st["log"][tid] = update_reid_log(st["log"].get(tid, {}), prev, cur, tt)
                # 换绑/大跳 → 清空继承票池（邻牌旧错名不该跟过来；后续帧重新累积）
                lb = st["lastbox"].get(tid)
                box = getattr(tr, "box", None)
                if cfg["clear_on_rebind_jump"] and lb is not None and box is not None \
                        and jump_tiles(box, lb) > float(cfg["jump_tiles"]):
                    st["log"][tid] = {}
                    stats["cleared_on_jump"] += 1
                if box is not None:
                    st["lastbox"][tid] = list(box)
                windowed = windowed_reid_votes(st["log"][tid], tt, float(cfg["reid_window_s"]),
                                               float(cfg["min_weight"]))
                # 只收缩、不新增：以生产当前票池的键为准，票取 min(窗口和, 生产值)
                new_pool: dict[str, float] = {}
                for tile, v in cur.items():
                    w = min(v, windowed.get(tile, 0.0))
                    if w > float(cfg["min_weight"]):
                        new_pool[tile] = w
                if new_pool != cur:
                    removed = sum(cur.values()) - sum(new_pool.values())
                    if removed > 0:
                        stats["pruned_tracks"] += 1
                        stats["pruned_weight"] += removed
                    tr.reid_votes = new_pool
                st["prev"][tid] = new_pool
        except Exception:
            stats["errors"] += 1
        return out

    memory.update = wrapped_update
    memory._ml_r14_pool_state = st
    memory._ml_r14_stats = stats
    stats["installed"] = True
    stats["config"] = cfg
    return stats
