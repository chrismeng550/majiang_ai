# -*- coding: utf-8 -*-
"""ML R13 候选：reid 路径「证据卫生」收紧（纯函数 + 实例级组合包装，默认关）。

目的（主线要在真机开 ML R12 前必须排掉的雷）
------------------------------------------------
ML R12 稀疏段 **89.5s 事故**：tid=11「8条」长行（hits=36）被 `reid_disagree` 单族误放，
根因是「reid 复核票被邻牌 9.9s 前的错名史污染」——`track.reid_votes` 无时间戳，旧错名票一直
占着 top1，而该位置当前其实正确。R12 的 `strong_internal_only` 收紧门只挡了 det_streak 单族，
**没有约束 reid 单族**，于是长行照样被 reid 误放。

本候选在 R12 的 `ml_r12_plan` 与 `apply_decisions` 之间插一道**卫生 filter**，只收紧 reid 一族：
1) **长行保护**：`hits ≥ long_row_hits` 的轨迹不许走 reid 单族解锁，必须有 `votes_disagree`/
   `refresh_disagree`/`conflict_flag` 佐证（对应 ML 报告 §4/§7.3 建议）。
2) **新鲜度 / self-agreement**：最近 `reid_fresh_s` 秒内，该槽位出现过支持旧行**自身牌名**的
   本帧检测（det 侧，剥离后仍可见）→ 判 reid 反证为陈旧污染 → 不许 reid 解锁。
3) **票池连续性**：reid 异名 top1 必须连续观测 ≥ `reid_min_streak` 帧（不是 R8 的改名 streak，
   是票池内 top1 的连续存在），否则视为抖动残留。

严格因果：`observe_frame` 只用当前帧 `history_rows()` + 进入 `update` 的检测行（生产 `_observe`
真实可见），绝不偷看剥离前分类原始行（R8 翻车点）、不看 GT、不看未来帧。
`enabled=False`（默认）时 `install_ml_r13_hygiene` 严格空操作；`hygiene_enabled=False` 时组合
包装与 `install_ml_r12_release` 逐位一致（卫生层直通）。

开关候选名 `MAHJONG_ML_R13_HYGIENE=0`（默认关）。生产不接入，接线由主线决定。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

from .ml_r12_stale_release_cand import (
    DEFAULT_CONFIG as R12_DEFAULT_CONFIG,
    apply_decisions,
    is_protected_row,
    ml_r12_plan,
    new_state as r12_new_state,
    slot_match,
)

HYGIENE_CONFIG: dict = {
    "hygiene_enabled": False,   # 主开关（对应 MAHJONG_ML_R13_HYGIENE=0 默认关）
    "long_row_hits": 20,        # H：hits ≥ H 不许 reid 单族解锁（候选 20/30/36）
    "reid_fresh_s": 6.0,        # T_s：reid 陈旧判定窗（候选 4/6/8）
    "reid_min_streak": 2,       # 票池内连续性：reid 异名 top1 连续帧数下限
    "self_agree_det_conf": 0.60,  # 支持旧行自身牌名的本帧 det 置信下限
    "min_det_conf": 0.70,       # 计算 self-agreement 时纳入的 det 置信下限
    # 槽位几何沿用 R12（中心距按较小框宽归一，绝不用 IoU）
    "same_slot_norm": 0.55,
    "size_ratio_lo": 0.6,
    "size_ratio_hi": 1.6,
}

# reid 之外的内部佐证族：只要决策证据含其一，卫生层就不再干预（只收紧 reid 单族）
_CORROBORATORS = ("votes_disagree", "refresh_disagree", "conflict_flag")


def _num(v: Any, d: float = 0.0) -> float:
    try:
        f = float(v)
        return f if f == f else d
    except (TypeError, ValueError):
        return d


def new_hygiene_state() -> dict:
    """{"tid": {"reid_top","reid_streak","reid_first_t","last_self_agree_t","last_seen_t"}}"""
    return {"tid": {}, "last_t": None}


def _reid_top(row: Mapping[str, Any], min_share: float = 0.75) -> str:
    rc = row.get("reid_candidates") or []
    if not rc:
        return ""
    top = rc[0] if isinstance(rc[0], Mapping) else {}
    if _num(top.get("share")) < min_share:
        return ""
    return str(top.get("tile") or "")


def observe_frame(rows: Sequence[Mapping[str, Any]], dets: Sequence[Mapping[str, Any]],
                  t: float, state: dict, cfg: Mapping[str, Any]) -> None:
    """每帧调用（因果）：更新每个 tid 的 reid 异名连续性、reid 首次出现时刻、self-agreement 最近时刻。

    只用该帧真实可见的 `history_rows()` 行与进入 update 的检测行；不改任何轨迹。
    """
    t = float(t)
    prev = state.get("last_t")
    if prev is not None and t < prev - 0.5:
        state["tid"].clear()   # 回拖：卫生状态作废，防跨时段串档
    state["last_t"] = t
    slot_cfg = {k: cfg[k] for k in ("same_slot_norm", "size_ratio_lo", "size_ratio_hi")}
    for r in rows:
        tid = r.get("track_id")
        if not isinstance(tid, int):
            continue
        st = state["tid"].get(tid)
        if st is None:
            st = {"reid_top": "", "reid_streak": 0, "reid_first_t": None,
                  "last_self_agree_t": None, "last_seen_t": t}
            state["tid"][tid] = st
        st["last_seen_t"] = t
        tile_old = str(r.get("tile") or "")
        if is_protected_row(r) or not tile_old or tile_old == "?":
            st["reid_top"], st["reid_streak"], st["reid_first_t"] = "", 0, None
            continue
        rt = _reid_top(r, float(cfg.get("reid_disagree_share", R12_DEFAULT_CONFIG["reid_disagree_share"])))
        disagree = bool(rt and rt != tile_old)
        if disagree:
            if st["reid_top"] == rt:
                st["reid_streak"] += 1
            else:
                st["reid_top"], st["reid_streak"] = rt, 1
                st["reid_first_t"] = t
        else:
            st["reid_top"], st["reid_streak"], st["reid_first_t"] = "", 0, None
        # self-agreement：同槽存在支持旧行自身牌名的本帧 det（det 侧，剥离后仍可见）
        for d in dets:
            if (str(d.get("tile") or "") == tile_old
                    and _num(d.get("conf")) >= float(cfg["min_det_conf"])
                    and slot_match(r.get("box"), d.get("box"), slot_cfg) is not None):
                if _num(d.get("conf")) >= float(cfg["self_agree_det_conf"]):
                    st["last_self_agree_t"] = t
                break


def reid_hygiene_ok(tid: int, evidence: Sequence[str], hits: int, state: dict,
                    now_t: float, cfg: Mapping[str, Any]) -> tuple[bool, str]:
    """单条决策的 reid 卫生判定。返回 (是否放行, 原因码)。非 reid 决策一律放行（卫生只收紧 reid）。"""
    ev = set(evidence or ())
    if "reid_disagree" not in ev:
        return True, "not_reid"
    if ev & set(_CORROBORATORS):
        return True, "corroborated"          # 有 votes/refresh/conflict 佐证 → 不干预
    st = (state.get("tid") or {}).get(tid) or {}
    # ① 长行保护
    if int(hits) >= int(cfg["long_row_hits"]):
        return False, "long_row_reid_only"
    # ③ 票池连续性
    if int(st.get("reid_streak", 0)) < int(cfg["reid_min_streak"]):
        return False, "reid_not_continuous"
    # ② 新鲜度 / self-agreement：最近 reid_fresh_s 内出现过支持旧行自身牌名的 det → reid 陈旧
    last_sa = st.get("last_self_agree_t")
    if last_sa is not None and (float(now_t) - float(last_sa)) <= float(cfg["reid_fresh_s"]):
        return False, "reid_stale_self_agree"
    return True, "reid_clean"


def filter_decisions(decisions: Sequence[Mapping[str, Any]], rows_by_tid: Mapping[int, Mapping[str, Any]],
                     state: dict, now_t: float, cfg: Mapping[str, Any],
                     *, hygiene_enabled: bool = True) -> tuple[list, list]:
    """在 R12 决策与 apply 之间过滤。返回 (kept, vetoes)。

    hygiene_enabled=False → 直通（kept=全部 decisions，逐位等同纯 R12）。
    """
    dec = list(decisions or ())
    if not hygiene_enabled or not dec:
        return dec, []
    kept: list = []
    vetoes: list = []
    for d in dec:
        tid = int(d.get("old_tid") or -1)
        row = rows_by_tid.get(tid) or {}
        hits = int(_num(row.get("hits"), 0))
        ok, reason = reid_hygiene_ok(tid, d.get("evidence") or (), hits, state, now_t, cfg)
        if ok:
            kept.append(d)
        else:
            vetoes.append({"t": round(float(now_t), 3), "old_tid": tid, "reason": reason,
                           "evidence": list(d.get("evidence") or ()), "hits": hits,
                           "was": d.get("was"), "new_tile": d.get("new_tile")})
    return kept, vetoes


def install_ml_r13_hygiene(memory: Any, *, r12_enabled: bool = True, hygiene_enabled: bool = False,
                           config: Optional[Mapping[str, Any]] = None,
                           r12_config: Optional[Mapping[str, Any]] = None) -> dict:
    """组合包装（实例级、幂等、不改任何文件）：R12 计划 → 卫生过滤 → R12 应用。

    - `r12_enabled=False` → 严格空操作（纯生产基线）。
    - `hygiene_enabled=False` → 只做 R12，与 `install_ml_r12_release(enabled=True, r12_config)` 逐位一致。
    - `hygiene_enabled=True` → R12 + reid 证据卫生收紧。
    统计：released_total / handovers_row / handovers_det / hygiene_vetoes / veto_events / hygiene_signal。
    """
    stats: dict = {"r12_enabled": bool(r12_enabled), "hygiene_enabled": bool(hygiene_enabled),
                   "installed": False, "released_total": 0, "handovers_row": 0, "handovers_det": 0,
                   "released_events": [], "hygiene_vetoes": 0, "veto_events": [],
                   "hygiene_signal": {"long_row_reid_only": 0, "reid_not_continuous": 0,
                                       "reid_stale_self_agree": 0},
                   "frames_touched": 0, "errors": 0}
    if not r12_enabled:
        return stats

    r12_cfg = dict(R12_DEFAULT_CONFIG)
    if r12_config:
        r12_cfg.update({k: v for k, v in r12_config.items() if k in r12_cfg})
    hcfg = dict(HYGIENE_CONFIG)
    if config:
        hcfg.update({k: v for k, v in config.items() if k in hcfg})
    hcfg["hygiene_enabled"] = bool(hygiene_enabled)
    hcfg.setdefault("reid_disagree_share", r12_cfg["reid_disagree_share"])

    r12_state = r12_new_state()
    hy_state = new_hygiene_state()
    orig_update = memory.update

    def wrapped_update(t, rows=None, motion=None, *a, **kw):
        out = orig_update(t, rows, motion=motion, *a, **kw)
        try:
            tt = float(t)
            prev = r12_state.get("last_t")
            if prev is not None and tt < prev - 0.5:
                r12_state.clear(); r12_state.update(r12_new_state())
                hy_state.clear(); hy_state.update(new_hygiene_state())
            hist = memory.history_rows()
            snap = {}
            for tr in list(memory._tracks.values()):
                snap[int(tr.track_id)] = {
                    "label": tr.label, "votes": dict(tr.votes),
                    "refresh_tile": getattr(tr, "refresh_tile", ""),
                    "refresh_streak": getattr(tr, "refresh_streak", 0),
                    "reid_hits": getattr(tr, "reid_hits", 0),
                    "confirmed": tr.confirmed, "pending_association": tr.pending_association,
                }
            rows_list = list(rows or ())
            if hcfg["hygiene_enabled"]:
                observe_frame(hist, rows_list, tt, hy_state, hcfg)
            dec = ml_r12_plan(hist, rows_list, tt, cfg=r12_cfg, state=r12_state, tracks=snap)
            if hcfg["hygiene_enabled"] and dec:
                rows_by_tid = {int(r["track_id"]): r for r in hist
                               if isinstance(r.get("track_id"), int)}
                dec, vetoes = filter_decisions(dec, rows_by_tid, hy_state, tt, hcfg,
                                               hygiene_enabled=True)
                for v in vetoes:
                    stats["hygiene_vetoes"] += 1
                    key = v.get("reason")
                    if key in stats["hygiene_signal"]:
                        stats["hygiene_signal"][key] += 1
                    if len(stats["veto_events"]) < 500:
                        stats["veto_events"].append(v)
            if dec:
                n = apply_decisions(memory, dec, tt, cfg=r12_cfg, stats=stats)
                stats["frames_touched"] += int(n > 0)
        except Exception:
            stats["errors"] += 1
        return out

    memory.update = wrapped_update
    memory._ml_r13_state = {"r12": r12_state, "hy": hy_state, "hcfg": hcfg, "r12cfg": r12_cfg}
    memory._ml_r13_stats = stats
    stats["installed"] = True
    return stats
