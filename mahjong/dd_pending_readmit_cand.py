# -*- coding: utf-8 -*-
"""DD 候选：pending_association 超时回填（纯函数，无副作用，默认不接入生产）。

背景（docs/死牌重新识别_函数级定位与修复方案_20261228.md 根因③）
------------------------------------------------------------------
`mahjong/tm_state.py::_history` 与 `mahjong/table_memory.py::_chain` 把 `pending_association`
轨迹**整条排除**出牌河账本；现有 `mahjong/tm_live_flags.py::_resolve_live_flags` 只在轨迹
**稳定**（misses==0、hits≥2、不 moving）时才清 pending。于是那些"漏检/抖动、始终不稳定"的
真实死牌会**永久卡在 pending**、再也进不了账本——DD 此前实测这是稀疏段最大单一漏口（34 条）。

本候选：pending 超过 `readmit_s` 秒仍未确认关联、且该位置当前**没有被任何其它活轨迹覆盖**
（防双身份）时，**只解除 pending_association 标志**回填进链——绝不改 `label/seq/first_t`。
被覆盖的继续待确认。同帧多条超时用"一对一门"互斥（重叠候选只放最强的一条），避免一次放出整片碎框。

生产不接入；开关 `MAHJONG_PENDING_READMIT_S`（0=禁用）与接入由主线决定。
字段事实：TileTrack 有 label_source，但 history_rows() 行没有 label_source（有 source/track_state）；
生产 TileTrack 无 pending_since_t，故 `pending_since` 由调用方维护（本模块纯函数不写回轨迹）。
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Optional, Sequence

# 冻结的推荐参数（离线扫描 S∈{2,3,4,5} 后由主线定稿；此处仅候选默认）
RECOMMENDED_CONFIG: dict[str, Any] = {
    "readmit_s": 3.0,       # pending 超过这么多秒仍无关联 → 候选回填（0=禁用）
    "min_hits": 2,          # 至少累计看到过这么多帧，才认为是一张真实牌（非单帧碎框）
    "cover_tiles": 0.6,     # 位置被其它活轨迹"覆盖"的中心距阈值（按牌宽归一）
    "max_per_frame": 0,     # 单帧最多回填条数（0=不限，靠互斥门控制）
    "require_observed": False,  # 现有 _resolve_live_flags 已覆盖 misses==0 稳定态；本候选专收不稳定漏口
}

_PROTECTED = ("user_fixed", "event_frozen", "claimed")


def _g(obj: Any, key: str, default: Any = None) -> Any:
    """统一读 TileTrack 属性或 dict 行（候选既能吃轨迹对象也能吃快照 dict）。"""
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _center(box: Sequence[float]) -> Optional[tuple[float, float]]:
    if not box or len(box) < 4:
        return None
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


def _dist_tiles(a: Sequence[float], b: Sequence[float]) -> float:
    """中心距按两者较大框宽归一（与 tm_history._dedup 的 scale 口径一致，最小 40px）。"""
    ca, cb = _center(a), _center(b)
    if ca is None or cb is None:
        return 1e9
    aw = max(1.0, float(a[2]) - float(a[0]))
    bw = max(1.0, float(b[2]) - float(b[0]))
    scale = max(40.0, (aw + bw) / 2.0)
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / scale


def _is_protected(tr: Any) -> bool:
    if any(bool(_g(tr, k, False)) for k in _PROTECTED):
        return True
    if _g(tr, "mark_key") is not None:
        return True
    if _g(tr, "meld_id") is not None:
        return True
    return False


def _is_covering(o: Any) -> bool:
    """能作为"该位置已有主"的活轨迹：live、未隐藏、未移除、非 pending、非副露/认领。"""
    if not bool(_g(o, "live", False)):
        return False
    if bool(_g(o, "hidden", False)) or bool(_g(o, "removed", False)):
        return False
    if bool(_g(o, "pending_association", False)):
        return False
    if _g(o, "meld_id") is not None or bool(_g(o, "claimed", False)):
        return False
    if _g(o, "box") is None:
        return False
    return True


def _strength(tr: Any) -> tuple:
    """互斥门排序键：证据帧数 → 是否已确认 → 票份额高 → seq 小（保持牌河顺序）。"""
    votes = _g(tr, "votes", {}) or {}
    share = 0.0
    try:
        tot = float(sum(votes.values()))
        if tot > 0:
            share = max(votes.values()) / tot
    except Exception:
        share = 0.0
    return (
        int(_g(tr, "hits", 0) or 0),
        1 if bool(_g(tr, "confirmed", False)) else 0,
        round(share, 4),
        -int(_g(tr, "seq", 0) or 0),
    )


def pending_readmit_plan(
    tracks: Iterable[Any],
    now_t: float,
    *,
    pending_since: Optional[Mapping[int, float]] = None,
    readmit_s: float = 3.0,
    min_hits: int = 2,
    cover_tiles: float = 0.6,
    max_per_frame: int = 0,
    require_observed: bool = False,
) -> dict[str, Any]:
    """返回 ``{"readmit": [track_id...], "covered": [...], "too_young": [...], "stats": {...}}``。

    - ``readmit``：应解除 pending_association 回填的 track_id（已按互斥门两两去重叠）。
    - ``covered``：因位置已被别的活轨迹占住而**不回填**（防双身份）。
    - ``too_young``：pending 未超时的。
    纯函数：绝不修改入参轨迹/dict，也不改 label/seq/first_t（回填动作在 apply_readmit 里，只清标志）。
    """
    now_t = float(now_t)
    if readmit_s is None or float(readmit_s) <= 0.0:
        return {"readmit": [], "covered": [], "too_young": [],
                "stats": {"disabled": True, "n_pending": 0}}

    tlist = [t for t in (tracks or ())]
    ps = pending_since or {}

    def _pending_start(tr: Any) -> float:
        tid = _g(tr, "track_id")
        if tid is not None and tid in ps:
            return float(ps[tid])
        v = _g(tr, "pending_since_t", None)
        if v is not None:
            return float(v)
        f = _g(tr, "first_t", None)
        return float(f) if f is not None else now_t

    pendings = [t for t in tlist if bool(_g(t, "pending_association", False))]
    too_young: list[int] = []
    covered: list[int] = []
    cand: list[Any] = []
    for tr in pendings:
        tid = _g(tr, "track_id")
        if tid is None or _is_protected(tr):
            continue
        if (now_t - _pending_start(tr)) < float(readmit_s):
            too_young.append(int(tid))
            continue
        if int(_g(tr, "hits", 0) or 0) < int(min_hits):
            continue
        if require_observed and int(_g(tr, "misses", 0) or 0) > 0:
            continue
        box = _g(tr, "box")
        if box is None:
            continue
        # 位置是否已被别的活轨迹覆盖 → 不回填（防双身份）
        is_covered = any(
            _g(o, "track_id") != tid and _is_covering(o) and _dist_tiles(box, _g(o, "box")) <= float(cover_tiles)
            for o in tlist
        )
        if is_covered:
            covered.append(int(tid))
            continue
        cand.append(tr)

    # 一对一门：候选按强度降序，逐条与"已选候选"比距离，重叠则跳过（避免一次放出整片碎框）
    cand.sort(key=_strength, reverse=True)
    chosen: list[Any] = []
    for tr in cand:
        box = _g(tr, "box")
        clash = any(_dist_tiles(box, _g(s, "box")) <= float(cover_tiles) for s in chosen)
        if clash:
            continue
        if max_per_frame and len(chosen) >= int(max_per_frame):
            break
        chosen.append(tr)

    readmit = [int(_g(t, "track_id")) for t in chosen]
    return {"readmit": readmit, "covered": covered, "too_young": too_young,
            "stats": {"disabled": False, "n_pending": len(pendings), "n_candidate": len(cand),
                      "n_readmit": len(readmit), "n_covered": len(covered), "n_too_young": len(too_young)}}


def apply_readmit(tracks: Iterable[Any], readmit_ids: Sequence[int]) -> int:
    """把 ``readmit_ids`` 对应轨迹的 pending_association 解除（并清 assoc_candidates/pending_stable）。

    **只清关联标志，绝不改 label/seq/first_t/box/hits**。返回实际解除条数。
    仅用于评估脚本/主线接入；纯判定逻辑在 pending_readmit_plan。
    """
    want = set(int(x) for x in (readmit_ids or ()))
    n = 0
    for tr in tracks or ():
        tid = _g(tr, "track_id")
        if tid is None or int(tid) not in want:
            continue
        if not bool(_g(tr, "pending_association", False)):
            continue
        if isinstance(tr, Mapping):
            tr["pending_association"] = False
        else:
            tr.pending_association = False
            with __import__("contextlib").suppress(Exception):
                tr.assoc_candidates = []
            with __import__("contextlib").suppress(Exception):
                tr.pending_stable = 0
        n += 1
    return n
