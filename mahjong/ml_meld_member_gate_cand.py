# -*- coding: utf-8 -*-
"""副露成员「当前帧真实观测」准入纯函数候选（ML，默认不接入生产）。

治理的问题：``TableMemory._detect_melds`` 判碰/杠时，
  - ``recent``（可见成员）只要求 ``live and misses<=1``，未排除 ``occluded`` / ``tentative`` 轨迹；
  - ``prevs``（补全第 3 张的「刚消失弃牌」）来自 ``self._history()``，含 ``_gone`` / ``occluded`` /
    ``misses>=claim_miss`` 的外推残留轨迹。
离线取证抓到「碰 白板」用 ``misses=13 / occluded`` 的 tid17、``misses=10 / occluded`` 的 tid83 凑数，
以及 2 个 track_ids + tentative 成员凑成碰。本候选把成员准入收敛到**当前帧真实观测**轨迹，
并以纯函数形式提供，可在 ``table_memory._detect_melds`` 内接入（由主模型决定，本模块不改生产）。

所有参数均为通用物理/统计参数（漏检帧数、状态集合、牌宽倍数），不写死时间戳/帧号/坐标→牌名。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

_ZONES = ("我", "下家", "对家", "上家")
_BAD_STATES = ("TENTATIVE", "OCCLUDED", "PENDING_ASSOCIATION")


def _num(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _get(tr: Any, name: str, default: Any = None) -> Any:
    if isinstance(tr, Mapping):
        return tr.get(name, default)
    return getattr(tr, name, default)


def _zone_of(box: Any, meld_zone_of: Any) -> str:
    if meld_zone_of is None or not box or len(box) < 4:
        return ""
    try:
        return str(meld_zone_of(box) or "")
    except Exception:
        return ""


def meld_member_eligible(
    tr: Any,
    *,
    meld_zone_of: Any = None,
    zones: Sequence[str] = _ZONES,
    require_observed: bool = True,
    max_misses: int = 0,
    require_confirmed: bool = False,
    require_settled: bool = False,
    require_meld_zone: bool = True,
    allow_gone: bool = False,
    in_gone: bool = False,
) -> bool:
    """这条轨迹能否作为「当前帧真实观测到的副露成员」参与判碰/杠。

    默认要求（``require_observed=True``）：
      - 未离开桌面：``live``（``not hidden and not removed``）且 ``allow_gone=False`` 时不在 ``_gone``；
      - ``misses <= max_misses``（默认 0，即当前帧真实观测到）；
      - ``state`` 不属于 ``TENTATIVE / OCCLUDED / PENDING_ASSOCIATION``，且 ``occluded`` / ``tentative`` 标记为假；
      - 若提供 ``meld_zone_of`` 且 ``require_meld_zone=True``：``box``（或落定框）落在合法副露带 ``zones`` 内。
    """
    if tr is None:
        return False
    if require_observed:
        if in_gone and not allow_gone:
            return False
        live = _get(tr, "live", None)
        if live is False:
            return False
        if _get(tr, "hidden", False) or _get(tr, "removed", False):
            return False
        if _num(_get(tr, "misses", 0)) > float(max_misses):
            return False
        st = str(_get(tr, "state", "") or "")
        if st in _BAD_STATES:
            return False
        if _get(tr, "occluded", False) or _get(tr, "tentative", False):
            return False
        if _get(tr, "pending_association", False):
            return False
        if _get(tr, "meld_id", None) is not None or _get(tr, "claimed", False):
            return False
        if _get(tr, "retracted", False) or _get(tr, "predeal", False):
            return False
    if require_confirmed and not _get(tr, "confirmed", False):
        return False
    if require_settled and not _get(tr, "settled", False):
        return False
    if require_meld_zone and meld_zone_of is not None:
        box = _get(tr, "box", None)
        settled = _get(tr, "settled_box", None)
        z_ok = _zone_of(box, meld_zone_of) in zones
        if not z_ok and settled:
            z_ok = _zone_of(settled, meld_zone_of) in zones
        if not z_ok:
            return False
    return True


def filter_meld_candidates(
    tracks: Sequence[Any],
    *,
    meld_zone_of: Any = None,
    zones: Sequence[str] = _ZONES,
    max_misses: int = 0,
    require_confirmed: bool = False,
    require_settled: bool = False,
    require_meld_zone: bool = True,
    track_gone_ids: Sequence[int] = (),
) -> list[Any]:
    """从候选轨迹列表里筛出「当前帧真实观测」的副露成员，保持原相对顺序。"""
    gone = set(track_gone_ids)
    out = []
    for tr in tracks or ():
        tid = _get(tr, "track_id", None)
        if meld_member_eligible(
            tr, meld_zone_of=meld_zone_of, zones=zones, require_observed=True,
            max_misses=max_misses, require_confirmed=require_confirmed,
            require_settled=require_settled, require_meld_zone=require_meld_zone,
            in_gone=(tid in gone),
        ):
            out.append(tr)
    return out


def member_gate_summary(cluster: Sequence[Any], *, meld_zone_of: Any = None,
                        track_gone_ids: Sequence[int] = ()) -> dict[str, Any]:
    """纯函数诊断：给定一组副露成员，返回每个成员是否合格与不合格原因（供审计/接入验证）。"""
    gone = set(track_gone_ids)
    rows = []
    for tr in cluster or ():
        tid = _get(tr, "track_id", None)
        reasons = []
        if tid in gone:
            reasons.append("in_gone")
        if _num(_get(tr, "misses", 0)) > 0:
            reasons.append("misses>0")
        st = str(_get(tr, "state", "") or "")
        if st in _BAD_STATES:
            reasons.append(f"state={st}")
        if _get(tr, "occluded", False):
            reasons.append("occluded")
        if _get(tr, "tentative", False):
            reasons.append("tentative")
        if _get(tr, "pending_association", False):
            reasons.append("pending_association")
        if meld_zone_of is not None and _zone_of(_get(tr, "box"), meld_zone_of) not in _ZONES:
            reasons.append("outside_meld_zone")
        ok = meld_member_eligible(tr, meld_zone_of=meld_zone_of, in_gone=(tid in gone))
        rows.append({"track_id": tid, "eligible": ok, "reasons": reasons})
    return {"n_total": len(rows), "n_eligible": sum(1 for r in rows if r["eligible"]), "members": rows}
