# -*- coding: utf-8 -*-
"""P4 组合视图策略入口（协调者集成硬契约模块，默认关）。

契约：
- 顶层常量 `RECOMMENDED_CONFIG: dict`（离线网格选出的最简推荐参数）；
- `create_p4_view_session(*, v4_enabled=False, config=None, bowl_enabled=True)` 返回带内部状态的
  会话对象；`session.compute(memory, *, t, motion=None, copies=None, hand_boxes=None,
  bowl_box=None, bowl_gate=None) -> list[dict]` 输出完整 `table_history`；
- `v4_enabled=False` 且 `config` 为 None/`{}` 且 `bowl_enabled=True` 时，与生产默认下游链
  （原版 `RiverHistoryStabilizer` + 原版 `apply_fp_filter` 等参数，链序同
  `live_server.py:1179-1211`：history_rows → drop_stale(8) → filter_dead_history_rows →
  hand_band → apply_fp_filter → _exclude_meldzone_ledger_rows → BowlViewGate → Stabilizer）
  逐帧逐字段一致（单测/回放双重验证）；
- `config` 支持 `"stab_enabled": bool`（默认 True；False = 稳定器之前的完整过滤链输出，即
  协调者实测的强基线口径）。

只读使用 `memory`（history_rows()/_tracks/_gone/melds/meld_zone_lookup），绝不修改其任何
属性或轨迹字段；不用未来帧；不读写学习库；不加载模型。
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Optional, Sequence

from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter
from mahjong.live_correct import _exclude_meldzone_ledger_rows
from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.river_ledger import BowlViewGate
from mahjong.table_regions import meld_zone_of_box

from P4_stabilizer_v4 import RiverStabilizerV4, is_trusted_meld_removal, make_stabilizer

W, H = 1920, 1080

# ---------------------------------------------------------------------------
# 推荐配置（离线网格定稿值；全部默认关：v4_enabled=False 时本模块=生产原版链）
# ---------------------------------------------------------------------------
RECOMMENDED_CONFIG: dict = {
    # 离线 12 输入 + 协调者 CPU 1x ABBA 一致结论：唯一显著正收益的下游治理 = 关稳定器。
    # V4（比旧稳定器好）打不过关稳定器强基线（dense dP −20.3pp）；fp max_unseen_s / 假副露回补
    # 在关稳定器链上均为中性或负收益（dense 回补 dP −3.49）。故推荐 = 纯关稳定器，其余保持生产原样。
    "stab_enabled": False,
    "v4_enabled": False,
    "reinstate_untrusted_meld": False,
    "fp_overrides": {},
    "drop_stale_kwargs": {},
    "v4_kwargs": {},
    "trusted_meld_kwargs": {},
    "orig_stab_kwargs": {},
}


def _default_copies() -> dict[str, int]:
    from mahjong.glasses import load_ruleset_config
    from mahjong.rules import get_tile_spec

    spec = get_tile_spec(load_ruleset_config("hainan_mahjong"))
    return {str(k): int(v) for k, v in (spec.copies or {}).items()}


def is_trusted_meld(tr: Any, melds_by_id: Mapping[int, Mapping[str, Any]], *, now_t: float,
                    kwargs: Optional[Mapping[str, Any]] = None,
                    meld_zone_lookup: Any = None) -> tuple[bool, str]:
    kw = dict(kwargs or {})
    return is_trusted_meld_removal(
        tr, melds_by_id, now_t=now_t,
        allow_sources=tuple(kw.get("allow_sources", ("meld_zone", "origin"))),
        require_zone=bool(kw.get("require_zone", True)),
        max_uncertain=bool(kw.get("max_uncertain", False)),
        min_persist_s=float(kw.get("min_persist_s", 0.0)),
        meld_zone_lookup=meld_zone_lookup if meld_zone_lookup is not None else kw.get("meld_zone_lookup"),
    )


def _reinstate_row(tr: Any) -> dict[str, Any]:
    """从只读轨迹构造与 `_row()`（`tm_state.py:93`）同 schema 的最小视图行（审计字段带 `p4_reinstated`）。

    副露标志置 False：本行的语义是「该轨迹的假副露证据不足，先按牌河行展示待上游复核」，
    因此必须能通过稳定器 base 过滤与 unowned 过滤。多余置信字段保留真值供审计。
    """
    label, _share, _tot = None, 0.0, 0.0
    votes = getattr(tr, "votes", None)
    try:
        tot = float(sum(float(v) for v in (votes or {}).values()))
        label = str(getattr(tr, "label", None) or (max((votes or {}).items(), key=lambda kv: kv[1])[0] if (votes and tot > 0) else "") or "")
        share = float((votes or {}).get(label, 0.0)) / tot if (label and tot > 0) else 0.0
    except Exception:
        label, share = str(getattr(tr, "label", "") or ""), 0.0
    box = [round(float(v), 1) for v in (getattr(tr, "box", None) or [])]
    return {
        "tile": label or "?",
        "conf": round(share, 3),
        "share": round(share, 3),
        "uncertain": True,
        "box": box,
        "zone": getattr(tr, "zone", ""),
        "zone_source": getattr(tr, "zone_source", ""),
        "zone_uncertain": bool(getattr(tr, "zone_uncertain", False)),
        "owner_unknown": True,
        "confirmed": bool(getattr(tr, "confirmed", False)),
        "marked": getattr(tr, "mark_key", None) is not None,
        "predeal": False,
        "claimed": False,
        "claimed_by": getattr(tr, "claimed_by", ""),
        "meld": False,
        "meld_id": getattr(tr, "meld_id", None),
        "track_state": str(getattr(tr, "state", "") or ""),
        "track_id": int(getattr(tr, "track_id", -1)),
        "seq": int(getattr(tr, "seq", 0) or 0),
        "first_t": round(float(getattr(tr, "first_t", 0.0) or 0.0), 3),
        "locked": getattr(tr, "label", None) is not None,
        "settled": bool(getattr(tr, "settled", False)),
        "tentative": bool(getattr(tr, "state", "") == "tentative"),
        "hidden": False,
        "retracted": False,
        "pending_association": bool(getattr(tr, "pending_association", False)),
        "hits": int(getattr(tr, "hits", 0) or 0),
        "source": "p4_reinstate",
        "p4_reinstated": True,
        "p4_reinstate_reason": "untrusted_meld",
    }


def compute_view_from_snapshot(
    hr: Sequence[Mapping[str, Any]],
    tracks: Iterable[Any],
    melds: Iterable[Mapping[str, Any]],
    *,
    t: float,
    motion: Any = None,
    copies: Optional[Mapping[str, int]] = None,
    hand_boxes: Optional[Sequence[Sequence[float]]] = None,
    bowl_box: Any = None,
    bowl_gate: Any = None,
    cfg: Optional[Mapping[str, Any]] = None,
    state: Optional[dict[str, Any]] = None,
    meld_zone_lookup: Any = None,
) -> list[dict[str, Any]]:
    """纯函数式下游视图链：给定 `history_rows()` 输出与只读轨迹/副露快照，按生产链序计算 `table_history`。

    `cfg`/`state` 说明见模块 docstring；`state` 至少承载 `{"stab": 实例, "reincluded": int}`，
    由调用方（session 或离线网格）保证同一配置内连续复用、跨配置完全独立。
    """
    c = dict(cfg) if cfg is not None else {
        # 未传 cfg = 生产透传语义（不是推荐配置！推荐配置须由调用方显式传入）
        "stab_enabled": True, "v4_enabled": False, "reinstate_untrusted_meld": False,
        "fp_overrides": {}, "drop_stale_kwargs": {}, "v4_kwargs": {},
        "trusted_meld_kwargs": {}, "orig_stab_kwargs": {},
    }
    st = state if state is not None else {}
    tracks = list(tracks or ())
    melds = list(melds or ())
    melds_by_id: dict[int, Mapping[str, Any]] = {}
    for m in melds:
        try:
            melds_by_id[int(m.get("id"))] = m
        except (TypeError, ValueError, AttributeError):
            continue
    cm = copies if copies is not None else _default_copies()

    h = _drop_stale_occluded_history(list(hr or ()), tracks, **dict(c.get("drop_stale_kwargs") or {}))
    if c.get("dead_ledger_view", True):
        h = filter_dead_history_rows(h, hide_occluded=True)
    h = _filter_hand_band_history(h, list(hand_boxes or []), W, H)
    h = apply_fp_filter(h, now_t=float(t), tracks=tracks, **dict(c.get("fp_overrides") or {}))
    h = _exclude_meldzone_ledger_rows(h, W, H)

    excl = None
    if bowl_gate is not None:
        h = bowl_gate.filter_rows(h, bowl_box)
        excl = bowl_gate.exclude_circle(bowl_box)

    # 可信副露门：假副露（uncertain/非可信 source）轨迹若被 history_rows 排除，按参数补回视图行
    if c.get("reinstate_untrusted_meld"):
        represented = set()
        for r in h:
            for k in ("table_track_id", "track_id"):
                v = r.get(k)
                if v is not None:
                    try:
                        represented.add(int(v))
                    except (TypeError, ValueError):
                        pass
        for tr in tracks:
            try:
                tid = int(getattr(tr, "track_id"))
            except (TypeError, ValueError, AttributeError):
                continue
            if tid in represented or bool(getattr(tr, "removed", False)):
                continue
            has_flag = bool(getattr(tr, "claimed", False)) or getattr(tr, "meld_id", None) is not None
            if not has_flag:
                continue
            trusted, _reason = is_trusted_meld(
                tr, melds_by_id, now_t=float(t),
                kwargs=c.get("trusted_meld_kwargs"), meld_zone_lookup=meld_zone_lookup,
            )
            if trusted:
                continue  # 真副露：维持上游排除
            row = _reinstate_row(tr)
            b = row.get("box") or []
            if not b or len(b) < 4 or str(row.get("tile") or "") in ("", "?"):
                continue
            if excl is not None:
                cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                if math.hypot(cx - excl[0], cy - excl[1]) <= excl[2]:
                    continue  # 内碗禁区立即清除，禁复活
            too_near = False
            for r0 in h:
                b0 = r0.get("box") or []
                if len(b0) >= 4:
                    if math.hypot((b[0] + b[2]) / 2 - (b0[0] + b0[2]) / 2,
                                  (b[1] + b[3]) / 2 - (b0[1] + b0[3]) / 2) <= 25.0:
                        too_near = True
                        break
            if too_near:
                continue
            h.append(row)
            st["reincluded"] = int(st.get("reincluded", 0)) + 1

    if c.get("stab_enabled", True):
        stab = st.get("stab")
        if stab is None:
            raise ValueError("state['stab'] must be provided when stab_enabled=True")
        if isinstance(stab, RiverStabilizerV4):
            out = stab.update(h, float(t), motion=motion, copies=cm, tracks=tracks,
                              exclude_circle=excl, melds=melds)
        else:
            out = stab.update(h, float(t), motion=motion, copies=cm, tracks=tracks, exclude_circle=excl)
        return out
    return h


class P4ViewSession:
    """每次会话独立的视图会话（内部自建稳定器实例，绝不共享类级状态）。"""

    def __init__(self, *, v4_enabled: bool = False, config: Optional[Mapping[str, Any]] = None,
                 bowl_enabled: bool = True) -> None:
        # 缺省 = 生产透传（逐字段等于原版链）；只有显式传 config（或 v4_enabled=True）才启用候选行为
        cfg = {
            "stab_enabled": True, "v4_enabled": False, "reinstate_untrusted_meld": False,
            "fp_overrides": {}, "drop_stale_kwargs": {}, "v4_kwargs": {},
            "trusted_meld_kwargs": {}, "orig_stab_kwargs": {},
        }
        if config is not None:
            cfg.update(dict(config))
        if v4_enabled:
            cfg["v4_enabled"] = True
        self.cfg = cfg
        self.v4_enabled = bool(cfg.get("v4_enabled", False))
        self.stab_enabled = bool(cfg.get("stab_enabled", True))
        self.stab = make_stabilizer(
            v4_enabled=self.v4_enabled and self.stab_enabled,
            v4_kwargs=dict(cfg.get("v4_kwargs") or {}),
            orig_kwargs=dict(cfg.get("orig_stab_kwargs") or {}),
        )
        self.bowl_gate = BowlViewGate() if bowl_enabled else None
        self.reincluded = 0

    def compute(
        self,
        memory: Any,
        *,
        t: float,
        motion: Any = None,
        copies: Optional[Mapping[str, int]] = None,
        hand_boxes: Optional[Sequence[Sequence[float]]] = None,
        bowl_box: Any = None,
        bowl_gate: Any = None,
    ) -> list[dict[str, Any]]:
        hr = memory.history_rows()
        tracks = list(getattr(memory, "_tracks", {}).values()) + list(getattr(memory, "_gone", []))
        melds = [dict(m) for m in (getattr(memory, "melds", []) or [])]
        st = {"stab": self.stab, "reincluded": self.reincluded}
        out = compute_view_from_snapshot(
            hr, tracks, melds, t=float(t), motion=motion, copies=copies,
            hand_boxes=hand_boxes, bowl_box=bowl_box,
            bowl_gate=(bowl_gate if bowl_gate is not None else (self.bowl_gate if self.cfg.get("bowl_enabled", True) else None)),
            cfg=self.cfg, state=st,
            meld_zone_lookup=getattr(memory, "meld_zone_lookup", None),
        )
        self.reincluded = int(st.get("reincluded", 0))
        return out


def create_p4_view_session(*, v4_enabled: bool = False, config: Optional[Mapping[str, Any]] = None,
                           bowl_enabled: bool = True) -> P4ViewSession:
    """契约工厂（详见模块 docstring）。"""
    return P4ViewSession(v4_enabled=v4_enabled, config=config, bowl_enabled=bowl_enabled)
