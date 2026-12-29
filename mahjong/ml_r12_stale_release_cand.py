# -*- coding: utf-8 -*-
"""ML R12 候选：陈旧错名行释放 + 新检测替换（stale-release & takeover）。

背景（docs/并行 ML 系列）：
- R8 取证「GT 位置有正确检测但旧行错位」桶（稠密 10 / 稀疏 37 例）：旧错名行滞留牌河账本，
  正确的新证据要么是同槽位一条**未认领的本帧检测**（尚未成行），要么已成**新行**（双身份并存）。
- 已证伪、本模块刻意绕开的路线：
  * R7 共位独占（绑定阶段抑制）——本模块不碰关联/绑定，只做账本层释放+替换；
  * R8 连续高置信改名替换——**绝不修改任何既有轨迹的 label**（替换是身份退役+后继继承，非改名）；
  * R11 ghost_stale 硬隐藏——本模块释放**不可逆**（retracted 在 _history 两通道都被排除，
    不会被 _revive_gone 接回），杜绝「消失又重现」；
  * 全局牌名打分 / 视图层挪框、并框、隐藏——均不采用。

判定只用生产在该帧真实可见的通用统计量（吸取 R8 收口教训：不得偷看 `_observe` 拿不到的证据）：
- 旧行自身反证：`conflict` 标记、票池 top1 与 label 显著相左（share≥阈值）、移动复核
  `reid_candidates` 相左、本帧同槽位检测以 det 侧名连续 ≥N 帧相左；
- 槽位几何：中心距按**框宽归一**（不是 IoU！相邻真牌天然 IoU 0.3~0.6），加尺寸比守卫；
- 保护名单（绝不释放/不吞并）：user_fixed、event_frozen、mark_key、claimed、meld_id、
  predeal、hidden、retracted、pending_association、手牌证据（ev_hand / label_source=="hand"）。

交接语义（原子性红线）：
- 决策与生效都在同一帧 t 内：旧行 `removed+retracted` 转入 `_gone`（账本即刻排除、永不复活），
  同时后继行**本帧即可见**：
  * mode="row"：新行已存在 → 继承旧行的 `seq/first_t`（牌河位次与放置时刻不变，队内顺序零扰动）；
  * mode="det"：槽位只有本帧检测 → 用生产构造器 `_new_track` 建立后继轨迹并继承
    `seq/first_t/zone`，置 `confirmed`，本帧进账本。
- 因此槽位覆盖不出现空帧：账本条目数每帧 ±0/−1+1，无“消失又重现”。

开关默认关：`install_ml_r12_release(memory, enabled=False)` 严格空操作；生产不接入，
是否接线由主线决定（接线位置与 `locked_label_audit.install_displaced_track_release` 同层：
`update` 之后的实例级包装）。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

DEFAULT_CONFIG: dict = {
    # 槽位几何（中心距按框宽归一；绝不用重叠/IoU 判同牌）
    "same_slot_norm": 0.55,        # ≤0.55 张牌宽 = 同一物理槽位
    "size_ratio_lo": 0.6,
    "size_ratio_hi": 1.6,
    # 本帧检测反证（det 侧名，剥离后仍可见）
    "min_det_conf": 0.70,          # 检测自身置信下限（det 侧，不用 cls）
    "strong_min_det_conf": 0.85,   # 强内部反证时，本帧接续检测的置信下限
    "min_det_streak": 2,           # 无反证时纯检测相左的连续帧数（禁止单帧改判）
    # 轨迹内部票池反证
    "votes_disagree_share": 0.75,  # 票池 top1≠label 且占比 ≥0.75（强反证）
    "votes_min_total": 1.0,
    "reid_disagree_share": 0.75,   # 移动复核候选 top1≠label 且占比 ≥0.75（强反证）
    "reid_min_hits": 2,
    # 主线接线新增（默认 True = 与交付行为逐位一致）：是否允许 reid 票池作为反证族。
    # DD R13 审计证明 reid 释放 100% 是单族无佐证，且稀疏 89.5s 型误放（reid 票被邻牌旧错名污染）
    # 与稠密正当 reid 修复在因果可见量上同形不可分 → 提供"彻底关掉 reid 族"的可选形态。
    "reid_evidence_enabled": True,
    "conflict_min_hits": 6,        # conflict 标记单独作强反证要求的最长行龄（帧）
    # 稠密诊断证明：纯 det_streak（同槽异名检测）会误杀“本来正确、只是被相邻牌/摆放箱贴住”的
    # 长行（70/124 错放，其中 61 条来自 det_streak）。开启后只允许票池/复核内部强反证，
    # 或 conflict∧长行∧本帧高置信检测 的组合。默认关（宽松行为留档对比）。
    "strong_internal_only": True,
    "conflict_det_conf": 0.90,     # conflict 组合路径要求的本帧接续检测置信
    "self_agree_min_conf": 0.60,   # 旧行本帧同槽存在支持自身牌名的检测（≥此置信）→ 拒走 conflict 路径
    # 新行侧门槛（防把噪声行扶正）
    "min_new_share": 0.60,         # row 模式的行 share/conf
    "min_new_hits": 2,             # row 模式的行命中帧数
    # 节奏与安全阀
    "max_per_frame": 2,
    "handover_seq": True,          # 后继继承旧行 seq/first_t（False=只释放，保新行自身顺序）
    "require_evidence": True,      # 无任一反证则绝不释放
}

STATE_KEY = "_ml_r12_state"


def _num(v: Any, d: float = 0.0) -> float:
    try:
        f = float(v)
        return f if f == f else d
    except (TypeError, ValueError):
        return d


def _center(box: Any) -> Optional[tuple[float, float]]:
    if box is None or len(box) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)


def _wh(box: Any) -> Optional[tuple[float, float]]:
    if box is None or len(box) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    return (max(x1 - x0, 1.0), max(y1 - y0, 1.0))


def slot_match(box_a: Any, box_b: Any, cfg: Mapping[str, Any]) -> Optional[float]:
    """同物理槽位判定：中心距按较小框宽归一 ≤ same_slot_norm，且尺寸比在守卫区间。

    返回归一化中心距（可用于择优）；不满足返回 None。
    相邻真牌的中心距 ≈1.0 张牌（IoU 可到 0.3~0.6 但中心距远大于 0.55），天然被排除；
    本判定完全不使用重叠面积，符合“绝不能靠重叠判同牌”的红线。
    """
    ca, cb = _center(box_a), _center(box_b)
    wa, hb_ = _wh(box_a), _wh(box_b)
    if ca is None or cb is None or wa is None or hb_ is None:
        return None
    tw = min(wa[0], hb_[0])
    if tw <= 1.0:
        return None
    d = math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / tw
    if d > float(cfg["same_slot_norm"]):
        return None
    for (w0, h0), (w1, h1) in ((wa, hb_), (hb_, wa)):
        if not (float(cfg["size_ratio_lo"]) <= w0 / w1 <= float(cfg["size_ratio_hi"])):
            return None
        if not (float(cfg["size_ratio_lo"]) <= h0 / h1 <= float(cfg["size_ratio_hi"])):
            return None
    return d


def is_protected_obj(tr: Any) -> bool:
    """保护谓词（轨迹对象版）：绝对不许释放/退役的旧行。"""
    if tr is None:
        return True
    return bool(
        getattr(tr, "user_fixed", False)
        or getattr(tr, "event_frozen", False)
        or getattr(tr, "mark_key", None) is not None
        or getattr(tr, "claimed", False)
        or getattr(tr, "meld_id", None) is not None
        or getattr(tr, "predeal", False)
        or getattr(tr, "hidden", False)
        or getattr(tr, "retracted", False)
        or getattr(tr, "removed", False)
        or getattr(tr, "pending_association", False)
        or not getattr(tr, "confirmed", False)
        or getattr(tr, "ev_hand", False)
        or str(getattr(tr, "label_source", "") or "") == "hand"
        or getattr(tr, "label", None) is None
    )


def is_protected_row(row: Mapping[str, Any]) -> bool:
    """保护谓词（行字典版）：新行侧的“不可吞并”与旧行的行级快筛共用。"""
    return bool(
        row.get("user") or row.get("corrected") or row.get("event_frozen")
        or row.get("marked") or row.get("claimed") or row.get("meld")
        or row.get("predeal") or row.get("hidden") or row.get("retracted")
        or row.get("pending_association") or not row.get("confirmed")
        or row.get("ev_hand") or str(row.get("source") or "") == "hand"
        or not row.get("tile") or str(row.get("tile")) == "?"
    )


def _row_evidence(row: Mapping[str, Any], tr: Optional[Mapping[str, Any]],
                  streak_cnt: int, cfg: Mapping[str, Any]) -> list[str]:
    """旧行反证收集（全部为生产该帧可见的通用统计量）。"""
    ev: list[str] = []
    if row.get("conflict"):
        ev.append("conflict_flag")
    if isinstance(tr, Mapping):
        votes = tr.get("votes") or {}
        label = str(tr.get("label") or row.get("tile") or "")
        if votes and label:
            total = sum(_num(v) for v in votes.values())
            if total >= float(cfg["votes_min_total"]):
                top_tile, top_v = max(votes.items(), key=lambda kv: _num(kv[1]))
                if str(top_tile) != label and _num(top_v) / total >= float(cfg["votes_disagree_share"]):
                    ev.append("votes_disagree")
        rst = int(_num(tr.get("refresh_streak"), 0))
        rtile = str(tr.get("refresh_tile") or "")
        if rst >= 2 and rtile and rtile != label:
            ev.append("refresh_disagree")
    rc = row.get("reid_candidates") or []
    if rc and bool(cfg.get("reid_evidence_enabled", True)) and int(_num(row.get("hits"), 0)) > 0:
        top = rc[0] if isinstance(rc[0], Mapping) else {}
        if (str(top.get("tile") or "") and str(top.get("tile")) != str(row.get("tile") or "")
                and _num(top.get("share")) >= float(cfg["reid_disagree_share"])):
            tr_ok = isinstance(tr, Mapping) and _num(tr.get("reid_hits"), 0) >= float(cfg["reid_min_hits"])
            if tr_ok or str(row.get("source") or "") in ("reid", "strong_refresh"):
                ev.append("reid_disagree")
    if streak_cnt >= int(cfg["min_det_streak"]):
        ev.append("det_streak")
    return ev


def ml_r12_plan(rows: Sequence[Mapping[str, Any]], dets: Sequence[Mapping[str, Any]],
                t: float, *, cfg: Optional[Mapping[str, Any]] = None,
                state: Optional[dict] = None,
                tracks: Optional[Mapping[int, Mapping[str, Any]]] = None) -> list[dict]:
    """纯函数规划器：输入该帧的账本行 + 本帧检测 + 轨迹快照（可选），输出释放/替换决策。

    rows：`memory.history_rows()` 级别的行字典（含 tile/box/conflict/reid_candidates/hits/...）
    dets：本帧进入 update 的检测行（det 侧 tile/conf 在 cls 剥离后仍可见）
    tracks：{track_id: 快照 dict}（votes/refresh_*/reid_hits 等轨迹态；缺省则票池证据缺席）
    state：跨帧状态 {"streak": {(tid,tile): n}, "released": set, "handled": set, "last_t": None}
    返回：决策列表 [{t, old_tid, new_tile, mode("row"/"det"), evidence, seq, first_t, box, zone}]
    """
    c = dict(DEFAULT_CONFIG)
    if cfg:
        c.update({k: v for k, v in cfg.items() if k in c})
    st = state if isinstance(state, dict) else new_state()
    t = float(t)
    st["last_t"] = t
    tr_map = dict(tracks or {})
    rows = list(rows or ())
    dets = list(dets or ())

    # 1) 更新“本帧同槽异名检测”连续计数（只依赖当前及过去帧：因果）
    by_tid = {}
    for r in rows:
        tid = r.get("track_id")
        if isinstance(tid, int):
            by_tid[tid] = r
    hits_now: set = set()
    for tid, row in by_tid.items():
        rc = row.get("box")
        tile_old = str(row.get("tile") or "")
        if not tile_old or tile_old == "?":
            continue
        for d in dets:
            name = str(d.get("tile") or "")
            if not name or name == tile_old:
                continue
            if _num(d.get("conf")) < float(c["min_det_conf"]):
                continue
            if slot_match(rc, d.get("box"), c) is None:
                continue
            hits_now.add((tid, name))
    sk: dict = st["streak"]
    for key in list(sk.keys()):
        if key not in hits_now:
            sk.pop(key, None)
    for key in hits_now:
        sk[key] = sk.get(key, 0) + 1

    # 2) 逐旧行收集反证并择优
    cands: list[dict] = []
    for r in rows:
        tid = r.get("track_id")
        if not isinstance(tid, int) or tid in st["released"] or tid in st["handled"]:
            continue
        if is_protected_row(r):
            continue
        tr = tr_map.get(tid)
        snap = dict(tr) if isinstance(tr, Mapping) else None
        best_name, best_ev, best_streak = "", [], 0
        names: list[str] = []
        seen = set()
        for d in dets:
            nm = str(d.get("tile") or "")
            if (nm and nm != str(r.get("tile") or "") and nm not in seen
                    and slot_match(r.get("box"), d.get("box"), c) is not None
                    and _num(d.get("conf")) >= float(c["min_det_conf"])):
                seen.add(nm)
                names.append(nm)
        if isinstance(snap, Mapping):
            vs = snap.get("votes") or {}
            if vs:
                total = sum(_num(v) for v in vs.values())
                if total >= float(c["votes_min_total"]):
                    tv = str(max(vs.items(), key=lambda kv: _num(kv[1]))[0])
                    if tv and tv != str(r.get("tile") or "") and tv not in names:
                        names.append(tv)
        for nm in (names or [""]):
            ev = _row_evidence(r, snap, int(sk.get((tid, nm), 0)) if nm else 0, c)
            score = len(ev) + (0.5 if nm and sk.get((tid, nm), 0) >= 2 else 0.0)
            if ev and score > len(best_ev) + (0.5 if best_name and sk.get((tid, best_name), 0) >= 2 else 0.0):
                best_name, best_ev, best_streak = nm, ev, int(sk.get((tid, nm), 0)) if nm else 0
        if not best_ev:
            continue
        cands.append({"row": r, "tid": tid, "new_tile": best_name,
                      "evidence": best_ev, "streak": best_streak})

    # 3) 配对替换对象（row 优先，其次 det 扶正），生成决策
    decisions: list[dict] = []
    budget = int(c["max_per_frame"])
    used_rows: set = set()
    for cd in sorted(cands, key=lambda x: (-len(x["evidence"]), x["tid"])):
        if budget <= 0:
            break
        r = cd["row"]
        old_tile = str(r.get("tile") or "")
        want = cd["new_tile"] or ""
        if not want:
            continue
        strong_ev = bool({"votes_disagree", "reid_disagree", "refresh_disagree"} & set(cd["evidence"])) or (
            "conflict_flag" in cd["evidence"]
            and _num(r.get("hits")) >= float(c["conflict_min_hits"]))
        if bool(c.get("strong_internal_only", True)):
            # 收紧门：det_streak 单独不再解锁；conflict 组合还要求本帧检测高置信
            has_internal = bool({"votes_disagree", "reid_disagree", "refresh_disagree"}
                                & set(cd["evidence"]))
            _dc_now = 0.0
            for d in dets:
                if (str(d.get("tile") or "") == want
                        and slot_match(r.get("box"), d.get("box"), c) is not None):
                    _dc_now = max(_dc_now, _num(d.get("conf")))
            has_conflict_combo = ("conflict_flag" in cd["evidence"]
                                  and _num(r.get("hits")) >= float(c["conflict_min_hits"])
                                  and _dc_now >= float(c["conflict_det_conf"])
                                  and not any(
                                      str(d.get("tile") or "") == str(r.get("tile") or "")
                                      and _num(d.get("conf")) >= float(c["self_agree_min_conf"])
                                      and slot_match(r.get("box"), d.get("box"), c) is not None
                                      for d in dets))
            if not (has_internal or has_conflict_combo):
                continue
        unlocked = strong_ev or cd["streak"] >= int(c["min_det_streak"])
        if not unlocked:
            continue
        need_conf = float(c["strong_min_det_conf"]) if strong_ev else float(c["min_det_conf"])
        # row 模式：已存在异名新行，槽位匹配旧行位置
        pair: Optional[Mapping[str, Any]] = None
        for r2 in rows:
            tid2 = r2.get("track_id")
            if not isinstance(tid2, int) or tid2 == cd["tid"] or tid2 in used_rows:
                continue
            if str(r2.get("tile") or "") != want:
                continue
            if is_protected_row(r2):
                continue
            if _num(r2.get("share"), _num(r2.get("conf"))) < float(c["min_new_share"]):
                continue
            if int(_num(r2.get("hits"))) < int(c["min_new_hits"]):
                continue
            if slot_match(r.get("box"), r2.get("box"), c) is None:
                continue
            if pair is None or int(_num(r2.get("hits"))) > int(_num(pair.get("hits"))):
                pair = r2
        if pair is not None:
            decisions.append({
                "t": t, "old_tid": cd["tid"], "mode": "row", "new_tile": want,
                "new_tid": int(pair["track_id"]), "evidence": list(cd["evidence"]),
                "seq": r.get("seq"), "first_t": r.get("first_t"), "was": old_tile,
            })
            used_rows.add(int(pair["track_id"]))
        else:
            db = None
            det_conf_now = 0.0
            for d in dets:
                if (str(d.get("tile") or "") == want
                        and slot_match(r.get("box"), d.get("box"), c) is not None):
                    if _num(d.get("conf")) >= det_conf_now:
                        db, det_conf_now = list(d.get("box")), _num(d.get("conf"))
            if (cd["streak"] >= int(c["min_det_streak"]) or strong_ev) and db is not None \
                    and det_conf_now >= need_conf:
                decisions.append({
                    "t": t, "old_tid": cd["tid"], "mode": "det", "new_tile": want,
                    "new_tid": None, "evidence": list(cd["evidence"]), "box": db,
                    "seq": r.get("seq"), "first_t": r.get("first_t"), "was": old_tile,
                    "conf": det_conf_now, "streak": cd["streak"],
                })
            else:
                continue
        budget -= 1
        st["handled"].add(cd["tid"])
    return decisions


def new_state() -> dict:
    return {"streak": {}, "released": set(), "handled": set(), "last_t": None}


def apply_decisions(memory: Any, decisions: Sequence[Mapping[str, Any]], t: float,
                   *, cfg: Mapping[str, Any], stats: dict) -> int:
    """把决策应用到 memory（生产参考接线；仅退役/继承，绝不改名既有轨迹 label）。"""
    from .table_memory import ACTIVE, TENTATIVE

    n = 0
    for dec in decisions:
        tid = int(dec["old_tid"])
        tr = memory._tracks.get(tid)
        if tr is None or is_protected_obj(tr):
            continue
        mode = str(dec.get("mode") or "")
        new_tile = str(dec.get("new_tile") or "")
        if not new_tile:
            continue
        # ① 旧身份退役：removed+retracted → _gone（账本两通道均排除 retracted，绝不复活重现）
        try:
            tr.removed = True
            tr.retracted = True
            memory._tracks.pop(tid, None)
            memory._gone.append(tr)
        except Exception:
            continue
        stats["released_total"] += 1
        stats.setdefault("released_events", []).append({
            "t": round(float(t), 3), "old_tid": tid, "mode": mode,
            "new_tile": new_tile, "evidence": list(dec.get("evidence") or ()),
            "was": dec.get("was"), "box": [float(v) for v in (getattr(tr, "box", None) or (0, 0, 0, 0))],
            "hits": int(getattr(tr, "hits", 0)),
        })
        # ② 新身份接手（同帧、原子）
        if mode == "row":
            ntr = memory._tracks.get(int(dec.get("new_tid") or -1))
            if ntr is not None and bool(cfg.get("handover_seq", True)):
                if not (getattr(ntr, "user_fixed", False) or getattr(ntr, "event_frozen", False)
                        or getattr(ntr, "mark_key", None) is not None):
                    if isinstance(dec.get("seq"), int):
                        ntr.seq = int(dec["seq"])
                    if dec.get("first_t") is not None:
                        ntr.first_t = float(dec["first_t"])
                    stats["handovers_row"] += 1
        elif mode == "det":
            box = dec.get("box")
            if not box:
                continue
            d = {"box": [float(v) for v in box], "tile": new_tile,
                 "conf": float(dec.get("conf") or 0.0),
                 "det_tile": new_tile, "det_conf": float(dec.get("conf") or 0.0)}
            try:
                suc = memory._new_track(float(t), d)
            except Exception:
                continue
            suc.label = new_tile
            suc.label_source = "ml_r12"
            suc.votes = {new_tile: max(float(dec.get("conf") or 0.0), 1.0)}
            suc.state = ACTIVE
            suc.confirmed = True
            suc.confirm_t = float(t)
            suc.hits = max(1, int(dec.get("streak") or 1))
            if isinstance(dec.get("seq"), int):
                suc.seq = int(dec["seq"])
            if dec.get("first_t") is not None:
                suc.first_t = float(dec["first_t"])
            if bool(cfg.get("inherit_zone", True)):
                old = tr
                suc.zone = getattr(old, "zone", "") or ""
                suc.zone_source = getattr(old, "zone_source", "") or ""
                suc.zone_uncertain = bool(getattr(old, "zone_uncertain", False))
            memory._tracks[suc.track_id] = suc
            memory._next_id = max(memory._next_id, int(suc.track_id) + 1)
            stats["handovers_det"] += 1
        stats["frames_touched"] = stats.get("frames_touched", 0)
        n += 1
    return n


def install_ml_r12_release(memory: Any, *, enabled: bool = False,
                           config: Optional[Mapping[str, Any]] = None) -> dict:
    """实例级接线参考（幂等；enabled=False 严格空操作）。

    包装 `memory.update`：每帧 update 之后用**该帧真实输入行**+账本行+轨迹快照做规划并应用。
    统计 dict 关键字段：enabled / installed / released_total / handovers_row / handovers_det /
    released_events(≤500)。
    """
    stats = {"enabled": bool(enabled), "installed": False, "released_total": 0,
             "handovers_row": 0, "handovers_det": 0, "released_events": [],
             "frames_touched": 0}
    if not enabled:
        return stats
    if getattr(memory, STATE_KEY, None) is not None:
        return memory._ml_r12_stats  # type: ignore[attr-defined]

    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update({k: v for k, v in config.items() if k in cfg})
    state = new_state()
    orig_update = memory.update

    def wrapped_update(t, rows=None, motion=None, *a, **kw):
        out = orig_update(t, rows, motion=motion, *a, **kw)
        try:
            tt = float(t)
            prev = state.get("last_t")
            if prev is not None and tt < prev - 0.5:
                state.clear(); state.update(new_state())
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
            dec = ml_r12_plan(hist, list(rows or ()), tt, cfg=cfg, state=state, tracks=snap)
            if dec:
                n = apply_decisions(memory, dec, tt, cfg=cfg, stats=stats)
                stats["frames_touched"] += int(n > 0)
            stats["active_tids"] = sorted(state["released"])[:500]
        except Exception:
            stats["errors"] = int(stats.get("errors", 0)) + 1
        return out

    memory.update = wrapped_update
    memory.__setattr__(STATE_KEY, state)
    memory._ml_r12_stats = stats
    stats["installed"] = True
    stats["config"] = cfg
    return stats
