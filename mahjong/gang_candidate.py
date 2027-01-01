# -*- coding: utf-8 -*-
"""C 线影子探索：杠候选事件证据链（暗杠/加杠/明杠）+ 置信分级 + gang_source + F8 hint 超时降权。

状态（2027-01-01）：**影子式探索，不接生产**。
- 本模块为纯函数，无副作用、无生产调用点；开关 ``MAHJONG_GANG_CANDIDATE_SHADOW`` 默认 "0"，
  登记在 ``mahjong/flags.py``；``MAHJONG_F8_HINT_DECAY_SHADOW`` 默认 "0"。
- 只做「定义 + 离线统计」：不接管轮转锚、不改生产判定、不写 learning 库。

问题背景（派工单 / 现状）：
- 暗杠（4 张扣牌）/ 加杠（碰后补第 4 张）的牌面「不进检测、实时识别不出」；
- 账本侧：真暗杠若被误标 ``ming_gang``，``meld_ledger_rows()`` 按 claim 型副露记 1 笔
  吸收打牌（无 prev 证据时落 1 行 unknown，owner=None）→ 多记 1 行；
- F8：我方弃牌漏检（牌没检出落桌）→ hint 仍按 5s 窗口挂着 → 下家同名牌被锚成「我」。

四块内容 + 影子生成器：
1. **间接证据清单** ``EVIDENCE``（强/弱/矛盾三类）+ 置信分级 ``grade_gang_evidence``
   （A/B/C，A 级精确率判据 ≥95% 才议接管，``A_TIER_PRECISION_GATE``）；
2. **``gang_source`` 证据链** ``gang_source_of`` + ``gang_ledger_effect``：把「4 张明牌」拆成
   claimed_discard / hand_self_drawn / peng_upgrade / duplicate_of_peng / unknown_no_discard_evidence，
   给 DD 账本多记问题一个可落地的判别字段；
3. **他家暗杠牌名未知显式建模**：``unknown_posterior()`` → ``posterior={}``（空分布 = 未知，
   不许猜牌名），候选事件 dict 字段与 Qwen 1710 影子 ``CandidateEvent`` 对齐
   （ceid/t_first/t_last/kind/posterior/evidence/status/track_id/seq/box/anchor_oid/source/
   confirmed_names/closed_reason/hand_provenance），不改 ``event_shadow.py``；
4. **F8 hint 超时降权（影子侧）**：``hint_timeout_weight(age_s)`` 给出随时间衰减的锚权重，
   供影子层消费；不接生产 ``_hand_hint``；
5. **A 级候选生成器（影子接线）**：``GangCandidateGenerator`` / ``run_shadow`` 从帧流
   （t / hand / rows）与账本流（melds / claimed / slots）生成候选事件；``MAHJONG_GANG_CANDIDATE_SHADOW``
   默认 "0"（关时 ``run_shadow`` 直接返回空、不消费帧）；生产链路零调用点、不接管轮转锚。
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from typing import Any, Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# 1. 证据清单与置信分级
# ---------------------------------------------------------------------------

# 每条证据分三类：strong（可支撑 A/B）/ weak（只能到 C）/ contradiction（矛盾证据→降级/否决）
EVIDENCE: dict[str, dict[str, str]] = {
    # ---- 强证据 ----
    "hand_same_tile_drop4": {
        "tier": "strong",
        "desc": "本家手牌多重集一次少 4 张同名牌（无对应新弃牌行）→ 暗杠（仅限本家，手牌可见）",
    },
    "meld_zone_group4": {
        "tier": "strong",
        "desc": "某副露带出现同带同牌 4 张（框去重后）→ 4 张明牌组（明杠/加杠 的可见面）",
    },
    "peng_upgrade_3to4": {
        "tier": "strong",
        "desc": "同玩家同牌已有 3 张组（碰），本次变为 4 张 → 加杠/补杠",
    },
    "claimed_discard_evidence": {
        "tier": "strong",
        "desc": "4 张组存在被拿走的同牌弃牌证据（from_track_id 非空或 claimed 列表命中）→ 真明杠",
    },
    # ---- 弱证据 ----
    "hand_total_drop_ge3": {
        "tier": "weak",
        "desc": "本家手牌张数单步掉 ≥3（含识别抖动噪声）→ 只能作弱旁证",
    },
    "turn_skip": {
        "tier": "weak",
        "desc": "出牌轮转跳位 / 摸牌节奏异常（杠后补牌再打，弱）",
    },
    "same_player_double_discard": {
        "tier": "weak",
        "desc": "同一玩家连续两次打牌（杠后补牌连打，弱）",
    },
    "track_first_t_span_small": {
        "tier": "weak",
        "desc": "同组 4 条同牌 track 首现时刻跨度 ≤0.5s（同刻出现，支持真杠）",
    },
    # ---- 矛盾证据（出现即不能给 A/B）----
    "same_time_peng_duplicate": {
        "tier": "contradiction",
        "desc": "同一时刻同玩家同牌另有 peng 记录（重复副露/双记账）→ 降级 C",
    },
    "track_first_t_span_large": {
        "tier": "contradiction",
        "desc": "同组 4 条同牌 track 首现时刻跨度 >2s（跨时间拼接的 4 张）→ 降级 C",
    },
}

STRONG_EVIDENCE = tuple(k for k, v in EVIDENCE.items() if v["tier"] == "strong")
WEAK_EVIDENCE = tuple(k for k, v in EVIDENCE.items() if v["tier"] == "weak")
CONTRADICTION_EVIDENCE = tuple(k for k, v in EVIDENCE.items() if v["tier"] == "contradiction")

# A 级「议接管」的精确率门槛：A 级候选在 GT 上的精确率必须 ≥95% 才讨论接管。
# 本轮（2027-01-01）只定义判据与离线统计，**不接管**。
A_TIER_PRECISION_GATE = 0.95

TIER_A, TIER_B, TIER_C = "A", "B", "C"

# 组 4 张 track 的「同刻」判定阈值（秒）：跨度 ≤0.5s 记同刻；>2s 记跨时间拼接。
TRACK_SPAN_SAME_T = 0.5
TRACK_SPAN_LARGE_T = 2.0


def grade_gang_evidence(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """把一份证据映射（{证据码: bool/真值}）分成 A/B/C 三级。

    规则（与 ``docs`` 交付文档一致）：
    - 出现任一 ``contradiction`` 证据 → **C**（只记录，不可接管）
    - ≥2 条 ``strong`` → **A**
    - 1 条 ``strong`` → **B**
    - 只有 ``weak`` → **C**
    - 什么都没有 → 返回空 tier（不是候选）

    返回 ``{"tier": "A"/"B"/"C"/"", "strong": [...], "weak": [...], "contradiction": [...], "reason": "..."}``。
    """
    ev = dict(evidence or {})
    strong = [c for c in STRONG_EVIDENCE if ev.get(c)]
    weak = [c for c in WEAK_EVIDENCE if ev.get(c)]
    contra = [c for c in CONTRADICTION_EVIDENCE if ev.get(c)]
    if contra:
        return {"tier": TIER_C, "strong": strong, "weak": weak, "contradiction": contra,
                "reason": "contradiction:" + ",".join(contra)}
    if len(strong) >= 2:
        return {"tier": TIER_A, "strong": strong, "weak": weak, "contradiction": [],
                "reason": f"strong>=2:{','.join(strong)}"}
    if len(strong) == 1:
        return {"tier": TIER_B, "strong": strong, "weak": weak, "contradiction": [],
                "reason": f"strong==1:{strong[0]}"}
    if weak:
        return {"tier": TIER_C, "strong": [], "weak": weak, "contradiction": [],
                "reason": f"weak_only:{','.join(weak)}"}
    return {"tier": "", "strong": [], "weak": [], "contradiction": [], "reason": "no_evidence"}


def a_tier_precision_gate(n_a: int, n_a_true: int) -> dict[str, Any]:
    """A 级精确率判据：``n_a_true / n_a >= A_TIER_PRECISION_GATE`` 才「议接管」。

    ``n_a == 0`` 时返回 ``{"precision": None, "pass": False, "note": "no_samples"}``
    —— 0 样本不得视为通过。
    """
    if n_a <= 0:
        return {"precision": None, "pass": False, "n_a": int(n_a), "n_a_true": int(n_a_true),
                "note": "no_samples"}
    prec = float(n_a_true) / float(n_a)
    return {"precision": round(prec, 4), "pass": prec >= A_TIER_PRECISION_GATE,
            "n_a": int(n_a), "n_a_true": int(n_a_true),
            "gate": A_TIER_PRECISION_GATE, "note": "gate_defined_not_taken_over"}


# ---------------------------------------------------------------------------
# 2. gang_source 证据链（给 DD 账本「多记 1 行 unknown」用）
# ---------------------------------------------------------------------------

GANG_SOURCE_VALUES = (
    "claimed_discard",            # 有被拿走的同牌弃牌证据 → 真明杠，记 1 笔打牌
    "hand_self_drawn",            # 本家手牌同牌一次 -4 → 暗杠（我），0 笔打牌
    "peng_upgrade",               # 已有同牌碰 → 3→4 加杠，0 笔打牌
    "duplicate_of_peng",          # 同刻同玩家同牌另有 peng 记录 → 重复副露，去重，0 笔打牌
    "unknown_no_discard_evidence",  # 4 张明牌、无任何弃牌证据 → 来源未知（DD 现标注），0 笔打牌
)


def gang_source_of(
    meld: Mapping[str, Any],
    *,
    claimed_tiles: Sequence[str] = (),
    has_prior_peng_same_tile: bool = False,
    same_time_peng_duplicate: bool = False,
    hand_same_tile_drop4: bool = False,
) -> str:
    """把一条 4 张的副露记录分到 ``GANG_SOURCE_VALUES`` 之一（判定顺序从硬到软）。

    顺序：
    1) 同刻同玩家同牌另有 peng 记录 → ``duplicate_of_peng``（重复副露，先于其它）；
    2) ``from_track_id`` 非空 或 meld 牌名在 claimed 弃牌牌名表里 → ``claimed_discard``；
    3) ``hand_same_tile_drop4`` → ``hand_self_drawn``；
    4) ``has_prior_peng_same_tile`` → ``peng_upgrade``；
    5) 其它 → ``unknown_no_discard_evidence``。
    """
    if same_time_peng_duplicate:
        return "duplicate_of_peng"
    tile = str(meld.get("tile") or "")
    if meld.get("from_track_id") is not None or (tile and tile in set(map(str, claimed_tiles))):
        return "claimed_discard"
    if hand_same_tile_drop4:
        return "hand_self_drawn"
    if has_prior_peng_same_tile:
        return "peng_upgrade"
    return "unknown_no_discard_evidence"


def gang_ledger_effect(gang_source: str) -> dict[str, Any]:
    """``gang_source`` → 账本影响（供 DD 的 ``meld_ledger_rows()`` 消费）。

    - 只有 ``claimed_discard`` 是真明杠（claim 型副露）→ ``discard_kept=True``，记 1 笔打牌；
    - 其它 4 个来源一律 ``discard_kept=False``（0 笔打牌），原因码 ``gang_source:<name>``。
    这直接把「真暗杠被误标 ming_gang 多记 1 行 unknown」的账收回来（0 笔）。
    """
    src = str(gang_source or "")
    if src not in GANG_SOURCE_VALUES:
        return {"discard_kept": False, "rows": 0, "reason_code": f"invalid_gang_source:{src}"}
    if src == "claimed_discard":
        return {"discard_kept": True, "rows": 1, "reason_code": ""}
    return {"discard_kept": False, "rows": 0, "reason_code": f"gang_source:{src}"}


# ---------------------------------------------------------------------------
# 3. 他家暗杠牌名未知：显式未知 + 对齐 Qwen 影子 CandidateEvent 字段
# ---------------------------------------------------------------------------

# 与 mahjong/event_shadow.py::CandidateEvent 同名同序的字段（只对齐字段，不改 event_shadow.py）
CANDIDATE_EVENT_FIELDS = (
    "ceid", "t_first", "t_last", "kind", "posterior", "evidence", "status",
    "track_id", "seq", "box", "anchor_oid", "source", "confirmed_names",
    "closed_reason", "hand_provenance", "obs_frames", "anchor_source",
    "anchor_age_s", "anchor_weight",   # Qwen v2-F8（1810）：消费时 hint age 与 F8 降权权重
)


def unknown_posterior() -> dict[str, float]:
    """他家暗杠牌名未知时的显式后验：**空分布**（不编造任何牌名）。

    约定：``posterior == {}`` 即「牌名未知」；消费方不得用剩余牌池猜名字回填。
    """
    return {}


def is_unknown_posterior(posterior: Optional[Mapping[str, Any]]) -> bool:
    return not bool(posterior)


def make_gang_candidate_event(
    *,
    ceid: int,
    t_first: float,
    t_last: float,
    posterior: Optional[Mapping[str, float]] = None,
    evidence: Optional[Sequence[int]] = None,
    status: str = "open",
    track_id: Optional[int] = None,
    seq: Optional[int] = None,
    box: Optional[Sequence[float]] = None,
    anchor_oid: Optional[int] = None,
    source: str = "gang_shadow",
    confirmed_names: int = 0,
    closed_reason: str = "",
    hand_provenance: bool = False,
    gang_kind: str = "an_gang",          # an_gang / bu_gang / ming_gang_unknown_source
    gang_tier: str = "",
    evidence_codes: Sequence[str] = (),
    obs_frames: int = 0,
    anchor_source: str = "",
    anchor_age_s: float = -1.0,
    anchor_weight: float = 0.0,
) -> dict[str, Any]:
    """构造一条与 Qwen ``CandidateEvent`` 字段对齐的杠候选事件。

    - ``posterior={}``（缺省）表示牌名未知（他家暗杠不编造牌名），``confirmed_names=0``；
    - 扩展字段以 ``gang_*`` / ``evidence_codes`` 命名，不改 event_shadow 的字段集合；
    - ``anchor_age_s``/``anchor_weight`` 对齐 Qwen v2-F8（未消费时 -1.0 / 0.0）。
    """
    post = dict(posterior) if posterior else unknown_posterior()
    ev = {
        "ceid": int(ceid),
        "t_first": round(float(t_first), 3),
        "t_last": round(float(t_last), 3),
        "kind": "meld_claim",
        "posterior": post,
        "evidence": list(evidence or []),
        "status": str(status),
        "track_id": track_id,
        "seq": seq,
        "box": list(box) if box is not None else None,
        "anchor_oid": anchor_oid,
        "source": str(source),
        "confirmed_names": int(confirmed_names),
        "closed_reason": str(closed_reason),
        "hand_provenance": bool(hand_provenance),
        "obs_frames": int(obs_frames),
        "anchor_source": str(anchor_source),
        "anchor_age_s": float(anchor_age_s),
        "anchor_weight": float(anchor_weight),
        # ---- 杠专用扩展字段（只增不改）----
        "gang_kind": str(gang_kind),
        "gang_tier": str(gang_tier),
        "evidence_codes": [str(x) for x in (evidence_codes or ())],
        "tile_unknown": is_unknown_posterior(post),
    }
    return ev


# ---------------------------------------------------------------------------
# 4. F8 diagnostics：漏检场景下 hint 无对应 discard 候选 → 超时降权（影子侧）
# ---------------------------------------------------------------------------

# hint 出生后 full_until 秒内保持满权 1.0；之后线性衰减，到 zero_at 秒降为 0（不再能锚别人）。
F8_HINT_FULL_UNTIL_S = 0.8
F8_HINT_ZERO_AT_S = 3.0


def hint_timeout_weight(
    age_s: float,
    *,
    full_until_s: float = F8_HINT_FULL_UNTIL_S,
    zero_at_s: float = F8_HINT_ZERO_AT_S,
) -> float:
    """F8 影子侧的超时降权系数：``age_s = t - hint_t``。

    - ``age_s <= full_until_s`` → 1.0
    - ``full_until_s < age_s < zero_at_s`` → 线性衰减 ``(zero_at_s - age_s)/(zero_at_s - full_until_s)``
    - ``age_s >= zero_at_s`` → 0.0（hint 不再可消费/不可当锚）
    负 age（时间穿越）按 0 处理（不允许未来 hint）。
    """
    try:
        a = float(age_s)
    except (TypeError, ValueError):
        return 0.0
    if a < 0.0:
        return 0.0
    fu = float(full_until_s)
    za = float(zero_at_s)
    if za <= fu:
        return 1.0 if a <= fu else 0.0
    if a <= fu:
        return 1.0
    if a >= za:
        return 0.0
    return round((za - a) / (za - fu), 6)


def hint_should_anchor(age_s: float, *, weight_floor: float = 0.3) -> bool:
    """F8 影子侧：hint 是否仍可作为锚（权重 ≥ floor）。低于 threshold 只留诊断，不锚。"""
    return hint_timeout_weight(age_s) >= float(weight_floor)


# ---------------------------------------------------------------------------
# 5. 影子候选生成器：帧流 / 账本流 → 杠候选事件（只读，零生产调用点）
# ---------------------------------------------------------------------------

GANG_KINDS = ("an_gang", "bu_gang", "ming_gang", "ming_gang_unknown_source")
SHADOW_FLAG = "MAHJONG_GANG_CANDIDATE_SHADOW"
_FALSE_TOKENS = ("0", "false", "off", "no", "")

# 账本 meld 联调默认时间容差（与生成器 peng_same_time_tol_s 一致）
LEDGER_PENG_TOL_S = 1.0


def same_time_peng_duplicate(
    meld: Mapping[str, Any], melds: Sequence[Mapping[str, Any]], *, tol_s: float = LEDGER_PENG_TOL_S
) -> bool:
    """账本联调：同刻（|Δt| ≤ tol_s）同玩家同牌另有 peng 记录 → True（重复副露/双记账）。"""
    t = float(meld.get("t") or 0.0)
    player = str(meld.get("player") or "")
    tile = str(meld.get("tile") or "")
    if not tile:
        return False
    for o in melds or ():
        if o is meld or not isinstance(o, Mapping):
            continue
        if str(o.get("action") or "") != "peng":
            continue
        if str(o.get("player") or "") != player or str(o.get("tile") or "") != tile:
            continue
        if abs(float(o.get("t") or 0.0) - t) <= float(tol_s):
            return True
    return False


def prior_peng_same_tile(
    meld: Mapping[str, Any], melds: Sequence[Mapping[str, Any]], *, tol_s: float = LEDGER_PENG_TOL_S
) -> bool:
    """账本联调：同玩家同牌在更早时刻（t' < t - tol_s）已有 peng → True（碰后加杠）。"""
    t = float(meld.get("t") or 0.0)
    player = str(meld.get("player") or "")
    tile = str(meld.get("tile") or "")
    if not tile:
        return False
    for o in melds or ():
        if o is meld or not isinstance(o, Mapping):
            continue
        if str(o.get("action") or "") != "peng":
            continue
        if str(o.get("player") or "") != player or str(o.get("tile") or "") != tile:
            continue
        if float(o.get("t") or 0.0) < t - float(tol_s):
            return True
    return False


def track_first_t_span(
    track_ids: Sequence[Any], slots: Optional[Mapping[str, Any]]
) -> Optional[float]:
    """从账本 slots 取这组 track 的 first_t 跨度（≥2 个有效 first_t 才返回，否则 None）。"""
    if not slots:
        return None
    fts: list[float] = []
    for tid in track_ids or ():
        sl = slots.get(str(tid)) if isinstance(slots, Mapping) else None
        if isinstance(sl, Mapping) and sl.get("first_t") is not None:
            try:
                fts.append(float(sl["first_t"]))
            except (TypeError, ValueError):
                pass
    if len(fts) < 2:
        return None
    return max(fts) - min(fts)


def gang_source_for_ledger_meld(
    meld: Mapping[str, Any],
    melds: Sequence[Mapping[str, Any]] = (),
    *,
    slots: Optional[Mapping[str, Any]] = None,
    claimed_tiles: Sequence[str] = (),
    hand_same_tile_drop4: bool = False,
    tol_s: float = LEDGER_PENG_TOL_S,
) -> dict[str, Any]:
    """DD 账本联调「全证据」一次调用入口（纯函数，只读）。

    返回 ``{"gang_source", "gang_ledger_effect", "evidence", "evidence_codes", "tier"}``；
    与 ``gang_source_of`` 的差别：自动判定 same_time_peng_duplicate / prior_peng /
    claimed_discard（from_track_id 或 claimed_tiles 命中）/ track span（弱/矛盾）。
    """
    evidence: dict[str, Any] = {}
    if same_time_peng_duplicate(meld, melds, tol_s=tol_s):
        evidence["same_time_peng_duplicate"] = True
    prior_peng = prior_peng_same_tile(meld, melds, tol_s=tol_s)
    if prior_peng:
        evidence["peng_upgrade_3to4"] = True
    tile = str(meld.get("tile") or "")
    claimed_hit = bool(tile) and tile in set(map(str, claimed_tiles or ()))
    if meld.get("from_track_id") is not None or claimed_hit:
        evidence["claimed_discard_evidence"] = True
    if hand_same_tile_drop4:
        evidence["hand_same_tile_drop4"] = True
    span = track_first_t_span(meld.get("track_ids") or (), slots)
    if span is not None:
        if span <= TRACK_SPAN_SAME_T:
            evidence["track_first_t_span_small"] = True
        elif span > TRACK_SPAN_LARGE_T:
            evidence["track_first_t_span_large"] = True
    src = gang_source_of(
        meld,
        claimed_tiles=claimed_tiles,
        has_prior_peng_same_tile=prior_peng,
        same_time_peng_duplicate=bool(evidence.get("same_time_peng_duplicate")),
        hand_same_tile_drop4=hand_same_tile_drop4,
    )
    grade = grade_gang_evidence(evidence)
    return {
        "gang_source": src,
        "gang_ledger_effect": gang_ledger_effect(src),
        "evidence": {k: bool(v) for k, v in sorted(evidence.items()) if v},
        "evidence_codes": _evidence_codes(evidence),
        "tier": str(grade["tier"]),
    }


def shadow_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    """开关 ``MAHJONG_GANG_CANDIDATE_SHADOW``（默认 "0"）是否开启。

    读取语义与 ``mahjong.flags.env_flag`` 一致（``"0"/"false"/"off"/"no"/""`` 为关）。
    生产链路无任何调用点；只有离线统计脚本 / 影子采集入口会问这个开关。
    """
    e = os.environ if env is None else env
    return str(e.get(SHADOW_FLAG, "0")).strip().lower() not in _FALSE_TOKENS


def _meld_zone_of_box(box: Sequence[float], w: int, h: int) -> str:
    """像素框中心落在哪家的副露带（复用 table_regions；不可用时保守返回 ""）。"""
    try:
        from .table_regions import meld_zone_of_box
        return meld_zone_of_box(box, w, h)
    except Exception:
        return ""


def _tile_distance_px(a: Sequence[float], b: Sequence[float]) -> float:
    """两框中心距（以“一张牌”为单位）；与 tm_geometry.tile_distance 同义，带纯 python 兜底。"""
    try:
        from .tm_geometry import tile_distance
        return float(tile_distance(a, b))
    except Exception:
        ax, ay = (float(a[0]) + float(a[2])) / 2.0, (float(a[1]) + float(a[3])) / 2.0
        bx, by = (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0
        aw, ah = max(1e-6, float(a[2]) - float(a[0])), max(1e-6, float(a[3]) - float(a[1]))
        bw, bh = max(1e-6, float(b[2]) - float(b[0])), max(1e-6, float(b[3]) - float(b[1]))
        return max(abs(ax - bx) / max(aw, bw), abs(ay - by) / max(ah, bh))


def _hand_counter(hand_tiles: Optional[Sequence[str]]) -> Optional[Counter]:
    """手牌列表 → 多重集 Counter；``None`` 表示本帧没有手牌观测（不更新基线）。"""
    if hand_tiles is None:
        return None
    return Counter(str(x) for x in hand_tiles if str(x or "").strip())


def _evidence_codes(evidence: Mapping[str, Any]) -> list[str]:
    """按 EVIDENCE 声明顺序返回触发的证据码（确定性顺序，便于哈希比对）。"""
    return [c for c in EVIDENCE if evidence.get(c)]


class GangCandidateGenerator:
    """杠候选影子生成器：吃「帧流」（t / hand / rows）与「账本流」（melds/claimed/slots）。

    - 纯内存、无副作用：不写库、不改 TableMemory、不接管轮转锚；生产链路零调用点。
    - 触发（strong 证据）：
      * ``hand_same_tile_drop4``：本家手牌多重集单步少 ≥4 张同名牌 → 暗杠候选；
      * ``meld_zone_group4``：副露带同带同牌框去重后 ≥4 张 → 4 张明牌组候选；
      * ``peng_upgrade_3to4``：同组先见过 3 张（碰）后变 4 张 / 账本先有碰再杠 → 加杠候选；
      * ``claimed_discard_evidence``：账本 meld 有 from_track_id 或 claimed 牌名命中 → 明杠；
      * 仅弱证据（``hand_total_drop_ge3`` 等）也会产候选，但分级只到 C（记录不接管）。
    - 矛盾证据（``same_time_peng_duplicate`` / ``track_first_t_span_large``）→ C。
    - 他家暗杠牌名未知：``posterior={}``、``tile_unknown=True``，不编造牌名。
    - 与 Qwen ``CandidateEvent`` 字段同名同序（``make_gang_candidate_event``），另加
      ``gang_kind / gang_tier / gang_source / evidence_codes / evidence_map / tile_unknown``。
    - 确定性：同输入两遍 → 候选列表与 sha256 完全相等。
    """

    def __init__(
        self,
        *,
        table_w: int = 1920,
        table_h: int = 1080,
        self_player: str = "我",
        box_dedup_dist: float = 0.5,
        group_gap_s: float = 5.0,
        hand_min_size: int = 1,
        hand_drop_same: int = 4,
        hand_drop_total_weak: int = 3,
        hand_drop_cooldown_s: float = 10.0,
        peng_same_time_tol_s: float = 1.0,
        ledger_link_window_s: float = 5.0,
    ) -> None:
        self.table_w = int(table_w)
        self.table_h = int(table_h)
        self.self_player = str(self_player)
        self.box_dedup_dist = float(box_dedup_dist)
        self.group_gap_s = float(group_gap_s)
        self.hand_min_size = int(hand_min_size)
        self.hand_drop_same = int(hand_drop_same)
        self.hand_drop_total_weak = int(hand_drop_total_weak)
        self.hand_drop_cooldown_s = float(hand_drop_cooldown_s)
        self.peng_same_time_tol_s = float(peng_same_time_tol_s)
        self.ledger_link_window_s = float(ledger_link_window_s)

        self._ceid = 0
        self._candidates: list[dict[str, Any]] = []
        self._by_ceid: dict[int, dict[str, Any]] = {}
        self._prev_hand: Optional[Counter] = None
        self._groups: dict[tuple[str, str], dict[str, Any]] = {}
        self._last_hand_drop: dict[str, float] = {}
        self._hand_drops: list[tuple[float, str]] = []
        self._ledger_marks: set[tuple[Any, ...]] = set()
        self._n_frames = 0
        self._n_ledger_melds = 0

    # ---- 候选构造 ---------------------------------------------------------
    def _new_candidate(
        self,
        *,
        t: float,
        t_first: Optional[float],
        evidence: Mapping[str, Any],
        tile: str,
        gang_kind: str,
        posterior: Optional[Mapping[str, float]],
        confirmed_names: int,
        source: str,
        hand_provenance: bool,
        gang_source: str,
        box: Optional[Sequence[float]] = None,
        track_id: Optional[int] = None,
        seq: Optional[int] = None,
    ) -> dict[str, Any]:
        self._ceid += 1
        grade = grade_gang_evidence(evidence)
        ev = make_gang_candidate_event(
            ceid=self._ceid,
            t_first=float(t_first if t_first is not None else t),
            t_last=float(t),
            posterior=posterior,
            evidence=[],
            status="open",
            track_id=track_id,
            seq=seq,
            box=box,
            anchor_oid=None,
            source=source,
            confirmed_names=int(confirmed_names),
            closed_reason="",
            hand_provenance=bool(hand_provenance),
            gang_kind=str(gang_kind),
            gang_tier=str(grade["tier"]),
            evidence_codes=_evidence_codes(evidence),
            obs_frames=1,
            anchor_source="",
        )
        # 证据明细/分级/来源 挂在扩展字段（不改 CandidateEvent 既有字段集合）
        ev["evidence_map"] = {k: bool(v) for k, v in sorted(evidence.items()) if v}
        ev["grade_reason"] = str(grade["reason"])
        ev["grade_strong"] = list(grade["strong"])
        ev["grade_weak"] = list(grade["weak"])
        ev["grade_contradiction"] = list(grade["contradiction"])
        ev["gang_source"] = str(gang_source)
        ev["tile_hint"] = str(tile or "")
        ev["ledger_merged"] = False
        self._candidates.append(ev)
        self._by_ceid[int(ev["ceid"])] = ev
        return ev

    # ---- 帧流 -------------------------------------------------------------
    def observe_frame(
        self,
        t: float,
        *,
        hand_tiles: Optional[Sequence[str]] = None,
        rows: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> list[dict[str, Any]]:
        """喂一帧（t + 手牌多重集 + 桌面检测行），返回本帧新产生的候选。"""
        t = float(t)
        self._n_frames += 1
        out: list[dict[str, Any]] = []

        # ---- (1) 本家手牌多重集差分 ----
        hand = _hand_counter(hand_tiles)
        if hand is not None and len(hand) >= self.hand_min_size:
            prev = self._prev_hand
            if prev is not None and len(prev) >= self.hand_min_size:
                removed = prev - hand
                drop_total = int(sum(removed.values()))
                tile4 = sorted(tile for tile, c in removed.items() if c >= self.hand_drop_same)
                if tile4:
                    for tile in tile4:
                        last = self._last_hand_drop.get(tile)
                        if last is not None and (t - last) < self.hand_drop_cooldown_s:
                            continue
                        self._last_hand_drop[tile] = t
                        self._hand_drops.append((t, tile))
                        evidence: dict[str, Any] = {"hand_same_tile_drop4": True}
                        if drop_total >= self.hand_drop_total_weak:
                            evidence["hand_total_drop_ge3"] = True
                        out.append(self._new_candidate(
                            t=t, t_first=t, evidence=evidence, tile=tile,
                            gang_kind="an_gang", posterior={tile: 1.0},
                            confirmed_names=1, source="hand_multiset",
                            hand_provenance=True,
                            gang_source=gang_source_of({"tile": tile}, hand_same_tile_drop4=True),
                        ))
                elif drop_total >= self.hand_drop_total_weak:
                    out.append(self._new_candidate(
                        t=t, t_first=t, evidence={"hand_total_drop_ge3": True}, tile="",
                        gang_kind="an_gang", posterior=unknown_posterior(),
                        confirmed_names=0, source="hand_multiset",
                        hand_provenance=True,
                        gang_source=gang_source_of({"tile": ""}),
                    ))
            self._prev_hand = hand
        # hand_tiles is None 或空列表（识别抖空）：保留 prev 基线，避免把整副手牌消失误判为 -4

        # ---- (2) 副露带同牌分组（框去重）----
        frame_groups: dict[tuple[str, str], list[Sequence[float]]] = {}
        frame_first_t: dict[tuple[str, str], list[float]] = {}
        for r in rows or ():
            if not isinstance(r, Mapping):
                continue
            tile = str(r.get("tile") or "")
            box = r.get("box")
            if not tile or not box or len(box) < 4:
                continue
            zone = _meld_zone_of_box(box, self.table_w, self.table_h)
            if not zone:
                continue
            key = (zone, tile)
            uniq = frame_groups.setdefault(key, [])
            if all(_tile_distance_px(box, u) > self.box_dedup_dist for u in uniq):
                uniq.append(box)
            if r.get("first_t") is not None:
                try:
                    frame_first_t.setdefault(key, []).append(float(r["first_t"]))
                except (TypeError, ValueError):
                    pass

        # 关闭超时未再出现的组 episode
        for key in list(self._groups.keys()):
            if key not in frame_groups and (t - float(self._groups[key]["last_seen"])) > self.group_gap_s:
                self._groups.pop(key, None)

        for key in sorted(frame_groups.keys()):
            boxes = frame_groups[key]
            n = len(boxes)
            if n < 3:
                continue
            st = self._groups.get(key)
            if st is None:
                st = {"since": t, "last_seen": t, "max_n": n, "had3": (n == 3),
                      "ceid": None, "n_frames": 0}
                self._groups[key] = st
            st["last_seen"] = t
            st["n_frames"] = int(st["n_frames"]) + 1
            if n == 3:
                st["had3"] = True
            st["max_n"] = max(int(st["max_n"]), n)
            if n >= 4 and st["ceid"] is None:
                zone, tile = key
                evidence = {"meld_zone_group4": True}
                if st["had3"]:
                    evidence["peng_upgrade_3to4"] = True
                fts = sorted(frame_first_t.get(key) or [])
                if len(fts) >= 4:
                    span = fts[-1] - fts[0]
                    if span <= TRACK_SPAN_SAME_T:
                        evidence["track_first_t_span_small"] = True
                    elif span > TRACK_SPAN_LARGE_T:
                        evidence["track_first_t_span_large"] = True
                ev = self._new_candidate(
                    t=t, t_first=float(st["since"]), evidence=evidence, tile=tile,
                    gang_kind="bu_gang" if st["had3"] else "ming_gang_unknown_source",
                    posterior={tile: 1.0}, confirmed_names=1,
                    source="meld_zone_group",
                    hand_provenance=False,
                    gang_source=gang_source_of({"tile": tile},
                                               has_prior_peng_same_tile=bool(st["had3"])),
                    box=list(boxes[0]),
                )
                st["ceid"] = int(ev["ceid"])
                out.append(ev)
            elif st["ceid"] is not None:
                ev = self._by_ceid.get(int(st["ceid"]))
                if ev is not None:
                    ev["t_last"] = round(t, 3)
                    ev["obs_frames"] = int(ev.get("obs_frames") or 0) + 1
        return out

    # ---- 账本流 -----------------------------------------------------------
    def observe_ledger(self, ledger: Any) -> list[dict[str, Any]]:
        """喂一份账本（``{"melds", "claimed", "slots"}`` 或 meld 序列），返回新/合并的候选。

        只处理杠类副露（action 含 gang 或 tiles ≥4 张）；其余副露跳过。
        """
        out: list[dict[str, Any]] = []
        if isinstance(ledger, Mapping):
            melds = list(ledger.get("melds") or [])
            claimed = list(ledger.get("claimed") or [])
            slots = ledger.get("slots") or {}
        else:
            melds = list(ledger or [])
            claimed, slots = [], {}
        claimed_tiles = [str(c.get("tile")) for c in claimed
                         if isinstance(c, Mapping) and c.get("tile")]
        claimed_set = set(claimed_tiles)

        by_pt: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
        for m in melds:
            if isinstance(m, Mapping):
                by_pt.setdefault((str(m.get("player") or ""), str(m.get("tile") or "")), []).append(m)

        for m in melds:
            if not isinstance(m, Mapping):
                continue
            action = str(m.get("action") or "")
            tiles = [str(x) for x in (m.get("tiles") or [])]
            tile = str(m.get("tile") or "")
            if "gang" not in action and len(tiles) < 4:
                continue
            self._n_ledger_melds += 1
            t = float(m.get("t") or 0.0)
            player = str(m.get("player") or "")
            mark = (m.get("id"), round(t, 3), player, action, tile, len(tiles))
            if mark in self._ledger_marks:
                continue
            self._ledger_marks.add(mark)

            unknown_tile = (action == "an_gang" and player != self.self_player) or not tile
            others = [x for x in by_pt.get((player, tile), []) if x is not m]
            same_t_peng = any(
                str(x.get("action") or "") == "peng"
                and abs(float(x.get("t") or 0.0) - t) <= self.peng_same_time_tol_s
                for x in others
            )
            prior_peng = any(
                str(x.get("action") or "") == "peng"
                and float(x.get("t") or 0.0) < t - self.peng_same_time_tol_s
                for x in others
            )
            claimed_ev = (not unknown_tile) and (
                m.get("from_track_id") is not None or (bool(tile) and tile in claimed_set)
            )
            hand_drop4 = False
            if player == self.self_player and tile:
                hand_drop4 = any(
                    dt <= t and (t - dt) <= self.ledger_link_window_s and dtil == tile
                    for dt, dtil in self._hand_drops
                )

            evidence: dict[str, Any] = {}
            if same_t_peng:
                evidence["same_time_peng_duplicate"] = True
            if prior_peng:
                evidence["peng_upgrade_3to4"] = True
            if claimed_ev:
                evidence["claimed_discard_evidence"] = True
            if hand_drop4:
                evidence["hand_same_tile_drop4"] = True
            tids = [int(x) for x in (m.get("track_ids") or []) if x is not None]
            fts: list[float] = []
            for tid in tids:
                sl = slots.get(str(tid)) if isinstance(slots, Mapping) else None
                if isinstance(sl, Mapping) and sl.get("first_t") is not None:
                    try:
                        fts.append(float(sl["first_t"]))
                    except (TypeError, ValueError):
                        pass
            if len(fts) >= 2:
                span = max(fts) - min(fts)
                if span <= TRACK_SPAN_SAME_T:
                    evidence["track_first_t_span_small"] = True
                elif span > TRACK_SPAN_LARGE_T:
                    evidence["track_first_t_span_large"] = True

            if action == "an_gang" or hand_drop4:
                gang_kind = "an_gang"
            elif action in ("bu_gang", "jia_gang") or prior_peng:
                gang_kind = "bu_gang"
            elif claimed_ev:
                gang_kind = "ming_gang"
            else:
                gang_kind = "ming_gang_unknown_source"

            if unknown_tile:
                posterior: dict[str, float] = unknown_posterior()
                tile_out = ""
                conf_names = 0
            else:
                posterior = {tile: 1.0}
                tile_out = tile
                conf_names = 1

            src = gang_source_of(
                {"tile": tile_out or tile, "from_track_id": m.get("from_track_id")},
                claimed_tiles=() if unknown_tile else claimed_tiles,
                has_prior_peng_same_tile=prior_peng,
                same_time_peng_duplicate=same_t_peng,
                hand_same_tile_drop4=hand_drop4,
            )

            merged = self._merge_with_frame_candidate(t=t, tile=tile_out or tile, evidence=evidence)
            if merged is not None:
                out.append(merged)
                continue
            out.append(self._new_candidate(
                t=t, t_first=t, evidence=evidence, tile=tile_out,
                gang_kind=gang_kind, posterior=posterior, confirmed_names=conf_names,
                source="ledger_meld", hand_provenance=(player == self.self_player),
                gang_source=src, track_id=(tids[0] if tids else None),
            ))
        return out

    def _merge_with_frame_candidate(
        self, *, t: float, tile: str, evidence: Mapping[str, Any]
    ) -> Optional[dict[str, Any]]:
        """账本杠与同牌近邻帧候选（±5s）合并证据并重分级；返回被合并的候选或 None。"""
        if not tile:
            return None
        best: Optional[dict[str, Any]] = None
        for ev in self._candidates:
            if ev.get("ledger_merged"):
                continue
            if ev.get("source") not in ("meld_zone_group", "hand_multiset"):
                continue
            if tile not in (ev.get("posterior") or {}):
                continue
            dt = abs(t - float(ev.get("t_first") or 0.0))
            if dt > self.ledger_link_window_s:
                continue
            if best is None or dt < abs(t - float(best.get("t_first") or 0.0)):
                best = ev
        if best is None:
            return None
        merged_ev = dict(best.get("evidence_map") or {})
        merged_ev.update({k: bool(v) for k, v in evidence.items() if v})
        grade = grade_gang_evidence(merged_ev)
        best["evidence_map"] = {k: bool(v) for k, v in sorted(merged_ev.items()) if v}
        best["evidence_codes"] = _evidence_codes(merged_ev)
        best["gang_tier"] = str(grade["tier"])
        best["grade_reason"] = str(grade["reason"])
        best["grade_strong"] = list(grade["strong"])
        best["grade_weak"] = list(grade["weak"])
        best["grade_contradiction"] = list(grade["contradiction"])
        best["t_last"] = round(max(float(best.get("t_last") or t), t), 3)
        best["ledger_merged"] = True
        best["gang_source"] = gang_source_of(
            {"tile": tile},
            claimed_tiles=(tile,) if merged_ev.get("claimed_discard_evidence") else (),
            has_prior_peng_same_tile=bool(merged_ev.get("peng_upgrade_3to4")),
            same_time_peng_duplicate=bool(merged_ev.get("same_time_peng_duplicate")),
            hand_same_tile_drop4=bool(merged_ev.get("hand_same_tile_drop4")),
        )
        if merged_ev.get("hand_same_tile_drop4"):
            best["gang_kind"] = "an_gang"
        elif merged_ev.get("peng_upgrade_3to4"):
            best["gang_kind"] = "bu_gang"
        elif merged_ev.get("claimed_discard_evidence"):
            best["gang_kind"] = "ming_gang"
        return best

    # ---- 收尾 / 汇总 ------------------------------------------------------
    def finalize(self, t: Optional[float] = None) -> dict[str, Any]:
        """关闭活跃组 episode，并按分级落候选状态（A/B→settled，C→dropped），返回 dump。"""
        for key in list(self._groups.keys()):
            st = self._groups.pop(key)
            ev = self._by_ceid.get(int(st["ceid"])) if st.get("ceid") else None
            if ev is not None:
                ev["t_last"] = round(float(ev.get("t_last") or st["last_seen"]), 3)
        for ev in self._candidates:
            if ev.get("status") != "open":
                continue
            tier = str(ev.get("gang_tier") or "")
            if tier in (TIER_A, TIER_B):
                ev["status"] = "settled"
                ev["closed_reason"] = ""
            else:
                ev["status"] = "dropped"
                ev["closed_reason"] = str(ev.get("grade_reason") or "grade_c")
        return self.dump()

    def dump(self) -> dict[str, Any]:
        tiers = {TIER_A: 0, TIER_B: 0, TIER_C: 0}
        kinds: dict[str, int] = {}
        sources: dict[str, int] = {}
        codes: dict[str, int] = {}
        for ev in self._candidates:
            tier = str(ev.get("gang_tier") or "")
            if tier in tiers:
                tiers[tier] += 1
            kinds[str(ev.get("gang_kind") or "")] = kinds.get(str(ev.get("gang_kind") or ""), 0) + 1
            sources[str(ev.get("gang_source") or "")] = sources.get(str(ev.get("gang_source") or ""), 0) + 1
            for c in (ev.get("evidence_codes") or []):
                codes[str(c)] = codes.get(str(c), 0) + 1
        blob = json.dumps(self._candidates, ensure_ascii=False, sort_keys=True, default=str)
        return {
            "candidates": list(self._candidates),
            "summary": {
                "n_candidates": len(self._candidates),
                "tiers": dict(tiers),
                "gang_kinds": dict(sorted(kinds.items())),
                "gang_sources": dict(sorted(sources.items())),
                "evidence_counts": dict(sorted(codes.items())),
                "n_frames": self._n_frames,
                "n_ledger_melds": self._n_ledger_melds,
                "tile_unknown": sum(1 for ev in self._candidates if ev.get("tile_unknown")),
            },
            "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
        }


def run_shadow(
    frames: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    ledger: Any = None,
    env: Optional[Mapping[str, str]] = None,
    generator: Optional[GangCandidateGenerator] = None,
    **gen_kw: Any,
) -> dict[str, Any]:
    """影子入口：开关关（默认）时直接返回空结果，**不消费任何帧**（零副作用）。

    开（``MAHJONG_GANG_CANDIDATE_SHADOW=1``）时按序喂帧流（缓存 item：t/hand/rows）与
    账本流，finalize 后返回 dump。生产链路无调用点；只供离线统计与真机影子采集脚本使用。
    """
    if not shadow_enabled(env):
        return {"enabled": False, "candidates": [],
                "summary": {"n_candidates": 0, "tiers": {TIER_A: 0, TIER_B: 0, TIER_C: 0}},
                "sha256": ""}
    gen = generator or GangCandidateGenerator(**gen_kw)
    last_t: Optional[float] = None
    for it in frames or ():
        last_t = float(it.get("t"))
        gen.observe_frame(last_t, hand_tiles=it.get("hand"), rows=it.get("rows"))
    if ledger is not None:
        gen.observe_ledger(ledger)
    dump = gen.finalize(last_t)
    dump["enabled"] = True
    return dump


__all__ = [
    "EVIDENCE", "STRONG_EVIDENCE", "WEAK_EVIDENCE", "CONTRADICTION_EVIDENCE",
    "A_TIER_PRECISION_GATE", "TIER_A", "TIER_B", "TIER_C",
    "TRACK_SPAN_SAME_T", "TRACK_SPAN_LARGE_T",
    "grade_gang_evidence", "a_tier_precision_gate",
    "GANG_SOURCE_VALUES", "gang_source_of", "gang_ledger_effect",
    "CANDIDATE_EVENT_FIELDS", "unknown_posterior", "is_unknown_posterior",
    "make_gang_candidate_event",
    "F8_HINT_FULL_UNTIL_S", "F8_HINT_ZERO_AT_S", "hint_timeout_weight", "hint_should_anchor",
    "GANG_KINDS", "SHADOW_FLAG", "shadow_enabled",
    "LEDGER_PENG_TOL_S", "same_time_peng_duplicate", "prior_peng_same_tile",
    "track_first_t_span", "gang_source_for_ledger_meld",
    "GangCandidateGenerator", "run_shadow",
]
