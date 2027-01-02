# -*- coding: utf-8 -*-
"""事件层 A+D 影子 v2（2027-01-01 派工单：Qwen 第二轮，返工 C1/C3/C4 + 裁决执行）。

与 v1（1710 轮，HEAD 82bae32）的语义变更（大脑验收裁决逐条落实）：
1. **纯 append-only**：LedgerRow 落定后永不改写——claimed_by 改 link-only（claim 只建
   TrackLink，行本体不动；消费视图由 links 派生）；锚迟到也不再回填旧行，改 link 挂回。
2. **改名走 supersede 新行 + 证据门**：已落定行不追改名；同名 track 上出现不同牌名且
   连续 rename_confirm_frames(=3) 帧确认 → 产新 discard 行（supersedes_lid 指旧行）+
   TrackLink rename_supersedes。旧行保留（行级字面口径下两行都在，track 级口径由族归一）。
3. **unknown 行准入门槛**：短命 tentative 不再成行——成 unknown 行需满足任一：
   confirmed_names>0 / obs_frames≥unknown_min_frames / 存活≥deadline_s /
   hand_inferred 且存活≥hand_inferred_min_alive_s。不满足 → 候选显式 dropped
   （dropped_candidates 表审计，非静默——它不是"打牌事件的丢失"，是未成立的检测）。
4. **内源 hint 分源**：影子多重集差分自产锚 = internal；HS hand_hint = external。
   hint 队列带 src，落定与 C1 窄口径只认 external（防自证循环），宽口径 external∪internal。
5. **owner 求解 v2**（OwnerResolution 第五张 append-only 表，行本体不动）：
   轮转顺序全局一致性（逆时针 turn_order 占槽推进）+ hand 锚硬约束（external 锚行 owner=我，
   冲突时以锚重锚并记 contradiction）+ 延迟落定（每次 pass 追加新 resolution，最终视图取
   每 lid 最后一条）。discard 行 owner 不再恒空——消费方 join owner_resolutions。
6. **原因码对齐 DD 枚举表 v1**（outputs/handoff_1610/DD/reason_codes_v1.md）：
   meld 拆两档 meld_no_prev_track（=DD no_prev_evidence）/ meld_prev_owner_unknown
   （=DD from_player_unknown）；discard 行 owner 缺席用 owner_reason="owner_unresolved"
   字段（不占 reason_code，保持"discard 行 reason 空"的既有口径）。
   **multi_change_ambiguous 删除**：v1 修 bug 后差分候选单牌化，不存在"后验分散"形态，
   multi_change 事实记录在 hand_multiset 观测里（multi_change/pair_off 字段），不产码。

结构（五张 append-only 表，无删除、落定行不原地改写）：
Observation / CandidateEvent / LedgerRow / TrackLink / OwnerResolution（+ dropped_candidates 审计表）。

求解器三件事（v1 继承）：multi-change 不丢弃 / hint 队列化（分源）/ 延迟落定两级。
约束求解（轮转全局一致性）本轮以"链式推进+强锚重锚+矛盾显式"实现，完整 CSP 留第三版。

在线只读钩子见 event_shadow_hook.py（开关 MAHJONG_EVENT_LAYER_SHADOW 默认 0，开关 0
生产链路逐字节等价——本模块零生产依赖、不回写任何传入对象）。
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

DEAD_LEDGER_ID_BASE = 10_000_000  # DeadLedger 假 track_id 起点（GEMMA 1510 考古，主线 r28 亲验）
ZONES_DEFAULT = ("我", "下家", "对家", "上家")  # 生产 tm_models.ZONES 同序（影子零生产依赖，内置副本）

# DS R7#1：影子确认视图对齐 DD confirmed 状态机的 2 帧一致门（默认关）。
# DD 侧语义（replay_official.prod_table_memory）：lock_min_hits=2 + quality_weighting
# 清晰度门（tm_labels._quality_factor，min_sharpness=40，模糊帧 q=0 不投票）。
# 影子输入面（EventShadowHook.on_frame 12 字段）不含 sharpness/quality 字段——清晰度门
# 作用在 TableMemory.update 输入侧，tracked_rows 的 confirmed 标志本身即质量门产物
# （模糊帧 confirmed=False 不计数）。故"2 帧一致+清晰度门"在影子侧由
# confirmed_names≥CONFIRM_MIN_HITS 承载：只数通过质量门的确认帧，不重复加门。
CONFIRM_GATE_ENV = "MAHJONG_SHADOW_CONFIRM_GATE"
CONFIRM_MIN_HITS = 2

# Qwen R9（1810 第九轮，大脑裁决 C4 空间口径）：alias 归族的 box 空间一致性门（默认关）。
# 背景：C4 两对 9筒 FAIL 复判证实系不同空间位置的感知错牌名（IoU=0），扩窗归族无效且有害。
# 开=1 时 _find_alias 追加条件：新旧 track 首见 box 的 IoU ≥ ALIAS_IOU_MIN 才归族；
# 任一侧 box 缺失按"不可验证"处理（不归族，显式计数）。阈值 0.55 沿用 meld_guard 去重惯例。
# 默认关=行为与第八轮表逐字节等价（门零评估、零计数差异）。
ALIAS_IOU_GATE_ENV = "MAHJONG_SHADOW_ALIAS_IOU"
ALIAS_IOU_MIN = 0.55

# Qwen R16（1810 第十六轮，大脑派工 K1 吸收时序修复）：unknown 先落定后桌行仍可吸收手锚。
# 背景（outputs/handoff_1810/QWEN/7筒115.03归属考古_v1.md）：手差分候选按 unknown 门槛先落定
# 关闭后，晚到的同名桌行两条既有吸收路径全失效（`_absorb_hand_provenance` 与 `_settle_pass`
# 尾部 absorb 循环只吞 status=="open"），且 internal 0.5 软锚不进 `_owner_pass` 的 fixed 集，
# 行落 gap 被轮转相位填充 → 我打的牌被判给邻座（7筒@115.3 实测判下家）。
# 开=1 时两环同补：①桌 discard 行落定后向窗内（LATE_ABSORB_WINDOW_S）同名
# `hand_inferred_no_track` unknown 行追加 link kind=late_absorb（不删行、不改写行本体、
# 不回填 anchor 字段——v2 link-only 纪律保持）；②`_owner_pass` fixed 集特批收
# 该桌行为 ("我","hand_internal_late",0.5) 软固定点，阻断 gap 轮转。
# 默认关=零 link、零 fixed、零计数差异，表哈希与基线逐字节等价（同 ALIAS_IOU 门型）。
LATE_ABSORB_GATE_ENV = "MAHJONG_SHADOW_LATE_ABSORB"
LATE_ABSORB_WINDOW_S = 4.0   # 与既有 absorb 窗口 4.0s 同源常量



def boxes_iou(b1: Any, b2: Any) -> float | None:
    """两 box [x1,y1,x2,y2] 的 IoU；任一侧缺失/非法返回 None（不可验证）。"""
    try:
        if not b1 or not b2 or len(b1) != 4 or len(b2) != 4:
            return None
        x1, y1, x2, y2 = (float(v) for v in b1)
        x3, y3, x4, y4 = (float(v) for v in b2)
        iw = max(0.0, min(x2, x4) - max(x1, x3))
        ih = max(0.0, min(y2, y4) - max(y1, y3))
        inter = iw * ih
        union = (x2 - x1) * (y2 - y1) + (x4 - x3) * (y4 - y3) - inter
        return inter / union if union > 0 else 0.0
    except (TypeError, ValueError):
        return None

# F8 hint 超时降权（1810 轮接入，裁决=新2 采纳）：与新2 mahjong/gang_candidate.py 同式内置副本，
# 影子保持零跨模块依赖；两库一致性由 tests/test_event_shadow.py 对齐断言守卫。
F8_HINT_FULL_UNTIL_S = 0.8   # age≤0.8s 满权 1.0
F8_HINT_ZERO_AT_S = 3.0      # age≥3.0s 权重 0（不可再锚）
F8_WEIGHT_FLOOR = 0.3        # 权重门：<0.3 不作锚，只留诊断


def hint_timeout_weight(age_s: float, *, full_until_s: float = F8_HINT_FULL_UNTIL_S,
                        zero_at_s: float = F8_HINT_ZERO_AT_S) -> float:
    """F8 降权系数（同式 gang_candidate.hint_timeout_weight）：≤full 1.0；线性衰减；≥zero 0.0；负 age 0.0。"""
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

# 原因码 v2（DD 枚举表 v1 对齐；Qwen 侧独有码注明）
REASON_CODES: dict[str, str] = {
    "expired_unsettled": "候选超过截止仍未满足落定条件，按牌名后验最高项落 unknown 行",
    "no_tile_evidence": "全程没有任何牌名证据（tentative 检测从未确认）",
    "hint_unmatched": "hint 队列中到期未被任何候选消费（影子独有，链接码非账行码）",
    "hand_inferred_no_track": "仅由手牌多重集差分推断、桌面轨迹未建立，落 unknown（身份未定）",
    "meld_absorbed": "打牌行被副露认领（原行保留，副露另有恰 1 行；影子独有，链接码）",
    "meld_no_prev_track": "claim 型副露恰 1 行但弃牌未建轨迹（=DD no_prev_evidence）",
    "meld_prev_owner_unknown": "claim 型副露恰 1 行，弃牌轨迹在但其归属未定（=DD from_player_unknown）",
    "hint_expired_f8": "hint 超 F8 权重门（age≥门槛）不再作锚，只留诊断（1810 轮接入，阈值同新2 gang_candidate）",
}
# v1 已删码（写明）：multi_change_ambiguous——差分候选单牌化后无"后验分散"形态，不产码；
# multi_change 事实记录在 hand_multiset 观测（multi_change/pair_off）。
# v1 meld_from_player_unknown 更名为 meld_no_prev_track（对齐 DD v1 §4-1，拆分见 _meld_row）。

DROP_REASONS: dict[str, str] = {
    "transient_tentative": "短命 tentative：无确认牌名、观测帧不足、存活未到期——不成 unknown 行（显式审计）",
    "transient_hand_diff": "短命手牌差分：无外源锚佐证且存活<门槛——不成 unknown 行（显式审计）",
}

KIND_OBS = ("hand_multiset", "hand_hint", "hand_hint_internal", "table_candidate", "meld_claim", "turn_state")
KIND_ROW = ("discard", "meld", "unknown")
KIND_LINK = ("provenance", "consumes_hint", "consumes_hint_internal", "claim", "supersedes",
             "rename_supersedes", "alias_of", "dead_ledger_assoc", "hint_expired", "meld_from",
             "late_absorb")   # R16 K1 门开才产（默认关零产）；不入 _superseded_lids（非改名链）


@dataclass
class Observation:
    oid: int
    t: float
    kind: str                      # KIND_OBS
    tile_dist: dict[str, int] | None
    payload: dict[str, Any]
    source: str                    # vision | hand_stab | memory | live_hint


@dataclass
class CandidateEvent:
    ceid: int
    t_first: float
    t_last: float
    kind: str                      # discard | meld_claim
    posterior: dict[str, float]
    evidence: list[int]
    status: str                    # open | settled | unknown | absorbed | dropped
    track_id: int | None
    seq: int | None
    box: list[float] | None
    anchor_oid: int | None = None
    source: str = "table"          # table | hand_inferred
    confirmed_names: int = 0
    closed_reason: str = ""
    hand_provenance: bool = False
    obs_frames: int = 0            # v2：观测帧计数（门槛用；创建与每帧更新都 +1）
    anchor_source: str = ""        # v2："" | external | internal
    anchor_age_s: float = -1.0     # v2-F8：消费时的 age = 消费帧 t - hint_t（未消费 -1）
    anchor_weight: float = 0.0     # v2-F8：F8 降权后的锚权重（消费时按 hint_timeout_weight 计）


@dataclass
class LedgerRow:
    lid: int
    kind: str                      # KIND_ROW
    tile: str
    posterior: dict[str, float]
    seq: int | None
    first_t: float
    t_settled: float
    owner: str                     # 行本体 owner（meld=player；discard 创建时 ""，owner 走 resolutions）
    owner_source: str
    reason_code: str               # unknown 行必填；discard 行 ""
    evidence: list[int]            # candidate ceid
    track_id: int | None
    claimed_by: str = ""           # v1 遗留字段：v2 起不再写（恒 ""，claim 走 link）——保留字段形状兼容 dump
    anchor_oid: int | None = None
    anchor_tile: str = ""
    anchor_source: str = ""        # v2：external(HS hint) | internal(影子差分自产)
    anchor_age_s: float = -1.0     # v2-F8：消费/挂回时的 age = t - hint_t（无锚 -1）
    anchor_weight: float = 0.0     # v2-F8：F8 降权后的锚权重（1810 轮接入，阈值同新2）
    owner_reason: str = ""         # v2："" | owner_unresolved（对齐 DD river 行，不占 reason_code）
    supersedes_lid: int | None = None  # v2 创建时写：本行是 rename supersede 新行，取代旧 lid


@dataclass
class TrackLink:
    linkid: int
    t: float
    left: tuple[str, Any]
    right: tuple[str, Any]
    kind: str                      # KIND_LINK
    reason: str = ""


@dataclass
class OwnerResolution:
    rid: int
    lid: int
    t: float
    owner: str                     # ZONES 或 ""（未决）
    source: str                    # hand_anchor | hand_internal | rotation | meld_relay | turn_memory | unresolved
    confidence: float
    contradiction: str = ""        # 非空 = 与既有期望冲突的显式记录（不覆盖行）


class EventShadow:
    """A+D 影子 v2（multi-change / hint 分源队列 / 延迟落定 / supersede 改名 / unknown 门槛 / owner 求解）。"""

    def __init__(self, *, settle_delay_s: float = 2.0, deadline_s: float = 8.0,
                 hand_window_s: float = 5.0, anchor_pos_window: int = 4,
                 rename_confirm_frames: int = 3,
                 unknown_min_frames: int = 3,
                 hand_inferred_min_alive_s: float = 2.5,
                 f8_weight_floor: float = F8_WEIGHT_FLOOR,
                 turn_order: Sequence[str] = ZONES_DEFAULT,
                 log_path: str | Path | None = None) -> None:
        self.settle_delay_s = float(settle_delay_s)
        self.deadline_s = float(deadline_s)
        self.hand_window_s = float(hand_window_s)
        self.anchor_pos_window = int(anchor_pos_window)
        self.rename_confirm_frames = int(rename_confirm_frames)
        self.unknown_min_frames = int(unknown_min_frames)
        self.hand_inferred_min_alive_s = float(hand_inferred_min_alive_s)
        self.f8_weight_floor = float(f8_weight_floor)   # v2-F8（新2 裁决 0.3）
        # Qwen R9：C4 空间一致性 alias 门（默认关=逐字节等价；构造时读一次会话级 env）
        self.alias_iou_gate = os.environ.get(ALIAS_IOU_GATE_ENV, "0") not in ("0", "false", "off", "no", "")
        self.alias_gate_rejects = 0   # 门开时：同名同刻但空间不可验证/IoU<0.55 被拒归族的显式计数
        # Qwen R16：K1 late-absorb 门（默认关=逐字节等价；构造时读一次会话级 env）
        self.late_absorb_anchor = os.environ.get(LATE_ABSORB_GATE_ENV, "0") not in ("0", "false", "off", "no", "")
        self.late_absorb_links = 0    # 门开时：unknown→桌行 late_absorb link 显式计数
        self.turn_order = tuple(str(p) for p in turn_order)
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("", encoding="utf-8")
        self.observations: list[Observation] = []
        self.candidates: list[CandidateEvent] = []
        self.rows: list[LedgerRow] = []
        self.links: list[TrackLink] = []
        self.owner_resolutions: list[OwnerResolution] = []
        self.dropped: list[dict[str, Any]] = []      # 显式审计：未成行的短命候选
        self.hints: list[dict[str, Any]] = []        # {oid,t,tile,consumed_by,expired,src}
        self._by_track: dict[int, CandidateEvent | LedgerRow] = {}
        self._meld_rows: dict[Any, int] = {}
        self._prev_hand: Counter[str] | None = None
        self._emitted_keys: dict[tuple[Any, Any], int] = {}
        self._track_tile_streak: dict[int, tuple[str, int]] = {}  # rename 证据门：(牌名, 连续确认帧)

    # ---- append-only 原语 -------------------------------------------------
    def _append_obs(self, t: float, kind: str, tile_dist: dict[str, int] | None,
                    payload: dict[str, Any], source: str) -> Observation:
        o = Observation(len(self.observations) + 1, round(float(t), 3), kind,
                        dict(tile_dist) if tile_dist is not None else None,
                        dict(payload), source)
        self.observations.append(o)
        self._log({"tab": "observation", **o.__dict__})
        return o

    def _append_link(self, t: float, left: tuple[str, Any], right: tuple[str, Any],
                     kind: str, reason: str = "") -> TrackLink:
        l = TrackLink(len(self.links) + 1, round(float(t), 3), tuple(left), tuple(right), kind, reason)
        self.links.append(l)
        self._log({"tab": "link", **l.__dict__})
        return l

    def _next_of(self, player: str) -> str:
        if not player or player not in self.turn_order:
            return ""
        return self.turn_order[(self.turn_order.index(player) + 1) % len(self.turn_order)]

    def _log(self, obj: dict[str, Any]) -> None:
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str) + "\n")

    # ---- 每帧入口（在线钩子与离线重放共用） --------------------------------
    def apply_frame(
        self,
        t: float,
        *,
        tracked_rows: Sequence[Mapping[str, Any]] = (),
        hand_tiles: Sequence[str] | None = None,
        hand_hint: str | None = None,
        melds: Sequence[Mapping[str, Any]] = (),
        turn: Mapping[str, Any] | None = None,
        greedy_history: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        t = float(t)
        if hand_tiles is not None:
            dist = Counter(str(x) for x in hand_tiles if str(x or ""))
            self._append_obs(t, "hand_multiset", dict(dist),
                             {"n": sum(dist.values())}, "hand_stab")
            self._hand_diff_candidates(t, dist)
            self._prev_hand = dist
            # 持续缺席计数：open 的手牌差分候选，其牌名若仍不在当前手牌里，
            # 观测帧 +1（多重集"持续少这张"本身就是打出去的强证据，非单帧噪声）。
            for c in self.candidates:
                if c.status == "open" and c.source == "hand_inferred":
                    tile0 = max(c.posterior, key=c.posterior.get) if c.posterior else ""
                    if tile0 and dist.get(tile0, 0) == 0:
                        c.obs_frames += 1
                        c.t_last = round(t, 3)
        if hand_hint:
            hint = {"oid": len(self.hints) + 1, "t": round(t, 3), "tile": str(hand_hint),
                    "consumed_by": None, "expired": False, "src": "external"}
            self.hints.append(hint)
            self._append_obs(t, "hand_hint", {hint["tile"]: 1},
                             {"hint_seq": hint["oid"]}, "live_hint")
        for r in tracked_rows:
            self._table_candidate(t, r)
        for m in melds:
            self._meld_row(t, m)
        if turn is not None:
            self._append_obs(t, "turn_state", None,
                             {"last_player": str(turn.get("last_player") or ""),
                              "turn_certain": bool(turn.get("turn_certain"))}, "memory")
        self._consume_hints(t)
        self._settle_pass(t)
        self._owner_pass(t)
        self._dead_ledger_assoc(t, greedy_history)
        return self.summary()

    # ---- 求解 1：multi-change 手牌多重集软约束拆分（v1 继承 + 门槛计数） ----
    def _hand_diff_candidates(self, t: float, dist: Counter[str]) -> None:
        prev = self._prev_hand
        self._prev_hand = dist
        if prev is None:
            return
        removed = prev - dist
        added = dist - prev
        if not removed:
            return
        net_removed = Counter(removed)
        pair_off = added & net_removed
        net_removed.subtract(pair_off)
        if not net_removed:
            return
        n = sum(net_removed.values())
        for tile, cnt in net_removed.items():
            for _ in range(cnt):
                merged = False
                for c in self.candidates:
                    if c.source == "hand_inferred" and c.status == "open" and tile in c.posterior \
                            and 0.0 <= (t - c.t_first) <= 4.0:
                        c.t_last = round(t, 3)
                        c.obs_frames += 1
                        merged = True
                        break
                if merged:
                    continue
                dup_table = False
                for ent in self._by_track.values():
                    if isinstance(ent, LedgerRow):
                        if str(ent.tile) == tile and abs(float(ent.first_t) - t) <= 4.0:
                            dup_table = True
                            break
                    elif ent.status in ("open", "settled", "unknown") and tile in ent.posterior \
                            and abs(float(ent.t_first) - t) <= 4.0:
                        dup_table = True
                        break
                if not dup_table:
                    for r0 in reversed(self.rows):
                        if r0.track_id is not None or r0.kind == "meld":
                            continue
                        if str(r0.tile) == tile and abs(float(r0.first_t) - t) <= 4.0:
                            dup_table = True
                            break
                        if t - float(r0.t_settled) > 6.0:
                            break
                if dup_table:
                    continue
                ce = CandidateEvent(
                    len(self.candidates) + 1, round(t, 3), round(t, 3), "discard",
                    {tile: 1.0}, [], "open", None, None, None,
                    source="hand_inferred", confirmed_names=0, obs_frames=1,
                )
                self.candidates.append(ce)
                self._log({"tab": "candidate", **ce.__dict__})
        if n > 1:
            self._append_obs(t, "hand_multiset", dict(net_removed),
                             {"multi_change": n, "pair_off": dict(pair_off)}, "hand_stab")

    # ---- 求解 2（消费侧）+ 桌面对象：候选建立 / 别名 / supersede 改名 -------
    def _table_candidate(self, t: float, r: Mapping[str, Any]) -> None:
        tile = str(r.get("tile") or "")
        tid = r.get("track_id")
        if tid is None:
            tid = r.get("slot_id")
        try:
            tid = int(tid) if tid is not None else None
        except (TypeError, ValueError):
            tid = None
        if tid is None or tid >= DEAD_LEDGER_ID_BASE:
            return
        claimed = bool(r.get("claimed"))
        melded = bool(r.get("meld")) or r.get("meld_id") is not None
        if melded:
            return
        confirmed = bool(r.get("confirmed")) and not bool(r.get("tentative"))
        if bool(r.get("predeal")):
            return
        existing = self._by_track.get(tid)
        if isinstance(existing, LedgerRow):
            # 已落定行：v2 纯 append-only——claimed 只建 link（link-only 裁决），不改行。
            if claimed:
                already = any(l.kind == "claim" and l.left == ("ledger", existing.lid) for l in self.links)
                if not already:
                    self._append_link(t, ("ledger", existing.lid), ("track", tid),
                                      "claim", REASON_CODES["meld_absorbed"])
                # link 的右端补记副露者（payload 在 reason 内），行本体 claimed_by 恒 ""
            # 改名证据门（裁决：supersede 新行，连续 rename_confirm_frames 帧确认才产）
            self._rename_gate(t, tid, tile, confirmed, existing)
            return
        if existing is None:
            try:
                first_hint = round(float(r.get("first_t") or t), 3)
            except (TypeError, ValueError):
                first_hint = round(t, 3)
            if tile:
                alias = self._find_alias(tid, tile, first_hint, r.get("box"))
                if alias is not None:
                    ent, lid = alias
                    self._by_track[tid] = ent
                    self._append_link(t, ("track", tid),
                                      ("ledger", lid) if lid is not None else ("candidate", ent.ceid),
                                      "alias_of", "同名同首刻轨碎片（感知重编号），恰一行")
                    if claimed and lid is not None:
                        self._append_link(t, ("ledger", lid), ("track", tid),
                                          "claim", REASON_CODES["meld_absorbed"])
                    return
            obs = self._append_obs(t, "table_candidate", {tile: 1} if tile else None,
                                   {"track_id": tid, "seq": r.get("seq"),
                                    "first_t": round(float(r.get("first_t") or t), 3),
                                    "confirmed": confirmed}, "vision")
            try:
                first_t = round(float(r.get("first_t") or t), 3)
            except (TypeError, ValueError):
                first_t = round(t, 3)
            ce = CandidateEvent(
                len(self.candidates) + 1, first_t, round(t, 3), "discard",
                {tile: 1.0} if tile else {}, [obs.oid], "open",
                tid, int(r.get("seq") or 0), list(r.get("box") or []) or None,
                source="table", confirmed_names=1 if (confirmed and tile) else 0, obs_frames=1,
            )
            self.candidates.append(ce)
            self._by_track[tid] = ce
            self._log({"tab": "candidate", **ce.__dict__})
            if tile:
                self._absorb_hand_provenance(t, ce, tile, first_t)
        else:
            ce = existing
            ce.t_last = round(t, 3)
            ce.obs_frames += 1
            if tile:
                if confirmed:
                    if str(max(ce.posterior, key=ce.posterior.get) if ce.posterior else "") != tile:
                        ce.hand_provenance = False
                    ce.posterior = {tile: 1.0}
                    ce.confirmed_names += 1
                elif not ce.posterior:
                    ce.posterior = {tile: 1.0}
            obs = self._append_obs(t, "table_candidate", {tile: 1} if tile else None,
                                   {"track_id": tid, "confirmed": confirmed}, "vision")
            ce.evidence.append(obs.oid)
            if tile:
                self._absorb_hand_provenance(t, ce, tile, ce.t_first)

    def _absorb_hand_provenance(self, t: float, ce: CandidateEvent, tile: str, first_t: float) -> None:
        """桌面候选吸收同名手牌差分候选（1:1），并记 internal 自产锚（分源，防自证）。"""
        for c in self.candidates:
            if c is ce or c.track_id is not None or c.status != "open":
                continue
            if tile in c.posterior and abs(c.t_first - first_t) <= 4.0:
                self._append_link(t, ("candidate", c.ceid), ("candidate", ce.ceid),
                                  "provenance", "手牌差分先于桌面轨迹")
                if c.anchor_oid is not None and ce.anchor_oid is None:
                    ce.anchor_oid = c.anchor_oid
                    ce.anchor_source = c.anchor_source or "external"
                    h_src = next((x for x in self.hints if x["oid"] == c.anchor_oid), None)
                    if h_src is not None:
                        ce.anchor_age_s = round(max(0.0, t - float(h_src["t"])), 3)
                        ce.anchor_weight = hint_timeout_weight(ce.anchor_age_s)
                    self._append_link(t, ("hint", c.anchor_oid), ("candidate", ce.ceid),
                                      "consumes_hint", "锚随被吸收候选转移")
                    for h in self.hints:
                        if h["oid"] == c.anchor_oid:
                            h["consumed_by"] = ce.ceid
                elif not ce.anchor_oid:
                    # 内源自产锚：差分推断本身 = 本家少了一张牌（external 缺席时记 internal）
                    ih = {"oid": len(self.hints) + 1, "t": round(c.t_first, 3), "tile": tile,
                          "consumed_by": ce.ceid, "expired": False, "src": "internal"}
                    self.hints.append(ih)
                    ce.anchor_oid = ih["oid"]
                    ce.anchor_source = "internal"
                    self._append_obs(c.t_first, "hand_hint_internal", {tile: 1},
                                     {"hint_seq": ih["oid"], "from_ceid": c.ceid}, "hand_stab")
                    self._append_link(t, ("hint", ih["oid"]), ("candidate", ce.ceid),
                                      "consumes_hint_internal", "影子多重集差分自产锚")
                ce.hand_provenance = True
                c.status = "absorbed"
                c.closed_reason = "并入桌面轨迹候选"
                break

    def _rename_gate(self, t: float, tid: int, tile: str, confirmed: bool, row: LedgerRow) -> None:
        """已落定行改名：连续 confirmed 帧达到证据门 → supersede 新行（旧行保留不改写）。"""
        if not tile:
            return
        cur = self._track_tile_streak.get(tid)
        if tile == str(row.tile):
            self._track_tile_streak[tid] = (tile, (cur[1] + 1) if cur else 1)
            return
        if not confirmed:
            return  # 证据门只数确认帧
        self._track_tile_streak[tid] = (tile, (cur[1] + 1) if cur and cur[0] == tile else 1)
        if self._track_tile_streak[tid][1] < self.rename_confirm_frames:
            return
        # 已有该旧行的 supersede 新行（同一改名链只 supersede 一次）？
        if any(l.kind == "rename_supersedes" and l.left == ("ledger", row.lid) for l in self.links):
            self._track_tile_streak[tid] = (tile, 0)
            return
        new_row = LedgerRow(
            len(self.rows) + 1, "discard", tile, {tile: 1.0}, row.seq,
            row.first_t, round(t, 3), "", "shadow_v2_rename",
            reason_code="", evidence=list(row.evidence), track_id=tid,
            supersedes_lid=row.lid,
        )
        self.rows.append(new_row)
        self._by_track[tid] = new_row
        self._emitted_keys[("track", tid)] = new_row.lid
        self._append_link(t, ("ledger", row.lid), ("ledger", new_row.lid),
                          "rename_supersedes",
                          f"连续 {self.rename_confirm_frames} 帧确认改名 {row.tile}→{tile}（旧行保留）")
        self._log({"tab": "ledger", **new_row.__dict__})
        self._track_tile_streak[tid] = (tile, 0)

    def _find_alias(self, tid: int, tile: str, first_hint: float,
                    new_box: Any = None) -> tuple[CandidateEvent | LedgerRow, int | None] | None:
        for other_tid, ent in self._by_track.items():
            if other_tid == tid:
                continue
            hit: CandidateEvent | LedgerRow | None = None
            hit_lid: int | None = None
            if isinstance(ent, LedgerRow):
                if str(ent.tile) == tile and abs(float(ent.first_t) - float(first_hint)) <= 1.5:
                    hit, hit_lid = ent, ent.lid
            elif ent.status in ("open", "settled", "unknown"):
                if tile in ent.posterior and abs(float(ent.t_first) - float(first_hint)) <= 1.5:
                    hit, hit_lid = ent, None
            if hit is None:
                continue
            if self.alias_iou_gate:
                # C4 空间口径（Qwen R9）：同名同首刻还必须空间一致（首见 box IoU≥0.55）；
                # 任一侧 box 缺失=不可验证，拒绝归族并显式计数（不静默）。
                iou = boxes_iou(new_box, self._entry_box(hit))
                if iou is None or iou < ALIAS_IOU_MIN:
                    self.alias_gate_rejects += 1
                    continue
            return hit, hit_lid
        return None

    def _entry_box(self, ent: CandidateEvent | LedgerRow) -> Any:
        """track 实体的首见 box：CandidateEvent 直读；LedgerRow 经 evidence ceid 回查。"""
        if isinstance(ent, CandidateEvent):
            return ent.box
        ce_by_id = {c.ceid: c for c in self.candidates}
        for ceid in ent.evidence:
            c = ce_by_id.get(ceid)
            if c is not None and c.box:
                return c.box
        return None

    def _meld_row(self, t: float, m: Mapping[str, Any]) -> None:
        mid = m.get("id")
        if mid is None or mid in self._meld_rows:
            return
        tiles = [str(x) for x in (m.get("tiles") or ([m.get("tile")] if m.get("tile") else []))]
        player = str(m.get("player") or "")
        from_player = str(m.get("from_player") or "")
        from_track = m.get("from_track_id")          # DD v1 对齐：两档拆分
        if from_track is None and not from_player:
            reason = "meld_no_prev_track"
        elif from_track is None:
            reason = "meld_no_prev_track"
        elif from_player not in self.turn_order:
            reason = "meld_prev_owner_unknown"
        else:
            reason = ""
        row = LedgerRow(
            len(self.rows) + 1, "meld", str(m.get("tile") or (tiles[0] if tiles else "")),
            {x: 1.0 for x in tiles} if tiles else {}, None,
            round(float(m.get("t") or t), 3), round(t, 3),
            owner=player,
            owner_source=str(m.get("source") or "memory"),
            reason_code=reason, evidence=[], track_id=None,
        )
        self.rows.append(row)
        self._meld_rows[mid] = row.lid
        self._log({"tab": "ledger", **row.__dict__})
        # from_player 显式建模为 link（行本体不动）：meld 行 ← 弃牌来源 zone
        if from_player and from_player in self.turn_order:
            self._append_link(t, ("ledger", row.lid), ("zone", from_player),
                              "meld_from", f"弃牌来源={from_player}")
        elif from_track is not None:
            self._append_link(t, ("ledger", row.lid), ("track", from_track),
                              "meld_from", "弃牌轨迹在但其归属未定（meld_prev_owner_unknown）")
        # claim 关联 link-only（v2）：被吸收弃牌行不改写，只建 link
        for tid in (m.get("track_ids") or []):
            try:
                tid = int(tid)
            except (TypeError, ValueError):
                continue
            ent = self._by_track.get(tid)
            if isinstance(ent, LedgerRow):
                already = any(l.kind == "claim" and l.left == ("ledger", ent.lid) for l in self.links)
                if not already:
                    self._append_link(t, ("ledger", ent.lid), ("ledger", row.lid),
                                      "claim", REASON_CODES["meld_absorbed"])

    # ---- 求解 2：hint 队列消费（只消费 external；internal 自产锚不参赛；F8 权重门） ----
    def _consume_hints(self, t: float) -> None:
        for h in self.hints:
            if h["consumed_by"] is not None or h.get("src") == "internal":
                continue
            age = round(max(0.0, t - float(h["t"])), 3)
            w = hint_timeout_weight(age)
            if w < self.f8_weight_floor:
                # F8 降权（新2 裁决）：age≥门槛的 hint 不再作锚，只留诊断。
                # 我方弃牌漏检时 hint 挂 5s 窗口、把下家同名牌锚成「我」的病灶在此切断。
                if not h["expired"] and age >= F8_HINT_ZERO_AT_S:
                    h["expired"] = True
                    h["f8_expired"] = True
                    self._append_link(t, ("hint", h["oid"]), ("candidate", None),
                                      "hint_expired", REASON_CODES["hint_expired_f8"])
                continue
            best: CandidateEvent | None = None
            for ce in self.candidates:
                if ce.status != "open" or ce.anchor_source == "external":
                    continue
                if h["tile"] not in ce.posterior:
                    continue
                if not (h["t"] - self.hand_window_s <= ce.t_first <= h["t"] + self.hand_window_s):
                    continue
                key = (1 if ce.source == "table" else 0, ce.t_first)
                if best is None or key > (1 if best.source == "table" else 0, best.t_first):
                    best = ce
            if best is not None:
                if best.anchor_source == "internal":
                    # external 替换 internal（外源证据升级；旧 internal hint 释放并显式 link）
                    for h2 in self.hints:
                        if h2["oid"] == best.anchor_oid and h2.get("src") == "internal":
                            h2["consumed_by"] = None
                            h2["expired"] = True
                            self._append_link(t, ("hint", h2["oid"]), ("candidate", best.ceid),
                                              "hint_expired", "被外源锚替换（internal 释放）")
                            break
                best.anchor_oid = h["oid"]
                best.anchor_source = "external"
                best.anchor_age_s = age
                best.anchor_weight = w
                h["consumed_by"] = best.ceid
                self._append_link(t, ("hint", h["oid"]), ("candidate", best.ceid), "consumes_hint",
                                  f"age={age}s weight={w}")
            elif t - h["t"] > self.deadline_s:
                h["expired"] = True
                self._append_link(t, ("hint", h["oid"]), ("candidate", None),
                                  "hint_expired", REASON_CODES["hint_unmatched"])

    # ---- 求解 3：延迟落定 / 截止 unknown（含 unknown 准入门槛） -------------
    def _unknown_admissible(self, ce: CandidateEvent, t: float) -> str:
        """unknown 成行门槛（返工项 4）：短命检测不成行，避免 unknown 淹没牌河。

        准入任一：① confirmed_names>0（有确认牌名）；② obs_frames≥unknown_min_frames
        （多帧持续观测）；③ 存活≥deadline_s 且 obs_frames≥2（长命但稀疏）。
        否则显式 dropped（审计表记录，非静默——它不是打牌事件的丢失）。
        """
        if ce.confirmed_names > 0:
            return ""
        if ce.obs_frames >= self.unknown_min_frames:
            return ""
        alive = max(ce.t_last - ce.t_first, t - ce.t_first)
        if alive >= self.deadline_s and ce.obs_frames >= 2:
            return ""
        if ce.source == "hand_inferred":
            if alive >= self.hand_inferred_min_alive_s and ce.obs_frames >= 2:
                return ""
            return "transient_hand_diff"
        return "transient_tentative"

    def _drop_candidate(self, t: float, ce: CandidateEvent, reason: str) -> None:
        rec = {"ceid": ce.ceid, "tile": max(ce.posterior, key=ce.posterior.get) if ce.posterior else "",
               "source": ce.source, "t_first": ce.t_first, "t_last": ce.t_last,
               "obs_frames": ce.obs_frames, "confirmed_names": ce.confirmed_names,
               "dropped_t": round(t, 3), "reason": reason}
        self.dropped.append(rec)
        ce.status = "dropped"
        ce.closed_reason = reason
        self._log({"tab": "dropped", **rec})

    def _settle_pass(self, t: float) -> None:
        max_first = max((c.t_first for c in self.candidates if c.status == "open"),
                        default=-1.0)
        for ce in self.candidates:
            if ce.status != "open":
                continue
            later_discard = max_first > ce.t_first + 0.25
            old_enough = (t - ce.t_first) >= self.settle_delay_s
            if not later_discard and not old_enough:
                continue
            tile = max(ce.posterior, key=ce.posterior.get) if ce.posterior else ""
            ext_anchor_tile = bool(tile) and any(
                h["oid"] == ce.anchor_oid and h.get("src") != "internal" and h["tile"] == tile
                for h in self.hints)
            # F8 权重门（新2 裁决 0.8/3.0/0.3）：外源锚在落定判据里按消费时权重；
            # 权重 <floor 时外源锚降级（不再支撑 hand_inferred 落定），只留诊断。
            if ext_anchor_tile and ce.anchor_weight < self.f8_weight_floor:
                if ce.anchor_age_s >= 0:
                    age_now = ce.anchor_age_s
                else:
                    h_src = next((x for x in self.hints if x["oid"] == ce.anchor_oid), None)
                    age_now = round(max(0.0, t - float(h_src["t"])), 3) if h_src else 999.0
                ce.anchor_weight = hint_timeout_weight(age_now)
                if ce.anchor_weight < self.f8_weight_floor:
                    ext_anchor_tile = False
            if ce.source == "table" and tile and (ce.confirmed_names > 0 or ext_anchor_tile):
                status, reason = "settled", ""
            elif ce.confirmed_names == 0 and (t - ce.t_first) >= self.deadline_s:
                status, reason = "unknown", ("no_tile_evidence" if not tile else "expired_unsettled")
            elif ce.source == "hand_inferred" and ext_anchor_tile:
                status, reason = "settled", ""   # 手牌差分 + 外源手检锚 = 完整手侧证据链
            elif ce.source == "hand_inferred":
                status, reason = "unknown", "hand_inferred_no_track"
            elif t - ce.t_first >= self.deadline_s:
                status, reason = "unknown", "expired_unsettled"
            else:
                continue
            if status == "unknown":
                why = self._unknown_admissible(ce, t)
                if why:
                    self._drop_candidate(t, ce, why)
                    continue
            prev_lid = self._key_taken(ce)
            if prev_lid is not None:
                # 恰一行守卫：link-only（v2 不回填旧行 anchor）
                self._append_link(t, ("candidate", ce.ceid), ("ledger", prev_lid),
                                  "supersedes", "同键已有账本行（恰一行守卫）")
                ce.status = "absorbed"
                ce.closed_reason = "同键已有账本行（恰一行守卫）"
                continue
            anchor_src = ce.anchor_source if ce.anchor_oid else ""
            anchor_tile_val = str(next((h["tile"] for h in self.hints if h["oid"] == ce.anchor_oid), ""))
            row = LedgerRow(
                len(self.rows) + 1, "discard" if status == "settled" else "unknown",
                tile, dict(ce.posterior), ce.seq, ce.t_first, round(t, 3),
                owner="", owner_source="shadow_v2",
                reason_code=reason, evidence=[ce.ceid], track_id=ce.track_id,
                anchor_oid=ce.anchor_oid, anchor_tile=anchor_tile_val, anchor_source=anchor_src,
                anchor_age_s=ce.anchor_age_s, anchor_weight=ce.anchor_weight,
            )
            self.rows.append(row)
            ce.status = status
            self._register_key(ce, row.lid)
            self._log({"tab": "ledger", **row.__dict__})
            # 锚迟到：link-only 挂回（v2 不改行 anchor 字段）
            if row.anchor_oid is None:
                late = None
                for h in self.hints:
                    if h.get("src") == "internal":   # v2：内源锚不参赛，但 external 可挂回无锚行
                        continue
                    if h["consumed_by"] is not None and h["consumed_by"] != ce.ceid:
                        continue
                    if h["tile"] != tile:
                        continue
                    if not (ce.t_first - self.hand_window_s <= h["t"] <= t + 0.5):
                        continue
                    if late is None or h["t"] > late["t"]:
                        late = h
                if late is not None:
                    late["consumed_by"] = ce.ceid
                    self._append_link(t, ("hint", late["oid"]), ("ledger", row.lid),
                                      "consumes_hint", "锚迟到挂回（link-only，行 anchor 字段不回填）")
            if ce.track_id is not None:
                self._by_track[ce.track_id] = row
                absorbed_cnt = 0
                for c2 in self.candidates:
                    if c2 is ce or c2.status != "open" or c2.source != "hand_inferred":
                        continue
                    if str(tile) in c2.posterior and abs(c2.t_first - ce.t_first) <= 4.0:
                        c2.status = "absorbed"
                        c2.closed_reason = "桌面轨迹同名牌落定，手牌差分候选并入防重复"
                        self._append_link(t, ("candidate", c2.ceid), ("ledger", row.lid),
                                          "supersedes")
                        absorbed_cnt += 1
                        if absorbed_cnt >= 1:
                            break
                # R16 K1（MAHJONG_SHADOW_LATE_ABSORB 门开）：上面既有 absorb 只吞 open 候选；
                # 先落定关闭的 hand_inferred unknown 行改由本块向晚到桌行提供手证据链。
                if self.late_absorb_anchor:
                    self._late_absorb_unknown_rows(t, row, tile)

    def _late_absorb_unknown_rows(self, t: float, row: LedgerRow, tile: str) -> None:
        """R16 K1（门开才调用）：桌 discard 行向窗内已落定的同名 hand_inferred_no_track
        unknown 行追加 late_absorb link。

        边界（接口冻结 §3）：不删除/不改写 unknown 行本体、不回填桌行 anchor 字段
        （v2 link-only 纪律）、不动 _key_taken/supersede/rename 链、每桌行至多吸 1 条；
        late_absorb 不入 _superseded_lids（非改名链），unknown 行自身 owner 填充不变。
        """
        if row.track_id is None or not tile:
            return
        for u in reversed(self.rows):
            if u is row or u.kind != "unknown" or u.track_id is not None:
                continue
            if u.reason_code != "hand_inferred_no_track" or str(u.tile) != str(tile):
                continue
            if abs(float(u.first_t) - float(row.first_t)) > LATE_ABSORB_WINDOW_S:
                continue
            if any(l.kind == "late_absorb" and l.right == ("ledger", row.lid) for l in self.links):
                return   # 本桌行已吸收过一条
            self._append_link(t, ("ledger", u.lid), ("ledger", row.lid), "late_absorb",
                              f"手差分 unknown lid{u.lid}@{u.first_t} 向晚到同名桌行 "
                              f"lid{row.lid}@{row.first_t} 提供手证据链（行本体不改写）")
            self.late_absorb_links += 1
            return

    def _key_taken(self, ce: CandidateEvent) -> int | None:
        if ce.track_id is not None:
            key = ("track", ce.track_id)
            if key in self._emitted_keys:
                return self._emitted_keys[key]
            for r in self.rows:
                if r.track_id == ce.track_id:
                    self._emitted_keys[key] = r.lid
                    return r.lid
            self._emitted_keys[key] = -1
            return None
        tile = max(ce.posterior, key=ce.posterior.get) if ce.posterior else ""
        key = ("hand", str(tile), int(round(ce.t_first)))
        if key in self._emitted_keys:
            lid = self._emitted_keys[key]
            return lid if lid >= 0 else -1
        self._emitted_keys[key] = -1
        return None

    def flush_open(self, t: float) -> None:
        """重放收尾：仍 open 候选 → 门槛准入的落显式 unknown 行；不达门槛的显式 dropped。"""
        for ce in self.candidates:
            if ce.status != "open":
                continue
            tile = max(ce.posterior, key=ce.posterior.get) if ce.posterior else ""
            prev_lid = self._key_taken(ce)
            if prev_lid is not None:
                self._append_link(float(t), ("candidate", ce.ceid), ("ledger", prev_lid),
                                  "supersedes", "同键已有账本行（恰一行守卫）")
                ce.status = "absorbed"
                ce.closed_reason = "同键已有账本行（恰一行守卫）"
                continue
            why = self._unknown_admissible(ce, float(t))
            if why:
                self._drop_candidate(float(t), ce, why)
                continue
            reason = "expired_unsettled" if tile else "no_tile_evidence"
            if ce.source == "hand_inferred":
                reason = "hand_inferred_no_track"
            lid = len(self.rows) + 1
            self._register_key(ce, lid)
            row = LedgerRow(
                lid, "unknown", tile, dict(ce.posterior), ce.seq,
                ce.t_first, round(float(t), 3), "", "shadow_v2", reason,
                [ce.ceid], ce.track_id, anchor_oid=ce.anchor_oid,
                anchor_source=ce.anchor_source if ce.anchor_oid else "",
            )
            self.rows.append(row)
            ce.status = "unknown"
            self._log({"tab": "ledger", **row.__dict__})

    def _register_key(self, ce: CandidateEvent, lid: int) -> None:
        if ce.track_id is not None:
            key = ("track", ce.track_id)
            if self._emitted_keys.get(key) == -1:
                self._emitted_keys[key] = lid
        else:
            tile = max(ce.posterior, key=ce.posterior.get) if ce.posterior else ""
            key = ("hand", str(tile), int(round(ce.t_first)))
            if self._emitted_keys.get(key) == -1:
                self._emitted_keys[key] = lid

    # ---- owner 求解（第五表 OwnerResolution，append-only；行本体不动） -------
    def _superseded_lids(self) -> set[int]:
        return {l.left[1] for l in self.links if l.kind == "rename_supersedes" and l.left[0] == "ledger"}

    def _latest_resolution(self) -> dict[int, OwnerResolution]:
        out: dict[int, OwnerResolution] = {}
        for r in self.owner_resolutions:
            out[r.lid] = r
        return out

    def _row_anchor_owner(self, row: LedgerRow) -> tuple[str, str, float]:
        """hand 锚硬约束：external 锚且牌名匹配 → 我（confidence 1.0）；internal → 我（0.5 软）。

        v2-F8（新2 裁决）：外锚权重 < f8_weight_floor（hint 超时降权）→ 不作 1.0 硬约束，
        降为 0.4 软证据。切断病灶 F8：我方弃牌漏检时 5s 窗 hint 把下家同名牌锚成「我」。
        """
        if row.anchor_oid is None:
            return "", "", 0.0
        h = next((x for x in self.hints if x["oid"] == row.anchor_oid), None)
        if h is None or h["tile"] != row.tile:
            return "", "", 0.0
        if h.get("src") == "internal":
            return "我", "hand_internal", 0.5
        if float(row.anchor_weight) < self.f8_weight_floor:
            return "我", "hand_anchor_f8_expired", 0.4
        return "我", "hand_anchor", 1.0

    def _owner_pass(self, t: float) -> None:
        """owner 求解（轮转全局一致性）：强锚点分段 + 段内正反轮转填充 + 矛盾显式。

        证据优先级（conf）：hand 外锚 1.0（硬约束）= meld 副露者 1.0
        > 轮转推断 0.5（正/反两假设取冲突较少者，种子=turn_state next_player）
        > 内源锚 0.5 软（_row_anchor_owner internal）。
        """
        superseded = self._superseded_lids()
        seq = [r for r in self.rows if r.lid not in superseded]
        seq.sort(key=lambda r: (float(r.first_t), r.lid))
        latest = self._latest_resolution()
        seed = ""
        last_turn = next((o for o in reversed(self.observations) if o.kind == "turn_state"), None)
        if last_turn is not None:
            lp = str(last_turn.payload.get("last_player") or "")
            if lp in self.turn_order:
                seed = self._next_of(lp)
        fixed: dict[int, tuple[str, str, float, str]] = {}
        # R16 K1（门开）：late_absorb link 建 {桌行 lid: unknown lid} 映射，供 fixed 特批收软锚
        la_map: dict[int, int] = {}
        if self.late_absorb_anchor:
            for l in self.links:
                if l.kind == "late_absorb" and l.left[0] == "ledger" and l.right[0] == "ledger":
                    la_map[int(l.right[1])] = int(l.left[1])
        for row in seq:
            if row.kind == "meld":
                if row.owner in self.turn_order:
                    fixed[row.lid] = (row.owner, "meld_relay", 1.0, "")
                else:
                    fixed[row.lid] = ("", "meld_owner_unknown", 0.0, "副露者不在 ZONES，不参与轮转")
                continue
            a_owner, a_src, a_conf = self._row_anchor_owner(row)
            if a_owner and a_src == "hand_anchor":
                contra = ""
                prev = latest.get(row.lid)
                if prev is not None and prev.owner in self.turn_order and prev.owner != a_owner \
                        and prev.confidence >= 1.0 and prev.source not in ("hand_anchor", "meld_relay"):
                    contra = f"轮转/turn 期望 {prev.owner}，hand 锚硬约束重锚为 {a_owner}"
                fixed[row.lid] = (a_owner, a_src, a_conf, contra)
            elif self.late_absorb_anchor and row.lid in la_map:
                # 特批口径（接口冻结 §4）：手差分证据（我手少一张该牌）+同名桌行 4s 窗 =
                # "我打"软固定点（conf 0.5），阻断 gap 轮转相位填充。与 F8 病灶不同族：
                # 内源证据即时自产、无超时把邻座牌锚成我的问题。既有 internal 软锚不进
                # fixed 的缺口正是 K1 的一半，此处门控补上。
                contra = ""
                prev = latest.get(row.lid)
                if prev is not None and prev.owner in self.turn_order and prev.owner != "我" \
                        and prev.confidence >= 0.5 and prev.source not in ("hand_anchor", "meld_relay"):
                    contra = f"轮转期望 {prev.owner}，late-absorb 手差分锚改判 我（软 0.5）"
                fixed[row.lid] = ("我", "hand_internal_late", 0.5, contra)
        resolved: dict[int, tuple[str, str, float, str]] = dict(fixed)
        n = len(seq)
        i = 0
        while i < n:
            if seq[i].lid in fixed:
                i += 1
                continue
            j = i
            while j < n and seq[j].lid not in fixed:
                j += 1
            gap = seq[i:j]
            prev_anchor = ""
            k = i - 1
            while k >= 0:
                if seq[k].lid in fixed:
                    prev_anchor = fixed[seq[k].lid][0]
                    break
                k -= 1
            fwd_owner = self._next_of(prev_anchor) if prev_anchor else seed
            fwd: list[tuple[str, str, float]] = []
            for _row in gap:
                fwd.append((fwd_owner, "rotation" if fwd_owner else "unresolved",
                            0.5 if fwd_owner else 0.0))
                fwd_owner = self._next_of(fwd_owner) if fwd_owner else ""
            conflicts_fwd = 0
            for row, (o, _s, c) in zip(gap, fwd):
                prev = latest.get(row.lid)
                if o and prev is not None and prev.owner in self.turn_order \
                        and prev.owner != o and prev.confidence >= c:
                    conflicts_fwd += 1
            bwd: list[tuple[str, str, float]] = [("", "unresolved", 0.0)] * len(gap)
            conflicts_bwd = 0
            if gap and j < n and seq[j].lid in fixed:
                b_owner = self._prev_of(fixed[seq[j].lid][0])
                for idx in range(len(gap) - 1, -1, -1):
                    bwd[idx] = (b_owner, "rotation_bwd" if b_owner else "unresolved",
                                0.5 if b_owner else 0.0)
                    b_owner = self._prev_of(b_owner) if b_owner else ""
                for row, (o, _s, c) in zip(gap, bwd):
                    prev = latest.get(row.lid)
                    if o and prev is not None and prev.owner in self.turn_order \
                            and prev.owner != o and prev.confidence >= c:
                        conflicts_bwd += 1
            pick = fwd if conflicts_fwd <= conflicts_bwd else bwd
            both_conflict = conflicts_fwd > 0 and conflicts_bwd > 0
            for row, (o, s, c) in zip(gap, pick):
                prev = latest.get(row.lid)
                contra = "轮转冲突：取正反假设中冲突较少解" if both_conflict else ""
                if prev is not None and prev.owner and o and prev.owner != o and prev.confidence >= c:
                    o, s, c = prev.owner, prev.source, prev.confidence
                    contra = f"新轮转推断被既有高置信推翻（{prev.source}）"
                resolved[row.lid] = (o, s, c, contra)
            i = j if j > i else i + 1
        for row in seq:
            got = resolved.get(row.lid)
            if got is None:
                continue
            o, s, c, contra = got
            prev = latest.get(row.lid)
            if prev is not None and prev.owner == o and prev.source == s and prev.contradiction == contra:
                continue
            self._append_resolution(row.lid, t, o, s, c, contra)
            latest[row.lid] = OwnerResolution(-1, row.lid, round(t, 3), o, s, c, contra)

    def _prev_of(self, player: str) -> str:
        if not player or player not in self.turn_order:
            return ""
        return self.turn_order[(self.turn_order.index(player) - 1) % len(self.turn_order)]

    def _append_resolution(self, lid: int, t: float, owner: str, source: str,
                           confidence: float, contradiction: str) -> None:
        r = OwnerResolution(len(self.owner_resolutions) + 1, lid, round(float(t), 3),
                            owner, source, round(float(confidence), 2), contradiction)
        self.owner_resolutions.append(r)
        self._log({"tab": "owner", **r.__dict__})

    # ---- DeadLedger 假 id 显式建模（只读） ---------------------------------
    def _dead_ledger_assoc(self, t: float, greedy_history: Sequence[Mapping[str, Any]]) -> None:
        seen_keys = {(l.left[0], l.left[1]) for l in self.links if l.kind == "dead_ledger_assoc"}
        for r in greedy_history:
            try:
                tid = int(r.get("track_id") or 0)
            except (TypeError, ValueError):
                continue
            if tid < DEAD_LEDGER_ID_BASE:
                continue
            lid = tid - DEAD_LEDGER_ID_BASE
            if ("dead_ledger", lid) in seen_keys:
                continue
            real = None
            for row in self.rows:
                if row.track_id is None:
                    continue
                if str(row.tile) == str(r.get("tile") or "") and \
                        abs(float(row.first_t or 0) - float(r.get("first_t") or 0)) <= 0.5:
                    real = row.track_id
                    break
            self._append_link(t, ("dead_ledger", lid), ("track", real),
                              "dead_ledger_assoc",
                              "" if real is not None else "无同名同首刻真实轨迹可关联")

    # ---- 汇总 / 确定性 ------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        superseded = self._superseded_lids()
        settled = [r for r in self.rows if r.kind == "discard" and r.lid not in superseded]
        unknown = [r for r in self.rows if r.kind == "unknown" and r.lid not in superseded]
        meld = [r for r in self.rows if r.kind == "meld"]
        latest = self._latest_resolution()
        ext_anchored = [r for r in settled if r.anchor_source == "external"]
        any_anchored = [r for r in settled if r.anchor_oid]
        owner_covered = sum(1 for r in settled
                            if latest.get(r.lid) is not None and latest[r.lid].owner in self.turn_order
                            and not latest[r.lid].contradiction)
        summary = {
            "observations": len(self.observations),
            "candidates": len(self.candidates),
            "rows_discard": len(settled),
            "rows_discard_superseded": len([r for r in self.rows if r.kind == "discard" and r.lid in superseded]),
            "rows_unknown": len(unknown),
            "rows_meld": len(meld),
            "rows_dropped": len(self.dropped),
            "links": len(self.links),
            "owner_resolutions": len(self.owner_resolutions),
            "owner_covered_discards": owner_covered,
            "hints_total": len(self.hints),
            "hints_external": sum(1 for h in self.hints if h.get("src") != "internal"),
            "hints_internal": sum(1 for h in self.hints if h.get("src") == "internal"),
            "hints_consumed": sum(1 for h in self.hints if h["consumed_by"]),
            "hints_expired": sum(1 for h in self.hints if h["expired"]),
            "hints_f8_expired": sum(1 for h in self.hints if h.get("f8_expired")),
            "anchor_rows_low_weight": sum(1 for r in settled
                                          if r.anchor_oid and r.anchor_source == "external"
                                          and r.anchor_weight < self.f8_weight_floor),
            "anchor_rows_external": len(ext_anchored),
            "anchor_rows_any": len(any_anchored),
            "open_candidates": len([c for c in self.candidates if c.status == "open"]),
        }
        if self.alias_iou_gate:
            # 门开时才增键（默认关=summary 形状与第八轮逐字节一致）
            summary["alias_iou_gate"] = True
            summary["alias_gate_rejects"] = self.alias_gate_rejects
        if self.late_absorb_anchor:
            # R16 K1 门开时才增键（默认关=summary 形状与 R15 逐字节一致）
            summary["late_absorb_gate"] = True
            summary["late_absorb_links"] = self.late_absorb_links
        return summary

    def dump_tables(self) -> dict[str, Any]:
        return {
            "observations": [o.__dict__ for o in self.observations],
            "candidates": [c.__dict__ for c in self.candidates],
            "ledger_rows": [r.__dict__ for r in self.rows],
            "track_links": [l.__dict__ for l in self.links],
            "owner_resolutions": [r.__dict__ for r in self.owner_resolutions],
            "dropped_candidates": [dict(d) for d in self.dropped],
            "hints": [dict(h) for h in self.hints],
        }

    def confirmed_rows(self) -> list[dict[str, Any]]:
        """确认入河口径只读视图（DD 1730 轮方案甲，DS R5 施工）。

        口径（reconcile_plan_1730 §方案一原文）：只输出
        ``track_id is not None 且（kind=discard（settled 落定）或 unknown 行满足 confirmed_names>0）``
        的 LedgerRow，dict 形式（同 dump_tables["ledger_rows"] 元素结构），**纯读零副作用**、
        不改行本体、不改任何判定路径；superseded（被改名链取代的旧行）与被 claim 吸收的行不在此视图——
        吸收事实由 claim link 承载（link-only 语义），对账时由消费方按 TrackLink 归一。
        confirmed_names 在 CandidateEvent 上（LedgerRow 无此字段），经 evidence ceid 回查。

        与 DD `_history()` 确认口径的已知差（方案甲 §缺点原文，不视为缺陷）：
        DD confirmed 需 2 帧一致+清晰度门限的状态机；影子只看 track 绑定 + 确认观测数。
        复算脚本：outputs/handoff_1610/DD/reconcile_1740.py 换数据源即跑。

        DS R7#1 对齐门（MAHJONG_SHADOW_CONFIRM_GATE，默认关=视图逐字节等价）：
        开=1 时本视图追加 DD confirmed 状态机对齐门——discard 行（含 rename supersede
        链新行）要求证据链 confirmed_names >= CONFIRM_MIN_HITS(=2)（DD lock_min_hits=2
        的"2 帧一致"）；unknown 行 confirmed_names>0 门槛不变（其语义本就是"有确认
        证据的未落定行"，与 min_hits 无关）。清晰度门不重复加：输入面 confirmed 标志
        是 TableMemory 质量门（模糊帧不投票）的产物，confirmed_names 只数通过质量门
        的确认帧——"≥2 帧确认"即 DD 语义"2 帧一致（且各自过清晰度门）"。视图仍是
        纯读零副作用；门只收窄本视图，不改五表与任何落定路径。
        """
        confirm_gate = os.environ.get(CONFIRM_GATE_ENV, "0") not in ("0", "false", "off", "no", "")
        superseded = self._superseded_lids()
        claim_lids = {l.left[1] for l in self.links
                      if l.kind == "claim" and l.left[0] == "ledger"}
        ce_conf = {c.ceid: int(c.confirmed_names) for c in self.candidates}
        out: list[dict[str, Any]] = []
        for r in self.rows:
            if r.track_id is None or r.lid in superseded or r.lid in claim_lids:
                continue
            if r.kind == "discard":
                if confirm_gate:
                    row_conf = max((ce_conf.get(ceid, 0) for ceid in r.evidence), default=0)
                    if row_conf < CONFIRM_MIN_HITS:
                        continue
                out.append(r.__dict__)
            elif r.kind == "unknown" and any(ce_conf.get(ceid, 0) > 0 for ceid in r.evidence):
                out.append(r.__dict__)
        return out

    @staticmethod
    def dump_hash(tables: Mapping[str, Any]) -> str:
        blob = json.dumps(tables, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def replay_log(log_path: str | Path, **kw: Any) -> EventShadow:
    """从证据日志离线重放（同输入同输出）。"""
    shadow = EventShadow(**kw)
    last_t = 0.0
    with Path(log_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("tab"):
                continue
            last_t = float(rec["t"])
            shadow.apply_frame(
                last_t,
                tracked_rows=rec.get("tracked_rows") or (),
                hand_tiles=rec.get("hand_tiles") if "hand_tiles" in rec else None,
                hand_hint=rec.get("hand_hint"),
                melds=rec.get("melds") or (),
                turn=rec.get("turn"),
                greedy_history=rec.get("greedy_history") or (),
            )
    shadow.flush_open(last_t)
    return shadow
