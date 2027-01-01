# -*- coding: utf-8 -*-
"""事件层 A+D 合并影子（2026-12-31 派工单：Qwen 执行版，第一版不做约束求解）。

结构（四张 append-only 表，无删除、无原地改写落定行）：
- Observation   原始观测：时间、类型、牌名**分布**（Counter 而非点估计）、来源。
- CandidateEvent 候选事件：打牌/副露候选 + 后验分布 + 证据引用（observation id 列表）。
- LedgerRow     账本行：每张落定打牌恰 1 行；claim 型副露恰 1 行；未落定显式
                unknown 行 + 原因码（REASON_CODES）。暂定行不进账本，停在候选表
                （两级显示：暂定=候选态 open，已落定=LedgerRow）。
- TrackLink     别名/关联表：DeadLedger 假 id（lid+10_000_000）与真实 track 的关联、
                hint↔事件消费、副露认领、后继替换——全部显式建模，不靠隐式 id。

最小求解器只做三件事（多的不做，约束求解留第二版）：
1. multi-change 不丢弃：手牌多重集守恒软约束拆分（移除多重集 ∖ 加入多重集），
   多张同时变化时产出多候选 + 后验分布，而不是像生产 v2 那样整段丢弃不产事件。
2. hint 队列化：hand_discard_hint 作为观测入队，按（牌名 + 时间窗）FIFO 消费，
   消灭生产单槽 `_hand_hint` 的覆盖问题（DS F1/F4）。
3. 延迟落定：候选默认暂定；满足落定条件（确认 + 停留 ≥ settle_delay_s，或被后牌/
   副露推进）转 settled 入账；超过 deadline 仍未落定 → 显式 unknown 行 + 原因码。

在线只读钩子见 ``event_shadow_hook.py``（开关 MAHJONG_EVENT_LAYER_SHADOW 默认 0，
开关 0 时生产链路逐字节不变）。本模块自身零生产依赖（只用标准库与 mahjong.tiles），
离线重放与在线钩子共用同一 apply_frame 入口——同输入同输出（确定性哈希自检）。
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

DEAD_LEDGER_ID_BASE = 10_000_000  # DeadLedger 假 track_id 起点（GEMMA 1510 考古，主线 r28 亲验）

REASON_CODES: dict[str, str] = {
    "expired_unsettled": "候选超过截止仍未满足落定条件，按牌名后验最高项落 unknown 行",
    "no_tile_evidence": "全程没有任何牌名证据（tentative 检测从未确认）",
    "multi_change_ambiguous": "手牌一次多张变化且无 hint/副露可消歧，后验分散落 unknown",
    "hint_unmatched": "hint 队列中到期未被任何候选消费",
    "hand_inferred_no_track": "仅由手牌多重集差分推断、桌面轨迹未建立，落 unknown（身份未定）",
    "meld_absorbed": "打牌行被副露认领（原行保留，副露另有恰 1 行）",
    "meld_from_player_unknown": "claim 型副露恰 1 行，但无 prev 弃牌证据：来源玩家显式 unknown（不丢行）",
}

KIND_OBS = ("hand_multiset", "hand_hint", "table_candidate", "meld_claim", "turn_state")
KIND_ROW = ("discard", "meld", "unknown")


@dataclass
class Observation:
    oid: int
    t: float
    kind: str                      # KIND_OBS
    tile_dist: dict[str, int] | None   # 牌名 → 张数（分布，非点估计）
    payload: dict[str, Any]        # 结构化引用（键值拷贝，勿存活对象）
    source: str                    # vision | hand_stab | memory | live_hint


@dataclass
class CandidateEvent:
    ceid: int
    t_first: float
    t_last: float
    kind: str                      # discard | meld_claim
    posterior: dict[str, float]    # 牌名 → 后验（第一版：等权 1/n 或确认牌名 1.0）
    evidence: list[int]            # observation oid
    status: str                    # open | settled | unknown | absorbed
    track_id: int | None
    seq: int | None
    box: list[float] | None
    anchor_oid: int | None = None  # 消费的 hand hint（观测 id）
    source: str = "table"          # table | hand_inferred
    confirmed_names: int = 0       # 确认态观测里出现过的牌名数
    closed_reason: str = ""
    hand_provenance: bool = False  # 曾吸收同名手牌差分候选（手侧证据旁证）


@dataclass
class LedgerRow:
    lid: int
    kind: str                      # KIND_ROW
    tile: str
    posterior: dict[str, float]
    seq: int | None
    first_t: float
    t_settled: float
    owner: str                     # 归属（第一版沿用 memory zone/""，不做轮转求解）
    owner_source: str
    reason_code: str               # unknown 行必填；discard 行 ""
    evidence: list[int]            # candidate ceid
    track_id: int | None
    claimed_by: str = ""           # 副露玩家（行保留但标注被拿走）
    anchor_oid: int | None = None
    anchor_tile: str = ""


@dataclass
class TrackLink:
    linkid: int
    t: float
    left: tuple[str, Any]          # ("track",id) ("observation",oid) ("candidate",ceid) ("ledger",lid) ("hint",oid)
    right: tuple[str, Any]
    kind: str                      # provenance | consumes_hint | claim | supersedes | dead_ledger_assoc | hint_expired
    reason: str = ""


class EventShadow:
    """A+D 合并影子求解器（第一版：multi-change 拆分 / hint 队列 / 延迟落定）。"""

    def __init__(self, *, settle_delay_s: float = 2.0, deadline_s: float = 8.0,
                 hand_window_s: float = 5.0, anchor_pos_window: int = 4,
                 log_path: str | Path | None = None) -> None:
        self.settle_delay_s = float(settle_delay_s)
        self.deadline_s = float(deadline_s)
        self.hand_window_s = float(hand_window_s)
        self.anchor_pos_window = int(anchor_pos_window)
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("", encoding="utf-8")   # 每次重放从头写，保证可复现
        self.observations: list[Observation] = []
        self.candidates: list[CandidateEvent] = []
        self.rows: list[LedgerRow] = []
        self.links: list[TrackLink] = []
        self.hints: list[dict[str, Any]] = []          # {oid,t,tile,consumed_by,expired}
        self._by_track: dict[int, CandidateEvent | LedgerRow] = {}
        self._meld_rows: dict[Any, int] = {}           # meld id → lid
        self._prev_hand: Counter[str] | None = None
        self._emitted_keys: dict[tuple[Any, Any], int] = {}  # 恰一行守卫：键 → 已发 ledger lid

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
        # 1) 观测入账：手牌多重集 / hint / 桌面候选 / 副露 / 轮转
        if hand_tiles is not None:
            dist = Counter(str(x) for x in hand_tiles if str(x or ""))
            self._append_obs(t, "hand_multiset", dict(dist),
                             {"n": sum(dist.values())}, "hand_stab")
            self._hand_diff_candidates(t, dist)
            self._prev_hand = dist
        if hand_hint:
            hint = {"oid": len(self.hints) + 1, "t": round(t, 3),
                    "tile": str(hand_hint), "consumed_by": None, "expired": False}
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
        # 2) hint FIFO 消费（牌名 + 时间窗）
        self._consume_hints(t)
        # 3) 延迟落定 / 截止转 unknown
        self._settle_pass(t)
        # 4) DeadLedger 假 id 显式关联（只读比对，不改任何生产行）
        self._dead_ledger_assoc(t, greedy_history)
        return self.summary()

    # ---- 求解 1：multi-change 手牌多重集软约束拆分 --------------------------
    def _hand_diff_candidates(self, t: float, dist: Counter[str]) -> None:
        prev = self._prev_hand
        self._prev_hand = dist
        if prev is None:
            return
        removed = prev - dist
        added = dist - prev
        if not removed:
            return
        # 守恒软约束：同名移除+加入对消（检测抖动/重排），剩余移除才是候选"从手里打出去"
        net_removed = Counter(removed)
        pair_off = added & net_removed
        net_removed.subtract(pair_off)
        if not net_removed:
            return
        n = sum(net_removed.values())
        # 每个被移除的"张"各产一个候选，后验单牌化（多重集差分本身就确定了牌名）。
        # multi-change 的"整段分布"记录在观测里（下方 hand_multiset 观测），不塞进
        # 候选后验——否则桌面候选按 `tile in posterior` 吸收时会把全部差分候选一并吞掉
        # （1710 合成自检 C 暴露的 bug：2万/白板 因此没有落显式 unknown 行）。
        for tile, cnt in net_removed.items():
            for _ in range(cnt):
                # 抖颤合并：同名候选仍 open 且近时刻（识别恢复又移除 = 同一事件），
                # 不新建候选——治手牌逐帧抖动导致同一手牌差分被反复计候选（1710 C4 主因）。
                merged = False
                for c in self.candidates:
                    if c.source == "hand_inferred" and c.status == "open" and tile in c.posterior \
                            and 0.0 <= (t - c.t_first) <= 4.0:
                        c.t_last = round(t, 3)
                        merged = True
                        break
                if merged:
                    continue
                # 前置查重：桌面已有同名同刻（±4s）候选或落定行 → 这次手牌差分已计入
                # 该事件，不新建候选（治 1710 C4 的 uH-dT/uH-uT 型重复：手检滞后于
                # 桌面落定时重复计一次出牌）。
                dup_table = False
                for ent in self._by_track.values():
                    if isinstance(ent, LedgerRow):
                        if str(ent.tile) == tile and abs(float(ent.first_t) - t) <= 4.0:
                            dup_table = True
                            break
                    elif ent.status == "open" and tile in ent.posterior \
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
                            break  # rows 按落定时间递增，早停
                if dup_table:
                    continue
                ce = CandidateEvent(
                    len(self.candidates) + 1, round(t, 3), round(t, 3), "discard",
                    {tile: 1.0},
                    [], "open", None, None, None,
                    source="hand_inferred", confirmed_names=0,
                )
                self.candidates.append(ce)
                self._log({"tab": "candidate", **ce.__dict__})
        if n > 1:
            self._append_obs(t, "hand_multiset", dict(net_removed),
                             {"multi_change": n, "pair_off": dict(pair_off)}, "hand_stab")
        # 差分推断与后续桌面候选/副露的挂接在 _table_candidate / hint 消费里做

    # ---- 求解 2（消费侧）+ 桌面对象：候选建立与合并 ------------------------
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
            return  # 假 id 走 _dead_ledger_assoc；影子本体只认真实轨迹
        claimed = bool(r.get("claimed"))
        melded = bool(r.get("meld")) or r.get("meld_id") is not None
        if melded:
            return  # 副露成员不是打牌，由 _meld_row 恰一行
        confirmed = bool(r.get("confirmed")) and not bool(r.get("tentative"))
        predeal = bool(r.get("predeal"))
        if predeal:
            return
        existing = self._by_track.get(tid)
        if isinstance(existing, LedgerRow):
            # 已落定：后来帧不再改写（append-only）；只在被副露拿走时标注
            if claimed and not existing.claimed_by:
                existing.claimed_by = str(r.get("claimed_by") or "?")
                self._append_link(t, ("ledger", existing.lid), ("track", tid),
                                  "claim", REASON_CODES["meld_absorbed"])
            return
        if existing is None:
            try:
                first_hint = round(float(r.get("first_t") or t), 3)
            except (TypeError, ValueError):
                first_hint = round(t, 3)
            # 轨碎片别名吸收：感知轨重编号（遮挡后另起新 track）但牌名与首刻几乎相同
            # → 不建新候选，新 track 经 TrackLink 关联到既有候选/行（恰一行）。
            # 治 1710 真缓存 C4 主因：TableMemory 轨链重链产生的碎片轨各落一行。
            if tile:
                alias = self._find_alias(tid, tile, first_hint)
                if alias is not None:
                    ent, lid = alias
                    self._by_track[tid] = ent
                    self._append_link(t, ("track", tid),
                                      ("ledger", lid) if lid is not None else ("candidate", ent.ceid),
                                      "alias_of", "同名同首刻轨碎片（感知重编号），恰一行")
                    if claimed:
                        row = next((r for r in self.rows if r.lid == lid), None) if lid is not None else None
                        if row is not None and not row.claimed_by:
                            row.claimed_by = str(r.get("claimed_by") or "?")
                            self._append_link(t, ("ledger", row.lid), ("track", tid),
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
                source="table", confirmed_names=1 if (confirmed and tile) else 0,
            )
            self.candidates.append(ce)
            self._by_track[tid] = ce
            self._log({"tab": "candidate", **ce.__dict__})
            # 挂接早先的手牌差分候选（同牌名 + 时间最近，1:1——每个桌面候选最多吸收
            # 一个同名差分候选拷贝，其余保留，防 multi-change 全吞）。多重集差分本身
            # 已按"张"计候选，同名多张时桌面每张各吸收一份，无需再查当前手牌。
            if tile:
                for c in self.candidates:
                    if c is ce or c.track_id is not None or c.status != "open":
                        continue
                    if tile in c.posterior and abs(c.t_first - first_t) <= 4.0:
                        self._append_link(t, ("candidate", c.ceid), ("candidate", ce.ceid),
                                          "provenance", "手牌差分先于桌面轨迹")
                        if c.anchor_oid is not None and ce.anchor_oid is None:
                            ce.anchor_oid = c.anchor_oid  # 锚随候选转移（hint 绑事件不绑槽）
                            self._append_link(t, ("hint", c.anchor_oid),
                                              ("candidate", ce.ceid), "consumes_hint",
                                              "锚随被吸收候选转移")
                            for h in self.hints:
                                if h["oid"] == c.anchor_oid:
                                    h["consumed_by"] = ce.ceid
                        ce.hand_provenance = True
                        c.status = "absorbed"
                        c.closed_reason = "并入桌面轨迹候选"
                        break
        else:
            ce = existing
            ce.t_last = round(t, 3)
            if tile:
                # 暂定期牌名可随观测更新（后验取确认态观测众数）；落定后不再更新
                if confirmed:
                    if str(max(ce.posterior, key=ce.posterior.get) if ce.posterior else "") != tile:
                        ce.hand_provenance = False  # 换名即旧手侧旁证失效
                    ce.posterior = {tile: 1.0}
                    ce.confirmed_names += 1
                elif not ce.posterior:
                    ce.posterior = {tile: 1.0}
            obs = self._append_obs(t, "table_candidate", {tile: 1} if tile else None,
                                   {"track_id": tid, "confirmed": confirmed}, "vision")
            ce.evidence.append(obs.oid)

    def _find_alias(self, tid: int, tile: str, first_hint: float) -> tuple[CandidateEvent | LedgerRow, int | None] | None:
        """找同名同首刻（±1.5s）的既有候选/落定行（不同 track_id）——轨碎片别名。"""
        for other_tid, ent in self._by_track.items():
            if other_tid == tid:
                continue
            if isinstance(ent, LedgerRow):
                if str(ent.tile) == tile and abs(float(ent.first_t) - float(first_hint)) <= 1.5:
                    return ent, ent.lid
            elif ent.status in ("open", "settled", "unknown"):
                if tile in ent.posterior and abs(float(ent.t_first) - float(first_hint)) <= 1.5:
                    return ent, None
        return None

    def _meld_row(self, t: float, m: Mapping[str, Any]) -> None:
        mid = m.get("id")
        if mid is None or mid in self._meld_rows:
            return  # 每 claim 型副露恰 1 行
        tiles = [str(x) for x in (m.get("tiles") or ([m.get("tile")] if m.get("tile") else []))]
        action = str(m.get("action") or "meld")
        player = str(m.get("player") or "")
        from_player = str(m.get("from_player") or "")
        # 无 prev 证据时不猜 from_player，也不丢行：显式 unknown 字段（对齐裁决 §2-①）
        row = LedgerRow(
            len(self.rows) + 1, "meld", str(m.get("tile") or (tiles[0] if tiles else "")),
            {x: 1.0 for x in tiles} if tiles else {}, None,
            round(float(m.get("t") or t), 3), round(t, 3),
            owner=player,
            owner_source=str(m.get("source") or "memory"),
            reason_code="" if from_player else "meld_from_player_unknown",
            evidence=[], track_id=None,
        )
        row.claimed_by = from_player  # meld 行的 claimed_by 语义 = 被吃的弃牌来源（空=未知）
        self.rows.append(row)
        self._meld_rows[mid] = row.lid
        self._log({"tab": "ledger", **row.__dict__})
        for tid in (m.get("track_ids") or []):
            try:
                tid = int(tid)
            except (TypeError, ValueError):
                continue
            ent = self._by_track.get(tid)
            if isinstance(ent, LedgerRow) and not ent.claimed_by:
                ent.claimed_by = player or "?"
                self._append_link(t, ("ledger", ent.lid), ("ledger", row.lid),
                                  "claim", REASON_CODES["meld_absorbed"])

    # ---- 求解 2：hint 队列消费 ---------------------------------------------
    def _consume_hints(self, t: float) -> None:
        for h in self.hints:
            if h["consumed_by"] is not None:
                continue
            # 每帧都尝试匹配（窗口由候选 first_t 与 hint 时间的距离保证）；
            # 若等 hint 满窗再消费，候选往往已先落定，锚就丢了（1710 合成 C 暴露）。
            best: CandidateEvent | None = None
            for ce in self.candidates:
                if ce.status != "open" or ce.anchor_oid is not None:
                    continue
                if h["tile"] not in ce.posterior:
                    continue  # 牌名不匹配（含无牌名候选）不参与消费
                # hint 发生在出牌被手检出的瞬间：候选 first_t 应落在 hint 前后窗口
                if not (h["t"] - self.hand_window_s <= ce.t_first <= h["t"] + self.hand_window_s):
                    continue
                # 优先绑真实桌面轨迹候选，其次才是手牌差分推断候选
                key = (1 if ce.source == "table" else 0, ce.t_first)
                if best is None or key > (1 if best.source == "table" else 0, best.t_first):
                    best = ce
            if best is not None:
                best.anchor_oid = h["oid"]
                if h["tile"] in best.posterior:
                    pass  # 牌名已含于后验：anchor 只加锚证据，不改后验
                elif not best.posterior:
                    best.posterior = {h["tile"]: 1.0}
                h["consumed_by"] = best.ceid
                self._append_link(t, ("hint", h["oid"]), ("candidate", best.ceid), "consumes_hint")
            elif t - h["t"] > self.deadline_s:
                h["expired"] = True
                self._append_link(t, ("hint", h["oid"]), ("candidate", None),
                                  "hint_expired", REASON_CODES["hint_unmatched"])

    # ---- 求解 3：延迟落定 / 截止 unknown ------------------------------------
    def _settle_pass(self, t: float) -> None:
        max_first = max((c.t_first for c in self.candidates if c.status == "open"),
                        default=-1.0)
        for ce in self.candidates:
            if ce.status != "open":
                continue
            later_discard = max_first > ce.t_first + 0.25      # 后面又有新牌上桌
            old_enough = (t - ce.t_first) >= self.settle_delay_s
            if not later_discard and not old_enough:
                continue
            tile = max(ce.posterior, key=ce.posterior.get) if ce.posterior else ""
            # 手检锚 = 一种确认（HandStabilizer 检出"从手里少这张并打出"，DS 红队认定
            # hand 为最强归属证据）：锚牌名与候选牌名一致时视同确认，落带锚 discard 行。
            anchored_tile = bool(tile) and any(
                h["oid"] == ce.anchor_oid and h["tile"] == tile for h in self.hints)
            if ce.source == "table" and tile and (ce.confirmed_names > 0 or anchored_tile):
                status, reason = "settled", ""
            elif ce.confirmed_names == 0 and (t - ce.t_first) >= self.deadline_s:
                status, reason = "unknown", ("no_tile_evidence" if not tile else "expired_unsettled")
            elif ce.source == "hand_inferred" and anchored_tile:
                status, reason = "settled", ""   # 手牌差分 + 手检锚 = 完整手侧证据链
            elif ce.source == "hand_inferred":
                status, reason = "unknown", "hand_inferred_no_track"
            elif t - ce.t_first >= self.deadline_s:
                status, reason = "unknown", "expired_unsettled"
            else:
                continue  # 未到期暂不处理
            prev_lid = self._key_taken(ce)
            if prev_lid is not None:
                # 恰一行守卫：同键已有行 → 不追加第二行；锚/证据挂回原行（TrackLink 显式）。
                # append-only 语义：不改原行内容，只补 anchor（原行 anchor 空时）与 link。
                if ce.anchor_oid is not None:
                    orig = next((r for r in self.rows if r.lid == prev_lid), None)
                    if orig is not None and orig.anchor_oid is None:
                        orig.anchor_oid = ce.anchor_oid
                        orig.anchor_tile = str(next(
                            (h["tile"] for h in self.hints if h["oid"] == ce.anchor_oid), ""))
                self._append_link(t, ("candidate", ce.ceid), ("ledger", prev_lid),
                                  "supersedes", "同键已有账本行（恰一行守卫）")
                ce.status = "absorbed"
                ce.closed_reason = "同键已有账本行（恰一行守卫）"
                continue
            row = LedgerRow(
                len(self.rows) + 1, "discard" if status == "settled" else "unknown",
                tile, dict(ce.posterior), ce.seq, ce.t_first, round(t, 3),
                owner="", owner_source="shadow_v1",
                reason_code=reason, evidence=[ce.ceid], track_id=ce.track_id,
                anchor_oid=ce.anchor_oid,
                anchor_tile=str(next((h["tile"] for h in self.hints if h["oid"] == ce.anchor_oid), "")),
            )
            self.rows.append(row)
            ce.status = status
            self._register_key(ce, row.lid)
            self._log({"tab": "ledger", **row.__dict__})
            # 后锚迟到：hint 晚于候选落定时补绑该行（治 1710 真缓存 hint 多在候选
            # 落定之后出现/到期、锚全丢的 C1 主因）。同名未消费 hint 优先取最近落定的行。
            if row.anchor_oid is None:
                late = None
                for h in self.hints:
                    if h["consumed_by"] is not None:
                        continue
                    if h["tile"] != tile:
                        continue
                    if not (ce.t_first - self.hand_window_s <= h["t"] <= t + 0.5):
                        continue
                    if late is None or h["t"] > late["t"]:
                        late = h
                if late is not None:
                    row.anchor_oid = late["oid"]
                    row.anchor_tile = late["tile"]
                    late["consumed_by"] = ce.ceid
                    self._append_link(t, ("hint", late["oid"]), ("ledger", row.lid),
                                      "consumes_hint", "锚迟到补绑（行已落定）")
            if ce.track_id is not None:
                self._by_track[ce.track_id] = row
                # 桌面轨迹落定 → 吸收同牌名近时刻的未落定手牌差分候选（防"一次出牌两行"）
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
                            break  # 1:1 吸收，防 multi-change 全吞

    def _key_taken(self, ce: CandidateEvent) -> int | None:
        """恰一行守卫：返回已占键的 ledger lid，None = 键未占用（并登记）。"""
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
            return lid if lid >= 0 else -1  # -1 = 占位但行未成（保守视为已占）
        self._emitted_keys[key] = -1
        return None

    def flush_open(self, t: float) -> None:
        """重放收尾：仍 open 的候选统一转显式 unknown 行（D 方案核心——不丢行）。"""
        for ce in self.candidates:
            if ce.status != "open":
                continue
            tile = max(ce.posterior, key=ce.posterior.get) if ce.posterior else ""
            prev_lid = self._key_taken(ce)
            if prev_lid is not None:
                if ce.anchor_oid is not None:
                    orig = next((r for r in self.rows if r.lid == prev_lid), None)
                    if orig is not None and orig.anchor_oid is None:
                        orig.anchor_oid = ce.anchor_oid
                        orig.anchor_tile = str(next(
                            (h["tile"] for h in self.hints if h["oid"] == ce.anchor_oid), ""))
                self._append_link(float(t), ("candidate", ce.ceid), ("ledger", prev_lid),
                                  "supersedes", "同键已有账本行（恰一行守卫）")
                ce.status = "absorbed"
                ce.closed_reason = "同键已有账本行（恰一行守卫）"
                continue
            reason = "expired_unsettled" if tile else "no_tile_evidence"
            if ce.source == "hand_inferred":
                reason = "hand_inferred_no_track"
            lid = len(self.rows) + 1
            self._register_key(ce, lid)
            row = LedgerRow(
                lid, "unknown", tile, dict(ce.posterior), ce.seq,
                ce.t_first, round(float(t), 3), "", "shadow_v1", reason,
                [ce.ceid], ce.track_id, anchor_oid=ce.anchor_oid,
            )
            self.rows.append(row)
            ce.status = "unknown"
            self._log({"tab": "ledger", **row.__dict__})

    def _register_key(self, ce: CandidateEvent, lid: int) -> None:
        """把 _key_taken 的占位 (-1) 更新为真实 lid，供后续守卫回填锚。"""
        if ce.track_id is not None:
            key = ("track", ce.track_id)
            if self._emitted_keys.get(key) == -1:
                self._emitted_keys[key] = lid
        else:
            tile = max(ce.posterior, key=ce.posterior.get) if ce.posterior else ""
            key = ("hand", str(tile), int(round(ce.t_first)))
            if self._emitted_keys.get(key) == -1:
                self._emitted_keys[key] = lid

    # ---- DeadLedger 假 id 显式建模（TrackLink，只读） -----------------------
    def _dead_ledger_assoc(self, t: float, greedy_history: Sequence[Mapping[str, Any]]) -> None:
        for r in greedy_history:
            try:
                tid = int(r.get("track_id") or 0)
            except (TypeError, ValueError):
                continue
            if tid < DEAD_LEDGER_ID_BASE:
                continue
            lid = tid - DEAD_LEDGER_ID_BASE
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
        settled = [r for r in self.rows if r.kind == "discard"]
        unknown = [r for r in self.rows if r.kind == "unknown"]
        meld = [r for r in self.rows if r.kind == "meld"]
        anchored = [r for r in settled if r.anchor_oid]
        open_c = [c for c in self.candidates if c.status == "open"]
        return {
            "observations": len(self.observations),
            "candidates": len(self.candidates),
            "rows_discard": len(settled),
            "rows_unknown": len(unknown),
            "rows_meld": len(meld),
            "links": len(self.links),
            "hints_total": len(self.hints),
            "hints_consumed": sum(1 for h in self.hints if h["consumed_by"]),
            "hints_expired": sum(1 for h in self.hints if h["expired"]),
            "anchor_rows": len(anchored),
            "open_candidates": len(open_c),
        }

    def dump_tables(self) -> dict[str, Any]:
        return {
            "observations": [o.__dict__ for o in self.observations],
            "candidates": [c.__dict__ for c in self.candidates],
            "ledger_rows": [r.__dict__ for r in self.rows],
            "track_links": [l.__dict__ for l in self.links],
            "hints": [dict(h) for h in self.hints],
        }

    @staticmethod
    def dump_hash(tables: Mapping[str, Any]) -> str:
        blob = json.dumps(tables, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def replay_log(log_path: str | Path, **kw: Any) -> EventShadow:
    """从证据日志离线重放（同输入同输出）。日志 = apply_frame 前的帧证据 JSONL。

    证据行格式：{"t":..., "tracked_rows":[...], "hand_tiles":[...], "hand_hint":..,
                 "melds":[...], "turn":{...}, "greedy_history":[...]}
    """
    shadow = EventShadow(**kw)
    last_t = 0.0
    with Path(log_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("tab"):
                continue  # 影子内部日志行（非证据帧）跳过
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
