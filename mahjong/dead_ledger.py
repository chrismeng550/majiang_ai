# -*- coding: utf-8 -*-
"""增量死牌账本（DeadLedger）。

范式：打过且没人要的牌就是「死牌」；准确识别入帐后不再重新识别，
后续每帧只做「当前观测 vs 已记录死牌锚点」的增量差集，只处理新增候选。

死牌四不变（自动过程永不违反）：
  1. 不改名：已入帐 DEAD 的 tile 永不被后续观测/置信度/refresh/reid 改写；
  2. 不删除：漏检、遮挡、手牌带扫过、镜头移动都不自动删除；
  3. 不换序：入帐时分配单调递增永不复用的 seq，snapshot() 永远按 seq 升序；
  4. 不被副本上限/去重顶掉：同牌达 copies_limit 后新候选标 overflow 留候选池自然淘汰。

唯一人工通道：user_fix(ledger_id, tile=..., remove=...)。
本模块纯 Python 逻辑，不调用任何视觉模型。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .table_memory import warp_box
from .table_regions import meld_zone_of_box

_NO_NAME = ("", "?", None)


@dataclass
class DeadLedgerConfig:
    # ---- 契约固定字段（签名与默认值一字不差） ----
    match_px: float = 45.0
    cand_match_px: float = 50.0
    window_s: float = 3.0
    min_hits: int = 3
    min_vote_share: float = 0.7
    settle_dist_px: float = 25.0
    hand_band_y_ratio: float = 0.64
    cand_ttl_s: float = 4.0
    copies_limit: int = 4
    claim_policy: str = "keep"          # "keep" | "hide_river_keep_pool"
    enable_claim: bool = True           # 评测时对比 enable_claim True/False
    # ---- 可调物理/概率参数（非写死坐标/时间→牌名） ----
    min_sharpness_vote: float = 40.0    # 模糊帧不给牌名票
    min_quality_vote: float = 0.0       # 低于此质量不给牌名票
    min_top_score: float = 0.0          # 入帐时 top 牌名平均票权重下限
    min_age_s: float = 0.0              # 候选首见到入帐的最小持续时间
    min_settle_obs: int = 2             # 静止判定所需的最近观测数
    ema_alpha: float = 0.25             # 死牌锚点平滑系数
    ema_max_shift_tiles: float = 0.25   # 单帧锚点平滑最大偏移（牌宽倍数）
    vote_sharpness_cap: float = 600.0   # 清晰度权重归一化上限
    vote_det_base: float = 0.5          # 检测置信度权重基线
    claim_min_age_s: float = 3.0        # 死牌入帐多久后才允许判副露认领
    claim_move_dist_px: float = 180.0   # 附近出现副露组合的搜索半径
    claim_min_meld_rows: int = 2        # 认定副露形成所需的最少邻域副露带行
    min_dead_spacing_tiles: float = 0.0 # 新死牌与已有死牌的最小中心距（牌宽倍数）；0=不额外阻止
    min_det_agree: float = 0.0          # 入帐时「检测名 == 分类名」的观测占比下限（通用一致性门）
    repeat_obs_discount: float = 1.0    # 连续同特征重复观测的证据折扣（1=不折扣；<1 抑制重复框刷票）


@dataclass
class _Candidate:
    cid: int
    box: list[float]
    anchor: list[float]
    first_t: float
    last_t: float
    hits: int = 0
    votes: dict[str, float] = field(default_factory=dict)
    obs: deque = field(default_factory=deque)   # (t, tile, weight, box, det_tile, sharpness, quality)
    overflow: bool = False
    overflow_counted: bool = False
    last_pos_only_t: float = -1.0


@dataclass
class _DeadRow:
    row: dict[str, Any]
    last_seen_t: float
    observations: deque = field(default_factory=deque)  # 仅诊断用，不参与改名


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = _center(a)
    bx, by = _center(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _box_w(box: Sequence[float]) -> float:
    return max(20.0, float(box[2]) - float(box[0]))


def _row_vote_weight(r: Mapping[str, Any], cfg: DeadLedgerConfig) -> float:
    """通用质量权重：置信度 + 清晰度 + 质量综合，模糊帧不给牌名票。"""
    try:
        sharp = float(r.get("sharpness") or 0.0)
    except (TypeError, ValueError):
        sharp = 0.0
    try:
        qual = float(r.get("quality") or 0.0)
    except (TypeError, ValueError):
        qual = 0.0
    if sharp < cfg.min_sharpness_vote or qual < cfg.min_quality_vote:
        return 0.0
    try:
        det = float(r.get("det_conf") or r.get("conf") or 0.0)
    except (TypeError, ValueError):
        det = 0.0
    try:
        cls_c = float(r.get("cls_conf") or 0.0)
    except (TypeError, ValueError):
        cls_c = 0.0
    conf = 0.5 * det + 0.5 * max(det, cls_c)
    sharp_w = min(1.0, max(0.25, sharp / max(1.0, cfg.vote_sharpness_cap)))
    qual_w = min(1.0, max(0.25, qual)) if qual > 0.0 else 1.0
    return max(0.05, cfg.vote_det_base + conf) * sharp_w * qual_w


class DeadLedger:
    """增量死牌账本：每帧仅做差集，主列表只增不减（仅 user_fix 可人工改/删）。"""

    def __init__(self, cfg: DeadLedgerConfig | None = None, *, frame_w: int = 1920, frame_h: int = 1080):
        self.cfg = cfg or DeadLedgerConfig()
        if self.cfg.claim_policy not in ("keep", "hide_river_keep_pool"):
            raise ValueError(f"unknown claim_policy: {self.cfg.claim_policy}")
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)
        self._dead: list[_DeadRow] = []
        self._cands: list[_Candidate] = []
        self._next_seq = 1
        self._next_ledger_id = 1
        self._next_cid = 1
        self._version = 0
        self._removed_user: list[dict[str, Any]] = []
        self._admission_debug: dict[int, dict[str, Any]] = {}
        self._pending_removed_ids: list[int] = []
        self._pending_updated_ids: list[int] = []
        self._stats: dict[str, int] = {
            "admitted": 0,
            "candidates_now": 0,
            "overflow_rejected": 0,
            "cand_created": 0,
            "cand_expired": 0,
            "claim_events": 0,
            "user_fix_count": 0,
            "dead_obs_matched": 0,
        }

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------
    def update(
        self,
        t: float,
        rows: list[dict],
        motion=None,
        hand_boxes: list | None = None,
    ) -> dict:
        """增量处理一帧，返回本帧相对上一帧的增量 delta。"""
        cfg = self.cfg
        t = float(t)
        base_version = self._version
        self._version += 1
        rows = list(rows or [])
        added: list[dict] = []
        claimed: list[dict] = []

        # 1) 运动补偿：只变换锚点框位置，绝不动 seq / tile / first_t / confirmed_t
        if motion is not None:
            for d in self._dead:
                wb = warp_box(d.row["box"], motion)
                if wb is not None:
                    d.row["box"] = wb
            for c in self._cands:
                wb = warp_box(c.box, motion)
                if wb is not None:
                    c.box = wb
                    c.anchor = wb

        # 2) 已入帐死牌一对一匹配：只更新观测时间/位置，绝不改牌名
        used_row = [False] * len(rows)
        dead_pairs = self._greedy_match(rows, [d.row["box"] for d in self._dead], cfg.match_px, used_row)
        for di, ri in dead_pairs:
            d = self._dead[di]
            r = rows[ri]
            d.last_seen_t = t
            self._stats["dead_obs_matched"] += 1
            nb = list(r.get("box") or d.row["box"])
            if len(nb) >= 4:
                max_shift = cfg.ema_max_shift_tiles * _box_w(d.row["box"])
                cx, cy = _center(d.row["box"])
                nx, ny = _center(nb)
                dx, dy = nx - cx, ny - cy
                dd = (dx * dx + dy * dy) ** 0.5
                if dd > max_shift and dd > 1e-6:
                    scale = max_shift / dd
                    dx, dy = dx * scale, dy * scale
                a = cfg.ema_alpha
                cx += a * dx
                cy += a * dy
                w, h = float(d.row["box"][2]) - float(d.row["box"][0]), float(d.row["box"][3]) - float(d.row["box"][1])
                d.row["box"] = [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
            d.observations.append((t, str(r.get("tile") or "")))
            if len(d.observations) > 32:
                d.observations.popleft()

        # 3) 剩余增量行 → 候选池（入帐前过滤手牌带/副露带/问号）
        hand_boxes = list(hand_boxes or [])
        for ri, r in enumerate(rows):
            if used_row[ri]:
                continue
            box = r.get("box")
            if not box or len(box) < 4:
                continue
            cx, cy = _center(box)
            if cy / max(1.0, float(self.frame_h)) >= cfg.hand_band_y_ratio:
                continue
            if self._in_hand_boxes(cx, cy, hand_boxes):
                continue
            if meld_zone_of_box(box, self.frame_w, self.frame_h):
                continue
            tile = str(r.get("tile") or "")
            weight = _row_vote_weight(r, cfg) if tile not in _NO_NAME else 0.0
            used_row[ri] = True
            ci = self._match_candidate(cx, cy, cfg.cand_match_px)
            if ci is None:
                cand = _Candidate(
                    cid=self._next_cid, box=list(box), anchor=list(box),
                    first_t=t, last_t=t,
                )
                self._next_cid += 1
                self._cands.append(cand)
                self._stats["cand_created"] += 1
            else:
                cand = self._cands[ci]
                cand.last_t = t
                # 未入帐候选允许跟随小幅位置更新，保持锚点居中
                if _dist(cand.anchor, box) <= cfg.settle_dist_px * 2.0:
                    cand.box = list(box)
            det_tile = str(r.get("det_tile") or "")
            sharp = float(r.get("sharpness") or 0.0)
            qual = float(r.get("quality") or 0.0)
            if cand.obs and cfg.repeat_obs_discount < 1.0:
                last = cand.obs[-1]
                if (last[1] == tile and last[4] == det_tile
                        and abs(last[5] - sharp) < 1.0 and abs(last[6] - qual) < 0.01):
                    weight *= cfg.repeat_obs_discount
            cand.obs.append((t, tile, weight, list(box), det_tile, sharp, qual))
            if tile not in _NO_NAME and weight > 0.0:
                cand.hits += 1
                cand.votes[tile] = cand.votes.get(tile, 0.0) + weight
            else:
                cand.last_pos_only_t = t

        # 4) 候选晋升（窗口内命中 + 票数占比 + 静止 + 副本上限）
        admit_ids = []
        for ci, cand in enumerate(self._cands):
            while cand.obs and t - cand.obs[0][0] > cfg.window_s:
                cand.obs.popleft()
            # 只统计时间窗口内的观测票数（跨窗旧票不参与当前决策）
            votes: dict[str, float] = {}
            for o in cand.obs:
                if o[1] not in _NO_NAME and o[2] > 0.0:
                    votes[o[1]] = votes.get(o[1], 0.0) + o[2]
            if not votes:
                continue
            top_tile, top_w = max(votes.items(), key=lambda kv: (kv[1], kv[0]))
            share = top_w / max(1e-9, sum(votes.values()))
            named_obs = [o for o in cand.obs if o[1] == top_tile and o[2] > 0.0]
            hits = len(named_obs)
            cand.overflow = False
            if self._count_dead(top_tile) >= cfg.copies_limit:
                cand.overflow = True
                if not cand.overflow_counted:
                    cand.overflow_counted = True
                    self._stats["overflow_rejected"] += 1
                continue
            # 空间互斥：防止同一张牌的重复框/宽框在邻近位置被重复入帐为多条死牌
            if cfg.min_dead_spacing_tiles > 0.0:
                cx, cy = _center(cand.obs[-1][3])
                tw = _box_w(cand.obs[-1][3])
                min_gap = cfg.min_dead_spacing_tiles * tw
                if any(math.hypot(cx - _center(d.row["box"])[0], cy - _center(d.row["box"])[1]) < min_gap
                       for d in self._dead):
                    continue
            if hits < cfg.min_hits or share < cfg.min_vote_share:
                continue
            if t - cand.first_t < cfg.min_age_s:
                continue
            avg_score = top_w / max(1, hits)
            if avg_score < cfg.min_top_score:
                continue
            if cfg.min_det_agree > 0.0:
                agree = sum(1 for o in named_obs if o[4] == top_tile) / max(1, len(named_obs))
                if agree < cfg.min_det_agree:
                    continue
            # 静止门槛：最近观测相对锚点、以及最近两次观测中心位移都要稳定
            if _dist(cand.anchor, cand.obs[-1][3]) > cfg.settle_dist_px:
                continue
            if len(named_obs) >= cfg.min_settle_obs:
                recent = named_obs[-cfg.min_settle_obs:]
                if any(_dist(recent[k - 1][3], recent[k][3]) > cfg.settle_dist_px
                       for k in range(1, len(recent))):
                    continue
            top_obs = max(named_obs, key=lambda o: o[2])
            admit_ids.append((ci, top_tile, avg_score, share, top_obs))

        # 按候选创建顺序（cid）入帐，保证 seq 单调稳定
        admit_ids.sort(key=lambda x: self._cands[x[0]].cid)
        for ci, top_tile, avg_score, share, top_obs in admit_ids:
            cand = self._cands[ci]
            lid = self._next_ledger_id
            self._next_ledger_id += 1
            seq = self._next_seq
            self._next_seq += 1
            row = {
                "ledger_id": lid,
                "track_id": lid + 10_000_000,
                "tile": top_tile,
                "box": [float(v) for v in cand.box],
                "seq": seq,
                "first_t": round(float(cand.first_t), 3),
                "confirmed_t": round(float(t), 3),
                "t": round(float(t), 3),
                "status": "DEAD",
                "claimed": False,
                "meld": False,
                "predeal": False,
                "marked": False,
                "locked": True,
                "tentative": False,
                "user_fixed": False,
                "source": "dead_ledger",
                "zone": "未归属",
            }
            d = _DeadRow(row=row, last_seen_t=t)
            d.observations.append((t, top_tile, round(avg_score, 3), round(share, 3)))
            # 注意：top_obs 必须在候选循环内按各自 cand 计算好随 admit_ids 传入，
            # 不能在这里引用外层循环残留变量 named_obs（否则调试信息张冠李戴）。
            self._admission_debug[lid] = {
                "votes": {str(k): round(float(v), 3) for k, v in sorted(votes.items(), key=lambda kv: -kv[1])},
                "share": round(share, 3), "avg_score": round(avg_score, 3),
                "top_det_tile": top_obs[4], "sharpness": round(top_obs[5], 1),
                "quality": round(top_obs[6], 3), "hits": hits,
            }
            self._dead.append(d)
            self._stats["admitted"] += 1
            added.append(dict(row))

        admit_cids = {self._cands[ci].cid for ci, _, _, _, _ in admit_ids}
        self._cands = [c for c in self._cands if c.cid not in admit_cids]

        # 5) 保守副露认领（单向迁移，绝不回退）
        if cfg.enable_claim:
            meld_obs = []
            for r in rows:
                b = r.get("box")
                if not b or len(b) < 4:
                    continue
                if meld_zone_of_box(b, self.frame_w, self.frame_h):
                    tile = str(r.get("tile") or "")
                    if tile not in _NO_NAME:
                        meld_obs.append((t, _center(b), tile))
            for d in self._dead:
                if d.row["status"] == "CLAIMED_MELD" or d.row["user_fixed"]:
                    continue
                if t - d.row["confirmed_t"] < cfg.claim_min_age_s:
                    continue
                if t - d.last_seen_t < cfg.claim_min_age_s:
                    continue
                dx, dy = _center(d.row["box"])
                near = [m for m in meld_obs
                        if m[0] >= d.last_seen_t
                        and ((m[1][0] - dx) ** 2 + (m[1][1] - dy) ** 2) ** 0.5 <= cfg.claim_move_dist_px]
                if len({m[2] for m in near}) >= cfg.claim_min_meld_rows:
                    d.row["status"] = "CLAIMED_MELD"
                    d.row["claimed"] = True
                    d.row["meld"] = True
                    self._stats["claim_events"] += 1
                    claimed.append(dict(d.row))

        # 6) 候选过期清理（不进 snapshot，不引起显示闪烁）
        before = len(self._cands)
        self._cands = [c for c in self._cands if t - c.last_t <= cfg.cand_ttl_s]
        self._stats["cand_expired"] += before - len(self._cands)
        self._stats["candidates_now"] = len(self._cands)

        removed_ids = list(self._pending_removed_ids)
        updated_ids = list(self._pending_updated_ids)
        self._pending_removed_ids.clear()
        self._pending_updated_ids.clear()
        return {
            "version": self._version,
            "base_version": base_version,
            "added": added,
            "claimed": claimed,
            "removed_ids": removed_ids,
            "updated_ids": updated_ids,
        }

    def snapshot(self) -> list[dict]:
        """按 seq 升序返回当前账本列表（只增不减，人工 remove 除外）。"""
        out = [dict(d.row) for d in self._dead]
        out.sort(key=lambda r: r["seq"])
        return out

    def river_rows(self) -> list[dict]:
        """视图辅助：未副露的 DEAD 行；hide_river_keep_pool 策略下同样排除 CLAIMED_MELD。"""
        return [dict(d.row) for d in self._dead if d.row["status"] == "DEAD"]

    def pool_tiles(self) -> list[str]:
        """记牌器已见牌扣除用：含 CLAIMED_MELD（副露牌仍亮在桌面）。"""
        return [d.row["tile"] for d in self._dead]

    def candidates(self) -> list[dict]:
        """调试用：候选池快照（不进 snapshot()）。"""
        return [{
            "cid": c.cid, "box": list(c.box), "first_t": c.first_t, "last_t": c.last_t,
            "hits": c.hits, "votes": dict(c.votes), "overflow": c.overflow,
        } for c in self._cands]

    def user_fix(self, ledger_id: int, tile: str | None = None, remove: bool = False) -> bool:
        """唯一允许的人工改牌/删除通道。"""
        idx = next((i for i, d in enumerate(self._dead) if d.row["ledger_id"] == int(ledger_id)), None)
        if idx is None:
            return False
        d = self._dead[idx]
        old = dict(d.row)
        d.row["user_fixed"] = True
        d.row["source"] = "user_fix"
        if tile is not None:
            d.row["tile"] = str(tile)
        if remove:
            self._dead.pop(idx)
            tomb = dict(old)
            tomb["removed_by_user"] = True
            tomb["user_fixed"] = True
            self._removed_user.append(tomb)
            self._pending_removed_ids.append(int(ledger_id))
        else:
            self._pending_updated_ids.append(int(ledger_id))
        self._stats["user_fix_count"] += 1
        return True

    def stats(self) -> dict:
        s = dict(self._stats)
        s["dead_now"] = len(self._dead)
        s["candidates_now"] = len(self._cands)
        s["removed_user_count"] = len(self._removed_user)
        return s

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------
    def _in_hand_boxes(self, cx: float, cy: float, hand_boxes: Sequence) -> bool:
        for hb in hand_boxes:
            if not hb or len(hb) < 4:
                continue
            if float(hb[0]) <= cx <= float(hb[2]) and float(hb[1]) <= cy <= float(hb[3]):
                return True
        return False

    def _count_dead(self, tile: str) -> int:
        return sum(1 for d in self._dead if d.row["tile"] == tile)

    @staticmethod
    def _greedy_match(rows: Sequence[Mapping], targets: Sequence[Sequence[float]],
                      max_px: float, used_row: list[bool]) -> list[tuple[int, int]]:
        all_pairs = []
        for ti, tb in enumerate(targets):
            for ri, r in enumerate(rows):
                rb = r.get("box")
                if not rb or len(rb) < 4:
                    continue
                d = _dist(tb, rb)
                if d <= max_px:
                    all_pairs.append((d, ti, ri))
        all_pairs.sort()
        used_t, out = set(), []
        for _, ti, ri in all_pairs:
            if ti in used_t or used_row[ri]:
                continue
            used_t.add(ti)
            used_row[ri] = True
            out.append((ti, ri))
        return out

    def _match_candidate(self, cx: float, cy: float, max_px: float) -> int | None:
        best, bd = None, max_px
        for i, c in enumerate(self._cands):
            x, y = _center(c.box)
            d = ((cx - x) ** 2 + (cy - y) ** 2) ** 0.5
            if d <= bd:
                best, bd = i, d
        return best


# ---------------------------------------------------------------------------
# 生产牌河/死牌视图准入过滤（主会话整合 M1 结论后的落地形态）
# ---------------------------------------------------------------------------

def filter_dead_history_rows(
    hist_rows: Sequence[Mapping[str, Any]],
    *,
    hide_occluded: bool = True,
    hide_unnamed: bool = True,
) -> list[dict]:
    """过滤 TableMemory.history_rows() 中的高污染行，供 HUD「未归属」与牌池扣除共用。

    为什么不直接上「只增不删」的独立空间账本（离线 A/B 结论，见 report_main_dead_ledger_integration.md）：
      - 把原始检测行直接喂 DeadLedger 会把早期幽灵/漂移框永久锁死，稠密 P 从 0.7402 崩到 0.3613；
      - 在生产 history_rows 上外挂槽位锚点/复活迟滞/永久 sticky 牌名同样掉 P（sticky 稠密 P 最低 0.22）。
    而真正干净且高收益的是**轨迹状态准入**：track_state == 'occluded' 的行是连续漏检期间的外推位置，
    实测 92% 为错（1 对 11 错），却会在 max_misses=8 的窗口内继续挂在牌河并参与牌池扣除。
    本函数只在**视图与扣除出口**隐藏它们，完全不碰 TableMemory 内部追踪与锁名状态——一旦重新观测到立即恢复。

    离线三缓存全量快照 A/B（调参/留出均验证，2026-12-25）：
      - 40-100 稠密：P 0.7402→0.7688（+2.86pp），R 0.8104→0.8135（+0.31pp）；
      - 40-100 稀疏：P 0.6235→0.6795（+5.60pp），R 0.6483→0.6483（不变）；
      - 280-320 留出：P 0.8132→0.8202（+0.70pp），R 0.8605→0.8488（-1.17pp，即 74→73 张）。
    返回新列表（浅拷贝行 dict），不修改传入行对象与调用方列表。
    """
    out: list[dict] = []
    for r in hist_rows or ():
        if not isinstance(r, Mapping):
            continue
        if hide_occluded and str(r.get("track_state") or "") == "occluded":
            continue
        if hide_unnamed and str(r.get("tile") or "") in ("", "?"):
            continue
        out.append(dict(r))
    return out


def dedup_near_history_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    dedup_px: float = 25.0,
) -> list[dict]:
    """纯视图层极近位置去重：中心距 <= dedup_px（约 1/4 牌宽）的重复框只留优先级更高的一条。

    只作用于 table_history 显示与牌池扣除出口，不改 TableMemory 内部轨迹，也不改行相对顺序
    （保留原列表相对次序，避免新增乱序闪烁）。优先级：用户行 > 当前在画面无漏检 > 票份额高 > 命中多。
    默认 dedup_px=25px，远小于相邻牌中心距（约 100–120px），不会把相邻两张真牌合并。
    离线三缓存（叠加 hide_occluded 视图后）：稠密 P 0.7688→0.7836/R 0.8135→0.8196，
    稀疏 P 0.6795→0.6928/R 不变，留出 P/R 不变。dedup_px<=0 时原样返回浅拷贝。
    """
    base = [dict(r) for r in (rows or ()) if isinstance(r, Mapping)]
    if dedup_px <= 0.0 or not base:
        return base

    def _prio(r: Mapping[str, Any]) -> tuple:
        src = str(r.get("source") or r.get("label_source") or "")
        user = bool(r.get("user") or r.get("user_fixed") or src == "user")
        try:
            misses = float(r.get("misses") or 0.0)
        except (TypeError, ValueError):
            misses = 0.0
        st = str(r.get("track_state") or "")
        try:
            share = float(r.get("share") if r.get("share") is not None else (r.get("conf") or 0.0))
        except (TypeError, ValueError):
            share = 0.0
        try:
            hits = float(r.get("hits") or 0.0)
        except (TypeError, ValueError):
            hits = 0.0
        return (1 if user else 0, 1 if (misses <= 0.0 and st != "occluded") else 0, share, hits)

    order = sorted(range(len(base)), key=lambda i: tuple(-x for x in _prio(base[i])))
    chosen: list[int] = []
    dropped: set[int] = set()
    for i in order:
        b = base[i].get("box")
        if not b or len(b) < 4:
            chosen.append(i)
            continue
        cx, cy = (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0
        dup = False
        for j in chosen:
            rb = base[j].get("box")
            if not rb or len(rb) < 4:
                continue
            rx, ry = (float(rb[0]) + float(rb[2])) / 2.0, (float(rb[1]) + float(rb[3])) / 2.0
            if math.hypot(cx - rx, cy - ry) <= float(dedup_px):
                dup = True
                break
        if dup:
            dropped.add(i)
        else:
            chosen.append(i)
    return [base[i] for i in range(len(base)) if i not in dropped]
