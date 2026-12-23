# -*- coding: utf-8 -*-
"""未归属历史与牌池数量同步（纯函数、只新增、不改生产）。

针对 95s 实拍「未归属 15 张」暴露的三类问题：
  1. `drop_claimed_meld_discards`：被碰/吃/杠拿走的弃牌仍留在未归属列表（claimed 未生效）；
  2. `dedupe_same_physical`：同一物理牌重复建轨（同牌名 + 中心距 <=max_dist 张 + first_t 差 >min_dt）；
  3. `pool_balance`：手牌 + 未归属 + 副露 与牌池张数守恒核对（解释「西0/北1/发2/白0/中4」）。

距离口径与 `history_dedupe.tile_center_dist` 一致：两框中心欧氏距离 / 两框中较大宽度。
所有函数不修改输入，幂等，缺字段/空输入安全；歧义不删、不跨 4 张上限硬删。
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Sequence

MELD_WINDOW_S = 3.0
DEDUP_DIST = 0.9
DEDUP_MIN_DT = 2.0
DEFAULT_COPIES = 4


def _box_of(item: Mapping[str, Any]) -> Sequence[float] | None:
    b = item.get("box")
    if b and len(b) >= 4:
        return b
    if item.get("cx") is not None and item.get("cy") is not None:
        cx, cy = float(item["cx"]), float(item["cy"])
        w = float(item.get("w") or 100.0)
        return [cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2]
    return None


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def tile_center_dist(a: Sequence[float], b: Sequence[float]) -> float:
    acx, acy = _center(a)
    bcx, bcy = _center(b)
    aw, bw = abs(float(a[2]) - float(a[0])), abs(float(b[2]) - float(b[0]))
    return math.hypot(acx - bcx, acy - bcy) / max(aw, bw, 1e-6)


def _ft(r: Mapping[str, Any]) -> float:
    return float(r.get("first_t") if r.get("first_t") is not None else (r.get("t") or 0.0))


def _seq(r: Mapping[str, Any]) -> int:
    return int(r.get("seq") or 0)


def _meld_tiles(m: Mapping[str, Any]) -> list[str]:
    tiles = m.get("tiles")
    if isinstance(tiles, (list, tuple)) and tiles:
        return [str(x) for x in tiles if str(x or "") not in ("", "未知")]
    tile = str(m.get("tile") or "")
    if not tile:
        return []
    n = {"peng": 3, "ming_gang": 4, "gang": 4, "chi": 3}.get(str(m.get("action") or ""), 3)
    return [tile] * n


def drop_claimed_meld_discards(
    rows: Sequence[Mapping[str, Any]],
    melds: Sequence[Mapping[str, Any]],
    *,
    window_s: float = MELD_WINDOW_S,
    max_dist: float = 1.35,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """剔除被碰/吃/杠拿走、但仍留在「未归属」里的那张弃牌。

    判据（对每个 meld）：同牌名、|first_t - meld.t| <= window_s、未 claimed/meld、
    且（若 meld 带 boxes 且 row 有 box）到副露框的最近距离 <=max_dist 张。
    歧义（同一 meld 有多个候选，或一张 row 被多个 meld 争用）一律不删。
    返回 (保留行, 删除记录)。幂等、无 meld 不动。
    """
    out_rows = [dict(r) for r in (rows or [])]
    removed: list[dict[str, Any]] = []
    if not melds:
        return out_rows, removed
    drop_ids: set[int] = set()
    claims: dict[int, list[tuple[int, float, str]]] = {}
    for mi, m in enumerate(melds):
        tile = str(m.get("tile") or "")
        mt = m.get("t")
        if not tile or mt is None:
            continue
        mboxes = m.get("boxes") or []
        cands: list[tuple[float, int, float]] = []
        for idx, r in enumerate(out_rows):
            if idx in drop_ids or str(r.get("tile") or "") != tile:
                continue
            if r.get("claimed") or r.get("meld") or r.get("meld_id") is not None:
                continue
            dt = abs(_ft(r) - float(mt))
            if dt > window_s:
                continue
            rb = _box_of(r)
            dist = 0.0
            if rb is not None and mboxes:
                dist = min(tile_center_dist(rb, mb) for mb in mboxes if mb and len(mb) >= 4)
                if dist > max_dist:
                    continue
            cands.append((dt + dist, idx, dist))
        if len(cands) == 1:
            claims.setdefault(cands[0][1], []).append((mi, cands[0][0], f"meld_{m.get('action') or 'peng'}_{tile}"))
        elif len(cands) > 1:
            # 多个同名候选：只有唯一显著最近者才算，否则歧义不删
            cands.sort(key=lambda x: x[0])
            if (cands[1][0] - cands[0][0]) >= 0.3:
                claims.setdefault(cands[0][1], []).append((mi, cands[0][0], f"meld_{m.get('action') or 'peng'}_{tile}"))
    for idx, cl in claims.items():
        if len(cl) != 1:
            continue
        mi, score, reason = cl[0]
        removed.append({"row": out_rows[idx], "meld_index": mi, "reason": reason,
                        "score": round(score, 4)})
        drop_ids.add(idx)
    kept = [r for i, r in enumerate(out_rows) if i not in drop_ids]
    return kept, removed


def dedupe_same_physical(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_dist: float = DEDUP_DIST,
    min_dt: float = DEDUP_MIN_DT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """同牌名 + 中心距 <=max_dist 张 + first_t 差 >min_dt 的重复条目只保留早的一条。

    保留 `seq` 更小 / `first_t` 更早的一条；不因「同牌总数 >4」硬删（合法 4 张同牌不误删）。
    返回 (保留行, 合并记录)。
    """
    order = sorted(range(len(rows)), key=lambda i: (_ft(rows[i]), _seq(rows[i]), i))
    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    for i in order:
        r = dict(rows[i])
        b = _box_of(r)
        dup_of = None
        if b is not None:
            for k in kept:
                if str(k.get("tile") or "") != str(r.get("tile") or ""):
                    continue
                if abs(_ft(r) - _ft(k)) <= min_dt:
                    continue
                kb = _box_of(k)
                if kb is not None and tile_center_dist(b, kb) <= max_dist:
                    dup_of = k
                    break
        if dup_of is None:
            kept.append(r)
        else:
            removed.append({"removed": r, "kept_track_id": dup_of.get("track_id"),
                            "kept_seq": dup_of.get("seq"), "kept_first_t": dup_of.get("first_t"),
                            "dist": round(tile_center_dist(b, _box_of(dup_of)), 4),
                            "dt": round(abs(_ft(r) - _ft(dup_of)), 3)})
    kept.sort(key=lambda r: (_ft(r), _seq(r)))
    return kept, removed


def pool_balance(
    rows: Sequence[Mapping[str, Any]],
    hand: Sequence[str],
    melds: Sequence[Mapping[str, Any]],
    copies: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """牌池守恒：已见 = 手牌 + 未归属 + 副露；剩余 = copies - 已见。"""
    seen = Counter(str(x) for x in (hand or []) if str(x or "") not in ("", "未知"))
    for r in rows or []:
        t = str(r.get("tile") or "")
        if t and t != "未知":
            seen[t] += 1
    meld_seen = Counter()
    for m in melds or []:
        for t in _meld_tiles(m):
            seen[t] += 1
            meld_seen[t] += 1
    tiles = set(seen.keys()) | set((copies or {}).keys())
    cap = copies or {}
    remaining = {t: int(cap.get(t, DEFAULT_COPIES)) - int(seen.get(t, 0)) for t in sorted(tiles)}
    over = {t: -v for t, v in remaining.items() if v < 0}
    return {
        "seen": dict(sorted(seen.items())),
        "seen_hand": dict(sorted(Counter(str(x) for x in (hand or [])).items())),
        "seen_meld": dict(sorted(meld_seen.items())),
        "remaining": remaining,
        "over": over,
        "over_total": sum(over.values()),
        "zero_remaining": sorted(t for t, v in remaining.items() if v == 0),
        "copies": dict(cap),
    }
