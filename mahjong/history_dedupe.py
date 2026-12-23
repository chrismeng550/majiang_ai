# -*- coding: utf-8 -*-
"""未归属历史去重与 _gone 轨迹复活（纯函数、不依赖 TableMemory 实例）。

供主会话评审后接入 `mahjong/table_memory.py`：
  - `revive_gone_match`：在 `observe` 的 `_rebind_occluded` 之后、建新轨迹之前调用，
    把与原位置几乎重合的已确认 `_gone` 轨迹复活（保留原 seq/first_t，避免重复条目与错序）。
  - `dedupe_history_rows`：在 `history_rows()` 末尾做兜底去重（同牌名 + 位置极近，
    保留 seq 更小 / first_t 更早的一条；不跨 4 张上限硬删）。

所有距离以「一张牌」为单位：两框中心的欧氏距离 / 两框中较大宽度。
与 `mahjong/table_memory.tile_distance` 的 Chebyshev 口径不同，本模块独立实现以便单测与离线评估。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

ASSOC_MARGIN = 0.4
SIZE_RATIO = 2.0
NO_TILE_DIST = 0.40


def _box_of(item: Mapping[str, Any]) -> Sequence[float] | None:
    b = item.get("box")
    if b and len(b) >= 4:
        return b
    if item.get("cx") is not None and item.get("cy") is not None:
        cx, cy = float(item["cx"]), float(item["cy"])
        w = float(item.get("w") or 100.0)
        return [cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2]
    return None


def tile_center_dist(a: Sequence[float], b: Sequence[float]) -> float:
    """两框中心欧氏距离 / 两框中较大宽度（1.0 ≈ 横向错开一整张牌）。"""
    acx, acy = (float(a[0]) + float(a[2])) / 2.0, (float(a[1]) + float(a[3])) / 2.0
    bcx, bcy = (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0
    aw, bw = abs(float(a[2]) - float(a[0])), abs(float(b[2]) - float(b[0]))
    ref = max(aw, bw, 1e-6)
    return math.hypot(acx - bcx, acy - bcy) / ref


def _box_size_ratio_ok(a: Sequence[float], b: Sequence[float], ratio_thr: float) -> bool:
    aa = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ba = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    r = aa / ba
    return (1.0 / ratio_thr) <= r <= ratio_thr


def revive_gone_match(
    det: Mapping[str, Any],
    gone_tracks: Sequence[Mapping[str, Any]],
    *,
    max_dist: float = 0.75,
    max_age: float = 45.0,
    min_label_conf: float = 0.50,
    assoc_margin: float = ASSOC_MARGIN,
    now_t: float | None = None,
) -> int | None:
    """在 `_gone` 轨迹中找唯一可复活的 track_id；歧义或无候选返回 None。

    入参 `det` 需含 box / tile / conf；`now_t` 默认取 det["t"]。
    `gone_tracks` 每条需含 track_id / box / tile(或 label) / last_t，
    可选 confirmed / hidden / claimed / retracted / meld_id / pending_association / predeal。
    """
    box = _box_of(det)
    if box is None:
        return None
    t = float(now_t if now_t is not None else (det.get("t") or 0.0))
    d_tile = str(det.get("tile") or "")
    d_conf = float(det.get("conf") or 0.0)
    cands: list[tuple[float, int]] = []
    for tr in gone_tracks or []:
        if not tr.get("confirmed", True) or tr.get("hidden") or tr.get("claimed") or tr.get("retracted"):
            continue
        if tr.get("meld_id") is not None or tr.get("pending_association") or tr.get("predeal"):
            continue
        last_t = tr.get("last_t")
        if last_t is None:
            continue
        age = t - float(last_t)
        if age < 0.0 or age > max_age:
            continue
        ref = _box_of(tr)
        if ref is None or not _box_size_ratio_ok(box, ref, SIZE_RATIO):
            continue
        dist = tile_center_dist(box, ref)
        if dist > max_dist:
            continue
        tr_tile = str(tr.get("tile") or tr.get("label") or "")
        if d_tile and tr_tile and d_tile != tr_tile and d_conf >= min_label_conf:
            continue
        if not d_tile and dist > NO_TILE_DIST:
            continue
        cands.append((dist, int(tr["track_id"])))
    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1]))
    if len(cands) >= 2 and (cands[1][0] - cands[0][0]) < assoc_margin:
        return None
    return cands[0][1]


def _sort_key(r: Mapping[str, Any]) -> tuple[float, int]:
    return (float(r.get("first_t") or 0.0), int(r.get("seq") or 0))


def dedupe_history_rows_detail(
    rows: Sequence[Mapping[str, Any]], *, max_dist: float = 0.35,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """同牌名 + 位置 <= max_dist 的重复条目去重，保留 seq 更小 / first_t 更早的一条。

    返回 (保留行, 被合并的重复行列表)。不因「同牌超过 4 张」而硬删（4 张上限内为合法多张）。
    """
    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    for r in sorted(rows, key=_sort_key):
        rr = dict(r)
        b = _box_of(rr)
        dup_of = None
        if b is not None:
            for k in kept:
                if str(k.get("tile") or "") != str(rr.get("tile") or ""):
                    continue
                kb = _box_of(k)
                if kb is not None and tile_center_dist(b, kb) <= max_dist:
                    dup_of = k
                    break
        if dup_of is None:
            kept.append(rr)
        else:
            removed.append({"removed": rr, "kept_seq": dup_of.get("seq"),
                            "kept_track_id": dup_of.get("track_id"),
                            "dist": round(tile_center_dist(b, _box_of(dup_of)), 4)})
    kept.sort(key=_sort_key)
    return kept, removed


def dedupe_history_rows(rows: Sequence[Mapping[str, Any]], *, max_dist: float = 0.35) -> list[dict[str, Any]]:
    """`dedupe_history_rows_detail` 的简化接口，直接返回去重后的行列表。"""
    return dedupe_history_rows_detail(rows, max_dist=max_dist)[0]
