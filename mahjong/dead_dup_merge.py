# -*- coding: utf-8 -*-
"""「未归属 / 牌河死牌视图」一对一身份合并纯函数（D1）。

治理的问题：一张已打出的死牌被碰撞、推走、遮挡重现后，TableMemory 会新建第二条
track_id，旧/外推轨迹与新轨迹同时挂在 ``history_rows()``，在视图里显示成两条记录。
本模块**只在视图层做一对一合并**（只减重复显示条目，不改 TableMemory 内部状态、
不改牌池扣除以外的任何数据），接在 ``apply_fp_filter`` 之后。

设计约束：
- 纯函数：不修改输入列表与任何行 dict，返回新列表（保留行浅拷贝 ``dict(r)``），保留行相对顺序；
- 用户人工行（``user`` / ``user_fixed`` / ``source`` 或 ``label_source=='user'``）永不作为被合并删除方；
- ``enabled=False`` 原样返回全部行的浅拷贝（一键完全回退）；
- 不写死时间戳 / 帧号 / 像素坐标 → 牌名规则，只用通用几何与轨迹统计特征：
  中心距按平均框宽归一、IoU、``first_t`` 先后间隔、``track_state`` 是否 collision/reappeared/moved、
  ``hits``、``label_source``、是否同牌名；
- 正常相邻两张同名真牌（中心距 >= 1 牌宽且都在画面、无碰撞/重现事件）绝不能合并。

默认参数即离线推荐配置（由 outputs/pkg_live/d_dead_dup_eval.py 稠密+稀疏网格选出）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

_NO_NAME = ("", "?", None, "未知")
_EVENT_STATES = ("collision", "reappeared", "moved")
_HEALTHY_STATES = ("stable", "confirmed")
_STATE_PRIORITY = {
    "stable": 4,
    "confirmed": 3,
    "reappeared": 2,
    "collision": 1,
    "moved": 1,
    "occluded": 0,
    "unknown": 0,
}


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5)


def _box_w(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0]))


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _num(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _is_user_row(r: Mapping[str, Any]) -> bool:
    src = str(r.get("label_source") or r.get("source") or "")
    return bool(r.get("user") or r.get("user_fixed") or src == "user")


def _keep_key(r: Mapping[str, Any]) -> tuple:
    """保留优先级（越大越优先留下）：用户 > 当前无漏检/稳定 > 高置信 > 高命中 > 更早 seq。"""
    state = str(r.get("track_state") or "")
    user = 1 if _is_user_row(r) else 0
    cur = 1 if (state not in ("occluded", "unknown") and not r.get("occluded")) else 0
    st = _STATE_PRIORITY.get(state, 1)
    settled = 1 if (r.get("settled") and state == "stable") else 0
    share = _num(r.get("share"), _num(r.get("conf")))
    hits = _num(r.get("hits"))
    seq_early = -_num(r.get("seq"), 1e9)
    return (user, cur, st, settled, share, hits, seq_early)


def merge_duplicate_dead_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    enabled: bool = True,
    same_tile_ratio: float = 1.10,
    same_tile_max_px: float = 110.0,
    same_tile_require_event: bool = True,
    min_first_gap_s: float = 0.5,
    allow_stable_stable: bool = False,
    diff_tile_ratio: float = 0.0,  # 异名近距合并实测大幅掉 R，推荐关闭
    diff_tile_max_px: float = 42.0,
    diff_tile_require_event: bool = True,
    diff_tile_strict_ratio: float = 0.25,
    min_iou: float = 0.0,
    same_event_states: Sequence[str] = ("reappeared", "moved"),
    min_miss_gap: int = 2,
) -> list[dict]:
    """对牌河死牌视图做一对一身份合并，消除同一物理牌的两条 track 重复显示。

    规则（仅合并非用户行，用户行永不作为被删除方）：
      - **同名**（``tile`` 相同且有效）：中心距 <= ``same_tile_ratio * 平均框宽`` 且 <= ``same_tile_max_px``，
        并且（``same_tile_require_event=False`` 或至少一方为 ``collision/reappeared/moved``、
        或两条 ``first_t`` 相差 >= ``min_first_gap_s``）。默认 ``allow_stable_stable=False``
        保护两条都 stable 且无先后事件的相邻同名真牌。
      - **异名**：中心几乎重合（<= ``diff_tile_ratio * 平均框宽`` 且 <= ``diff_tile_max_px``）并且
        （``diff_tile_require_event=False`` 或 ``ratio <= diff_tile_strict_ratio`` 或一方为
        ``collision/reappeared/moved``）→ 保留 ``_keep_key`` 更高的一条（当前无漏检/高置信/更早 seq）。
      - 可选 ``min_iou``：>0 时额外要求两框 IoU >= 该值。
      - 一对一：每条保留行最多吸收一条重复行；按 ``_keep_key`` 降序贪心配对，最后恢复输入相对顺序。
    """
    base = [dict(r) for r in (rows or ()) if isinstance(r, Mapping)]
    if not enabled or len(base) < 2:
        return base

    n = len(base)
    order = sorted(range(n), key=lambda i: _keep_key(base[i]), reverse=True)
    dropped: set[int] = set()
    locked: set[int] = set()  # 已参与配对的 keeper 或 drop 方，保证一对一

    for i in order:
        if i in dropped or i in locked:
            continue
        a = base[i]
        if a.get("meld") or a.get("claimed") or a.get("predeal"):
            continue  # 副露/认领/发牌前行不参与死牌合并
        if str(a.get("tile") or "") in _NO_NAME:
            continue  # 无名/'?' 行不参与合并
        ba = a.get("box")
        if not ba or len(ba) < 4:
            continue
        cax, cay = _center(ba)
        wa = _box_w(ba)
        ta = str(a.get("tile") or "")
        sa = str(a.get("track_state") or "")
        fta = _num(a.get("first_t"), 0.0)
        ev_states = set(same_event_states)
        event_a = sa in ev_states

        best_j: int | None = None
        best_score = float("inf")
        for j in range(n):
            if j == i or j in dropped or j in locked:
                continue
            b = base[j]
            if _is_user_row(b):
                continue  # 用户行永不合并掉
            if b.get("meld") or b.get("claimed") or b.get("predeal"):
                continue  # 副露/认领/发牌前行不参与死牌合并
            bb = b.get("box")
            if not bb or len(bb) < 4:
                continue
            cbx, cby = _center(bb)
            d = math.hypot(cax - cbx, cay - cby)
            w = (wa + _box_w(bb)) * 0.5
            if w <= 0.0:
                continue
            ratio = d / w
            tb = str(b.get("tile") or "")
            sb = str(b.get("track_state") or "")
            ftb = _num(b.get("first_t"), 0.0)
            event_b = sb in ev_states
            both_healthy = sa in _HEALTHY_STATES and sb in _HEALTHY_STATES
            # 「明显先后」只在非双健康态时作为事件证据；两条各自落定的健康同名行
            # 是两张真牌，即便创建时间不同也绝不合并
            has_event = event_a or event_b or (
                abs(fta - ftb) >= min_first_gap_s and not both_healthy
            )

            if ta in _NO_NAME or tb in _NO_NAME:
                continue  # 无名/'?' 行不参与合并（保位置框待后续复核）
            same_tile = ta == tb
            if same_tile:
                if ratio > same_tile_ratio or d > same_tile_max_px:
                    continue
                # 两条都处于健康落定态（stable/confirmed）的同名行是两张真牌，任何距离/先后都不合并
                if not allow_stable_stable and both_healthy:
                    continue
                if same_tile_require_event and not has_event:
                    continue
            else:
                if ratio > diff_tile_ratio or d > diff_tile_max_px:
                    continue
                if diff_tile_require_event and ratio > diff_tile_strict_ratio and not (event_a or event_b):
                    continue

            if min_iou > 0.0 and _iou(ba, bb) < min_iou:
                continue
            # min_miss_gap>0：只合并「被合并方连续漏检明显更多」的旧外推轨迹（旧幽灵），
            # 保留 miss 更少、当前更活跃的一条；miss 差不足则不合并（保护相邻真牌）。
            if min_miss_gap > 0:
                ma = _num(a.get("misses"))
                mb = _num(b.get("misses"))
                if mb - ma < float(min_miss_gap):
                    continue

            score = ratio + (0.0 if same_tile else 0.5)
            if score < best_score:
                best_score, best_j = score, j

        if best_j is not None:
            dropped.add(best_j)
            locked.add(i)
            locked.add(best_j)

    return [base[i] for i in range(n) if i not in dropped]
