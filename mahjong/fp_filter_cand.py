# -*- coding: utf-8 -*-
"""「未归属」列表隐藏 occluded 后的残余位置 FP 纯函数过滤（模型 A 候选方案）。

设计约束：
- 纯函数：不修改输入列表与任何行 dict，返回新列表（保留行浅拷贝 ``dict(r)``），保留行相对顺序不变；
- 不写死时间戳 / 帧号 / 像素坐标 → 牌名规则，只使用通用物理与统计量：
  轨迹状态 ``track_state``、连续漏检 ``misses``、距最后观测时长 ``now_t - last_t``、
  首见存活时长 ``now_t - first_t``、票份额 ``share`` / 置信度 ``conf``、检测置信 ``det_conf`` /
  分类置信 ``class_conf``、命中数 ``hits``、牌名来源 ``source``（label_source）、规则冲突 ``conflict``
  与检测-分类一致性 ``det_tile vs tile``、是否静止 ``settled`` 以及框中心距去重；
- 默认即推荐配置；``hide_unstable=False`` 时原样返回全部行的浅拷贝（一键完全回退到接入前行为）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

_NO_NAME = ("", "?", None, "未知")


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5)


def _dist_boxes(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = _center(a)
    bx, by = _center(b)
    return math.hypot(ax - bx, ay - by)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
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


def _track_lookup(tracks: Any) -> dict[Any, tuple[float, float | None]]:
    """从 track 对象/字典序列或 {track_id: track} 映射提取 {track_id: (misses, last_t)}。"""
    out: dict[Any, tuple[float, float | None]] = {}
    if tracks is None:
        return out
    if isinstance(tracks, Mapping):
        iterable = tracks.values()
    else:
        try:
            iterable = list(tracks)
        except TypeError:
            return out
    for tr in iterable:
        if tr is None:
            continue
        if isinstance(tr, Mapping):
            tid = tr.get("track_id")
            misses = tr.get("misses")
            last_t = tr.get("last_t", tr.get("t"))
        else:
            tid = getattr(tr, "track_id", None)
            misses = getattr(tr, "misses", None)
            last_t = getattr(tr, "last_t", None)
            if last_t is None:
                last_t = getattr(tr, "t", None)
        if tid is None:
            continue
        out[tid] = (
            _num(misses, 0.0),
            (_num(last_t) if last_t is not None else None),
        )
    return out


def _is_user_row(r: Mapping[str, Any]) -> bool:
    src = str(r.get("label_source") or r.get("source") or "")
    return bool(r.get("user") or src == "user")


def _keep_priority(r: Mapping[str, Any], info: tuple[float, float | None], mode: str) -> tuple:
    """去重保留优先级：用户确认 > 当前在画面 > 静止 > 其余（按 mode）。"""
    user = 1 if _is_user_row(r) else 0
    cur = 1 if (info[0] <= 0.0 and str(r.get("track_state") or "") != "occluded") else 0
    settled = 1 if (r.get("settled") and str(r.get("track_state") or "") == "stable") else 0
    seq_key = -_num(r.get("seq"), 1e9)
    if mode == "stable_old":
        return (user, cur, settled, seq_key, _num(r.get("share")))
    # "default"：维持 TableMemory 内部偏好的高 share / 高 hits 优先
    return (
        user,
        cur,
        settled,
        _num(r.get("share"), _num(r.get("conf"))),
        _num(r.get("hits")),
        seq_key,
    )


def apply_fp_filter(
    rows: Sequence[Mapping[str, Any]],
    *,
    hide_unstable: bool = True,
    low_conf_pair: Sequence[float] | None = (0.8, 0.7),
    low_conf_scope: str = "unsettled",
    hide_conflict_mismatch: bool = True,
    dedup_px: float = 30.0,
    dedup_priority: str = "stable_old",
    max_misses_visible: int = 99,
    max_unseen_s: float | None = None,
    min_age_s: float = 0.0,
    min_share: float = 0.0,
    min_conf: float = 0.0,
    min_hits: int = 0,
    hide_states: Sequence[str] = (),
    hide_sources: Sequence[str] = (),
    source_max_misses: Mapping[str, int] | None = None,
    hide_unsettled: bool = False,
    dedup_iou: float = 0.0,
    same_tile_dedup_px: float = 0.0,
    now_t: float | None = None,
    tracks: Any = None,
) -> list[dict]:
    """过滤隐藏 occluded 之后仍残留的「未归属」FP 行（默认参数即离线推荐配置）。

    核心规则（仅对非用户人工行生效，``user=True`` 或 ``source/label_source=='user'`` 永远保留）：
      - ``low_conf_pair`` + ``low_conf_scope``：检测置信 ``det_conf`` 与分类置信 ``class_conf``
        同时偏低（``det_conf < pair[0] and class_conf < pair[1]``）的低质量证据行，按作用域过滤：
        ``"always"`` 全部、``"unsettled"`` 仅未静止行（推荐）、``"not_stable"`` 仅非 stable 轨迹态。
      - ``hide_conflict_mismatch``：隐藏带 ``conflict=True`` 且检测框牌名 ``det_tile`` 非空、
        却与轨迹锁定牌名 ``tile`` 不一致的矛盾行（规则冲突 + 检测/锁定牌名互斥）。
      - ``dedup_px`` / ``dedup_priority``：中心距 <= ``dedup_px`` 的重复位置条目只留一条；
        ``dedup_priority="stable_old"`` 优先保留当前可见且静止、上桌更早（seq 小）的轨迹。
      - 其他通用可选门：``max_misses_visible``（非 occluded 轨迹允许的连续漏检上限，覆盖
        moving/collision 等覆盖 occluded 显示态的行）、``max_unseen_s``（距最后观测最大秒数）、
        ``min_age_s``、``min_share``、``min_conf``、``min_hits``、``hide_states``、``hide_sources``、
        ``source_max_misses``（按牌名来源定制的漏检上限，如 ``{"refresh": 0}``）、``hide_unsettled``。
      - ``now_t`` / ``tracks``：当前帧时刻与可选轨迹对象（提供 ``misses``/``last_t``，若行内未带）。
      - ``hide_unstable=False``：总开关关闭，原样返回所有行的浅拷贝，行为与未接入完全一致。
    """
    if isinstance(rows, Mapping):
        rows = [rows]
    base = [dict(r) for r in (rows or ()) if isinstance(r, Mapping)]
    if not hide_unstable:
        return base

    tinfo = _track_lookup(tracks)
    extra_states = {str(s) for s in (hide_states or ())}
    extra_sources = {str(s) for s in (hide_sources or ())}
    src_mm = dict(source_max_misses or {})
    pair = tuple(float(v) for v in low_conf_pair) if low_conf_pair is not None and len(low_conf_pair) >= 2 else None

    def _misses(r: Mapping[str, Any]) -> float:
        if "misses" in r and r.get("misses") is not None:
            return _num(r.get("misses"), 0.0)
        tid = r.get("track_id")
        if tid in tinfo:
            return tinfo[tid][0]
        return 0.0

    def _last_t(r: Mapping[str, Any]) -> float | None:
        for k in ("last_t", "last_seen_t"):
            if r.get(k) is not None:
                return _num(r.get(k))
        tid = r.get("track_id")
        if tid in tinfo and tinfo[tid][1] is not None:
            return tinfo[tid][1]
        return None

    kept: list[tuple[dict, tuple[float, float | None]]] = []
    for r in base:
        misses = _misses(r)
        last_t = _last_t(r)
        if not _is_user_row(r):
            state = str(r.get("track_state") or "")
            if state in extra_states:
                continue
            src = str(r.get("label_source") or r.get("source") or "")
            if extra_sources and src in extra_sources:
                continue
            if src_mm and src in src_mm and misses > float(src_mm[src]):
                continue
            if max_misses_visible is not None and misses > float(max_misses_visible):
                continue
            if max_unseen_s is not None and now_t is not None:
                if last_t is not None and float(now_t) - last_t > float(max_unseen_s):
                    continue
            if min_age_s and min_age_s > 0.0 and now_t is not None:
                ft = r.get("first_t")
                if ft is not None and float(now_t) - _num(ft) < float(min_age_s):
                    continue
            if min_share and min_share > 0.0:
                if _num(r.get("share"), 1.0) < float(min_share):
                    continue
            if min_conf and min_conf > 0.0:
                if _num(r.get("conf"), 1.0) < float(min_conf):
                    continue
            if min_hits and min_hits > 0:
                if _num(r.get("hits"), 999) < float(min_hits):
                    continue
            if hide_unsettled and state == "confirmed" and not r.get("settled"):
                continue

            if pair is not None:
                dc = _num(r.get("det_conf"), 0.0)
                cc = _num(r.get("class_conf"), 0.0)
                if dc < pair[0] and cc < pair[1]:
                    if low_conf_scope == "always":
                        continue
                    if low_conf_scope == "unsettled" and not r.get("settled"):
                        continue
                    if low_conf_scope == "not_stable" and state != "stable":
                        continue
            if hide_conflict_mismatch and r.get("conflict"):
                det_tile = str(r.get("det_tile") or "")
                if det_tile and det_tile != str(r.get("tile") or ""):
                    continue

        kept.append((r, (misses, last_t)))

    use_dedup = (
        (dedup_px and dedup_px > 0.0)
        or (dedup_iou and dedup_iou > 0.0)
        or (same_tile_dedup_px and same_tile_dedup_px > 0.0)
    )
    if use_dedup:
        # 按保留优先级排序贪心选取，最后恢复输入相对顺序，避免引入额外 order_inversions
        order_idx = sorted(
            range(len(kept)),
            key=lambda i: tuple(-x for x in _keep_priority(kept[i][0], kept[i][1], dedup_priority)),
        )
        dropped: set[int] = set()
        chosen: list[int] = []
        for i in order_idx:
            r, _ = kept[i]
            b = r.get("box")
            if not b or len(b) < 4:
                chosen.append(i)
                continue
            tile = str(r.get("tile") or "")
            dup = False
            for j in chosen:
                rb = kept[j][0].get("box")
                if not rb or len(rb) < 4:
                    continue
                if dedup_px and dedup_px > 0.0 and _dist_boxes(b, rb) <= float(dedup_px):
                    dup = True
                    break
                if dedup_iou and dedup_iou > 0.0 and _iou(b, rb) >= float(dedup_iou):
                    dup = True
                    break
                if (
                    same_tile_dedup_px and same_tile_dedup_px > 0.0
                    and tile not in _NO_NAME and tile == str(kept[j][0].get("tile") or "")
                    and _dist_boxes(b, rb) <= float(same_tile_dedup_px)
                ):
                    dup = True
                    break
            if dup:
                dropped.add(i)
            else:
                chosen.append(i)
        return [kept[i][0] for i in range(len(kept)) if i not in dropped]
    return [r for r, _ in kept]
