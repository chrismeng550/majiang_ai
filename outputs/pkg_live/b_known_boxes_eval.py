# -*- coding: utf-8 -*-
"""模型 B：known_boxes 分类跳过现状量化 + 扩展稳定轨迹跳过（extra_stable）离线 A/B。

硬红线遵守：
- 不加载 ONNX 模型、不调用 engine.analyze_frame、不做任何 1x 实时推理；
- 只做缓存回放 + TableMemory.update 纯 Python 计算（known_boxes 命中用 vision_auto._box_in_known 纯函数）；
- 反作弊口径：凡是被 known_boxes 覆盖而跳过分类的行，绝不沿用缓存里“跑过分类”的 tile / cls_tile /
  class_top3，而是用 _strip_cls 去掉分类字段并置 cls_skipped=True，再把输入 label 替换为该已知框
  所属 memory 轨迹的锁定 label（模拟生产跳过分类后“行 label 沿用 memory label、位置保留、不贡献
  新分类证据”的后果）。未被跳过的行（含 pick_recheck_ids 挑出的复核行）保留缓存真实分类结果，
  对应生产 _refine_table_rows 会正常跑分类的分支。

运行（Windows，仓库根目录）：
  .venv/Scripts/python.exe -B -X utf8 outputs/pkg_live/b_known_boxes_eval.py --phase tune
  .venv/Scripts/python.exe -B -X utf8 outputs/pkg_live/b_known_boxes_eval.py --phase holdout --holdout-configs '...'
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
for _p in (str(ROOT), str(LIVE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mahjong.table_memory import OCCLUDED, warp_box  # noqa: E402

OUT_JSON = LIVE / "b_known_boxes_results.json"
TUNE_SPECS = (
    ("cache_dyn_40_100_s3.pkl", (40, 100), "40-100 dense"),
    ("cache_dyn_40_100.pkl", (40, 100), "40-100 sparse"),
)
HOLDOUT_SPEC = ("cache_dyn_280_320.pkl", (280, 320), "280-320 holdout")
N_ROTATIONS = 3  # vision_auto.TABLE_CLS_ROTATIONS = (0, 90, 180)；生产 _analyze 未传 cls_cascade（默认 False）


# ---------------------------------------------------------------------------
# 纯函数：known_boxes 计划生成器、agree_streak 维护、跳过行构造、聚类分类张数估算
# ---------------------------------------------------------------------------
def _fbox(box: Sequence[float]) -> list[float]:
    return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]


def _center_dist(a: Sequence[float], b: Sequence[float]) -> float:
    acx, acy = (float(a[0]) + float(a[2])) / 2.0, (float(a[1]) + float(a[3])) / 2.0
    bcx, bcy = (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0
    return math.hypot(acx - bcx, acy - bcy)


def _box_iou_pure(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(1e-6, aa + ab - inter)


def _box_in_known_pure(box: Sequence[float], known: Sequence[Sequence[float]]) -> bool:
    """与 vision_auto._box_in_known 完全相同的判定（纯函数版，便于单测无重依赖导入）。"""
    if not known:
        return False
    bcx = (float(box[0]) + float(box[2])) / 2.0
    bcy = (float(box[1]) + float(box[3])) / 2.0
    bw = max(1.0, float(box[2]) - float(box[0]))
    bh = max(1.0, float(box[3]) - float(box[1]))
    b_area = bw * bh
    for kb in known:
        if kb is None or len(kb) < 4:
            continue
        kw = max(1.0, float(kb[2]) - float(kb[0]))
        kh = max(1.0, float(kb[3]) - float(kb[1]))
        if _box_iou_pure(box, kb) >= 0.30:
            return True
        kcx = (float(kb[0]) + float(kb[2])) / 2.0
        kcy = (float(kb[1]) + float(kb[3])) / 2.0
        dx = abs(bcx - kcx) / max(bw, kw)
        dy = abs(bcy - kcy) / max(bh, kh)
        ratio = b_area / max(1.0, kw * kh)
        if dx <= 0.25 and dy <= 0.25 and 0.55 <= ratio <= 1.8:
            return True
    return False


def rows_likely_same_pure(
    a: Mapping[str, Any], b: Mapping[str, Any], label_a: str, label_b: str
) -> bool:
    """与 vision_auto._rows_likely_same 完全相同的聚类判据（cluster_duplicates）。"""
    ba, bb = a.get("box") or [], b.get("box") or []
    if len(ba) < 4 or len(bb) < 4:
        return False
    acx, acy = (float(ba[0]) + float(ba[2])) / 2.0, (float(ba[1]) + float(ba[3])) / 2.0
    bcx, bcy = (float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0
    aw, ah = max(1.0, float(ba[2]) - float(ba[0])), max(1.0, float(ba[3]) - float(ba[1]))
    bw, bh = max(1.0, float(bb[2]) - float(bb[0])), max(1.0, float(bb[3]) - float(bb[1]))
    dist = max(abs(acx - bcx) / max(aw, bw), abs(acy - bcy) / max(ah, bh))
    same_label = bool(label_a and label_b and label_a == label_b)
    if same_label and dist <= 0.42:
        return True
    if dist <= 0.28:
        return True
    if same_label:
        a_area, b_area = aw * ah, bw * bh
        a_in_b = (bb[0] <= acx <= bb[2] and bb[1] <= acy <= bb[3])
        b_in_a = (ba[0] <= bcx <= ba[2] and ba[1] <= bcy <= ba[3])
        if a_in_b and a_area <= 0.72 * b_area:
            return True
        if b_in_a and b_area <= 0.72 * a_area:
            return True
    return False


def count_cluster_cls(todo_rows: Sequence[Mapping[str, Any]]) -> int:
    """估算 _refine_table_rows(cluster_duplicates=True) 实际送分类的代表框数。

    口径与 vision_auto.py:1380-1399 一致：
    - 只在 todo（未被 known 覆盖的行）内聚类，不包含 cls_skipped 行；
    - 生产在调用 _refine_table_rows 前 todo 的 conf 仍是检测 conf（分类尚未跑），故按 det_conf 降序贪心聚类；
    - label 取 det_tile（源码即 ``det_tile or tile``）；
    - 每簇只有 g[0] 代表框被分类，其余复制结果。每个代表框跑 TABLE_CLS_ROTATIONS 3 个方向。
    """
    rows = list(todo_rows or ())
    if not rows:
        return 0
    order = sorted(
        range(len(rows)),
        key=lambda i: -float(rows[i].get("det_conf") if rows[i].get("det_conf") is not None
                              else (rows[i].get("conf") or 0.0)),
    )
    groups: list[list[int]] = []
    for idx in order:
        row = rows[idx]
        label = str(row.get("det_tile") or row.get("tile") or "")
        placed = False
        for g in groups:
            if any(
                rows_likely_same_pure(
                    row, rows[j], label, str(rows[j].get("det_tile") or rows[j].get("tile") or "")
                )
                for j in g
            ):
                g.append(idx)
                placed = True
                break
        if not placed:
            groups.append([idx])
    return len(groups)


def skipped_row_with_label(row: Mapping[str, Any], locked_label: Optional[str]) -> dict[str, Any]:
    """模拟生产跳过分类后的输入行：去掉分类字段、cls_skipped=True，label 沿用 memory 锁定 label。

    未找到锁定 label 时回退检测标签 det_tile（与 analyze_frame 未分类时 tile 初值一致）。
    """
    r = dict(row)
    r["tile"] = str(r.get("det_tile") or r.get("tile") or "")
    r["conf"] = float(r.get("det_conf") if r.get("det_conf") is not None else (r.get("conf") or 0.0))
    for k in ("class_top3", "cls_conf", "cls_tile", "cls_source"):
        r.pop(k, None)
    r["cls_skipped"] = True
    if locked_label:
        r["tile"] = str(locked_label)
    return r


def update_agree_streaks(
    prev_streaks: Mapping[int, int], track_rows: Sequence[Mapping[str, Any]]
) -> dict[int, int]:
    """纯函数：根据本帧轨迹观测更新 ``det_tile == label`` 的连续帧数（漏检/不一致清零）。"""
    out: dict[int, int] = {}
    for m in track_rows or ():
        tid = int(m.get("track_id"))
        label = m.get("label")
        det = str(m.get("det_tile") or "")
        ok = (
            bool(label) and label not in ("?", "未知")
            and det == str(label)
            and int(m.get("misses") or 0) == 0
            and not m.get("removed") and not m.get("hidden")
        )
        out[tid] = (int((prev_streaks or {}).get(tid, 0)) + 1) if ok else 0
    # 已不在 track_rows 中的轨迹不保留旧连胜（返回字典只含当前观测到的 track_id）
    return out


def plan_known_boxes(
    mem_rows: Sequence[Mapping[str, Any]],
    locked_boxes: Sequence[Sequence[float]],
    *,
    extra_stable: bool = False,
    min_hits: int = 5,
    max_misses: int = 0,
    min_agree_streak: int = 3,
    require_det_agree: bool = True,
    require_state_active: bool = True,
    respect_recheck: bool = True,
    exclude_ids: Sequence[int] = (),
    motion: Any = None,
    max_extra: Optional[int] = None,
    return_details: bool = False,
):
    """纯函数：在基线 ``locked_boxes`` 基础上规划要传给 known_boxes 的框列表。

    参数 ``mem_rows``：候选轨迹字典列表（字段：``track_id/box/label/hits/confirmed/state/misses/
    moving/det_tile/refresh_tile/agree_streak``，可直接由 ``track_to_mem_row`` 生成）。
    ``locked_boxes``：基线已锁框（调用方已用 ``exclude_ids`` 排除本帧复核轨迹）。

    ``extra_stable=False``（方案 A）：原样返回基线 known_boxes 拷贝。
    ``extra_stable=True``（方案 B）：只**追加**同时满足以下条件的轨迹框，绝不删减基线框：
      - 已锁定牌名 ``label`` 非空且非 ?，``confirmed=True``，``hits >= min_hits``；
      - ``misses <= max_misses``、``not moving``、未 removed/hidden、非 claimed/副露；
      - ``state == "active"``（``require_state_active=True`` 时）；
      - 无正在累积的改判证据（``refresh_tile`` 为空）且 ``not conflict``；
      - 连续 ``agree_streak >= min_agree_streak`` 且当前 ``det_tile == label``（``require_det_agree`` 时）；
      - ``respect_recheck=True`` 时跳过 ``exclude_ids``（保留间歇复核预算给错名刷新让路）；
      - ``max_extra`` 非空时按 ``(-agree_streak, track_id)`` 排序截断，保证确定性。

    返回 ``list[list[float]]``（默认）或 ``(boxes, details_dict)``（``return_details=True``）。
    """
    base = [_fbox(b) for b in (locked_boxes or ()) if b is not None and len(b) >= 4]
    boxes: list[list[float]] = list(base)
    details: dict[str, Any] = {
        "n_base": len(base), "extra_track_ids": [], "extra_boxes": [],
    }
    if not extra_stable:
        if return_details:
            return boxes, details
        return boxes

    excl = {int(x) for x in (exclude_ids or ())}
    base_keys = {tuple(round(v, 4) for v in b) for b in base}
    picked: list[tuple[int, int, list[float]]] = []
    for m in mem_rows or ():
        try:
            tid = int(m.get("track_id"))
        except (TypeError, ValueError):
            continue
        label = m.get("label")
        if not label or str(label) in ("?", "未知"):
            continue
        if int(m.get("hits") or 0) < int(min_hits):
            continue
        if not bool(m.get("confirmed", False)):
            continue
        if int(m.get("misses") or 0) > int(max_misses):
            continue
        if m.get("moving") or m.get("removed") or m.get("hidden"):
            continue
        if m.get("claimed") or m.get("meld") or m.get("meld_id") is not None:
            continue
        if require_state_active and m.get("state") != "active":
            continue
        if respect_recheck and tid in excl:
            continue
        if m.get("refresh_tile") or m.get("conflict"):
            continue
        streak = int(m.get("agree_streak") or 0)
        if streak < int(min_agree_streak):
            continue
        if require_det_agree and str(m.get("det_tile") or "") != str(label):
            continue
        raw_b = m.get("box") or []
        if len(raw_b) < 4:
            continue
        if motion is not None:
            wb = warp_box(raw_b, motion)
            b = _fbox(wb) if wb is not None else None
        else:
            b = _fbox(raw_b)
        if b is None:
            continue
        bkey = tuple(round(v, 4) for v in b)
        if bkey in base_keys:
            continue  # 已在基线 locked_boxes 里（不重复计入新增，但本轨迹仍算被覆盖）
        picked.append((-streak, tid, b))

    picked.sort(key=lambda x: (x[0], x[1]))
    if max_extra is not None:
        picked = picked[:max(0, int(max_extra))]
    for _, tid, b in picked:
        boxes.append(b)
        base_keys.add(tuple(round(v, 4) for v in b))
        details["extra_track_ids"].append(tid)
        details["extra_boxes"].append(b)
    if return_details:
        return boxes, details
    return boxes


def track_to_mem_row(tr: Any, *, agree_streak: int = 0) -> dict[str, Any]:
    """从 TileTrack（或同名属性的轻量对象）提取 plan_known_boxes 所需字段。"""
    return {
        "track_id": int(getattr(tr, "track_id")),
        "box": list(getattr(tr, "box")),
        "label": getattr(tr, "label", None),
        "hits": int(getattr(tr, "hits", 0)),
        "confirmed": bool(getattr(tr, "confirmed", False)),
        "state": getattr(tr, "state", ""),
        "misses": int(getattr(tr, "misses", 0)),
        "moving": bool(getattr(tr, "moving", False)),
        "removed": bool(getattr(tr, "removed", False)),
        "hidden": bool(getattr(tr, "hidden", False)),
        "det_tile": str(getattr(tr, "det_tile", "") or ""),
        "refresh_tile": str(getattr(tr, "refresh_tile", "") or ""),
        "claimed": bool(getattr(tr, "claimed", False)),
        "meld_id": getattr(tr, "meld_id", None),
        "conflict": bool(getattr(tr, "conflict", False)),
        "agree_streak": int(agree_streak),
    }


# ---------------------------------------------------------------------------
# 缓存回放（仅 TableMemory.update + 纯函数 known_boxes 命中判定）
# ---------------------------------------------------------------------------
def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    arr = sorted(float(v) for v in sorted_vals)
    idx = min(len(arr) - 1, max(0, int(round((q / 100.0) * (len(arr) - 1)))))
    return arr[idx]


def _stats_summary(vals: Sequence[float]) -> dict[str, float]:
    vals = list(vals or [])
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0}
    return {
        "mean": round(sum(vals) / len(vals), 4),
        "p50": round(_percentile(vals, 50), 2),
        "p90": round(_percentile(vals, 90), 2),
        "max": round(max(vals), 2),
    }


def default_cfg(name: str, **kw) -> dict[str, Any]:
    cfg = {
        "name": name,
        "recheck_budget": 4,
        "extra_stable": False,
        "strip_mode": "memory_label",  # 主对比口径：跳过行 label 沿用 memory 锁定 label
        "min_hits": 5,
        "max_misses": 0,
        "min_agree_streak": 3,
        "require_det_agree": True,
        "require_state_active": True,
        "respect_recheck": True,
        "max_extra": None,
    }
    cfg.update(kw)
    return cfg


def simulate_cache(items: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any], seg: tuple[float, float]) -> dict[str, Any]:
    """对一个缓存回放单个配置，返回 L.eval_frames 指标 + 每帧分类负载/稳定漏跳过/风险统计。"""
    import eval_dynamic_ab as E
    import dead_ledger_eval_lib as L
    from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
    from mahjong.table_regions import meld_zone_of_box
    from mahjong.vision_auto import _box_in_known

    # 自检：纯函数 _box_in_known_pure 与生产 _box_in_known 在本缓存前 5 帧基线框上结果一致
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    max_miss = 2 if mem.live_tracking else 0
    budget = int(cfg.get("recheck_budget", 4))
    strip_mode = str(cfg.get("strip_mode", "memory_label"))

    agree_streaks: dict[int, int] = {}
    prev_labels: dict[int, Optional[str]] = {}
    label_change_events = 0
    label_change_by_source: dict[str, int] = {}

    hud_frames: list[tuple[float, list[dict]]] = []
    per_n_rows: list[float] = []
    per_n_skipped: list[float] = []
    per_n_todo: list[float] = []
    per_n_cls_reps: list[float] = []
    per_n_cls_crops: list[float] = []
    per_stable_unskipped: list[float] = []
    per_skipped_det_mismatch: list[float] = []
    per_skipped_trk_det_mismatch: list[float] = []

    tot_rows = tot_skipped = 0
    stable_unskip_reasons = {
        "recheck_excluded": 0, "was_moving": 0, "was_unlocked": 0,
        "was_tentative": 0, "was_misses_gt_max": 0, "geom_or_other": 0,
    }
    known_owner_invariant_checked = False
    box_in_known_pure_mismatches = 0

    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        recheck_ids = mem.pick_recheck_ids(t, budget) if budget > 0 else []
        recheck_set = {int(x) for x in recheck_ids}
        base_known = mem.locked_boxes(motion, exclude_ids=recheck_ids)

        tracks_pre = {tr.track_id: tr for tr in mem._tracks.values()}
        mem_rows = [track_to_mem_row(tr, agree_streak=agree_streaks.get(tr.track_id, 0))
                    for tr in tracks_pre.values()]
        known, kdet = plan_known_boxes(
            mem_rows, base_known,
            extra_stable=bool(cfg.get("extra_stable", False)),
            min_hits=int(cfg.get("min_hits", 5)),
            max_misses=int(cfg.get("max_misses", 0)),
            min_agree_streak=int(cfg.get("min_agree_streak", 3)),
            require_det_agree=bool(cfg.get("require_det_agree", True)),
            require_state_active=bool(cfg.get("require_state_active", True)),
            respect_recheck=bool(cfg.get("respect_recheck", True)),
            exclude_ids=recheck_ids,
            motion=motion,
            max_extra=cfg.get("max_extra"),
            return_details=True,
        )

        # 构造 known box -> (owner track label, owner tid) 映射（严格复刻 locked_boxes 的筛选与顺序）
        owners: list[tuple[list[float], str, int]] = []
        for tr in tracks_pre.values():
            if tr.label is None or tr.removed or tr.misses > max_miss or tr.moving:
                continue
            if tr.track_id in recheck_set:
                continue
            if tr.state == OCCLUDED and not mem.live_tracking:
                continue
            b = warp_box(tr.box, motion) if motion is not None else list(tr.box)
            if b is not None:
                owners.append((list(b), str(tr.label), int(tr.track_id)))
        if not known_owner_invariant_checked:
            assert len(owners) == len(base_known) and all(
                all(abs(x - y) < 1e-6 for x, y in zip(o[0], bk)) for o, bk in zip(owners, base_known)
            ), "locked_boxes owner 映射重建不一致"
            known_owner_invariant_checked = True
        label_by_tid = {int(m["track_id"]): str(m["label"]) for m in mem_rows if m.get("label")}
        for tid, eb in zip(kdet["extra_track_ids"], kdet["extra_boxes"]):
            owners.append((_fbox(eb), label_by_tid.get(int(tid), ""), int(tid)))

        rows_in: list[dict] = []
        skipped_flags: list[bool] = []
        skipped_labels: list[Optional[str]] = []
        n_skipped_det_ne_label = 0
        for r in rows:
            hit = _box_in_known(r["box"], known)
            if hit != _box_in_known_pure(r["box"], known):
                box_in_known_pure_mismatches += 1
            skipped_flags.append(bool(hit))
            if hit:
                best_o = None
                best_d = float("inf")
                for ob, olabel, otid in owners:
                    if _box_in_known(r["box"], [ob]):
                        d = _center_dist(r["box"], ob)
                        if d < best_d:
                            best_d, best_o = d, (olabel, otid)
                locked_label = best_o[0] if best_o else None
                skipped_labels.append(locked_label)
                if strip_mode == "memory_label":
                    rows_in.append(skipped_row_with_label(r, locked_label))
                else:
                    rows_in.append(E._strip_cls(r))
                det_t = str(r.get("det_tile") or "")
                if det_t and locked_label and det_t != locked_label:
                    n_skipped_det_ne_label += 1
            else:
                rows_in.append(dict(r))  # 保留缓存真实分类结果
                skipped_labels.append(None)

        pre_snap = {
            tid: (bool(tr.moving), tr.label is None, int(tr.misses), tr.state)
            for tid, tr in tracks_pre.items()
        }
        mem.update(
            t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None,
        )

        # 后帧 agree_streaks 更新（供下一帧 pre-update 判断）
        agree_streaks = update_agree_streaks(agree_streaks, [
            track_to_mem_row(tr, agree_streak=0) for tr in mem._tracks.values()
        ])

        # label 改判统计（区分 strong_refresh / refresh / 其他）
        for tid, tr in mem._tracks.items():
            old = prev_labels.get(tid)
            if tid in prev_labels and old != tr.label and tr.label is not None:
                label_change_events += 1
                src = str(tr.label_source or "other")
                label_change_by_source[src] = label_change_by_source.get(src, 0) + 1
            prev_labels[tid] = tr.label

        # 非跳过行里属于 history_rows() 稳定轨迹（hits>=5, confirmed, state active, misses==0）的行
        hist = mem.history_rows()
        h_ids = {int(r["track_id"]) for r in hist if r.get("track_id") is not None}
        tr_list = [tr for tr in mem._tracks.values() if not tr.removed and not tr.hidden]
        box_key_map: dict[tuple, list] = {}
        for tr in tr_list:
            bk = tuple(round(float(v), 2) for v in tr.box)
            box_key_map.setdefault(bk, []).append(tr)

        n_rows = len(rows)
        n_skipped = sum(1 for x in skipped_flags if x)
        todo_rows = [r for r, s in zip(rows, skipped_flags) if not s]
        n_todo = len(todo_rows)
        n_cls_reps = count_cluster_cls(todo_rows)

        stable_unskip = 0
        skipped_trk_ids = set()
        for r, s in zip(rows, skipped_flags):
            bk = tuple(round(float(v), 2) for v in r["box"])
            cand = box_key_map.get(bk) or []
            if not cand:
                # 兜底：中心最近且 IoU>=0.3
                cand = sorted(
                    [tr for tr in tr_list if _box_iou_pure(tr.box, r["box"]) >= 0.3],
                    key=lambda tr: _center_dist(tr.box, r["box"]),
                )[:1]
            tr = cand[0] if cand else None
            if s:
                if tr is not None and tr.label and tr.det_tile and tr.det_tile != tr.label:
                    skipped_trk_ids.add(int(tr.track_id))
                continue
            if tr is None or int(tr.track_id) not in h_ids:
                continue
            if not (int(tr.hits) >= 5 and tr.confirmed and tr.state == "active" and int(tr.misses) == 0):
                continue
            stable_unskip += 1
            tid = int(tr.track_id)
            p = pre_snap.get(tid)
            if tid in recheck_set:
                stable_unskip_reasons["recheck_excluded"] += 1
            elif p and p[0]:
                stable_unskip_reasons["was_moving"] += 1
            elif p and p[1]:
                stable_unskip_reasons["was_unlocked"] += 1
            elif p and p[3] != "active":
                stable_unskip_reasons["was_tentative"] += 1
            elif p and p[2] > max_miss:
                stable_unskip_reasons["was_misses_gt_max"] += 1
            else:
                stable_unskip_reasons["geom_or_other"] += 1

        per_n_rows.append(n_rows)
        per_n_skipped.append(n_skipped)
        per_n_todo.append(n_todo)
        per_n_cls_reps.append(n_cls_reps)
        per_n_cls_crops.append(n_cls_reps * N_ROTATIONS)
        per_stable_unskipped.append(stable_unskip)
        per_skipped_det_mismatch.append(n_skipped_det_ne_label)
        per_skipped_trk_det_mismatch.append(len(skipped_trk_ids))
        tot_rows += n_rows
        tot_skipped += n_skipped

        # HUD 输出与 dead_ledger_eval_lib.baseline_frames 完全一致
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(hist, all_tr, max_misses=8)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        rr = [
            {"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
            for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")
        ]
        hud_frames.append((float(t), L.filter_output_rows(rr)))

    ev = L.eval_frames(hud_frames, seg)
    per_snap = ev.pop("per_snapshot", [])
    return {
        "cfg": dict(cfg),
        "eval": ev,
        "per_snapshot": per_snap,
        "load": {
            "n_frames": len(items),
            "table_rows_mean": _stats_summary(per_n_rows)["mean"],
            "skipped_rows": _stats_summary(per_n_skipped),
            "skip_frac_pooled": round(tot_skipped / max(1, tot_rows), 4),
            "cls_todo_no_cluster": _stats_summary(per_n_todo),
            "cls_reps_clustered": _stats_summary(per_n_cls_reps),
            "cls_crops_3rot": _stats_summary(per_n_cls_crops),
            "stable_unskipped_rows": _stats_summary(per_stable_unskipped),
            "stable_unskip_reasons_total": dict(stable_unskip_reasons),
            "skipped_det_ne_label_per_frame": _stats_summary(per_skipped_det_mismatch),
            "skipped_tracks_det_mismatch_per_frame": _stats_summary(per_skipped_trk_det_mismatch),
            "label_change_events": label_change_events,
            "label_change_by_source": label_change_by_source,
            "box_in_known_pure_mismatches": box_in_known_pure_mismatches,
        },
    }


def summarize_pair(base: Mapping[str, Any], other: Mapping[str, Any]) -> dict[str, Any]:
    ev0, ev1 = base["eval"], other["eval"]
    sp0 = {round(float(x["t"]), 3): x for x in base.get("per_snapshot", [])}
    snap_diffs = []
    for x in other.get("per_snapshot", []):
        k = round(float(x["t"]), 3)
        o = sp0.get(k)
        if o and (o["correct"] != x["correct"] or o["pred"] != x["pred"] or o["gt"] != x["gt"]):
            snap_diffs.append({
                "t": x["t"], "gt": x["gt"],
                "base_pred": o["pred"], "other_pred": x["pred"],
                "base_correct": o["correct"], "other_correct": x["correct"],
            })
    b_cls = base["load"]["cls_reps_clustered"]["mean"]
    o_cls = other["load"]["cls_reps_clustered"]["mean"]
    return {
        "delta_cls_reps_per_frame": round(o_cls - b_cls, 4),
        "cls_reps_reduction_frac_vs_base": round((b_cls - o_cls) / max(1e-6, b_cls), 4),
        "delta_P": round(ev1["precision"] - ev0["precision"], 4),
        "delta_R": round(ev1["recall"] - ev0["recall"], 4),
        "delta_Top1": round(ev1["top1"] - ev0["top1"], 4),
        "delta_correct": int(ev1["correct"] - ev0["correct"]),
        "churn_removed_diff": int(ev1["churn"]["removed_events"] - ev0["churn"]["removed_events"]),
        "churn_renamed_diff": int(ev1["churn"]["renamed_at_pos_events"] - ev0["churn"]["renamed_at_pos_events"]),
        "changed_snapshots": snap_diffs,
    }


def tune_configs() -> list[dict[str, Any]]:
    cfgs = [
        # 生产精确复现锚点（det_tile 口径，应与 L.baseline_frames 完全一致）
        default_cfg("A_prod_detstrip", strip_mode="det_tile"),
        # 主对比基线 A：memory_label 反作弊口径
        default_cfg("A_mem_label", strip_mode="memory_label"),
        # B：只追加额外稳定轨迹，保留 4 张/帧复核预算（respect_recheck=True）
        default_cfg("B_extra_h5_s3_rg", extra_stable=True, min_hits=5, min_agree_streak=3, respect_recheck=True),
        default_cfg("B_extra_h5_s1_rg", extra_stable=True, min_hits=5, min_agree_streak=1, respect_recheck=True),
        default_cfg("B_extra_h3_s1_rg", extra_stable=True, min_hits=3, min_agree_streak=1, respect_recheck=True),
        # B 变体：respect_recheck=False（把复核预算也吃掉）
        default_cfg("B_extra_h5_s3_norg", extra_stable=True, min_hits=5, min_agree_streak=3, respect_recheck=False),
        # B 变体：缩减 recheck 预算 4 -> 2 / 1 / 0
        default_cfg("B_extra_h5_s1_rb2", extra_stable=True, min_hits=5, min_agree_streak=1, recheck_budget=2),
        default_cfg("B_extra_h5_s1_rb1", extra_stable=True, min_hits=5, min_agree_streak=1, recheck_budget=1),
        default_cfg("B_extra_h5_s1_rb0", extra_stable=True, min_hits=5, min_agree_streak=1, recheck_budget=0),
        default_cfg("B_norelock_rb2", extra_stable=False, recheck_budget=2),
    ]
    return cfgs


def load_items(cache_name: str) -> list[dict]:
    return pickle.loads((LIVE / cache_name).read_bytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("tune", "holdout"), default="tune")
    ap.add_argument("--holdout-configs", default="", help="holdout 阶段指定配置 name 列表（逗号分隔，仅跑指定配置）")
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args()
    out_path = Path(args.out)
    out: dict[str, Any] = {}
    if out_path.exists():
        out = json.loads(out_path.read_text(encoding="utf-8"))

    if args.phase == "tune":
        t0 = time.time()
        results: dict[str, Any] = {}
        cfgs = tune_configs()
        for cache_name, seg, tag in TUNE_SPECS:
            items = load_items(cache_name)
            results[tag] = {}
            base_mem_label = None
            for cfg in cfgs:
                r = simulate_cache(items, cfg, seg)
                results[tag][cfg["name"]] = r
                if cfg["name"] == "A_mem_label":
                    base_mem_label = r
                l = r["load"]
                e = r["eval"]
                print(
                    f"[{tag}] {cfg['name']:22s} cls_reps={l['cls_reps_clustered']['mean']:.2f}"
                    f"(P90={l['cls_reps_clustered']['p90']:.0f}) crops={l['cls_crops_3rot']['mean']:.1f}"
                    f" skip={l['skip_frac_pooled']:.3f} stable_unsk={l['stable_unskipped_rows']['mean']:.2f}"
                    f" | P={e['precision']:.4f} R={e['recall']:.4f} T={e['top1']:.4f} corr={e['correct']}",
                    flush=True,
                )
            # 与 L.baseline_frames 精确对拍
            import dead_ledger_eval_lib as L
            ref = L.eval_frames(L.baseline_frames(cache_name), seg)
            ref.pop("per_snapshot", None)
            a_prod = results[tag]["A_prod_detstrip"]
            pair_sum = {
                k: summarize_pair(base_mem_label, v) if base_mem_label else {}
                for k, v in results[tag].items()
            }
            # 精简 per_snapshot 存储：仅保留基线锚点对比摘要
            for v in results[tag].values():
                v.pop("per_snapshot", None)
            results[tag] = {
                "pairs_vs_A_mem_label": pair_sum,
                "baseline_frames_ref": {
                    k: ref[k] for k in ("precision", "recall", "top1", "correct", "pos_matched", "churn")
                },
                "a_prod_exact_match_ref": (
                    a_prod["eval"]["correct"] == ref["correct"]
                    and a_prod["eval"]["precision"] == ref["precision"]
                    and a_prod["eval"]["recall"] == ref["recall"]
                    and a_prod["eval"]["churn"] == ref["churn"]
                ),
                "configs": results[tag],
            }
        out["tune"] = results
        out["tune_elapsed_s"] = round(time.time() - t0, 2)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"tune done in {out['tune_elapsed_s']}s -> {out_path}", flush=True)

    else:
        names = [x.strip() for x in args.holdout_configs.split(",") if x.strip()]
        if not names:
            raise SystemExit("holdout 阶段必须用 --holdout-configs 显式指定已定稿的配置（且只跑一次）")
        all_cfgs = {c["name"]: c for c in tune_configs()}
        # 允许从命令行传 JSON 自定义配置
        for part in names:
            if part.startswith("{"):
                c = json.loads(part)
                all_cfgs[c["name"]] = c
        req = [x for x in names if not x.startswith("{")]
        cache_name, seg, tag = HOLDOUT_SPEC
        items = load_items(cache_name)
        hr = out.setdefault("holdout", {}).setdefault(tag, {})
        for nm in req:
            if nm not in all_cfgs:
                raise SystemExit(f"未知配置 {nm}")
            r = simulate_cache(items, all_cfgs[nm], seg)
            r.pop("per_snapshot", None)
            hr[nm] = r
            e, l = r["eval"], r["load"]
            print(
                f"[HOLDOUT {tag}] {nm} cls_reps={l['cls_reps_clustered']['mean']:.2f}"
                f" P={e['precision']} R={e['recall']} T={e['top1']} corr={e['correct']}", flush=True,
            )
        if "A_mem_label" in hr:
            hr.setdefault("pairs_vs_A_mem_label", {})
            for nm in req:
                if nm in hr:
                    hr["pairs_vs_A_mem_label"][nm] = summarize_pair(hr["A_mem_label"], hr[nm])
        import dead_ledger_eval_lib as L
        ref = L.eval_frames(L.baseline_frames(cache_name), seg)
        ref.pop("per_snapshot", None)
        hr["baseline_frames_ref"] = {
            k: ref[k] for k in ("precision", "recall", "top1", "correct", "pos_matched", "churn")
        }
        if "A_prod_detstrip" in hr:
            a_prod = hr["A_prod_detstrip"]["eval"]
            hr["a_prod_exact_match_ref"] = (
                a_prod["correct"] == ref["correct"]
                and a_prod["precision"] == ref["precision"]
                and a_prod["recall"] == ref["recall"]
                and a_prod["churn"] == ref["churn"]
            )
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
