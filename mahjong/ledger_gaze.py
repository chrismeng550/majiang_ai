# -*- coding: utf-8 -*-
"""模型 C6（纯函数，不接生产）：视线离开-回来的冻结账本 / 重关联决策规则。

不 import 任何生产类，只做 dict / list 变换；绝不修改输入对象。

设计契约（严格对应“离开后回来：记牌与顺序还在、且不重复记”的用户目标）：
- ``view_state="away"``（视线不在牌桌）：账本原样返回，不增、不改、不删、不动位置。
- ``view_state="realign_pending"``（刚回来、配准尚未确认可信）：
  - 原账本行全部保留并照常展示（``ledger_rows`` 中原行完全不动）；
  - 新轨迹不允许直接变成正式新账本行 → 全部 track_id 进 ``blocked_new_track_ids``；
  - 若新轨迹声称与旧轨迹配回（``same_as_old_id`` 非空）但 ``realign_ok=False`` → 同时进 ``pending_new_ids``。
- ``view_state="normal"``（配准已确认或本来就没离开）：
  - ``same_as_old_id`` 非空且能在账本中找到对应旧行 → ``rebind_pairs`` 追加 ``(新轨迹id, 旧track_id)``，
    建议主流程合并回旧轨迹并继承原 ``seq/first_t``；**不产生新账本行**；
  - 未匹配旧轨迹的新轨迹：只有当其位置**不落在任何仍缺失旧账本行的预测位置**（``pred_missing_boxes``）
    附近时才允许作为新账本行（``accept_new_ids`` / ``accepted_new_rows``，追加在原账本末尾）；
    否则进 ``pending_new_ids``（疑似旧牌重现但没配上，先挂起，不重复记牌）。
- 任何情况下都不删除缺失的旧账本行，不重排已有行的 ``seq`` 与 ``first_t``。

几何判断（能否与旧轨迹配回）由调用方或重配准模块传入 ``same_as_old_id``；本模块只做保守挂起/去重门。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

VIEW_STATES = ("normal", "away", "realign_pending")
DEFAULT_NEAR_DIST_PX = 45.0


def _box_center(box: Sequence[float]) -> Optional[tuple[float, float]]:
    if box is None or not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    try:
        return (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0
    except (TypeError, ValueError):
        return None


def _row_center(row: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    c = _box_center(row.get("box"))
    if c is not None:
        return c
    if row.get("cx") is not None and row.get("cy") is not None:
        try:
            return float(row["cx"]), float(row["cy"])
        except (TypeError, ValueError):
            return None
    return None


def _pred_center(item: Any) -> Optional[tuple[float, float]]:
    if isinstance(item, Mapping):
        c = _row_center(item)
        if c is not None:
            return c
        b = item.get("pred_box") or item.get("box")
        return _box_center(b)
    return _box_center(item)


def _near_any(pos: Optional[tuple[float, float]], boxes: Sequence[Any], near_dist_px: float) -> bool:
    if pos is None or not boxes:
        return False
    px, py = pos
    for item in boxes:
        pc = _pred_center(item)
        if pc is not None and math.hypot(px - pc[0], py - pc[1]) <= near_dist_px:
            return True
    return False


def _copy_row(row: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        out[k] = list(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v)
    return out


def ledger_decide(
    history_rows_in: Sequence[Mapping[str, Any]],
    new_tracks_info: Sequence[Mapping[str, Any]],
    *,
    view_state: str,
    realign_ok: bool = False,
    pred_missing_boxes: Optional[Sequence[Any]] = None,
    near_dist_px: float = DEFAULT_NEAR_DIST_PX,
) -> dict[str, Any]:
    """视线离开-回来的账本冻结/重关联决策（纯函数）。

    Args:
        history_rows_in: 冻结账本行序列 ``[{"track_id", "tile", "seq", "first_t", "box", ...}]``。
        new_tracks_info: 当前帧轨迹/候选 ``[{"track_id", "box", "tile", "same_as_old_id", "first_t", ...}]``。
        view_state: ``"normal" | "away" | "realign_pending"``。
        realign_ok: 配准是否已被确认为可信。
        pred_missing_boxes: 仍缺失旧账本行的预测位置列表（元素可为 box 或含 ``box`` 的 dict）。
        near_dist_px: “落在缺失旧行附近”的中心距阈值（像素，默认 45px，与项目 GT 配对口径一致）。

    Returns:
        ``{"ledger_rows", "rebind_pairs", "accept_new_ids", "accepted_new_rows",
        "pending_new_ids", "blocked_new_track_ids", "missing_old_ids", "view_state", "stats"}``。
    """
    if view_state not in VIEW_STATES:
        raise ValueError(f"unknown view_state: {view_state!r}, expected one of {VIEW_STATES}")

    old_rows = [_copy_row(r) for r in (history_rows_in or [])]
    new_tracks = list(new_tracks_info or ())
    old_by_id = {r.get("track_id"): r for r in old_rows if r.get("track_id") is not None}
    preds = list(pred_missing_boxes or ())

    # 仍缺失的旧行 id：显式传入 pred_missing_boxes 的 track_id（若有），供调用方做补充核对；账本永不删除
    missing_old_ids = []
    for item in preds:
        if isinstance(item, Mapping) and item.get("track_id") in old_by_id and item.get("track_id") not in missing_old_ids:
            missing_old_ids.append(item["track_id"])

    rebind_pairs: list[tuple[Any, Any]] = []
    accept_new_ids: list[Any] = []
    accepted_new_rows: list[dict[str, Any]] = []
    pending_new_ids: list[Any] = []
    blocked_new_track_ids: list[Any] = []

    if view_state == "away":
        # 账本不增不改不删；所有新轨迹都拦下，不改写账本状态
        for nt in new_tracks:
            tid = nt.get("track_id")
            if tid is not None:
                blocked_new_track_ids.append(tid)
        return {
            "view_state": view_state,
            "ledger_rows": old_rows,
            "rebind_pairs": [],
            "accept_new_ids": [],
            "accepted_new_rows": [],
            "pending_new_ids": [],
            "blocked_new_track_ids": blocked_new_track_ids,
            "missing_old_ids": missing_old_ids,
            "stats": {"n_old": len(old_rows), "n_new_in": len(new_tracks), "n_ledger": len(old_rows)},
        }

    max_seq = 0.0
    for r in old_rows:
        try:
            max_seq = max(max_seq, float(r.get("seq") or 0))
        except (TypeError, ValueError):
            pass

    for idx, nt in enumerate(new_tracks):
        tid = nt.get("track_id")
        same_id = nt.get("same_as_old_id")

        if view_state == "realign_pending":
            if tid is not None and tid not in blocked_new_track_ids:
                blocked_new_track_ids.append(tid)
            # 配准未确认可信时不允许重绑或新增；声称配回的记入 pending_new_ids 供复核
            if same_id is not None and not realign_ok and tid is not None:
                if tid not in pending_new_ids:
                    pending_new_ids.append(tid)
            continue

        # view_state == "normal"
        if same_id is not None and same_id in old_by_id:
            # 合并回旧轨迹：继承原 seq/first_t，不产生新账本行
            if tid is not None and (tid, same_id) not in rebind_pairs:
                rebind_pairs.append((tid, same_id))
            continue

        # 未匹配任何旧轨迹（或声称的 same_as_old_id 已不在账本里）：看是否靠近仍缺失旧行的预测位置
        pos = _row_center(nt)
        if _near_any(pos, preds, float(near_dist_px)):
            if tid is not None and tid not in pending_new_ids:
                pending_new_ids.append(tid)
            continue

        if tid is not None and tid not in accept_new_ids:
            accept_new_ids.append(tid)
            new_row = {
                "track_id": tid,
                "tile": nt.get("tile") or "?",
                "seq": int(max_seq + len(accepted_new_rows) + 1) if float(max_seq).is_integer() else max_seq + len(accepted_new_rows) + 1,
                "first_t": nt.get("first_t") if nt.get("first_t") is not None else nt.get("t"),
                "box": list(nt["box"]) if isinstance(nt.get("box"), (list, tuple)) else nt.get("box"),
                "from_gaze_candidate": True,
            }
            accepted_new_rows.append(new_row)

    ledger_rows = old_rows + accepted_new_rows
    return {
        "view_state": view_state,
        "ledger_rows": ledger_rows,
        "rebind_pairs": rebind_pairs,
        "accept_new_ids": accept_new_ids,
        "accepted_new_rows": accepted_new_rows,
        "pending_new_ids": pending_new_ids,
        "blocked_new_track_ids": blocked_new_track_ids,
        "missing_old_ids": missing_old_ids,
        "stats": {
            "n_old": len(old_rows),
            "n_new_in": len(new_tracks),
            "n_ledger": len(ledger_rows),
            "n_rebind": len(rebind_pairs),
            "n_accept": len(accept_new_ids),
            "n_pending": len(pending_new_ids),
        },
    }
