# -*- coding: utf-8 -*-
"""F1 回放器：镜像 P1.run_p1_replay 的上游与过滤链（基线可逐位对拍），额外提供：
- 每帧各环节（history_rows → drop_stale → dead_ledger → hand_band → fp_filter → meldzone → bowl → unowned）
  的 track_id 存活集合与行快照（供逐环归因）；
- `fp_overrides`（只改 apply_fp_filter 调用参数，不改源文件）；
- 候选钩子：`F1_flicker_policy.apply_f1_flicker_filter` 在 fp 与 meldzone 之间生效（默认关）；
- `mem_overrides`（实例级参数，经 P1.apply_param_overrides 白名单）。
绝不读 280_320；不加载 ONNX；单进程串行。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(Path(r"D:\ai\majiang_ai\outputs\pkg_live")), str(Path(r"D:\ai\majiang_ai"))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import P1_replay_lib as P1  # noqa: E402
import replay_official as R  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_correct import _exclude_meldzone_ledger_rows  # noqa: E402
from mahjong.live_helpers import (  # noqa: E402
    _drop_stale_occluded_history,
    _filter_hand_band_history,
)
from mahjong.river_ledger import BowlViewGate, apply_strict_lock_policy  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

HOLDOUT_MARK = "280_320"


def guard_items(items: Sequence[dict]) -> Sequence[dict]:
    for it in items:
        if any(k in str(it.get("_src", "")) for k in HOLDOUT_MARK):
            raise RuntimeError("HOLDOUT_FORBIDDEN")
    return items


def _ids(rows: Sequence[Mapping[str, Any]]) -> set:
    out = set()
    for r in rows:
        v = r.get("track_id")
        if v is not None:
            try:
                out.add(int(v))
            except (TypeError, ValueError):
                pass
    return out


def _by_id(rows: Sequence[Mapping[str, Any]]) -> dict[int, dict]:
    out = {}
    for r in rows:
        v = r.get("track_id")
        if v is None:
            continue
        try:
            out[int(v)] = r
        except (TypeError, ValueError):
            pass
    return out


def run_f1_replay(
    items: Sequence[dict],
    *,
    policy: str = "known_strip",
    fast1_proxy: str = "cls",
    dt_fast: float = 1.2,
    use_item_fast_flag: bool = False,
    recheck_n: int = 0,
    white_guard: bool = True,
    mem_update_fast: bool = True,
    hand_skip_on_fast: bool = False,
    det_mode: str = "all",
    wide_proxy: str = "union_in_wroi",
    roi_on_nofast: str = "time_gap",
    roi_gap_s: float = 1.0,
    strict_lock: bool = True,
    use_stab: bool = False,
    use_bowl: bool = True,
    mem_overrides: Optional[Mapping[str, Any]] = None,
    policy_hook: Optional[Any] = None,
    fp_overrides: Optional[Mapping[str, Any]] = None,
    flicker_cfg: Optional[Mapping[str, Any]] = None,
    collect_stages: bool = True,
) -> dict[str, Any]:
    """镜像 P1 链路的回放；返回 u_frames / all_frames / stage 序列 / flicker 统计输入。"""
    mem = P1.make_table_memory("prod")
    if policy_hook is not None:
        policy_hook(mem)                # 候选契约入口（默认关=空操作）
    if strict_lock:
        from mahjong.river_ledger import apply_strict_lock_policy as _asl
        _asl(mem)
    P1.apply_param_overrides(mem, mem_overrides, enabled=True)

    bvg = BowlViewGate() if use_bowl else None
    bowls = P1.bowl_map_from_dense(items) if use_bowl else {}
    flicker_state: dict[str, Any] = {"shown": {}}

    u_frames: list[tuple[float, list[dict]]] = []
    all_frames: list[tuple[float, list[dict]]] = []
    stages_seq: list[dict[str, Any]] = []
    prev_t: Optional[float] = None
    last_hand: Optional[list] = None
    last_roi_t: Optional[float] = None

    for it in items:
        t = float(it["t"])
        motion = it.get("motion")
        hand = it.get("hand")
        dt = None if prev_t is None else (t - prev_t)

        if use_item_fast_flag:
            is_fast = bool(it.get("_fast_flag", False))
        elif policy in ("fast_mix", "prod_fast_exact") and dt_fast is not None:
            is_fast = bool(dt is not None and dt > dt_fast)
        else:
            is_fast = False

        if policy in ("fast_mix", "prod_fast_exact"):
            known = mem.locked_boxes(motion) if is_fast else mem.locked_boxes(motion, exclude_ids=[])
        else:
            ids = mem.pick_recheck_ids(t, recheck_n) if recheck_n > 0 else []
            known = mem.locked_boxes(motion, exclude_ids=ids)

        roi_due = (last_roi_t is None) or ((t - last_roi_t) >= roi_gap_s - 1e-6) or ((t - last_roi_t) < 0)
        if roi_on_nofast == "always":
            roi_now = True
        elif roi_on_nofast == "never":
            roi_now = False
        else:
            roi_now = bool(roi_due and (not is_fast or (last_roi_t is None) or (t - last_roi_t >= 0.8)))
        if not is_fast and roi_now:
            last_roi_t = t

        det_rows = P1.filter_det_rows(it.get("rows") or [], det_mode, is_fast=is_fast, roi_now=roi_now,
                                      wide_proxy=wide_proxy)
        rows_in, _pm = P1.apply_cls_policy(
            det_rows, known, policy, is_fast=is_fast, dt_fast=dt_fast, dt=dt, fast1_proxy=fast1_proxy,
        )
        if white_guard:
            from mahjong.vision_gates import withhold_ghost_white_rows
            rows_in = [dict(r) for r in rows_in]
            withhold_ghost_white_rows(rows_in)

        if hand_skip_on_fast and is_fast and last_hand is not None:
            hand_use = last_hand
        else:
            hand_use = hand or None
            if hand:
                last_hand = list(hand)

        mem.update(t, rows_in, motion=motion, fast=(mem_update_fast and is_fast),
                   hand_tiles=hand_use, hand_discard=None)
        prev_t = t

        hr = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))

        s_hr = hr
        ds_unseen = (flicker_cfg or {}).get("drop_stale_unseen_s")
        if ds_unseen:
            # 候选（默认关）：把 drop_stale 的「misses>8 帧数口径」换成「unseen>秒数」口径
            # （TileTrack.last_t = 最近一次真实匹配时刻，因果可用；行位置仍是最后观测框）
            tr_by_id = {}
            for tr in all_tr:
                try:
                    tr_by_id[int(getattr(tr, "track_id"))] = tr
                except (TypeError, ValueError, AttributeError):
                    continue
            stale = set()
            for tid_r in _ids(hr):
                tr = tr_by_id.get(tid_r)
                if tr is None:
                    continue
                if str(getattr(tr, "state", "") or "") == "occluded":
                    lt = getattr(tr, "last_t", None)
                    if lt is not None and (t - float(lt)) > float(ds_unseen):
                        stale.add(tid_r)
            s_drop = [r for r in hr if r.get("track_id") not in stale]
        else:
            s_drop = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        s_dead = filter_dead_history_rows(s_drop, hide_occluded=True)
        s_hand = _filter_hand_band_history(s_dead, [], 1920, 1080)
        s_fp = apply_fp_filter(s_hand, now_t=t, tracks=all_tr, **dict(fp_overrides or {}))

        # 候选钩子（默认关）：对 fp 阶段被软规则丢掉的、近期展示过的行做上游准入容忍
        if flicker_cfg:
            from F1_flicker_policy import apply_f1_flicker_filter
            dropped = [r for r in s_hand if int(r.get("track_id", -1) or -1) not in _ids(s_fp)]
            s_fp = apply_f1_flicker_filter(s_fp, dropped, state=flicker_state, t=t, motion=motion,
                                           tracks=all_tr, cfg=flicker_cfg)

        s_meld = _exclude_meldzone_ledger_rows(s_fp, 1920, 1080)
        bowl_box = bowls.get(str(round(t, 4))) if use_bowl else None
        s_bowl = bvg.filter_rows(s_meld, bowl_box) if bvg is not None else s_meld
        u = R.unowned_of(s_bowl)

        u_frames.append((t, u))
        all_frames.append((t, s_bowl))
        if collect_stages:
            stages_seq.append({
                "t": t,
                "ids": {
                    "history_rows": _ids(s_hr), "drop_stale": _ids(s_drop), "dead_ledger": _ids(s_dead),
                    "hand_band": _ids(s_hand), "fp_filter": _ids(s_fp), "meldzone": _ids(s_meld),
                    "bowl": _ids(s_bowl), "unowned": _ids(u),
                },
                "rows": {
                    "hand_band": _by_id(s_hand), "fp_filter": _by_id(s_fp), "unowned": _by_id(u),
                },
                "fast": is_fast,
            })

    return {
        "u_frames": u_frames, "all_frames": all_frames, "stages": stages_seq if collect_stages else None,
        "n_frames": len(items),
    }
