# -*- coding: utf-8 -*-
"""P3 任务 A：实例级插桩诊断锁定轨迹 tr.box 跳牌/换绑的通道归因（纯 pkl，零模型/零视频/零 1x）。

硬约束：
- 绝不读取留出缓存 cache_dyn_280_320.pkl（load_cache 只放行 40–100 稠密/稀疏）。
- 所有插桩均为实例级 types.MethodType 包装，import 无全局副作用，不改任何类方法与生产文件。
- 只用 t_now 及更早输入/轨迹状态与 motion；无未来帧、无历史预写。
"""
from __future__ import annotations

import collections
import json
import math
import pickle
import sys
import types
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
HERE1227 = ROOT / "outputs" / "proposal_eval_1227"
HERE = Path(__file__).resolve().parent
for _p in (str(ROOT), str(LIVE), str(HERE1227), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import P1_replay_lib as P1  # noqa: E402
import replay_official as R  # noqa: E402
from mahjong.tm_geometry import warp_box  # noqa: E402

DENSE_NAME = "cache_dyn_40_100_s3.pkl"
SPARSE_NAME = "cache_dyn_40_100.pkl"


def _assert_no_holdout(name: str) -> None:
    if "280_320" in str(name):
        raise RuntimeError("HOLDOUT_FORBIDDEN")


def load_allowed_cache(name: str) -> list[dict]:
    _assert_no_holdout(name)
    if name not in (DENSE_NAME, SPARSE_NAME):
        raise ValueError(f"P3 forbidden cache name: {name!r}")
    return pickle.loads((LIVE / name).read_bytes())


def _center(b: Sequence[float]) -> tuple[float, float]:
    return (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5


def _disp_px(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = _center(a)
    bx, by = _center(b)
    return math.hypot(ax - bx, ay - by)


def install_channel_instrument(mem: Any) -> dict[str, Any]:
    """在指定 memory 实例上包装关联/位置更新方法，统计锁定轨迹 tr.box 更新的通道与冲突。

    返回 stats 字典（原地累计，调用方在回放后读取）。
    """
    stats: dict[str, Any] = {
        "n_locked_box_updates": 0,
        "cls_conflict_updates": 0,          # cls_tile 高置信冲突却仍更新 tr.box
        "cls_conflict_by_channel": collections.Counter(),
        "disp_gt_025_tile": 0,              # 运动补偿后中心位移 >0.25 张牌宽
        "disp_gt_035_tile": 0,
        "disp_gt_50px": 0,
        "by_channel": collections.Counter(),
        "disp_by_channel": collections.defaultdict(list),
        "match_score_calls_locked": 0,
        "match_score_via_orig_locked": 0,   # ref != tr.box（回退 orig_boxes）且锁名
        "channel_fn_lines": {
            "prim": "table_memory.py:1425-1492 (_match_score + greedy prim)",
            "pend": "table_memory.py:1494-1506 / 1698-1707 (_handover → _observe)",
            "rebind_occluded": "tm_transfer.py:201-294 (_rebind_occluded, called table_memory.py:1533)",
            "revive_gone": "tm_transfer.py:296-380 (_revive_gone, called table_memory.py:1539)",
            "pair_transfers": "tm_transfer.py (_pair_transfers, called table_memory.py:1526)",
            "split": "table_memory.py:1690-1692 (_split)",
        },
    }
    st = {"handover_tid": None, "pre_box": {}, "motion": None, "t": 0.0}
    orig_update = mem.update
    orig_observe = mem._observe
    orig_match = mem._match_score
    orig_transfers = mem._pair_transfers
    orig_rebind = mem._rebind_occluded
    orig_revive = mem._revive_gone
    orig_handover = mem._handover

    def _mark_channel(dets, idxs, name):
        for i in idxs or ():
            try:
                dets[int(i)]["_p3_channel"] = name
            except (KeyError, IndexError, TypeError):
                pass

    def _w_transfers(self, t, dets, *a, **kw):
        consumed, moved_map = orig_transfers(t, dets, *a, **kw)
        _mark_channel(dets, (moved_map or {}).keys(), "pair_transfers")
        return consumed, moved_map

    def _w_rebind(self, t, dets, *a, **kw):
        consumed = orig_rebind(t, dets, *a, **kw)
        _mark_channel(dets, consumed, "rebind_occluded")
        return consumed

    def _w_revive(self, t, dets, *a, **kw):
        consumed = orig_revive(t, dets, *a, **kw)
        _mark_channel(dets, consumed, "revive_gone")
        return consumed

    def _w_handover(self, tr, *a, **kw):
        st["handover_tid"] = int(tr.track_id)
        try:
            return orig_handover(tr, *a, **kw)
        finally:
            pass  # 由紧随其后的 _observe 消费，_observe 后清除

    def _w_update(self, t, rows, **kw):
        st["t"] = float(t)
        st["motion"] = kw.get("motion")
        st["handover_tid"] = None
        st["pre_box"] = {
            int(tr.track_id): list(tr.box)
            for tr in getattr(self, "_tracks", {}).values()
            if tr.label is not None and tr.box and len(tr.box) >= 4
        }
        return orig_update(t, rows, **kw)

    def _w_observe(self, tr, d, t):
        tid = int(tr.track_id)
        lbl = tr.label
        new_box = list(d["box"])
        channel = d.get("_p3_channel")
        if channel is None:
            channel = "pend" if st["handover_tid"] == tid else "prim"
        st["handover_tid"] = None
        if lbl is not None:
            pre = st["pre_box"].get(tid)
            motion = st["motion"]
            expected = warp_box(pre, motion) if (pre is not None and motion is not None) else pre
            disp = _disp_px(expected, new_box) if expected is not None else None
            w = max(1.0, new_box[2] - new_box[0])
            stats["n_locked_box_updates"] += 1
            stats["by_channel"][channel] += 1
            if disp is not None:
                stats["disp_by_channel"][channel].append(disp)
                if disp / w > 0.25:
                    stats["disp_gt_025_tile"] += 1
                if disp / w > 0.35:
                    stats["disp_gt_035_tile"] += 1
                if disp > 50.0:
                    stats["disp_gt_50px"] += 1
            cls_tile = str(d.get("cls_tile") or "")
            cls_conf = float(d.get("cls_conf") or 0.0)
            if cls_tile and cls_tile != lbl and cls_conf >= 0.80:
                stats["cls_conflict_updates"] += 1
                stats["cls_conflict_by_channel"][channel] += 1
        return orig_observe(tr, d, t)

    def _w_match(self, box, ref, tr=None):
        if tr is not None and tr.label is not None:
            stats["match_score_calls_locked"] += 1
            if _disp_px(ref, tr.box) > 1e-3:
                stats["match_score_via_orig_locked"] += 1
        return orig_match(box, ref, tr)

    mem.update = types.MethodType(_w_update, mem)
    mem._observe = types.MethodType(_w_observe, mem)
    mem._match_score = types.MethodType(_w_match, mem)
    mem._pair_transfers = types.MethodType(_w_transfers, mem)
    mem._rebind_occluded = types.MethodType(_w_rebind, mem)
    mem._revive_gone = types.MethodType(_w_revive, mem)
    mem._handover = types.MethodType(_w_handover, mem)
    return stats


def _finalize_stats(stats: dict[str, Any]) -> dict[str, Any]:
    out = dict(stats)
    out["by_channel"] = dict(stats["by_channel"])
    out["cls_conflict_by_channel"] = dict(stats["cls_conflict_by_channel"])
    dists = {}
    for ch, arr in stats["disp_by_channel"].items():
        if arr:
            s = sorted(arr)
            dists[ch] = {
                "n": len(arr), "mean": round(sum(arr) / len(arr), 2),
                "p50": round(s[len(s) // 2], 2), "p90": round(s[int(len(s) * 0.9)], 2),
                "max": round(s[-1], 2),
            }
    out["disp_by_channel"] = dists
    tot = max(1, stats["n_locked_box_updates"])
    out["cls_conflict_ratio"] = round(stats["cls_conflict_updates"] / tot, 4)
    out["disp_gt_025_tile_ratio"] = round(stats["disp_gt_025_tile"] / tot, 4)
    out["disp_gt_035_tile_ratio"] = round(stats["disp_gt_035_tile"] / tot, 4)
    out["disp_gt_50px_ratio"] = round(stats["disp_gt_50px"] / tot, 4)
    return out


def run_instrumented(items: list[dict], cache_name: str, *, white_guard: bool = True,
                     use_bowl: bool = True, use_stab: bool = True) -> dict[str, Any]:
    """按生产 prod_v1 链回放并插桩；输入行策略 policy=full（与 replay_official 逐位一致）。"""
    _assert_no_holdout(cache_name)
    mem = R.prod_table_memory()
    R.apply_strict_lock_policy(mem)
    stats = install_channel_instrument(mem)
    bvg = R.BowlViewGate() if use_bowl else None
    stab = R.RiverHistoryStabilizer() if use_stab else None
    bowls = P1.bowl_map_from_dense(items) if use_bowl else {}
    cm = R.copies_map()

    u_frames = []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        known = mem.locked_boxes(motion)
        rows_in = [P1.E._strip_cls(r) if P1._box_in_known(r["box"], known) else dict(r) for r in rows]
        if white_guard:
            from mahjong.vision_gates import withhold_ghost_white_rows
            rows_in = [dict(r) for r in rows_in]
            withhold_ghost_white_rows(rows_in)
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        hr = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = P1._drop_stale_occluded_history(hr, all_tr, max_misses=8)
        h = P1.filter_dead_history_rows(h, hide_occluded=True)
        h = P1._filter_hand_band_history(h, [], 1920, 1080)
        h = P1.apply_fp_filter(h, now_t=t, tracks=all_tr)
        h = P1._exclude_meldzone_ledger_rows(h, 1920, 1080)
        bowl_box = bowls.get(str(round(t, 4)))
        excl = None
        if bvg is not None:
            h = bvg.filter_rows(h, bowl_box)
            excl = bvg.exclude_circle(bowl_box)
        if stab is not None:
            h = stab.update(h, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl)
        u_frames.append((t, R.unowned_of(h)))
    return {"stats": _finalize_stats(stats), "u_frames": u_frames}


def main() -> None:
    dense = load_allowed_cache(DENSE_NAME)
    cfgs = [
        ("dense_0.3", dense, "cache_dyn_40_100_s3.pkl"),
        ("step_0.9", P1.resample_with_phase(dense, 0.9, 0.0), "cache_dyn_40_100_s3.pkl"),
        ("step_1.2", P1.resample_with_phase(dense, 1.2, 0.0), "cache_dyn_40_100_s3.pkl"),
    ]
    out = {}
    for name, items, cname in cfgs:
        d = run_instrumented(items, cname)
        sc = d["stats"]
        out[name] = sc
        print(f"=== {name} n_frames={len(items)} locked_box_updates={sc['n_locked_box_updates']} "
              f"cls_conflict={sc['cls_conflict_updates']}({sc['cls_conflict_ratio']:.3f}) "
              f"disp>0.25={sc['disp_gt_025_tile']}({sc['disp_gt_025_tile_ratio']:.3f}) "
              f"disp>0.35={sc['disp_gt_035_tile']}({sc['disp_gt_035_tile_ratio']:.3f}) "
              f"disp>50px={sc['disp_gt_50px']}({sc['disp_gt_50px_ratio']:.3f})", flush=True)
        print("    by_channel:", sc["by_channel"], " cls_conflict_by_channel:", sc["cls_conflict_by_channel"], flush=True)
        print("    disp_by_channel:", json.dumps(sc["disp_by_channel"], ensure_ascii=False), flush=True)
        print("    match_score_via_orig_locked:", sc["match_score_via_orig_locked"], "/", sc["match_score_calls_locked"], flush=True)
    (HERE / "P3_attribution.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved P3_attribution.json")


if __name__ == "__main__":
    main()
