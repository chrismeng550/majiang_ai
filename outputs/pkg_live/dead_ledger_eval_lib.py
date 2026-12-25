# -*- coding: utf-8 -*-
"""死牌增量账本统一离线评测库（主会话提供，M1 只读调用，禁止修改）。

背景：labels_v3 是稀疏增量标注（很多时刻只标了新打出的 1~3 张牌，没把桌上旧牌全列出），
直接拿它算 precision 会把正确的死牌误判成“多出的 FP”。因此本库用 **labels_v4 全量桌面快照**
作为精确率/召回率真值：
  - 快照时刻判定：同一 t_ms 下同时含 zone=="我手牌" 行、且 zone=="中间出牌区" 行数 >= 4；
  - GT 仅取 zone=="中间出牌区"（排除副露带/我手牌/区域外）；
  - 预测列表与 GT 做 45px 一对一贪心匹配（预测顺序，距离最近优先）。
闪烁指标（无 GT 依赖）在相邻两次帧输出之间计算：
  - removed_events：上一帧的位置条目在本帧 45px 内找不到对应位置（真被摘掉/闪没）；
  - renamed_at_pos_events：位置对得上（45px 内）但牌名变了；
  - order_inversions：共同存在的条目按“上一帧顺序 vs 本帧顺序”的逆序对数之和。

用法（M1）：
    import dead_ledger_eval_lib as L
    # 把你的账本逐帧输出整理为 frames: list[(t, [{"tile": str, "box": [x1,y1,x2,y2]}, ...])]
    r = L.eval_frames(frames, seg=(40, 100))
    base = L.baseline_report()   # 生产基线（首次调用会回放三缓存，进程内缓存）
"""
from __future__ import annotations

import collections
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history,
    _filter_hand_band_history,
)
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

MATCH_PX = 45.0
TOL_S = 0.45
CACHE_SPECS = (
    ("cache_dyn_40_100_s3.pkl", (40, 100), "40-100 dense"),
    ("cache_dyn_40_100.pkl", (40, 100), "40-100 sparse"),
    ("cache_dyn_280_320.pkl", (280, 320), "280-320 holdout"),
)

_GT_SNAPS: dict[float, list[dict]] | None = None
_BASE_CACHE: dict[str, list[tuple[float, list[dict[str, Any]]]]] = {}
_REPLAY_CACHE: dict[str, list[tuple[float, list[dict]]]] = {}


def gt_snapshots(min_river_rows: int = 4) -> dict[float, list[dict]]:
    global _GT_SNAPS
    if _GT_SNAPS is None:
        p = ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl"
        by_t: dict[int, list[dict]] = collections.defaultdict(list)
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by_t[int(r["t_ms"])].append(r)
        snaps: dict[float, list[dict]] = {}
        for t_ms, rs in sorted(by_t.items()):
            has_hand = any(str(r.get("zone")) == "我手牌" for r in rs)
            riv = [
                r for r in rs
                if str(r.get("zone")) == "中间出牌区" and str(r.get("tile") or "") not in ("", "未知")
            ]
            if has_hand and len(riv) >= min_river_rows:
                snaps[t_ms / 1000.0] = riv
        _GT_SNAPS = snaps
    return _GT_SNAPS


def filter_output_rows(rows: Sequence[dict]) -> list[dict]:
    """统一输出口径：去掉 tile=='?' 与落在副露带的框（只保留牌河死牌）。"""
    out = []
    for r in rows or ():
        tname = str(r.get("tile") or "")
        b = r.get("box") or []
        if tname in ("", "?") or len(b) < 4:
            continue
        if meld_zone_of_box(b, 1920, 1080):
            continue
        out.append({
            "tile": tname,
            "box": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
            "track_id": r.get("track_id"),
            "status": r.get("status"),
        })
    return out


def production_raw_frames(cache_name: str) -> list[tuple[float, list[dict]]]:
    """同一缓存下生产 TableMemory.history_rows() 过滤副露/claimed/predeal 后的行（未做 stale/hand 过滤）。"""
    if cache_name in _REPLAY_CACHE:
        return _REPLAY_CACHE[cache_name]
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    frames = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        rr = [
            {"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
            for r in h
            if not r.get("meld") and not r.get("claimed") and not r.get("predeal")
        ]
        frames.append((float(t), rr))
    _REPLAY_CACHE[cache_name] = frames
    return frames


def baseline_frames(cache_name: str) -> list[tuple[float, list[dict]]]:
    """当前生产 HUD table_history 完整链路输出（含 _drop_stale_occluded_history 与 hand 过滤）。"""
    if cache_name in _BASE_CACHE:
        return _BASE_CACHE[cache_name]
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    frames = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        rr = [
            {"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
            for r in h
            if not r.get("meld") and not r.get("claimed") and not r.get("predeal")
        ]
        frames.append((float(t), filter_output_rows(rr)))
    _BASE_CACHE[cache_name] = frames
    return frames


def eval_frames(frames: Sequence[tuple[float, Sequence[dict]]], seg: tuple[float, float]) -> dict[str, Any]:
    """对 (t, [{tile, box}, ...]) 逐帧输出计算全量快照 P/R/Top1 与相邻帧闪烁指标。"""
    seg_a, seg_b = seg
    cleaned = [(float(t), filter_output_rows(rows)) for t, rows in frames]

    # 1) 全量快照精度/召回
    c = gt_n = pred_n = mp = 0
    matched_times = 0
    per_snapshot = []
    gt_list = sorted(gt_snapshots().items())
    for tg, glist in gt_list:
        if not (seg_a - TOL_S <= tg <= seg_b + TOL_S) or not cleaned:
            continue
        ft, rr = min(cleaned, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > TOL_S:
            continue
        matched_times += 1
        used = set()
        t_corr = 0
        for p in rr:
            pred_n += 1
            px, py = (p["box"][0] + p["box"][2]) / 2.0, (p["box"][1] + p["box"][3]) / 2.0
            bj, bd = None, MATCH_PX
            for j, g in enumerate(glist):
                if j in used:
                    continue
                d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
                if d <= bd:
                    bj, bd = j, d
            if bj is not None:
                used.add(bj)
                mp += 1
                if p["tile"] == str(glist[bj]["tile"]):
                    c += 1
                    t_corr += 1
        gt_n += len(glist)
        per_snapshot.append({"t": round(tg, 2), "gt": len(glist), "pred": len(rr), "correct": t_corr})

    # 2) 相邻帧闪烁（按中心 45px 一对一匹配，保留顺序）
    prev = None
    trans = rem = ren = inv_tot = inv_tr = rem_streak2 = 0
    for _, rows in cleaned:
        cur = [(
            (r["box"][0] + r["box"][2]) / 2.0,
            (r["box"][1] + r["box"][3]) / 2.0,
            r["tile"],
        ) for r in rows]
        if prev is not None:
            trans += 1
            used = set()
            pairs = []
            for i, (px, py, pt) in enumerate(prev):
                best, bd = None, MATCH_PX
                for j, (cx, cy, ct) in enumerate(cur):
                    if j in used:
                        continue
                    d = math.hypot(px - cx, py - cy)
                    if d <= bd:
                        bd, best = d, j
                if best is None:
                    rem += 1
                else:
                    used.add(best)
                    pairs.append((i, best))
                    if prev[i][2] != cur[best][2]:
                        ren += 1
            now_seq = [b for _, b in sorted(pairs)]
            iv = sum(
                1 for a in range(len(now_seq)) for b in range(a + 1, len(now_seq))
                if now_seq[a] > now_seq[b]
            )
            inv_tot += iv
            if iv > 0:
                inv_tr += 1
        prev = cur

    # 3) 缓存原始输入行（不做记忆）作为对照上限
    return {
        "snap_times": matched_times,
        "gt_rows": gt_n,
        "pred_rows": pred_n,
        "pos_matched": mp,
        "correct": c,
        "precision": round(c / max(1, pred_n), 4),
        "recall": round(c / max(1, gt_n), 4),
        "pos_recall": round(mp / max(1, gt_n), 4),
        "top1": round(c / max(1, mp), 4),
        "churn": {
            "transitions": trans,
            "removed_events": rem,
            "renamed_at_pos_events": ren,
            "order_inversions": inv_tot,
            "order_inv_transitions": inv_tr,
            "removed_per_100_transitions": round(rem * 100.0 / max(1, trans), 1),
        },
        "per_snapshot": per_snapshot,
    }


def input_ceiling(cache_name: str, seg: tuple[float, float]) -> dict[str, Any]:
    """缓存原始检测/分类行直接按位置过滤后的精度/召回上限参照（非账本可超越的物理极限，账本可跨帧补漏）。"""
    items = pickle.loads((LIVE / cache_name).read_bytes())
    frames = []
    for it in items:
        t = it["t"]
        rows = [
            {"tile": str(r.get("tile") or ""), "box": r["box"]}
            for r in it["rows"]
            if (r["box"][1] + r["box"][3]) / 2.0 / 1080.0 < 0.64
        ]
        frames.append((t, rows))
    return eval_frames(frames, seg)


def baseline_report() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cache_name, seg, tag in CACHE_SPECS:
        b = eval_frames(baseline_frames(cache_name), seg)
        b.pop("per_snapshot", None)
        b["input_ceiling_no_memory"] = input_ceiling(cache_name, seg)
        b["raw_tracks_no_stale_filter"] = None
        # 便于定位掉点：只去掉 _drop_stale/_filter_hand 但仍用 history_rows
        b["history_rows_only"] = eval_frames(production_raw_frames(cache_name), seg)
        b["history_rows_only"].pop("per_snapshot", None)
        out[tag] = b
    return out


def verify_baseline_matches_expected() -> bool:
    """自检：与主会话 2026-12-25 实测基线完全一致才返回 True。"""
    d = baseline_frames("cache_dyn_40_100_s3.pkl")
    r = eval_frames(d, (40, 100))
    return (
        abs(r["precision"] - 0.7402) < 1e-4 and r["correct"] == 265
        and r["churn"]["removed_events"] == 71 and r["churn"]["renamed_at_pos_events"] == 42
        and r["churn"]["order_inversions"] == 86
    )


if __name__ == "__main__":
    print("verify_baseline_matches_expected:", verify_baseline_matches_expected(), flush=True)
    print(json.dumps(baseline_report(), ensure_ascii=False, indent=2), flush=True)
