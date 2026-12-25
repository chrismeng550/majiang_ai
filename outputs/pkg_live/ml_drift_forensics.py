# -*- coding: utf-8 -*-
"""ML 位置漂移归因 + 副露候补 6s 退回取证（只读 pkl 缓存，不改生产文件）。

4.2：查 TileTrack.box（current 观测/外推框）与 settled_box 的差异、row_box_mode='current'、
warp_box 在 motion=None 时的处理；按「外推框陈旧 / EMA 滞后 / warp 误补偿 / 真位移」等桶分类。
4.1-Q2：追踪 zone_source=='meld_zone' 候补轨迹的 age 跨 6s 与 table_history 进出。
"""
from __future__ import annotations
import collections
import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import a_fp_filter_eval as A  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402

OUT = LIVE / "ml_drift_forensics.json"


def _cx(box):
    return (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0


def _dist(a, b):
    ax, ay = _cx(a)
    bx, by = _cx(b)
    return math.hypot(ax - bx, ay - by)


def replay(cache_name):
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
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        trmap = {tr.track_id: tr for tr in all_tr}
        hr = mem.history_rows()
        v = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        v = filter_dead_history_rows(v, hide_occluded=True)
        v = _filter_hand_band_history(v, [], 1920, 1080)
        v = apply_fp_filter(v, now_t=float(t), tracks=all_tr)
        view = [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []),
                 "track_id": r.get("track_id")} for r in v]
        frames.append({"t": float(t), "motion_is_none": motion is None, "view": view,
                       "trmap": trmap, "chain_ids": {tr.track_id for tr in mem._chain()}})
    return frames


def drift_attribution(frames, seg, tag):
    """对 n_named_elsewhere 型漏口：GT 牌名已在视图别处出现、但 45px 内无同名行 → 归因对应轨迹的漂移来源。"""
    buckets = collections.Counter()
    cases = collections.defaultdict(list)
    for tg, glist in sorted(L.gt_snapshots().items()):
        if not (seg[0] - 0.45 <= tg <= seg[1] + 0.45):
            continue
        fr = min(frames, key=lambda f: abs(f["t"] - tg))
        if abs(fr["t"] - tg) > 0.45:
            continue
        view = fr["view"]
        view_tiles = collections.Counter(str(r["tile"]) for r in view if r["tile"])
        for g in glist:
            gt_tile = str(g["tile"])
            gx, gy = float(g["cx"]), float(g["cy"])
            # 位置 45px 内是否有同名行
            named_at_pos = any(
                str(r["tile"]) == gt_tile and math.hypot(_cx(r["box"])[0] - gx, _cx(r["box"])[1] - gy) <= 45.0
                for r in view
            )
            if named_at_pos or view_tiles.get(gt_tile, 0) == 0:
                continue
            # 牌名在视图别处，但位置漂了 >45px → n_named_elsewhere
            same_tile_rows = [r for r in view if str(r["tile"]) == gt_tile]
            # 找离 GT 最近的同名视图行
            best = min(same_tile_rows, key=lambda r: math.hypot(_cx(r["box"])[0] - gx, _cx(r["box"])[1] - gy))
            d_gt = math.hypot(_cx(best["box"])[0] - gx, _cx(best["box"])[1] - gy)
            tr = fr["trmap"].get(best.get("track_id"))
            if tr is None:
                buckets["no_track"] += 1
                continue
            misses = int(getattr(tr, "misses", 0) or 0)
            settled = bool(getattr(tr, "settled", False))
            sb = tr.settled_box
            box_vs_settled = _dist(tr.box, sb) if sb else None
            age_unseen = float(tg) - float(getattr(tr, "last_t", tg) or tg)
            state = fr["trmap"][tr.track_id].state if False else str(getattr(tr, "state", ""))
            # 分桶（互斥，按优先顺序）
            if misses > 0 and box_vs_settled is not None and box_vs_settled > 10.0:
                b = "extrapolated_stale_box"  # 漏检期间 box 靠 warp/外推，偏离 settled_box
            elif misses > 0 and age_unseen > 0.3:
                b = "occluded_stale_box"      # 漏检中、box 陈旧的原位/外推
            elif fr["motion_is_none"] and box_vs_settled is not None and box_vs_settled > 10.0:
                b = "warp_missing_compensation"  # motion=None 无补偿、box 退回原位
            elif settled and sb is not None and _dist(sb, [gx - 50, gy - 30, gx + 50, gy + 30]) > 45.0:
                b = "true_displacement_or_wrong_track"  # settled_box 本身就离 GT 很远（真位移或错配）
            else:
                b = "ema_lag_or_adjacent_tile"  # box≈settled_box 但整体偏移/同牌另一张
            buckets[b] += 1
            if len(cases[b]) < 6:
                cases[b].append({
                    "t": round(tg, 2), "tile": gt_tile, "track_id": tr.track_id,
                    "gt_xy": [round(gx, 1), round(gy, 1)],
                    "view_box": [round(float(v), 1) for v in best["box"]],
                    "settled_box": [round(float(v), 1) for v in sb] if sb else None,
                    "d_gt_px": round(d_gt, 1),
                    "box_vs_settled_px": round(box_vs_settled, 1) if box_vs_settled is not None else None,
                    "misses": misses, "age_unseen_s": round(age_unseen, 2),
                    "state": state, "settled": settled, "motion_is_none": fr["motion_is_none"],
                    "hits": int(getattr(tr, "hits", 0) or 0),
                })
    return {"buckets": dict(buckets), "total": sum(buckets.values()), "cases": dict(cases)}


def pending_meld_6s(frames):
    """追踪 zone_source=='meld_zone' 候补：首次出现→age>6s 回链，以及 table_history 进出。"""
    first_seen = {}
    events = []
    in_view_prev = set()
    for fr in frames:
        t = fr["t"]
        cur_view_ids = {r.get("track_id") for r in fr["view"]}
        for tid, tr in fr["trmap"].items():
            if str(getattr(tr, "zone_source", "")) != "meld_zone" or tr.meld_id is not None:
                continue
            age = t - float(tr.first_t)
            if tid not in first_seen:
                first_seen[tid] = (t, float(tr.first_t), str(tr.label or ""))
            if age > 6.0 and tid not in events:
                events.append({
                    "t": round(t, 3), "track_id": tid, "tile": str(tr.label or ""),
                    "first_t": round(float(tr.first_t), 3), "age_s": round(age, 3),
                    "in_chain": tid in fr["chain_ids"], "in_view": tid in cur_view_ids,
                })
        # 视图进出（消失超过 3s 后又出现的 track_id）
        for tid in in_view_prev - cur_view_ids:
            pass
        in_view_prev = cur_view_ids
    return {"n_meld_zone_pending_gt6s": len(events), "events": events[:40]}


def main():
    out = {"row_box_mode": "current",
           "warp_box_motion_none_behavior": "table_memory.py:3047 if motion is not None: warp_box; 3282 无匹配退回 orig_boxes；3373 _observe 观测到时 tr.box=list(d['box'])"}
    for cache_name, seg, tag in (A.CACHE_DENSE, A.CACHE_SPARSE, A.CACHE_HOLDOUT):
        fr = replay(cache_name)
        out[tag] = {
            "drift": drift_attribution(fr, seg, tag),
            "pending_meld_6s": pending_meld_6s(fr),
        }
        print(f"=== {tag} drift buckets:", out[tag]["drift"]["buckets"],
              "total=", out[tag]["drift"]["total"],
              "meld_zone_pending>6s=", out[tag]["pending_meld_6s"]["n_meld_zone_pending_gt6s"], flush=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
