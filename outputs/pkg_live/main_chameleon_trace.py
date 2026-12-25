# -*- coding: utf-8 -*-
"""主线 P1.2：变色龙轨迹逐帧追踪（只读缓存 + 只读包装，不改生产行为）。

对指定 track_id 输出：每帧 box 中心 / 牌名 / 来源 / misses / state / settled / moved / reid_active，
以及所有会改变身份的事件（transfer / handover / rebind / revive）与改名事件。
用法：python main_chameleon_trace.py dense 2 33 1 56
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import a_fp_filter_eval as A  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.table_memory import tile_distance  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

CACHES = {"dense": A.CACHE_DENSE[0], "sparse": A.CACHE_SPARSE[0], "holdout": A.CACHE_HOLDOUT[0]}


def _c(b) -> tuple[float, float]:
    return (round((float(b[0]) + float(b[2])) / 2.0, 1), round((float(b[1]) + float(b[3])) / 2.0, 1))


def trace(cache_name: str, want: set[int]) -> dict[int, list[dict[str, Any]]]:
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    events: list[dict[str, Any]] = []
    seen_tr: set[tuple] = set()
    seen_rv: set[tuple] = set()

    orig_handover = mem._handover
    orig_rebind = mem._rebind_occluded
    orig_revive = mem._revive_gone

    def _handover(tr, t, matched_ids=None):
        old = list(tr.box)
        lab = tr.label
        orig_handover(tr, t, matched_ids)
        events.append({"t": round(float(t), 3), "kind": "handover", "track_id": tr.track_id,
                       "dist": round(float(tile_distance(tr.box, old)), 3),
                       "from": _c(old), "to": _c(tr.box), "label": lab or "",
                       "settled_before": None})

    def _rebind(t, dets, free, tracks, prim, pend, ambiguous_dets):
        before = set(prim)
        out = orig_rebind(t, dets, free, tracks, prim, pend, ambiguous_dets)
        for i in set(prim) - before:
            tid = prim[i]
            tr = mem._tracks.get(tid)
            events.append({"t": round(float(t), 3), "kind": "rebind", "track_id": tid,
                           "dist": round(float(tile_distance(dets[i]["box"], tr.box if tr else dets[i]["box"])), 3),
                           "to": _c(dets[i]["box"]), "label": (tr.label or "") if tr else "",
                           "det_tile": str(dets[i].get("tile") or ""),
                           "det_conf": round(float(dets[i].get("conf") or 0.0), 3)})
        return out

    def _revive(t, dets, free, tracks, prim, pend, ambiguous_dets):
        out = orig_revive(t, dets, free, tracks, prim, pend, ambiguous_dets)
        for ev in list(mem.revivals):
            key = (ev.get("t"), ev.get("track_id"))
            if key in seen_rv:
                continue
            seen_rv.add(key)
            events.append({"t": ev["t"], "kind": "revive", "track_id": ev["track_id"],
                           "dist": ev["dist"], "to": _c(ev["box"]), "label": ev.get("label") or "",
                           "det_tile": ev.get("det_tile"), "det_conf": ev.get("det_conf")})
        return out

    mem._handover = _handover
    mem._rebind_occluded = _rebind
    mem._revive_gone = _revive

    out: dict[int, list[dict[str, Any]]] = {tid: [] for tid in want}
    prev_label: dict[int, Any] = {}
    prev_center: dict[int, tuple] = {}

    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)

        for ev in list(mem.transfers):
            key = (ev.get("t"), ev.get("track_id"))
            if key in seen_tr:
                continue
            seen_tr.add(key)
            events.append({"t": ev["t"], "kind": "transfer", "track_id": ev["track_id"],
                           "dist": ev["dist"], "from": _c(ev["from"]), "to": _c(ev["to"]),
                           "label": ev.get("tile") or ""})

        all_tr = {getattr(tr, "track_id", None): tr
                  for tr in list(mem._tracks.values()) + list(mem._gone)}
        for tid in want:
            tr = all_tr.get(tid)
            if tr is None:
                continue
            center = _c(tr.box)
            lab = tr.label or ""
            moved_px = None
            if tid in prev_center:
                moved_px = round(float(((center[0] - prev_center[tid][0]) ** 2
                                        + (center[1] - prev_center[tid][1]) ** 2) ** 0.5), 1)
            changed = (prev_label.get(tid) != lab) or (moved_px or 0) > 12.0
            if changed:
                out[tid].append({
                    "t": round(float(t), 3), "c": center, "label": lab,
                    "src": str(getattr(tr, "label_source", "") or ""),
                    "misses": int(getattr(tr, "misses", 0) or 0),
                    "state": str(getattr(tr, "state", "") or ""),
                    "settled": bool(getattr(tr, "settled", False)),
                    "moved": bool(getattr(tr, "moved", False)),
                    "moving": bool(getattr(tr, "moving", False)),
                    "reid": bool(getattr(tr, "reid_active", False)),
                    "det_tile": str(getattr(tr, "det_tile", "") or ""),
                    "det_conf": round(float(getattr(tr, "det_conf", 0.0) or 0.0), 3),
                    "cls_conf": round(float(getattr(tr, "cls_conf", 0.0) or 0.0), 3),
                    "moved_px": moved_px,
                    "in_gone": tid not in mem._tracks,
                })
            prev_label[tid] = lab
            prev_center[tid] = center

    for ev in events:
        tid = int(ev["track_id"])
        if tid in out:
            out[tid].append({**ev, "_event": True})
    return out


def main() -> None:
    tag = sys.argv[1]
    want = {int(x) for x in sys.argv[2:]}
    res = trace(CACHES[tag], want)
    for tid in sorted(want):
        print(f"=== {tag} track {tid} ===")
        for r in sorted(res[tid], key=lambda x: (x["t"], not x.get("_event"))):
            if r.get("_event"):
                print(f"  t={r['t']:>7} EVENT {r['kind']:<8} d={r.get('dist')} "
                      f"{r.get('from')}->{r.get('to')} label={r.get('label')} "
                      f"det={r.get('det_tile')}/{r.get('det_conf')}")
            else:
                print(f"  t={r['t']:>7} c={r['c']} label={r['label']:<4} src={r['src']:<14} "
                      f"miss={r['misses']} st={r['state']:<9} settled={int(r['settled'])} "
                      f"moved={int(r['moved'])} reid={int(r['reid'])} "
                      f"det={r['det_tile']}/{r['det_conf']} cls={r['cls_conf']} "
                      f"dpx={r['moved_px']} gone={int(r['in_gone'])}")


if __name__ == "__main__":
    main()
