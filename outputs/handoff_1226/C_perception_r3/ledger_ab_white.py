# -*- coding: utf-8 -*-
"""候选A（白板FP抑制）账本双口径 A/B：在喂给 TableMemory 前丢弃低det+低face的白板行，
对比基线，稠密+稀疏 v5，L.eval_frames。CPU 批量，拿 safe_lock。"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
LIVE = ROOT / "outputs/pkg_live"; OUT = ROOT / "outputs/handoff_1226/C_perception_r3"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong")); sys.path.insert(0, str(LIVE))
sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))
from safe_lock import safe_lock  # noqa
import dead_ledger_eval_lib as L  # noqa
import eval_dynamic_ab as E  # noqa
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa
from mahjong.table_regions import meld_zone_of_box  # noqa
from mahjong.vision_auto import _box_in_known  # noqa

CACHES = {"dense": "cache_dyn_40_120_s3_v5.pkl", "sparse": "cache_dyn_40_100_v5.pkl"}
CACHES = {"dense": "cache_dyn_40_100_s3_v5.pkl", "sparse": "cache_dyn_40_100_v5.pkl"}
SEG = (40, 100)
SETS = [(0.25, 0.45), (0.30, 0.45), (0.25, 0.40)]

def is_white_fp(r, dt, ft):
    if str(r.get("tile") or "") != "白板" and str(r.get("cls_tile") or "") != "白板":
        return False
    return float(r.get("det_conf") or 0.0) < dt and float(r.get("face_score") or 0.0) < ft

def replay(cache_name, dt=None, ft=None):
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    frames = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        if dt is not None:
            rows = [r for r in rows if not is_white_fp(r, dt, ft)]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        rr = [{"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
              for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
        frames.append((float(t), L.filter_output_rows(rr)))
    return frames

def summ(b, g):
    return {"P": [b["precision"], g["precision"], round(g["precision"]-b["precision"],4)],
            "R": [b["recall"], g["recall"], round(g["recall"]-b["recall"],4)],
            "Top1": [b["top1"], g["top1"], round(g["top1"]-b["top1"],4)],
            "correct": [b["correct"], g["correct"]], "pred": [b["pred_rows"], g["pred_rows"]],
            "FP_removed": (b["pred_rows"]-b["correct"])-(g["pred_rows"]-g["correct"]),
            "broken_lost_correct": b["correct"]-g["correct"],
            "churn_removed": [b["churn"]["removed_events"], g["churn"]["removed_events"]]}

def main():
    res = {"seg": SEG, "sets": [list(s) for s in SETS]}
    with safe_lock("C_perc_r3_white", 1800):
        for cname, cache in CACHES.items():
            base = L.eval_frames(L.baseline_frames(cache), SEG)
            entry = {"baseline": {k: base[k] for k in ("precision","recall","top1","pred_rows","correct")},
                     "gated": {}}
            for dt, ft in SETS:
                g = L.eval_frames(replay(cache, dt, ft), SEG)
                entry["gated"][f"det{dt}_face{ft}"] = summ(base, g)
            res[cname] = entry
            print(f"\n=== {cname} === baseline P{base['precision']} R{base['recall']} Top1{base['top1']}")
            for dt, ft in SETS:
                s = entry["gated"][f"det{dt}_face{ft}"]
                print(f"  det<{dt}&face<{ft}: P{s['P']} R{s['R']} Top1{s['Top1']} FPdel{s['FP_removed']} broken{s['broken_lost_correct']}")
    (OUT / "ledger_ab_white.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote ledger_ab_white.json")

if __name__ == "__main__":
    main()
