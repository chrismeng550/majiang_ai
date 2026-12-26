# -*- coding: utf-8 -*-
"""账本双口径 A/B（Task 4B）：门开(阈值) vs 基线，稠密+稀疏 v5 缓存，生产同参 TableMemory 回放 + L.eval_frames。
门在"喂给 TableMemory 的输入行"处过滤（等价 analyze_frame 里丢整行），fixed/broken 分开报。CPU 批量评测，拿 safe_lock。"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
LIVE = ROOT / "outputs/pkg_live"
OUT = ROOT / "outputs/handoff_1226/C_perception_r2"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong"))
sys.path.insert(0, str(LIVE)); sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))
from safe_lock import safe_lock  # noqa: E402

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
from mahjong import tile_gate  # noqa: E402

CACHES = {"dense": "cache_dyn_40_100_s3_v5.pkl", "sparse": "cache_dyn_40_100_v5.pkl"}
SEG = (40, 100)
THRS = [0.12, 0.3, 0.4]


def gated_frames(cache_name: str, thr: float):
    items = pickle.loads((LIVE / cache_name).read_bytes())
    model = tile_gate.load()
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    frames = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        # 门：喂给记忆前按 p(是牌面) 丢弃低分整行（等价 analyze_frame 丢整行）
        def _keep(r):
            p = tile_gate.score_row(r, model)
            return p is None or p >= thr
        rows = [r for r in rows if _keep(r)]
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


def summarize(base: dict, gated: dict) -> dict:
    fp_base = base["pred_rows"] - base["correct"]
    fp_g = gated["pred_rows"] - gated["correct"]
    return {
        "precision": [base["precision"], gated["precision"], round(gated["precision"] - base["precision"], 4)],
        "recall": [base["recall"], gated["recall"], round(gated["recall"] - base["recall"], 4)],
        "top1": [base["top1"], gated["top1"], round(gated["top1"] - base["top1"], 4)],
        "pred_rows": [base["pred_rows"], gated["pred_rows"]],
        "correct": [base["correct"], gated["correct"]],
        "FP_removed": fp_base - fp_g,
        "broken(lost correct tiles)": base["correct"] - gated["correct"],
        "churn_removed": [base["churn"]["removed_events"], gated["churn"]["removed_events"]],
        "churn_renamed": [base["churn"]["renamed_at_pos_events"], gated["churn"]["renamed_at_pos_events"]],
        "churn_orderinv": [base["churn"]["order_inversions"], gated["churn"]["order_inversions"]],
    }


def main():
    model = tile_gate.load()
    assert model, "tile_gate 模型缺失"
    res = {"thresholds": THRS, "seg": SEG}
    with safe_lock("C_perc_r2_ledger", 1800):
        for cname, cache in CACHES.items():
            base = L.eval_frames(L.baseline_frames(cache), SEG)
            entry = {"baseline": {k: base[k] for k in ("precision", "recall", "top1", "pred_rows", "correct")},
                     "churn": base["churn"], "gated": {}}
            for thr in THRS:
                g = L.eval_frames(gated_frames(cache, thr), SEG)
                entry["gated"][str(thr)] = summarize(base, g)
            res[cname] = entry
            print(f"\n=== {cname} ({cache}) ===")
            print("  baseline:", entry["baseline"], "churn_removed:", base["churn"]["removed_events"])
            for thr in THRS:
                s = entry["gated"][str(thr)]
                print(f"  thr={thr}: P {s['precision']} R {s['recall']} Top1 {s['top1']} FP_removed={s['FP_removed']} broken={s['broken(lost correct tiles)']}")
    (OUT / "ledger_ab.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote ledger_ab.json")


if __name__ == "__main__":
    main()
