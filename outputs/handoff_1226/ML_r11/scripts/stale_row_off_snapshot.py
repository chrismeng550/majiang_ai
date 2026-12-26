# -*- coding: utf-8 -*-
"""ML R11 改前/改后快照：稠密+缓存双回放 ×（原始口径 / 生产完整视图口径）+ fixes + pick 序列，取 SHA256。"""
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/pkg_live"))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows,
)
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fix_enabled, _white_fixture_reject  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402

CACHES = {"dense": "cache_dyn_40_100_s3_v5.pkl", "sparse": "cache_dyn_100x.pkl"}
CACHES = {"dense": "cache_dyn_40_100_s3_v5.pkl", "sparse": "cache_dyn_40_100_v5.pkl"}


def snap(cache_name):
    items = pickle.loads((ROOT / "outputs/pkg_live" / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    out = []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        if _white_fix_enabled():
            rows, _ = _white_fixture_reject(rows)
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h1 = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        raw = [r for r in h1]
        hd = filter_dead_history_rows(h1, hide_occluded=True)
        hb = _filter_hand_band_history(hd, [], 1920, 1080)
        fp = apply_fp_filter(hb, now_t=t, tracks=all_tr)
        mz = _exclude_meldzone_ledger_rows(fp, 1920, 1080)
        out.append({
            "t": t, "ids": ids,
            "raw": [[str(r.get("tile") or ""), [round(float(x), 3) for x in r["box"]], r.get("track_id")] for r in raw],
            "prod": [[str(r.get("tile") or ""), [round(float(x), 3) for x in r["box"]], r.get("track_id")] for r in mz],
            "fixes": list(mem.fixes),
        })
    blob = json.dumps(out, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest(), out


def views_and_metrics(env_val):
    os.environ["MAHJONG_STALE_ROW_RELEASE"] = env_val
    res = {}
    for name, cache in CACHES.items():
        h, out = snap(cache)
        raw_f = [(x["t"], [{"tile": r[0], "box": r[1]} for r in x["raw"]]) for x in out]
        prod_f = [(x["t"], [{"tile": r[0], "box": r[1]} for r in x["prod"]]) for x in out]
        m_raw = L.eval_frames([(t, L.filter_output_rows([{"tile": a, "box": b} for a, b, _ in x["raw"]])) for t, x in [(y["t"], y) for y in out]], (40, 100))
        m_prod = L.eval_frames([(t, L.filter_output_rows([{"tile": a, "box": b} for a, b, _ in x["prod"]])) for t, x in [(y["t"], y) for y in out]], (64, 83))
        res[name] = {
            "sha256": h,
            "raw_40_100": {"P": m_raw["precision"], "R": m_raw["recall"], "Top1": m_raw["top1"],
                            "correct": m_raw["correct"], "gt": m_raw["gt_rows"], "pred": m_raw["pred_rows"],
                            "churn": [m_raw["churn"]["removed_events"], m_raw["churn"]["renamed_at_pos_events"], m_raw["churn"]["order_inversions"]]},
            "prod_64_83": {"P": m_prod["precision"], "R": m_prod["recall"], "Top1": m_prod["top1"],
                            "correct": m_prod["correct"], "gt": m_prod["gt_rows"], "pred": m_prod["pred_rows"],
                            "churn": [m_prod["churn"]["removed_events"], m_prod["churn"]["renamed_at_pos_events"], m_prod["churn"]["order_inversions"]]},
        }
    return res


if __name__ == "__main__":
    os.environ.pop("MAHJONG_WHITE_FIX", None)
    res = {"off": views_and_metrics("0"), "unset": views_and_metrics(None) if False else None}
    # unset 用默认解析（不设 env）
    os.environ.pop("MAHJONG_STALE_ROW_RELEASE", None)
    res["unset"] = views_and_metrics_off = {}
    rr = {}
    for name, cache in CACHES.items():
        h, out = snap(cache)
        rr[name] = {"sha256": h}
    res["unset"] = rr
    print(json.dumps(res, ensure_ascii=False, indent=2))
    (ROOT / "outputs/handoff_1226/ML_r11/stale_row_off_snapshot.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
