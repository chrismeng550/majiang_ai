# -*- coding: utf-8 -*-
"""一次性提取生产 TableMemory 每帧完整轨迹行（含 track_state/hits/locked 等字段），
缓存到 main_view_cands.pkl，供死牌账本视图层毫秒级离线 A/B（不必每次重放 TableMemory）。"""
from __future__ import annotations
import pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L
import eval_dynamic_ab as E
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

FIELDS = (
    "track_id", "tile", "box", "locked", "hits", "track_state", "moving", "settled",
    "collision", "first_t", "seq", "meld", "claimed", "predeal", "confirmed",
    "uncertain", "share", "tentative", "source", "user_fixed",
)


def main():
    out = {}
    for cache_name, seg, tag in L.CACHE_SPECS:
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
            h_raw = mem.history_rows()
            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            h_st = _drop_stale_occluded_history(list(h_raw), all_tr, max_misses=8)
            h_prod = _filter_hand_band_history(list(h_st), [], 1920, 1080)

            def pack(rows_):
                return [{k: r.get(k) for k in FIELDS} for r in rows_]

            frames.append({
                "t": float(t), "motion": motion,
                "raw": pack(h_raw), "stale": pack(h_st), "prod": pack(h_prod),
            })
        out[cache_name] = frames
        print("done", cache_name, len(frames), flush=True)
    (LIVE / "main_view_cands.pkl").write_bytes(pickle.dumps(out))
    # sanity: baseline_frames vs prod path
    for cache_name, seg, _ in L.CACHE_SPECS:
        bf = L.baseline_frames(cache_name)
        mf = [(f["t"], [
            {"tile": str(r.get("tile") or ""), "box": list(r["box"])}
            for r in f["prod"]
            if not r.get("meld") and not r.get("claimed") and not r.get("predeal")
        ]) for f in out[cache_name]]
        a = L.eval_frames(bf, seg)
        b = L.eval_frames(mf, seg)
        assert a["correct"] == b["correct"] and a["pred_rows"] == b["pred_rows"] and a["churn"] == b["churn"], (a, b)
    print("SANITY OK: prod cached == L.baseline_frames", flush=True)


if __name__ == "__main__":
    main()
