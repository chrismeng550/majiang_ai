# -*- coding: utf-8 -*-
"""ML R14 探针：隔离"纯时间窗"效应（关换绑清票），vs R12 基线（严格锁+white_fix）。"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

os.environ["MAHJONG_WHITE_FIX"] = "1"
ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1226"),
          str(ROOT / "outputs" / "mainline_1228")):
    sys.path.insert(0, p)

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402
import safe_lock as SL  # noqa: E402
from mahjong.ml_r12_stale_release_cand import DEFAULT_CONFIG as R12D, install_ml_r12_release  # noqa: E402
from mahjong.ml_r14_reid_pool_hygiene_cand import install_ml_r14_reid_pool_hygiene  # noqa: E402
from mahjong.river_ledger import apply_strict_lock_policy  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows,
)
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fixture_reject  # noqa: E402

PKG = ROOT / "outputs" / "pkg_live"
SEG = (40.0, 100.0)


def replay(cache, arm):
    items = pickle.loads((PKG / cache).read_bytes())
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    apply_strict_lock_policy(mem)
    hs = None
    if arm and arm[0] == "r14":
        hs = install_ml_r14_reid_pool_hygiene(mem, enabled=True,
                                             config={"reid_window_s": float(arm[1]), "clear_on_rebind_jump": bool(arm[2])})
    r12 = install_ml_r12_release(mem, enabled=True, config=dict(R12D))
    prod = []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        rows, _ = _white_fixture_reject(rows)
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, ri, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        at = list(mem._tracks.values()) + list(mem._gone)
        h1 = _drop_stale_occluded_history(h, at, max_misses=8)
        hd = filter_dead_history_rows(h1, hide_occluded=True)
        hb = _filter_hand_band_history(hd, [], 1920, 1080)
        fp = apply_fp_filter(hb, now_t=t, tracks=at)
        mz = _exclude_meldzone_ledger_rows(fp, 1920, 1080)
        prod.append((t, L.filter_output_rows([{"tile": str(r.get("tile") or ""), "box": list(r["box"])}
                                              for r in mz if not r.get("meld") and not r.get("claimed") and not r.get("predeal")])))
    return prod, r12, hs


def main():
    out = {}
    with SL.safe_lock("ml_r14_probe", 3600):
        for name, cache in [("dense", "cache_dyn_40_100_s3.pkl"), ("sparse", "cache_dyn_40_100.pkl")]:
            base, r12s, _ = replay(cache, None)
            mb = L.eval_frames(base, SEG)
            print(f"[{name}] R12基线 PROD P={mb['precision']} R={mb['recall']} T1={mb['top1']} rel={r12s['released_total']}", flush=True)
            for lbl, arm in [("win3_nojump", ("r14", 3.0, False)), ("win5_nojump", ("r14", 5.0, False)),
                             ("win8_nojump", ("r14", 8.0, False))]:
                prod, r14s, hs = replay(cache, arm)
                comp = CE.compare_arms(base, prod, seg=SEG)
                d = comp["paired"]["dedup_gt"]["m45"]["delta"]
                print(f"   [{name} {lbl}] vsR12 PROD dP={d['dP_pp']} dR={d['dR_pp']} dT1={d['dTop1_pp']} "
                      f"prune={hs['pruned_tracks']} jumpclear={hs['cleared_on_jump']}", flush=True)
                out[f"{name}/{lbl}"] = d
    print("done", flush=True)


if __name__ == "__main__":
    main()
