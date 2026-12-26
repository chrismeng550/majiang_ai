# -*- coding: utf-8 -*-
"""验收①：候选A开(MAHJONG_WHITE_FIX, det<0.25&face<0.40)后，54~56.2s history 里骰子盘白板是否消失、真西风是否在。"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); LIVE = ROOT / "outputs/pkg_live"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong")); sys.path.insert(0, str(LIVE))
import dead_ledger_eval_lib as L, eval_dynamic_ab as E
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

cache = "cache_dyn_40_100_s3_v5.pkl"
DT, FT = 0.25, 0.40
def is_white_fp(r):
    if str(r.get("tile") or "") != "白板" and str(r.get("cls_tile") or "") != "白板":
        return False
    return float(r.get("det_conf") or 0.0) < DT and float(r.get("face_score") or 0.0) < FT

def run(apply_fix):
    items = pickle.loads((LIVE / cache).read_bytes())
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    out = {}
    for it in items:
        t = float(it["t"]); rows = it["rows"]
        if apply_fix:
            rows = [r for r in rows if not is_white_fp(r)]
        ids = mem.pick_recheck_ids(t, 4); known = mem.locked_boxes(it["motion"], exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=it["motion"], fast=False, hand_tiles=it["hand"] or None, hand_discard=None)
        if 54.0 <= t <= 56.3:
            h = mem.history_rows()
            h = _drop_stale_occluded_history(h, list(mem._tracks.values())+list(mem._gone), max_misses=8)
            h = _filter_hand_band_history(h, [], 1920, 1080)
            names = [str(r.get("tile")) for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
            names = [n for n in names if n not in ("", "?")]
            out[round(t,2)] = {"names": names, "含白板": "白板" in names, "含西风": "西风" in names}
    return out

print("=== 基线(门关) ===")
for t, v in run(False).items():
    print(f"  t={t}: 白板={v['含白板']} 西风={v['含西风']} names={v['names']}")
print("=== 候选A开(det<0.25&face<0.40) ===")
for t, v in run(True).items():
    print(f"  t={t}: 白板={v['含白板']} 西风={v['含西风']} names={v['names']}")
