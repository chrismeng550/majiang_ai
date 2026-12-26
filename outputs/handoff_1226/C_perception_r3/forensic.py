# -*- coding: utf-8 -*-
"""两错例取证（CPU，重放缓存行过生产同参 TableMemory，dump 轨迹内部状态）。"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
LIVE = ROOT / "outputs/pkg_live"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong")); sys.path.insert(0, str(LIVE))
import eval_dynamic_ab as E  # noqa
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa
from mahjong.table_regions import meld_zone_of_box  # noqa
from mahjong.vision_auto import _box_in_known  # noqa

CACHE = LIVE / "cache_dyn_40_100_s3_v5.pkl"
items = pickle.loads(CACHE.read_bytes())

# 关注框中心（来自任务描述）
TARGETS = {
    "dice_white": (885, 453),     # 骰子盘白块 [850,432,920,474]
    "dice_low":   (873, 400),     # 低置信 1筒/5筒 [790,365,957,434]
    "real_west_55": (979, 437),   # 真西风 [918,408,1040,466]
    "west_60":    (970, 368),     # 59-60 西风/北风 [926,342,1015,394]
}

def near(box, c, px=60):
    if not box or len(box) < 4: return False
    cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
    return abs(cx-c[0]) <= px and abs(cy-c[1]) <= px

print("=== 缓存原始行（52-62s，命中关注框）===")
for it in items:
    t = float(it["t"])
    if not (52 <= t <= 62): continue
    for r in it.get("rows") or []:
        for name, c in TARGETS.items():
            if near(r.get("box"), c):
                print(f"t={t:.2f} {name:12s} tile={r.get('tile'):4s} conf={r.get('conf')} "
                      f"det_tile={r.get('det_tile')} det_conf={r.get('det_conf')} "
                      f"cls_tile={r.get('cls_tile')} cls_conf={r.get('cls_conf')} cls_src={r.get('cls_source')} "
                      f"face={r.get('face_score')} sharp={r.get('sharpness')} box={[round(float(v)) for v in r['box']]}")

print("\n=== TableMemory 重放：轨迹状态 + history_rows（52-62s）===")
mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                    strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                    meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
for it in items:
    t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
    ids = mem.pick_recheck_ids(t, 4)
    known = mem.locked_boxes(motion, exclude_ids=ids)
    rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
    mem.update(t, rows_in, motion=motion, fast=bool(it.get("fast", False)), hand_tiles=hand or None, hand_discard=None)
    if not (52 <= float(t) <= 62):
        continue
    print(f"\n--- t={float(t):.2f} ---")
    for tr in mem._tracks.values():
        for name, c in TARGETS.items():
            if near(tr.box, c):
                print(f"  track#{getattr(tr,'id','?')} {name:12s} label={tr.label} src={tr.label_source} "
                      f"confirmed={tr.confirmed} hits={getattr(tr,'hits','?')} first_t={round(float(tr.first_t),2)} "
                      f"votes={getattr(tr,'votes',None)} conflict={bool(tr.label_conflict)} "
                      f"meld={tr.meld_id} claimed={getattr(tr,'claimed',None)} box={[round(float(v)) for v in tr.box]}")
    h = mem.history_rows()
    h = _drop_stale_occluded_history(h, list(mem._tracks.values())+list(mem._gone), max_misses=8)
    h = _filter_hand_band_history(h, [], 1920, 1080)
    names = [str(r.get("tile")) for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
    print("  history 牌名序列:", names)
    print("  含西风?", "西风" in names, "| 含白板?", "白板" in names, "| 含北风?", "北风" in names)
