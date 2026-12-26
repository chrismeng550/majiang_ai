# -*- coding: utf-8 -*-
"""C_perc_r5 候选验证（GPU，safe_lock）：
1) 对两缓存逐帧套用 det_box_split（生产同参 classify）→ split-on 行；
2) 感知层：GT 快照上 baseline vs split 的 位置命中/FP（剔白板门已治白板）；
3) 账本双口径：同一 replay 分别喂 baseline / split-on 行 → L.eval_frames P/R/Top1/churn + fixed/broken。
"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); LIVE = ROOT / "outputs/pkg_live"
OUT = ROOT / "outputs/handoff_1226/C_perception_r5"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong")); sys.path.insert(0, str(LIVE)); sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))
from safe_lock import safe_lock  # noqa
import dead_ledger_eval_lib as L, eval_dynamic_ab as E  # noqa
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa
from mahjong.table_regions import meld_zone_of_box  # noqa
from mahjong.vision_auto import _box_in_known, get_vision_engine, class_to_tile, CLS_ORDER  # noqa
from mahjong.det_box_split import split_rows  # noqa
from mahjong.video import VideoFrameReader  # noqa
from mahjong.glasses import load_ruleset_config  # noqa

MATCH_PX = 45.0
TABLE_ZONES = ("中间出牌区", "上家副露带", "下家副露带", "我副露带")
SEG = (40, 100)
CACHES = {"dense": "cache_dyn_40_100_s3_v5.pkl", "sparse": "cache_dyn_40_100_v5.pkl"}
ALLOWED = {class_to_tile(c) for c in CLS_ORDER} - {None, ""}


def load_gt():
    gt = [json.loads(l) for l in (ROOT / "outputs/pkg_annot/labels_v4.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    snaps = {}
    for r in gt:
        t = round(float(r["t_ms"]) / 1000.0, 2)
        if str(r.get("zone")) in TABLE_ZONES and str(r.get("tile")) not in ("", "未知", "None"):
            snaps.setdefault(t, []).append(r)
    return snaps


def replay(frames_list):
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    out = []
    for it in frames_list:
        t, rows, hand, motion = it["t"], it["rows"], it.get("hand"), it.get("motion")
        ids = mem.pick_recheck_ids(t, 4); known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        rr = [{"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
              for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
        out.append((float(t), L.filter_output_rows(rr)))
    return out


def white_caught(r):
    if str(r.get("tile") or "") != "白板" and str(r.get("cls_tile") or "") != "白板":
        return False
    return float(r.get("det_conf") or 0.0) < 0.25 and float(r.get("face_score") or 0.0) < 0.40


def perc_metrics(frames_list, snaps):
    snap_times = sorted(snaps)
    hit = miss = fp = 0
    for it in frames_list:
        t = round(float(it["t"]), 2)
        cand = [tg for tg in snap_times if abs(tg - t) <= 0.45]
        if not cand:
            continue
        glist = snaps[min(cand, key=lambda x: abs(x - t))]
        rows = it["rows"]
        for g in glist:
            gx, gy = float(g["cx"]), float(g["cy"])
            m = any(len(r.get("box") or []) >= 4 and ((r["box"][0]+r["box"][2])/2-gx)**2+((r["box"][1]+r["box"][3])/2-gy)**2 <= MATCH_PX**2 for r in rows)
            if m: hit += 1
            else: miss += 1
        for r in rows:
            b = r.get("box") or []
            if len(b) < 4 or white_caught(r): continue
            tile = str(r.get("tile") or "")
            if tile in ("", "?"): continue
            cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
            if not any(((float(g["cx"])-cx)**2+(float(g["cy"])-cy)**2)**0.5 <= MATCH_PX for g in glist):
                fp += 1
    return {"hit": hit, "miss": miss, "fp": fp}


def main():
    eng = get_vision_engine(); assert eng.warmup(), eng.load_error
    prov = eng._classifier.get_providers(); print("providers:", prov)
    assert "CUDAExecutionProvider" in prov
    def classify(fr, box):
        res = eng._classify_crops(fr, [box])
        if not res: return "", 0.0
        raw, conf = res[0]; tile = class_to_tile(raw) or ""
        return (tile, float(conf)) if tile in ALLOWED else ("", 0.0)

    snaps = load_gt()
    res = {"providers": list(prov), "seg": SEG}
    with safe_lock("C_perc_r5_validate", 1800):
        for cname, cache in CACHES.items():
            items = pickle.loads((LIVE / cache).read_bytes())
            vr = VideoFrameReader(str(ROOT / "data/uploads/麻将素材1.mp4"))
            split_items = []
            n_split_events = 0
            for it in items:
                t = float(it["t"]); frame = vr.read_at(t)
                if frame is None:
                    split_items.append(it); continue
                new_rows, events = split_rows(it["rows"], frame=frame, classify=classify)
                n_split_events += len(events)
                ni = dict(it); ni["rows"] = new_rows
                split_items.append(ni)
            vr.close()
            base_eval = L.eval_frames(replay(items), SEG)
            split_eval = L.eval_frames(replay(split_items), SEG)
            pb = perc_metrics(items, snaps); ps = perc_metrics(split_items, snaps)
            res[cname] = {
                "split_events": n_split_events,
                "baseline": {k: base_eval[k] for k in ("precision","recall","top1","pred_rows","correct")},
                "split": {k: split_eval[k] for k in ("precision","recall","top1","pred_rows","correct")},
                "churn_base": [base_eval["churn"]["removed_events"], base_eval["churn"]["renamed_at_pos_events"]],
                "churn_split": [split_eval["churn"]["removed_events"], split_eval["churn"]["renamed_at_pos_events"]],
                "delta": {"P": round(split_eval["precision"]-base_eval["precision"],4),
                          "R": round(split_eval["recall"]-base_eval["recall"],4),
                          "Top1": round(split_eval["top1"]-base_eval["top1"],4)},
                "FP_removed": (base_eval["pred_rows"]-base_eval["correct"])-(split_eval["pred_rows"]-split_eval["correct"]),
                "broken_lost_correct": base_eval["correct"]-split_eval["correct"],
                "perc_base": pb, "perc_split": ps,
            }
            print(f"\n[{cname}] split事件={n_split_events}")
            print(f"  账本 baseline P{base_eval['precision']} R{base_eval['recall']} Top1{base_eval['top1']}")
            print(f"  账本 split    P{split_eval['precision']} R{split_eval['recall']} Top1{split_eval['top1']}  Δ{res[cname]['delta']}")
            print(f"  感知 baseline hit/miss/fp={pb['hit']}/{pb['miss']}/{pb['fp']}  split={ps['hit']}/{ps['miss']}/{ps['fp']}")
            (OUT / f"split_cache_{cname}.pkl").write_bytes(pickle.dumps(split_items))
    (OUT / "split_ab.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote split_ab.json")


if __name__ == "__main__":
    main()
