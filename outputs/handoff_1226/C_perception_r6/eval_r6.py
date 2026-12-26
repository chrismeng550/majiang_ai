# -*- coding: utf-8 -*-
"""C_perc_r6 检测输入侧候选离线验证（GPU + safe_lock）。

对稠密/稀疏 v5 缓存的每个时间戳，按时间顺序读一次原帧，分别跑
MAHJONG_ROI_REDETECT=0（基线）与 candidate 的 analyze_frame，输出：
1) 感知层 hit/miss/fp + fixed/broken（labels_v4 45px，剔白板门已治白板）；
2) 账本双口径：原始口径（drop_stale+hand_band）与生产完整视图口径（+dead+fp+meldzone）
   P/R/Top1/churn/fixed/broken；同时给 64–83s 子集以对照主线参考。
不跑 1x，不碰 280–320 留出，不改任何生产输入文件。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
LIVE = ROOT / "outputs/pkg_live"
OUT = ROOT / "outputs/handoff_1226/C_perception_r6"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from safe_lock import safe_lock  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _exclude_meldzone_ledger_rows, _filter_hand_band_history,
)
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402
from mahjong.vision_auto import _box_in_known, get_vision_engine  # noqa: E402

MATCH_PX = 45.0
SEG = (40.0, 100.0)
CACHES = {"dense": "cache_dyn_40_100_s3_v5.pkl", "sparse": "cache_dyn_40_100_v5.pkl"}
TABLE_ZONES = ("中间出牌区", "上家副露带", "下家副露带", "我副露带")


def cc(b):
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def load_snaps():
    """labels_v4 桌面牌快照（t -> [{tile,cx,cy}]），45px 匹配口径。"""
    snaps = {}
    for line in (ROOT / "outputs/pkg_annot/labels_v4.jsonl").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("zone")) in TABLE_ZONES and str(r.get("tile") or "") not in ("", "未知", "None"):
            snaps.setdefault(round(float(r["t_ms"]) / 1000.0, 2), []).append(r)
    return snaps


def white_caught(r):
    if str(r.get("tile") or "") != "白板" and str(r.get("cls_tile") or "") != "白板":
        return False
    return float(r.get("det_conf") or 0.0) < 0.25 and float(r.get("face_score") or 0.0) < 0.40


def perc_metrics(items, snaps):
    hit = miss = fp = 0
    hit_keys = set()
    snap_times = sorted(snaps)
    for it in items:
        t = round(float(it["t"]), 2)
        cand = [tg for tg in snap_times if abs(tg - t) <= 0.45]
        if not cand:
            continue
        glist = snaps[min(cand, key=lambda x: abs(x - t))]
        rows = it["rows"]
        used = set()
        for g in glist:
            gx, gy = float(g["cx"]), float(g["cy"])
            bj, bd = None, MATCH_PX
            for j, r in enumerate(rows):
                if j in used or len(r.get("box") or []) < 4:
                    continue
                cx, cy = cc(r["box"])
                d = math.hypot(cx - gx, cy - gy)
                if d <= bd:
                    bj, bd = j, d
            if bj is not None:
                used.add(bj)
                hit += 1
                hit_keys.add((round(t, 2), round(gx), round(gy), str(g["tile"])))
            else:
                miss += 1
        for j, r in enumerate(rows):
            if j in used or len(r.get("box") or []) < 4 or white_caught(r):
                continue
            if str(r.get("tile") or "") in ("", "?"):
                continue
            cx, cy = cc(r["box"])
            if not any(math.hypot(float(g["cx"]) - cx, float(g["cy"]) - cy) <= MATCH_PX for g in glist):
                fp += 1
    return {"hit": hit, "miss": miss, "fp": fp, "hit_keys": hit_keys}


def pair_map(pairs):
    seen = Counter(); out = {}
    for t, g, p in pairs:
        k = (t, g, seen[(t, g)]); seen[(t, g)] += 1
        out[k] = p
    return out


def snap_pairs(frames, seg=SEG):
    """按 L.eval_frames 口径取 (t, gt_tile, pred_tile) 配对列表。"""
    cleaned = [(float(t), L.filter_output_rows(rows)) for t, rows in frames]
    out = []
    for tg, glist in sorted(L.gt_snapshots().items()):
        if not (seg[0] - L.TOL_S <= tg <= seg[1] + L.TOL_S) or not cleaned:
            continue
        ft, rr = min(cleaned, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        used = set()
        for p in rr:
            px, py = cc(p["box"])
            bj, bd = None, MATCH_PX
            for j, g in enumerate(glist):
                if j in used:
                    continue
                d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
                if d <= bd:
                    bj, bd = j, d
            if bj is not None:
                used.add(bj)
                out.append((round(tg, 3), str(glist[bj]["tile"]), str(p["tile"])))
    return out


def fixed_broken(base_pairs, cand_pairs):
    bm, cm = pair_map(base_pairs), pair_map(cand_pairs)
    fx = br = 0
    for k, b in bm.items():
        if k not in cm:
            continue
        c, g = cm[k], k[1]
        if b != g and c == g:
            fx += 1
        elif b == g and c != g:
            br += 1
    return fx, br


def replay(items, view="raw"):
    """生产同参 TableMemory 回放；view=raw 仅 stale+hand，view=prod 加 dead+fp+meldzone。"""
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    out = []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it.get("hand"), it.get("motion")
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        if view == "prod":
            h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        if view == "prod":
            h = apply_fp_filter(h, now_t=t, tracks=all_tr)
            h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
        rr = [{"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
              for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
        out.append((float(t), L.filter_output_rows(rr)))
    return out


def eval_ledger(frames, seg=SEG):
    r = L.eval_frames(frames, seg)
    ch = r["churn"]
    return {"P": r["precision"], "R": r["recall"], "Top1": r["top1"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
            "correct": r["correct"], "pred_rows": r["pred_rows"], "gt_rows": r["gt_rows"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cache", choices=list(CACHES), required=True)
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()
    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    OUT.mkdir(parents=True, exist_ok=True)
    items = pickle.loads((LIVE / CACHES[args.cache]).read_bytes())
    snaps = load_snaps()
    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine(); eng.warmup()
    reader = VideoFrameReader(str(ROOT / "data/uploads/麻将素材1.mp4"))
    base_items, cand_items = [], []
    lat0, lat1 = [], []
    n_roi2 = 0
    # 一次顺序读帧，避免随机 seek 开销
    order = sorted(range(len(items)), key=lambda i: float(items[i]["t"]))
    t_start = time.perf_counter()
    for k, idx in enumerate(order):
        it = items[idx]
        t = float(it["t"])
        img = reader.read_at(t)
        if img is None:
            continue
        os.environ["MAHJONG_ROI_REDETECT"] = "0"
        a = time.perf_counter(); r0 = eng.analyze_frame(img, rules, fast=False, roi=True); lat0.append((time.perf_counter() - a) * 1000)
        os.environ["MAHJONG_ROI_REDETECT"] = "1"
        a = time.perf_counter(); r1 = eng.analyze_frame(img, rules, fast=False, roi=True); lat1.append((time.perf_counter() - a) * 1000)
        n_roi2 += sum(1 for r in (r1.get("table") or []) if r.get("roi2"))
        base_items.append({**it, "rows": r0.get("table") or []})
        cand_items.append({**it, "rows": r1.get("table") or []})
        if (k + 1) % 40 == 0:
            print(f"  [{args.cache}] {k+1}/{len(order)} elapsed={time.perf_counter()-t_start:.0f}s", flush=True)
    os.environ["MAHJONG_ROI_REDETECT"] = "0"
    reader.close()
    p0, p1 = perc_metrics(base_items, snaps), perc_metrics(cand_items, snaps)
    pfx = len(p1["hit_keys"] - p0["hit_keys"])
    pbr = len(p0["hit_keys"] - p1["hit_keys"])
    p0.pop("hit_keys"); p1.pop("hit_keys")
    res = {
        "tag": args.tag, "cache": args.cache, "env": args.env, "n_frames": len(base_items),
        "latency_ms": {"base_mean": round(sum(lat0) / max(1, len(lat0)), 1),
                       "cand_mean": round(sum(lat1) / max(1, len(lat1)), 1),
                       "base_p90": round(sorted(lat0)[int(0.9 * len(lat0))], 1),
                       "cand_p90": round(sorted(lat1)[int(0.9 * len(lat1))], 1),
                       "delta_mean": round((sum(lat1) - sum(lat0)) / max(1, len(lat0)), 1)},
        "roi2_rows_total": n_roi2,
        "perception": {"base": p0, "cand": p1, "fixed": pfx, "broken": pbr},
        "ledger": {},
    }
    for view in ("raw", "prod"):
        f0, f1 = replay(base_items, view), replay(cand_items, view)
        e0, e1 = eval_ledger(f0), eval_ledger(f1)
        fx, br = fixed_broken(snap_pairs(f0), snap_pairs(f1))
        res["ledger"][view] = {"base": e0, "cand": e1, "fixed": fx, "broken": br}
        if view == "prod":
            e0s, e1s = eval_ledger(f0, (64, 83)), eval_ledger(f1, (64, 83))
            res["ledger"]["prod_64_83"] = {"base": e0s, "cand": e1s}
        print(f"  [{args.cache}/{view}] base {e0['P']}/{e0['R']}/{e0['Top1']} churn={e0['churn']} -> "
              f"cand {e1['P']}/{e1['R']}/{e1['Top1']} churn={e1['churn']} fixed={fx} broken={br}", flush=True)
    print(f"[{args.cache}] perception base {p0} -> cand {p1} fixed={pfx} broken={pbr} "
          f"latency {res['latency_ms']}", flush=True)
    out = OUT / f"eval_r6_{args.tag}_{args.cache}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out, flush=True)


if __name__ == "__main__":
    with safe_lock("C_perc_r6_eval_" + os.environ.get("MAHJONG_ROI_REDETECT_CONF", "default"), 1800):
        main()
