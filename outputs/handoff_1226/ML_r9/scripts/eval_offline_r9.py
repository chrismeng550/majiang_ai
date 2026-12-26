# -*- coding: utf-8 -*-
"""ML R9 离线双口径 A/B：新 HEAD（MAHJONG_WHITE_FIX 默认开）下 s2_prod 关 vs 开。

生产同参 TableMemory（与 L.baseline_frames 完全同构），safe_lock 互斥；
ML_r9 生产 _observe 钩子只读送入的 d（尊重 cls_skipped）。
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
OUT = ROOT / "outputs/handoff_1226/ML_r9"
for p in (str(ROOT), str(ROOT / "outputs/pkg_live"), str(ROOT / "outputs/handoff_1226"),
          str(ROOT / "outputs/handoff_1226/ML_r8")):
    sys.path.insert(0, p)

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import ml_r8_forensics as F  # noqa: E402
from safe_lock import safe_lock  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fix_enabled, _white_fixture_reject  # noqa: E402

SEG = (40.0, 100.0)
CACHES = {"dense": "cache_dyn_40_100_s3_v5.pkl", "sparse": "cache_dyn_40_100_v5.pkl"}


def replay(cache_name):
    items = pickle.loads((ROOT / "outputs/pkg_live" / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    frames = []
    views_for_eval = []
    all_fixes = []
    n_fix = 0
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        # 模拟当前默认开的感知层 MAHJONG_WHITE_FIX（离线缓存早于该开关，生产同位置生效）
        if _white_fix_enabled():
            rows, _ = _white_fixture_reject(rows)
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        view = [
            {"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
            for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")
        ]
        view = L.filter_output_rows(view)
        views_for_eval.append((t, view))
        new_fixes = [dict(x) for x in mem.fixes[n_fix:]]
        n_fix = len(mem.fixes)
        # 防止 -20 截断：增量累计
        all_fixes.extend(new_fixes)
        frames.append({
            "t": t, "view": view,
            "tracks": {int(tr.track_id): F.track_snapshot(tr) for tr in all_tr},
            "raw_dets": rows,
        })
    r8_fixes = [f for f in all_fixes if f.get("reason") == "R8连续高置信分类冲突替换"]
    return views_for_eval, frames, r8_fixes


def pick_pairs(view_frames):
    snaps = L.gt_snapshots()
    out = []
    for tg, glist in sorted(snaps.items()):
        if not (SEG[0] - L.TOL_S <= tg <= SEG[1] + L.TOL_S):
            continue
        ft, rows = min(view_frames, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        used = set()
        for p in rows:
            px, py = F.cc(p["box"])
            bj, bd = None, 45.0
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


def pair_map(pairs):
    seen = Counter()
    out = {}
    for t, g, p in pairs:
        k = (t, g, seen[(t, g)])
        seen[(t, g)] += 1
        out[k] = p
    return out


def stale_stats(frames):
    # 复用 ML_r8 取证口径（只改入参结构对齐）
    import math as _m
    snaps = L.gt_snapshots()
    cases = []
    for tg, glist in sorted(snaps.items()):
        if not (SEG[0] - 0.45 <= tg <= SEG[1] + 0.45):
            continue
        fr = min(frames, key=lambda f: abs(f["t"] - tg))
        if abs(fr["t"] - tg) > 0.45:
            continue
        view = fr["view"]
        used = set()
        for g in glist:
            gc = (float(g["cx"]), float(g["cy"]))
            gt_tile = str(g["tile"])
            bj, bd = None, 45.0
            for j, r in enumerate(view):
                if j in used:
                    continue
                d = _m.hypot(F.cc(r["box"])[0] - gc[0], F.cc(r["box"])[1] - gc[1])
                if d <= bd:
                    bj, bd = j, d
            if bj is None:
                continue
            used.add(bj)
            vr = view[bj]
            if vr["tile"] == gt_tile or not vr["tile"] or gt_tile == "未知":
                continue
            tc = F.cc(vr["box"])
            own_dets = [d for d in fr["raw_dets"] if _m.hypot(F.cc(d["box"])[0] - tc[0], F.cc(d["box"])[1] - tc[1]) <= 25.0]
            own_det = max(own_dets, key=lambda d: max(float(d.get("cls_conf") or 0), float(d.get("conf") or 0))) if own_dets else None
            gt_dets = [d for d in fr["raw_dets"]
                       if _m.hypot(F.cc(d["box"])[0] - gc[0], F.cc(d["box"])[1] - gc[1]) <= 45.0
                       and (d.get("tile") == gt_tile or d.get("cls_tile") == gt_tile)]
            gt_det = max(gt_dets, key=lambda d: max(float(d.get("cls_conf") or 0), float(d.get("conf") or 0))) if gt_dets else None
            st = fr["tracks"].get(int(vr["track_id"])) if vr.get("track_id") is not None else None
            b = F.classify(st, own_det, gt_det, gt_tile)
            cases.append({"t": round(tg, 3), "gt": gt_tile, "label": vr["tile"], "bucket": b})
    stale = [c for c in cases if "错位" not in c["bucket"] and "均无正确证据" not in c["bucket"]]
    return len(stale), len(cases), [c for c in stale]


def main():
    # 固定 MAHJONG_WHITE_FIX 为生产默认开启
    os.environ.pop("MAHJONG_WHITE_FIX", None)
    result = {"head": os.popen("git rev-parse --short HEAD").read().strip(),
              "white_fix_default": _white_fix_enabled(), "caches": {}}
    with safe_lock("ML_r9_offline", 1800):
        print("[safe_lock] acquired", flush=True)
        for name, cache in CACHES.items():
            runs = {}
            for flag in ("0", "1"):
                os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = flag
                vf, fr, r8f = replay(cache)
                m = L.eval_frames(vf, SEG)
                pairs = pick_pairs(vf)
                st_n, wrong_n, st_list = stale_stats(fr)
                wind = Counter((g, p) for _, g, p in pairs if (g, p) in (("北风", "西风"), ("西风", "北风")))
                ch = m["churn"]
                runs[flag] = {
                    "P": m["precision"], "R": m["recall"], "Top1": m["top1"],
                    "correct": m["correct"], "pred_rows": m["pred_rows"], "gt_rows": m["gt_rows"],
                    "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
                    "stale_cases": st_n, "wrong_label_cases": wrong_n,
                    "wind_pairs": {"西风→北风": wind.get(("西风", "北风"), 0), "北风→西风": wind.get(("北风", "西风"), 0)},
                    "r8_fixes": r8f, "pairs": pairs, "stale_list": st_list,
                }
            bmap, cmap = pair_map(runs["0"]["pairs"]), pair_map(runs["1"]["pairs"])
            fx = br = 0
            for k, b in bmap.items():
                if k not in cmap:
                    continue
                c = cmap[k]
                g = k[1]
                if b != g and c == g:
                    fx += 1
                elif b == g and c != g:
                    br += 1
            for flag in ("0", "1"):
                runs[flag].pop("pairs")
            result["caches"][name] = {"off": runs["0"], "on": runs["1"], "fixed": fx, "broken": br}
            o, n = result["caches"][name]["off"], result["caches"][name]["on"]
            print(f"[{name}] OFF P={o['P']} R={o['R']} Top1={o['Top1']} churn={o['churn']} stale={o['stale_cases']} wind={o['wind_pairs']}", flush=True)
            print(f"[{name}] ON  P={n['P']} R={n['R']} Top1={n['Top1']} churn={n['churn']} stale={n['stale_cases']} wind={n['wind_pairs']} "
                  f"fixed={fx} broken={br} replaces={len(n['r8_fixes'])}", flush=True)
            for f in n["r8_fixes"]:
                print("   replace:", f, flush=True)
    (OUT / "ml_r9_offline_ab.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ml_r9_offline_ab.json", flush=True)


if __name__ == "__main__":
    main()
