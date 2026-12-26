# -*- coding: utf-8 -*-
"""ML R11 离线双口径 A/B：MAHJONG_STALE_ROW_RELEASE = 0 / release / rebind。

双视图口径：raw(40-100, drop_stale+hand_band 前段即 history_rows+stale8) 与
prod(64-83, dead+fp+meldzone 全链)。白板门按当前默认（0.25/0.40）过滤后再喂。
safe_lock 互斥；fixed/broken 按 (t,GT,同帧同牌序) 对齐；错位案例按 ML_r8 取证桶统计。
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
OUT = ROOT / "outputs/handoff_1226/ML_r11"
for p in (str(ROOT), str(ROOT / "outputs/pkg_live"), str(ROOT / "outputs/handoff_1226"),
          str(ROOT / "outputs/handoff_1226/ML_r8")):
    sys.path.insert(0, p)

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import ml_r8_forensics as F  # noqa: E402
from safe_lock import safe_lock  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows,
)
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fix_enabled, _white_fixture_reject  # noqa: E402

CACHES = {"dense": "cache_dyn_40_100_s3_v5.pkl", "sparse": "cache_dyn_40_100_v5.pkl"}
COMBOS = [("off", "0"), ("release", "1"), ("rebind", "rebind")]


def replay(cache_name):
    items = pickle.loads((ROOT / "outputs/pkg_live" / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    raw_frames, prod_frames, frames, n_fix = [], [], [], 0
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
        hd = filter_dead_history_rows(h1, hide_occluded=True)
        hb = _filter_hand_band_history(hd, [], 1920, 1080)
        fp = apply_fp_filter(hb, now_t=t, tracks=all_tr)
        mz = _exclude_meldzone_ledger_rows(fp, 1920, 1080)

        def pack(rs):
            return L.filter_output_rows([
                {"tile": str(r.get("tile") or ""), "box": list(r["box"])}
                for r in rs if not r.get("meld") and not r.get("claimed") and not r.get("predeal")
            ])
        raw_frames.append((t, pack(h1)))
        prod_frames.append((t, pack(mz)))
        new_fixes = [dict(x) for x in mem.fixes[n_fix:]]
        n_fix = len(mem.fixes)
        frames.append({"t": t, "view": [
            {"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
            for r in h1 if r.get("tile") and str(r.get("tile")) != "?" and not r.get("meld")
            and not r.get("claimed") and not r.get("predeal")
        ], "tracks": {int(tr.track_id): F.track_snapshot(tr) for tr in all_tr}, "raw_dets": rows})
    return {
        "raw": raw_frames, "prod": prod_frames, "frames": frames,
        "events": list(mem._stale_row_events),
        "ghosts_now": sorted(int(tr.track_id) for tr in mem._tracks.values() if tr.ghost_stale),
        "fixes": new_fixes,
    }


def pick_pairs(view_frames, seg):
    snaps = L.gt_snapshots()
    out = []
    for tg, glist in sorted(snaps.items()):
        if not (seg[0] - L.TOL_S <= tg <= seg[1] + L.TOL_S):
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
    seen, out = Counter(), {}
    for t, g, p in pairs:
        k = (t, g, seen[(t, g)])
        seen[(t, g)] += 1
        out[k] = p
    return out


def fb(base_pairs, cand_pairs):
    bmap, cmap = pair_map(base_pairs), pair_map(cand_pairs)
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
    return fx, br


def misplace_cases(frames, seg):
    snaps = L.gt_snapshots()
    n_case = n_wrong = 0
    for tg, glist in sorted(snaps.items()):
        if not (seg[0] - 0.45 <= tg <= seg[1] + 0.45):
            continue
        fr = min(frames, key=lambda f: abs(f["t"] - tg))
        if abs(fr["t"] - tg) > 0.45:
            continue
        view, used = fr["view"], set()
        for g in glist:
            gc = (float(g["cx"]), float(g["cy"]))
            gt_tile = str(g["tile"])
            bj, bd = None, 45.0
            for j, r in enumerate(view):
                if j in used:
                    continue
                d = math.hypot(F.cc(r["box"])[0] - gc[0], F.cc(r["box"])[1] - gc[1])
                if d <= bd:
                    bj, bd = j, d
            if bj is None:
                continue
            used.add(bj)
            vr = view[bj]
            if vr["tile"] == gt_tile or not vr["tile"] or gt_tile == "未知":
                continue
            n_wrong += 1
            tc = F.cc(vr["box"])
            own = [d for d in fr["raw_dets"] if math.hypot(F.cc(d["box"])[0] - tc[0], F.cc(d["box"])[1] - tc[1]) <= 25.0]
            od = max(own, key=lambda d: max(float(d.get("cls_conf") or 0), float(d.get("conf") or 0))) if own else None
            gtd = [d for d in fr["raw_dets"]
                   if math.hypot(F.cc(d["box"])[0] - gc[0], F.cc(d["box"])[1] - gc[1]) <= 45.0
                   and (d.get("tile") == gt_tile or d.get("cls_tile") == gt_tile)]
            gd = max(gtd, key=lambda d: max(float(d.get("cls_conf") or 0), float(d.get("conf") or 0))) if gtd else None
            st = fr["tracks"].get(int(vr["track_id"])) if vr.get("track_id") is not None else None
            b = F.classify(st, od, gd, gt_tile)
            if "错位" in b:
                n_case += 1
    return n_case, n_wrong


def mets(frames_v, seg):
    m = L.eval_frames(frames_v, seg)
    ch = m["churn"]
    return {"P": m["precision"], "R": m["recall"], "Top1": m["top1"], "correct": m["correct"],
            "gt": m["gt_rows"], "pred": m["pred_rows"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]]}


def main():
    os.environ.pop("MAHJONG_WHITE_FIX", None)
    os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = "0"
    os.environ["MAHJONG_RECHECK_CONFLICT"] = "0"
    result = {"white_fix_default": _white_fix_enabled(), "caches": {}}
    with safe_lock("ML_r11_offline", 1800):
        print("[safe_lock] acquired", flush=True)
        for name, cache in CACHES.items():
            runs = {}
            for key, val in COMBOS:
                os.environ["MAHJONG_STALE_ROW_RELEASE"] = val
                r = replay(cache)
                mr = mets(r["raw"], (40, 100))
                mp = mets(r["prod"], (64, 83))
                mc_r = misplace_cases(r["frames"], (40, 100)) if key == "off" else misplace_cases(r["frames"], (40, 100))
                runs[key] = {"raw_40_100": mr, "prod_64_83": mp,
                             "misplace_raw": mc_r[0], "wrong_rows_raw": mc_r[1],
                             "events_n": len(r["events"]), "events": r["events"][:40],
                             "ghosts_now": len(r["ghosts_now"]),
                             "_rp": pick_pairs(r["raw"], (40, 100)),
                             "_pp": pick_pairs(r["prod"], (64, 83))}
                print(f"[{name}/{key}] RAW P={mr['P']} R={mr['R']} Top1={mr['Top1']} c={mr['correct']} churn={mr['churn']} "
                      f"misplace={mc_r[0]} wrong={mc_r[1]} ev={len(r['events'])}", flush=True)
                print(f"[{name}/{key}] PROD P={mp['P']} R={mp['R']} Top1={mp['Top1']} c={mp['correct']}/{mp['gt']} "
                      f"churn={mp['churn']} pred={mp['pred']}", flush=True)
            base_rp, base_pp = list(runs["off"]["_rp"]), list(runs["off"]["_pp"])
            for key in runs:
                frx, fbr = fb(base_rp, runs[key]["_rp"])
                prx, pbr = fb(base_pp, runs[key]["_pp"])
                runs[key]["fixed_broken_raw"] = [frx, fbr]
                runs[key]["fixed_broken_prod"] = [prx, pbr]
                runs[key].pop("_rp")
                runs[key].pop("_pp")
            result["caches"][name] = runs
    (OUT / "ml_r11_offline_ab.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ml_r11_offline_ab.json", flush=True)


if __name__ == "__main__":
    main()
