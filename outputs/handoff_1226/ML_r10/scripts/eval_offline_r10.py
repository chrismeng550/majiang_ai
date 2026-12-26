# -*- coding: utf-8 -*-
"""ML R10 离线双口径四组合 A/B：MAHJONG_RECHECK_CONFLICT(0/1) × MAHJONG_ML_R8_STALE_REPLACE(0/1)。

生产同参 TableMemory，MAHJONG_WHITE_FIX 默认开（0.25/0.40）过滤白板行，safe_lock 互斥。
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
OUT = ROOT / "outputs/handoff_1226/ML_r10"
for p in (str(ROOT), str(ROOT / "outputs/pkg_live"), str(ROOT / "outputs/handoff_1226"),
          str(ROOT / "outputs/handoff_1226/ML_r8")):
    sys.path.insert(0, p)

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import ml_r8_forensics as F  # noqa: E402
from safe_lock import safe_lock  # noqa: E402
from mahjong import ml_r8_stale_label_replace_cand as C  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fix_enabled, _white_fixture_reject  # noqa: E402

SEG = (40.0, 100.0)
CACHES = {"dense": "cache_dyn_40_100_s3_v5.pkl", "sparse": "cache_dyn_40_100_v5.pkl"}
COMBOS = [("off_r8off", "0", "0"), ("on_r8off", "1", "0"), ("off_r8on", "0", "1"), ("on_r8on", "1", "1")]


def cc(b):
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def replay(cache_name):
    items = pickle.loads((ROOT / "outputs/pkg_live" / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    r_reasons = Counter()
    orig_s_obs = C.StaleReplaceState.observe

    def _count_obs(self, track, det, t):
        dec = orig_s_obs(self, track, det, t)
        r_reasons[dec.reason] += 1
        return dec

    C.StaleReplaceState.observe = _count_obs
    frames, view_frames, all_fixes = [], [], []
    n_fix = 0
    recheck_tot, recheck_targeted, recheck_got_cls = 0, 0, 0
    try:
        for it in items:
            t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
            if _white_fix_enabled():
                rows, _ = _white_fixture_reject(rows)
            ids = mem.pick_recheck_ids(t, 4)
            # 统计选中轨迹：是否属于冲突/疑似错名（优先级目标），当帧是否拿到未剥离 cls 输入行
            for tid in ids:
                tr = mem._tracks.get(int(tid))
                recheck_tot += 1
                if tr is not None:
                    is_tgt = bool(
                        tr.label_conflict is not None or tr.conflict
                        or (tr.refresh_tile and tr.refresh_streak > 0)
                        or (tr.det_tile and tr.det_tile != tr.label)
                    )
                    if is_tgt:
                        recheck_targeted += 1
                    tc = cc(tr.box)
                    got = any(
                        (not r.get("cls_skipped")) and bool(r.get("cls_tile"))
                        and math.hypot(cc(r["box"])[0] - tc[0], cc(r["box"])[1] - tc[1]) <= 25.0
                        for r in rows
                    )
                    if got:
                        recheck_got_cls += 1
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
            view_frames.append((t, view))
            new_fixes = [dict(x) for x in mem.fixes[n_fix:]]
            n_fix = len(mem.fixes)
            all_fixes.extend(new_fixes)
            frames.append({
                "t": t, "view": view,
                "tracks": {int(tr.track_id): F.track_snapshot(tr) for tr in all_tr},
                "raw_dets": rows,
            })
    finally:
        C.StaleReplaceState.observe = orig_s_obs
    r8_fixes = [f for f in all_fixes if f.get("reason") == "R8连续高置信分类冲突替换"]
    label_fixes = [f for f in all_fixes if "刷新锁错牌名" in str(f.get("reason") or "")]
    return {
        "view_frames": view_frames, "frames": frames, "r8_fixes": r8_fixes,
        "label_fixes_n": len(label_fixes), "r_reasons": dict(r_reasons),
        "recheck": {
            "budget_total": recheck_tot,
            "conflict_target_share": round(recheck_targeted / recheck_tot, 4) if recheck_tot else None,
            "got_cls_rate": round(recheck_got_cls / recheck_tot, 4) if recheck_tot else None,
        },
    }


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


def stale_stats(frames):
    snaps = L.gt_snapshots()
    cases = []
    for tg, glist in sorted(snaps.items()):
        if not (SEG[0] - 0.45 <= tg <= SEG[1] + 0.45):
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
            tc = F.cc(vr["box"])
            own_dets = [d for d in fr["raw_dets"] if math.hypot(F.cc(d["box"])[0] - tc[0], F.cc(d["box"])[1] - tc[1]) <= 25.0]
            own_det = max(own_dets, key=lambda d: max(float(d.get("cls_conf") or 0), float(d.get("conf") or 0))) if own_dets else None
            gt_dets = [d for d in fr["raw_dets"]
                       if math.hypot(F.cc(d["box"])[0] - gc[0], F.cc(d["box"])[1] - gc[1]) <= 45.0
                       and (d.get("tile") == gt_tile or d.get("cls_tile") == gt_tile)]
            gt_det = max(gt_dets, key=lambda d: max(float(d.get("cls_conf") or 0), float(d.get("conf") or 0))) if gt_dets else None
            st = fr["tracks"].get(int(vr["track_id"])) if vr.get("track_id") is not None else None
            b = F.classify(st, own_det, gt_det, gt_tile)
            cases.append({"gt": gt_tile, "label": vr["tile"], "bucket": b})
    stale = [c for c in cases if "错位" not in c["bucket"] and "均无正确证据" not in c["bucket"]]
    return len(stale), len(cases)


def main():
    os.environ.pop("MAHJONG_WHITE_FIX", None)
    result = {"white_fix_default": _white_fix_enabled(), "caches": {}}
    with safe_lock("ML_r10_offline", 1800):
        print("[safe_lock] acquired", flush=True)
        for name, cache in CACHES.items():
            runs = {}
            for key, sv, rv in COMBOS:
                os.environ["MAHJONG_RECHECK_CONFLICT"] = sv
                os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = rv
                r = replay(cache)
                m = L.eval_frames(r["view_frames"], SEG)
                pairs = pick_pairs(r["view_frames"])
                st_n, wrong_n = stale_stats(r["frames"])
                ch = m["churn"]
                runs[key] = {
                    "P": m["precision"], "R": m["recall"], "Top1": m["top1"],
                    "correct": m["correct"], "pred_rows": m["pred_rows"], "gt_rows": m["gt_rows"],
                    "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
                    "stale_cases": st_n, "wrong_label_cases": wrong_n,
                    "r8_replaces_n": len(r["r8_fixes"]), "r8_replaces": r["r8_fixes"],
                    "label_fixes_n": r["label_fixes_n"], "r_reasons": r["r_reasons"],
                    "recheck": r["recheck"], "_pairs": pairs,
                }
                print(f"[{name}/{key}] P={m['precision']} R={m['recall']} Top1={m['top1']} "
                      f"churn={[ch['removed_events'], ch['renamed_at_pos_events'], ch['order_inversions']]} "
                      f"stale={st_n} r8_rep={len(r['r8_fixes'])} label_fixes={r['label_fixes_n']} recheck={r['recheck']}", flush=True)
            base_pairs = runs["off_r8off"]["_pairs"]
            off_r8_pairs = runs["off_r8on"]["_pairs"]
            for key in runs:
                fx, br = fb(base_pairs, runs[key]["_pairs"])
                runs[key]["fixed_vs_base"] = fx
                runs[key]["broken_vs_base"] = br
                runs[key]["fixed_vs_r8on_off"] = fb(off_r8_pairs, runs[key]["_pairs"])[0] if key == "on_r8on" else None
                runs[key]["broken_vs_r8on_off"] = fb(off_r8_pairs, runs[key]["_pairs"])[1] if key == "on_r8on" else None
                runs[key].pop("_pairs")
            result["caches"][name] = runs
    (OUT / "ml_r10_offline_ab.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ml_r10_offline_ab.json", flush=True)


if __name__ == "__main__":
    main()
