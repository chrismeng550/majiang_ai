# -*- coding: utf-8 -*-
"""ML R14 离线验证：reid 票池时间卫生叠在 R12（生产现状）上，RAW/PROD 双视图 A/B（纯 pkl）。

臂（全部严格锁 + MAHJONG_WHITE_FIX=1）：
  off            生产现状无 R12（参考）
  r12            R12 开、reid_evidence_enabled=True —— 基线臂（主线要接的现状）
  r12_r14_T3/5/8 R12 + reid 票池卫生（T_s=3/5/8）—— 候选臂
门禁（候选 vs 基线 r12）：稠密 PROD 不得变差；稀疏 P/Top1 必须转正。
接线顺序：严格锁 → install_ml_r14（内层重写票池）→ install_ml_r12（外层读干净票池）。
红线：绝不读 cache_dyn_280_320；零 ONNX/视频/1x/LiveServer；输入=生产 _observe 可见行；safe_lock("ml_r14_eval")。
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1226"),
          str(ROOT / "outputs" / "mainline_1228")):
    if p not in sys.path:
        sys.path.insert(0, p)

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402
import safe_lock as SL  # noqa: E402
from mahjong.ml_r12_stale_release_cand import DEFAULT_CONFIG as R12_DEFAULT, install_ml_r12_release  # noqa: E402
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
OUT = Path(__file__).resolve().parent
CACHES = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_40_100.pkl"}
SEG = (40.0, 100.0)
TS = [3.0, 5.0, 8.0]


def _cc(b):
    return (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5


def dual_count(rows):
    n = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            ta, tb = str(a.get("tile") or ""), str(b.get("tile") or "")
            if not ta or not tb or ta == tb or ta == "?" or tb == "?":
                continue
            try:
                d = math.dist(_cc(a["box"]), _cc(b["box"]))
                tw = max(1.0, min(abs(a["box"][2] - a["box"][0]), abs(b["box"][2] - b["box"][0])))
            except (KeyError, TypeError, ValueError):
                continue
            if d <= 0.55 * tw:
                n += 1
    return n


def replay(cache_name, arm):
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads((PKG / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    apply_strict_lock_policy(mem)
    hstats = None
    if arm != "off":
        if isinstance(arm, tuple) and arm[0] == "r14":
            hstats = install_ml_r14_reid_pool_hygiene(mem, enabled=True, config={"reid_window_s": float(arm[1])})
        install_ml_r12_release(mem, enabled=True, config=dict(R12_DEFAULT))
    raw_frames, prod_frames = [], []
    dual = 0
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        rows, _ = _white_fixture_reject(rows)     # 强制 white_fix（三方基线差 4pp 全在此门）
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
                for r in rs if not r.get("meld") and not r.get("claimed") and not r.get("predeal")])
        raw_frames.append((t, pack(h1)))
        prod_frames.append((t, pack(mz)))
        dual += dual_count(pack(h1))
    return {"raw": raw_frames, "prod": prod_frames, "dual": dual, "stats": hstats}


def mets(frames_v):
    m = L.eval_frames(frames_v, SEG)
    ch = m["churn"]
    return {"P": m["precision"], "R": m["recall"], "Top1": m["top1"], "correct": m["correct"],
            "gt": m["gt_rows"], "pred": m["pred_rows"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]]}


def pick_pairs(view):
    snaps = L.gt_snapshots()
    out = {}
    for tg, glist in sorted(snaps.items()):
        if not (SEG[0] - L.TOL_S <= tg <= SEG[1] + L.TOL_S) or not view:
            continue
        ft, rows = min(view, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        assign, used = {}, set()
        for p in rows:
            px, py = _cc(p["box"])
            bj, bd = None, 45.0
            for j, g in enumerate(glist):
                if j in used:
                    continue
                d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
                if d <= bd:
                    bd, bj = d, j
            if bj is not None:
                used.add(bj)
                assign[bj] = str(p["tile"])
        for j, g in enumerate(glist):
            out[(round(tg, 3), j)] = (str(g["tile"]), assign.get(j))
    return out


def fb(base, cand):
    fx = br = 0
    for k, (g, b) in base.items():
        c = cand.get(k, (g, None))[1]
        if c is None:
            if b == g:
                br += 1
            continue
        if b != g and c == g:
            fx += 1
        elif b == g and c != g:
            br += 1
    return [fx, br]


def paired(a, b):
    comp = CE.compare_arms(a, b, seg=SEG)
    d = comp["paired"]["dedup_gt"]["m45"]["delta"]
    dr = comp["paired"]["raw_gt"]["m45"]["delta"]
    return {"n": comp["n_common_snaps"], "dedup": [d["dP_pp"], d["dR_pp"], d["dTop1_pp"]],
            "raw": [dr["dP_pp"], dr["dR_pp"], dr["dTop1_pp"]]}


def run_cache(name, cache):
    arms = ["off", "r12"] + [("r14", t) for t in TS]
    reps = {str(a) if not isinstance(a, tuple) else f"r14_T{a[1]}": replay(cache, a) for a in arms}
    out = {}
    r12_raw_map = pick_pairs(reps["r12"]["raw"])
    r12_prod_map = pick_pairs(reps["r12"]["prod"])
    for label, r in reps.items():
        mr, mp = mets(r["raw"]), mets(r["prod"])
        entry = {"raw": mr, "prod": mp, "dual": r["dual"],
                 "released": (r["stats"] or {}).get("released_total", 0) if label != "off" else 0,
                 "r14_pruned_tracks": (r["stats"] or {}).get("pruned_tracks", 0),
                 "r14_cleared_jump": (r["stats"] or {}).get("cleared_on_jump", 0),
                 "r14_pruned_weight": round((r["stats"] or {}).get("pruned_weight", 0.0), 2),
                 "errors": (r["stats"] or {}).get("errors", 0)}
        if label not in ("off", "r12"):
            entry["paired_vs_r12_raw"] = paired(reps["r12"]["raw"], r["raw"])
            entry["paired_vs_r12_prod"] = paired(reps["r12"]["prod"], r["prod"])
            entry["fb_vs_r12_raw"] = fb(r12_raw_map, pick_pairs(r["raw"]))
            entry["fb_vs_r12_prod"] = fb(r12_prod_map, pick_pairs(r["prod"]))
        out[label] = entry
        print(f"[{name}/{label}] RAW P={mr['P']} R={mr['R']} T1={mr['Top1']} churn={mr['churn']} | "
              f"PROD P={mp['P']} R={mp['R']} T1={mp['Top1']} churn={mp['churn']} dual={r['dual']} "
              f"rel={entry['released']} prune={entry['r14_pruned_tracks']} jump_clear={entry['r14_cleared_jump']}"
              + (f" vsR12PROD={entry.get('paired_vs_r12_prod',{}).get('dedup')}" if label not in ('off','r12') else ""),
              flush=True)
    return out


def main():
    os.environ["MAHJONG_WHITE_FIX"] = "1"
    result = {"seg": list(SEG), "T_s": TS, "config": "strict_lock+white_fix+R12(reid on)", "caches": {}}
    with SL.safe_lock("ml_r14_eval", 3600):
        print("[safe_lock] acquired ml_r14_eval", flush=True)
        for name, cache in CACHES.items():
            result["caches"][name] = run_cache(name, cache)
    (OUT / "ml_r14_offline.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved ml_r14_offline.json", flush=True)


if __name__ == "__main__":
    main()
