# -*- coding: utf-8 -*-
"""ML R13 离线验证：R12 收紧默认 + reid 证据卫生，RAW/PROD 双视图 A/B（纯 pkl）。

臂：
  off            纯生产基线（无 R12）
  r12            install_ml_r12_release（收紧默认）——对照 ML 报告
  r13_hy_off     install_ml_r13_hygiene(hygiene_enabled=False) —— 必须与 r12 逐位一致（自检）
  r13_H_T        install_ml_r13_hygiene(hygiene_enabled=True, long_row_hits=H, reid_fresh_s=T)

必须同时报 RAW 视图（history_rows+drop_stale8）与 PROD 视图（dead+hand+fp+meldzone 全链）的
P/R/Top1/churn——主线发现 R12 稀疏段 PROD P/T1 微降，本脚本回答卫生层能否转正。
红线：绝不读 cache_dyn_280_320；零 ONNX/视频/1x/LiveServer；safe_lock 自动释放。
"""
from __future__ import annotations

import json
import math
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
from mahjong.ml_r12_stale_release_cand import install_ml_r12_release  # noqa: E402
from mahjong.ml_r13_evidence_hygiene_cand import install_ml_r13_hygiene  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows,
)
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

PKG = ROOT / "outputs" / "pkg_live"
OUT = Path(__file__).resolve().parent
CACHES = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_40_100.pkl"}
SEG = (40.0, 100.0)
# (H, T_s)：H=999 关长行保护只留新鲜度；T_s=0 关新鲜度只留长行保护
GRIDS = [(20, 6.0), (30, 6.0), (36, 6.0), (20, 4.0), (20, 8.0), (999, 6.0), (20, 0.0)]


def _cc(box):
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


def dual_identity_count(rows):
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


def reentry_count(frames, *, assoc_px=30.0, k_max=3):
    open_clusters, reentry, permanent = [], 0, 0
    for _, rows in frames:
        pts = [(list(r["box"]), r) for r in rows]
        matched = set()
        for cl in open_clusters:
            best, bd = None, assoc_px
            for pi, (bx, _r) in enumerate(pts):
                if pi in matched:
                    continue
                if math.dist(_cc(cl["box"]), _cc(bx)) <= bd:
                    bd, best = math.dist(_cc(cl["box"]), _cc(bx)), pi
            if best is None:
                cl["miss"] += 1
                if cl["miss"] > k_max:
                    permanent += 1
            else:
                matched.add(best)
                if cl["miss"] >= 1:
                    reentry += 1
                cl["miss"] = 0
                cl["box"] = pts[best][0]
        open_clusters = [cl for cl in open_clusters if cl["miss"] <= k_max]
        for pi, (bx, _r) in enumerate(pts):
            if pi not in matched:
                open_clusters.append({"box": bx, "miss": 0})
    return reentry, permanent


def replay(cache_name, arm):
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads((PKG / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    hstats = None
    if arm == "r12":
        hstats = install_ml_r12_release(mem, enabled=True, config={})
    elif isinstance(arm, tuple) and arm[0] == "r13":
        H, T = arm[1], arm[2]
        hstats = install_ml_r13_hygiene(mem, r12_enabled=True, hygiene_enabled=(T != -1),
                                        config={"long_row_hits": H, "reid_fresh_s": (T if T > 0 else 0.0),
                                                "hygiene_enabled": T != -1},
                                        r12_config={})
        # arm ("r13","off") 用 T=-1 表示 hygiene_enabled=False（自检逐位一致）
    raw_frames, prod_frames = [], []
    dual = 0
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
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
        dual += dual_identity_count(pack(h1))
    return {"raw": raw_frames, "prod": prod_frames, "dual": dual, "stats": hstats}


def mets(frames_v):
    m = L.eval_frames(frames_v, SEG)
    ch = m["churn"]
    return {"P": m["precision"], "R": m["recall"], "Top1": m["top1"], "correct": m["correct"],
            "gt": m["gt_rows"], "pred": m["pred_rows"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]]}


def pick_pairs(view_frames):
    snaps = L.gt_snapshots()
    out = {}
    for tg, glist in sorted(snaps.items()):
        if not (SEG[0] - L.TOL_S <= tg <= SEG[1] + L.TOL_S) or not view_frames:
            continue
        ft, rows = min(view_frames, key=lambda x: abs(x[0] - tg))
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


def fb(base_map, cand_map):
    fx = br = 0
    for k, (g, b) in base_map.items():
        g2, c = cand_map.get(k, (g, None))
        if c is None:
            if b == g:
                br += 1
            continue
        if b != g and c == g:
            fx += 1
        elif b == g and c != g:
            br += 1
    return [fx, br]


def paired_vs(a_frames, b_frames):
    comp = CE.compare_arms(a_frames, b_frames, seg=SEG)
    d = comp["paired"]["dedup_gt"]["m45"]["delta"]
    dr = comp["paired"]["raw_gt"]["m45"]["delta"]
    return {"n_common": comp["n_common_snaps"], "dedup": [d["dP_pp"], d["dR_pp"], d["dTop1_pp"]],
            "raw": [dr["dP_pp"], dr["dR_pp"], dr["dTop1_pp"]]}


def run_cache(name, cache):
    arms = {}
    reps = {}
    plan = [("off", "off"), ("r12", "r12"), ("r13_hy_off", ("r13", 20, -1))]
    for H, T in GRIDS:
        plan.append((f"r13_H{H}_T{T}", ("r13", H, T)))
    for label, arm in plan:
        reps[label] = replay(cache, arm)
    off_raw_map = pick_pairs(reps["off"]["raw"])
    off_prod_map = pick_pairs(reps["off"]["prod"])
    for label, r in reps.items():
        mr, mp = mets(r["raw"]), mets(r["prod"])
        re_r, perm_r = reentry_count(r["raw"])
        st = r["stats"] or {}
        entry = {
            "raw": mr, "prod": mp, "dual": r["dual"], "reentry_raw": re_r, "permanent_raw": perm_r,
            "released": st.get("released_total", 0), "errors": st.get("errors", 0),
            "hygiene_vetoes": st.get("hygiene_vetoes", 0),
            "hygiene_signal": st.get("hygiene_signal", {}),
            "fixed_broken_raw": fb(off_raw_map, pick_pairs(r["raw"])),
            "fixed_broken_prod": fb(off_prod_map, pick_pairs(r["prod"])),
        }
        if label != "off":
            entry["paired_vs_off_raw"] = paired_vs(reps["off"]["raw"], r["raw"])
            entry["paired_vs_off_prod"] = paired_vs(reps["off"]["prod"], r["prod"])
        if label not in ("off", "r12"):
            entry["paired_vs_r12_prod"] = paired_vs(reps["r12"]["prod"], r["prod"])
        arms[label] = entry
        print(f"[{name}/{label}] RAW P={mr['P']} R={mr['R']} T1={mr['Top1']} churn={mr['churn']} | "
              f"PROD P={mp['P']} R={mp['R']} T1={mp['Top1']} churn={mp['churn']} | "
              f"rel={entry['released']} veto={entry['hygiene_vetoes']} dual={entry['dual']} "
              f"fbR={entry['fixed_broken_raw']} fbP={entry['fixed_broken_prod']}", flush=True)
    # 自检：r13_hy_off 必须与 r12 逐位一致
    same = (arms["r13_hy_off"]["raw"] == arms["r12"]["raw"] and arms["r13_hy_off"]["prod"] == arms["r12"]["prod"]
            and arms["r13_hy_off"]["dual"] == arms["r12"]["dual"])
    arms["_selfcheck_r13hy_off_equals_r12"] = bool(same)
    print(f"[{name}] SELF-CHECK r13_hy_off == r12: {same}", flush=True)
    return arms


def main():
    result = {"seg": list(SEG), "grids_H_T": GRIDS, "caches": {}}
    with SL.safe_lock("ml_r13_offline", 3600):
        print("[safe_lock] acquired ml_r13_offline", flush=True)
        for name, cache in CACHES.items():
            result["caches"][name] = run_cache(name, cache)
    (OUT / "ml_r13_offline.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved ml_r13_offline.json", flush=True)


if __name__ == "__main__":
    main()
