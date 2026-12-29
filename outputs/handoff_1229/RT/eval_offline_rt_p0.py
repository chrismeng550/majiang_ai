# -*- coding: utf-8 -*-
"""RT P0 离线五臂 A/B：死牌身份修复（MAHJONG_DEAD_TILE_REBIND / MAHJONG_RELEASE_TO_GONE）。

- 脚手架抄 outputs/handoff_1229/ML/eval_offline_ml_r12.py：make_memory + pick_recheck_ids/
  locked_boxes + _strip_cls 还原（评测输入 = 生产 _observe 实际拿到的行，不偷看未剥离分类行）。
- 完整生产视图：history_rows -> _drop_stale_occluded_history(8) -> filter_dead_history_rows
  -> _filter_hand_band_history -> apply_fp_filter -> _exclude_meldzone_ledger_rows。
- 五臂：baseline（双开关关）/ dead_rebind / release_to_gone / both / both+r12（与 ML R12 同开）。
  每臂每缓存跑 2 轮，取两轮并列报告（确定性脚本预期逐位一致，验证稳定性）。
- 双口径：RAW（h1）与 PROD（全链）P/R/Top1/churn；COOR D paired raw_gt/dedup_gt m45。
- 直接指标（优先于 P/R）：双身份对、同 track_id 改名、掉出-重入、spawned_new_track、
  taken_by_other_track、release_to_gone / revive 事件数、fixed/broken。
- 红线：只读 dense cache_dyn_40_100_s3.pkl 与 sparse cache_dyn_40_100.pkl；
  HOLDOUT 280_320 守卫；零 ONNX/视频/1x。
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from pathlib import Path

ROOT = Path("D:/ai/majiang_ai")
OUT = ROOT / "outputs/handoff_1229/RT"
for p in (str(ROOT), str(ROOT / "outputs/pkg_live"), str(ROOT / "outputs/handoff_1226"),
          str(ROOT / "outputs/handoff_1226/ML_r8"), str(ROOT / "outputs/mainline_1228")):
    sys.path.insert(0, p)

HOLDOUT = "280_320"
import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import ml_r8_forensics as F  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402
from safe_lock import safe_lock  # noqa: E402
from mahjong.locked_label_audit import install_displaced_track_release  # noqa: E402
from mahjong.ml_r12_stale_release_cand import install_ml_r12_release  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows,
)
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fix_enabled, _white_fixture_reject  # noqa: E402

CACHES = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_40_100.pkl"}
ARMS = ["baseline", "dead_rebind", "release_to_gone", "both", "both_r12"]
ROUNDS = 2
REL_CFG = {"release_px": 60.0, "streak_required": 3, "only_nonfast": True}  # cpu_river_fast_rel 预设口径


def _cc(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _tw(a, b):
    return max(1.0, min(abs(a[2] - a[0]), abs(b[2] - b[0])))


def dual_identity_count(rows):
    n = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            ta, tb = str(a.get("tile") or ""), str(b.get("tile") or "")
            if not ta or not tb or ta == tb or ta == "?" or tb == "?":
                continue
            try:
                d = math.hypot(*[x - y for x, y in zip(_cc(a["box"]), _cc(b["box"]))])
            except (KeyError, TypeError, ValueError):
                continue
            if d <= 0.55 * _tw(a["box"], b["box"]):
                n += 1
    return n


def reentry_count(frames, *, assoc_px=30.0, k_max=3):
    open_clusters = []
    reentry = permanent = 0
    for _, rows in frames:
        pts = [(list(r["box"]), r) for r in rows]
        matched = set()
        for cl in open_clusters:
            best, bd = None, assoc_px
            for pi, (bx, _r) in enumerate(pts):
                if pi in matched:
                    continue
                d = math.hypot(*[x - y for x, y in zip(_cc(cl["box"]), _cc(bx))])
                if d <= bd:
                    best, bd = pi, d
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
    path = ROOT / "outputs/pkg_live" / cache_name
    assert HOLDOUT not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads(path.read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
        dead_tile_rebind=(arm in ("dead_rebind", "both", "both_r12")),
    )
    rel_stats = None
    if arm in ("release_to_gone", "both", "both_r12"):
        rel_stats = install_displaced_track_release(
            mem, enabled=True, config=dict(REL_CFG),
            release_to_gone=(arm in ("both", "both_r12")),
        )
    r12_stats = None
    if arm == "both_r12":
        r12_stats = install_ml_r12_release(mem, enabled=True, config={})
    raw_frames, prod_frames = [], []
    dual = 0
    label_by_tid = {}          # track_id -> 最近看到的 label（同 track_id 改名计数）
    relabels = 0
    spawned = taken = 0       # 死亡后在同位置新建 / 被其它轨迹接管（近似口径，见下）
    prev_ids = set()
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
        dual += dual_identity_count(pack(h1))
        # 直接指标：同 track_id 改名 / 新生身份
        cur_ids = set()
        for tr in all_tr:
            cur_ids.add(tr.track_id)
            prev_lbl = label_by_tid.get(tr.track_id)
            if prev_lbl is not None and tr.label and tr.label != prev_lbl:
                relabels += 1
            if tr.label:
                label_by_tid[tr.track_id] = tr.label
        spawned += len(cur_ids - prev_ids)
        prev_ids = cur_ids
    return {
        "raw": raw_frames, "prod": prod_frames, "dual": dual,
        "relabels": relabels, "spawned_new_track": spawned,
        "released_total": (rel_stats or {}).get("released_total", 0),
        "r12_released_total": (r12_stats or {}).get("released_total", 0),
        "revivals": len(mem.revivals),
    }


def mets(frames_v, seg=(40, 100)):
    m = L.eval_frames(frames_v, seg)
    ch = m["churn"]
    return {"P": m["precision"], "R": m["recall"], "Top1": m["top1"], "correct": m["correct"],
            "gt": m["gt_rows"], "pred": m["pred_rows"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]]}


def pick_pairs(view_frames, seg):
    snaps = L.gt_snapshots()
    out = {}
    for tg, glist in sorted(snaps.items()):
        if not (seg[0] - L.TOL_S <= tg <= seg[1] + L.TOL_S):
            continue
        ft, rows = min(view_frames, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        assign = {}
        used = set()
        for p in rows:
            px, py = _cc(p["box"])
            bj, bd = None, 45.0
            for j, g in enumerate(glist):
                if j in used:
                    continue
                d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
                if d <= bd:
                    bj, bd = j, d
            if bj is not None:
                used.add(bj)
                assign[bj] = str(p["tile"])
        for j, g in enumerate(glist):
            out[(round(tg, 3), j)] = (str(g["tile"]), assign.get(j))
    return out


def fb(base_map, cand_map):
    fx = br = 0
    fl, bl = [], []
    for k, (g, b) in base_map.items():
        g2, c = cand_map.get(k, (g, None))
        if c is None:
            if b == g:
                br += 1
                bl.append({"key": k, "gt": g, "off": b, "on": None})
            continue
        if b != g and c == g:
            fx += 1
            fl.append({"key": k, "gt": g, "off": b, "on": c})
        elif b == g and c != g:
            br += 1
            bl.append({"key": k, "gt": g, "off": b, "on": c})
    return fx, br, fl[:12], bl[:12]


def main():
    os.environ.pop("MAHJONG_WHITE_FIX", None)
    os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = "0"
    os.environ["MAHJONG_RECHECK_CONFLICT"] = "0"
    os.environ["MAHJONG_DEAD_TILE_REBIND"] = "0"
    os.environ["MAHJONG_RELEASE_TO_GONE"] = "0"
    result = {"white_fix_default": _white_fix_enabled(), "caches": {}}
    with safe_lock("RT_p0_offline", 7200):
        print("[safe_lock] acquired", flush=True)
        for name, cache in CACHES.items():
            runs = {}
            for arm in ARMS:
                rounds = []
                for rnd in range(ROUNDS):
                    r = replay(cache, arm)
                    mr, mp = mets(r["raw"]), mets(r["prod"])
                    re_cnt, perm_cnt = reentry_count(r["raw"])
                    rec = {
                        "raw_40_100": mr, "prod_40_100": mp,
                        "dual_identity_pairs": r["dual"],
                        "reentry": re_cnt, "permanent_gone": perm_cnt,
                        "relabels_same_track": r["relabels"],
                        "spawned_new_track": r["spawned_new_track"],
                        "released_total": r["released_total"],
                        "r12_released_total": r["r12_released_total"],
                        "revivals": r["revivals"],
                        "_raw": r["raw"], "_prod": r["prod"],
                    }
                    rounds.append(rec)
                    print(f"[{name}/{arm}/r{rnd}] RAW P={mr['P']} R={mr['R']} Top1={mr['Top1']} "
                          f"churn={mr['churn']} dual={r['dual']} re={re_cnt} perm={perm_cnt} "
                          f"relabel={r['relabels']} spawn={r['spawned_new_track']} "
                          f"rel={r['released_total']} r12={r['r12_released_total']} rev={r['revivals']}",
                          flush=True)
                runs[arm] = rounds
            # paired vs baseline（第一轮）+ fixed/broken（RAW 视图）
            base_raw = runs["baseline"][0]["_raw"]
            base_map = pick_pairs(base_raw, (40, 100))
            for arm in ARMS:
                for rnd, rec in enumerate(runs[arm]):
                    if arm != "baseline":
                        ca = CE.compare_arms(base_raw, rec["_raw"], seg=(40, 100))
                        rec["paired_vs_baseline_raw"] = ca["paired"]
                        rec["paired_n_common"] = ca["n_common_snaps"]
                    m = pick_pairs(rec["_raw"], (40, 100))
                    fx, br, fl, bl = fb(base_map, m)
                    rec["fixed_broken_raw"] = [fx, br]
                    rec["fixed_list"] = fl
                    rec["broken_list"] = bl
                    rec.pop("_raw")
                    rec.pop("_prod")
            result["caches"][name] = runs
    (OUT / "rt_p0_offline_ab.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved rt_p0_offline_ab.json", flush=True)


if __name__ == "__main__":
    main()
