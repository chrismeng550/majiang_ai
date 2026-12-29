# -*- coding: utf-8 -*-
"""ML R12 离线双口径 A/B：陈旧错名行释放 + 新检测替换（mahjong/ml_r12_stale_release_cand.py）。

- 基线族沿用 ML R7/R8/R11 脚手架（eval_dynamic_ab.make_memory + strong_refresh + 45px 口径），
  但缓存按本轮任务书：dense=cache_dyn_40_100_s3.pkl，sparse=cache_dyn_40_100.pkl。
- 红线：绝不读 cache_dyn_280_320（HOLDOUT 守卫）；零 ONNX/视频/1x；只写本目录 JSON。
- 指标：
  * L.eval_frames（raw 视图 40-100 主判 + prod 视图）P/R/Top1/churn[removed,renamed,order_inv]
  * COORD.compare_arms(off vs arm) raw_gt/dedup_gt m45 双口径（共同快照配对）
  * 直接指标：双身份对数（同帧同槽异名，中心距 ≤0.55 牌宽）、fixed/broken（R11 帧对齐法）、
    框级掉出-重入（≤30px, K≤3 帧, 自写计数器）、错位案例数（R8 桶轻量复刻）
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("D:/ai/majiang_ai")
OUT = ROOT / "outputs/handoff_1229/ML"
for p in (str(ROOT), str(ROOT / "outputs/pkg_live"), str(ROOT / "outputs/handoff_1226"),
          str(ROOT / "outputs/handoff_1226/ML_r8"), str(ROOT / "outputs/mainline_1228")):
    sys.path.insert(0, p)

HOLDOUT = "280_320"
import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import ml_r8_forensics as F  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402
from safe_lock import safe_lock  # noqa: E402
from mahjong.ml_r12_stale_release_cand import install_ml_r12_release  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows,
)
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fix_enabled, _white_fixture_reject  # noqa: E402

CACHES = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_40_100.pkl"}
ARMS = {
    "off": None,
    "on": {},                                          # 收紧后默认（strong_internal_only=True）
    "on_loose": {"strong_internal_only": False},       # 宽松对照（已知稠密误杀，留档）
    "on_nohand": {"handover_seq": False},
}


def _cc(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _tw(a, b):
    return max(1.0, min(abs(a[2] - a[0]), abs(b[2] - b[0])))


def dual_identity_count(rows):
    """同帧双身份对：两行中心距 ≤0.55 张牌宽 且 牌名不同（通用几何量，不用 IoU）。"""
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
    """框级掉出-重入：位置簇消失 1..k_max 帧后在同位置重现，计 1 次；>k_max 计永久消失。"""
    open_clusters = []   # {box, miss}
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


def replay(cache_name, arm_cfg):
    path = ROOT / "outputs/pkg_live" / cache_name
    assert HOLDOUT not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads(path.read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    stats = None
    if arm_cfg is not None:
        stats = install_ml_r12_release(mem, enabled=True, config=arm_cfg)
    raw_frames, prod_frames, frames = [], [], []
    dual = 0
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
        frames.append({"t": t, "view": [
            {"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
            for r in h1 if r.get("tile") and str(r.get("tile")) != "?" and not r.get("meld")
            and not r.get("claimed") and not r.get("predeal")
        ], "tracks": {int(tr.track_id): F.track_snapshot(tr) for tr in all_tr}, "raw_dets": rows})
    return {"raw": raw_frames, "prod": prod_frames, "frames": frames, "dual": dual,
            "stats": stats}


def mets(frames_v, seg=(40, 100)):
    m = L.eval_frames(frames_v, seg)
    ch = m["churn"]
    return {"P": m["precision"], "R": m["recall"], "Top1": m["top1"], "correct": m["correct"],
            "gt": m["gt_rows"], "pred": m["pred_rows"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]]}


def pick_pairs(view_frames, seg):
    """按 GT 实例（快照序号+实例下标）对齐 pred：对两臂行集变化鲁棒（不像出现顺序键会错位）。"""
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
    fixed_list = []
    broken_list = []
    for k, (g, b) in base_map.items():
        g2, c = cand_map.get(k, (g, None))
        if c is None:
            if b == g:
                br += 1
                broken_list.append({"key": k, "gt": g, "off": b, "on": None})
            continue
        if b != g and c == g:
            fx += 1
            fixed_list.append({"key": k, "gt": g, "off": b, "on": c})
        elif b == g and c != g:
            br += 1
            broken_list.append({"key": k, "gt": g, "off": b, "on": c})
    return fx, br, fixed_list[:12], broken_list[:12]


def pair_map(pairs):
    return dict(pairs)


def main():
    os.environ.pop("MAHJONG_WHITE_FIX", None)
    os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = "0"
    os.environ["MAHJONG_RECHECK_CONFLICT"] = "0"
    result = {"white_fix_default": _white_fix_enabled(), "caches": {}}
    with safe_lock("ML_r12_offline", 3600):
        print("[safe_lock] acquired", flush=True)
        for name, cache in CACHES.items():
            runs = {}
            for arm, cfg in ARMS.items():
                r = replay(cache, cfg)
                mr = mets(r["raw"])
                mp = mets(r["prod"])
                re_cnt, perm_cnt = reentry_count(r["raw"])
                ca = CE.compare_arms(runs["off"]["_raw"], r["raw"], seg=(40, 100)) if "off" in runs else None
                runs[arm] = {
                    "raw_40_100": mr, "prod_40_100": mp,
                    "dual_identity_pairs": r["dual"],
                    "reentry": re_cnt, "permanent_gone": perm_cnt,
                    "released_total": (r["stats"] or {}).get("released_total", 0),
                    "handovers_row": (r["stats"] or {}).get("handovers_row", 0),
                    "handovers_det": (r["stats"] or {}).get("handovers_det", 0),
                    "errors": (r["stats"] or {}).get("errors", 0),
                    "released_events": ((r["stats"] or {}).get("released_events") or [])[:40],
                    "paired_vs_off": (ca or {}).get("paired"),
                    "paired_n_common": (ca or {}).get("n_common_snaps"),
                    "_raw": r["raw"],
                }
                print(f"[{name}/{arm}] RAW P={mr['P']} R={mr['R']} Top1={mr['Top1']} churn={mr['churn']} "
                      f"dual={r['dual']} re={re_cnt} perm={perm_cnt} rel={(r['stats'] or {}).get('released_total', 0)}",
                      flush=True)
            base_map = pick_pairs(runs["off"]["_raw"], (40, 100))
            for arm in runs:
                m = pick_pairs(runs[arm]["_raw"], (40, 100))
                fx, br, flist, blist = fb(base_map, m)
                runs[arm]["fixed_broken_raw"] = [fx, br]
                runs[arm]["fixed_list"] = flist
                runs[arm]["broken_list"] = blist
                runs[arm].pop("_raw")
            result["caches"][name] = runs
    (OUT / "ml_r12_offline_ab.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved ml_r12_offline_ab.json", flush=True)


if __name__ == "__main__":
    main()
