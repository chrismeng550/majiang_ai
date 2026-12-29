# -*- coding: utf-8 -*-
"""ML R13 取证：reid/votes/refresh 三族反证的触发·正确率·票跨度·误放行 hits 分布（纯 pkl）。

不改生产、不接卫生层——只跑 R12 收紧默认，逐条释放决策在**应用前**记录：
  family / t / tid / hits / GT 判定(正确=误放 / 错误=正当 / 无GT) / reid 反证时间跨度。
红线：绝不读 cache_dyn_280_320；零 ONNX/视频/1x/LiveServer；safe_lock 自动释放。
评测输入 = 生产 _observe 真实可见的 history_rows() + 进入 update 的检测行（不偷看未剥离原始行）。
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1226"),
          str(ROOT / "outputs" / "mainline_1228")):
    if p not in sys.path:
        sys.path.insert(0, p)

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import safe_lock as SL  # noqa: E402
from mahjong.ml_r12_stale_release_cand import (  # noqa: E402
    DEFAULT_CONFIG as R12_DEFAULT, apply_decisions, ml_r12_plan, new_state as r12_new_state,
)
from mahjong.ml_r13_evidence_hygiene_cand import HYGIENE_CONFIG, new_hygiene_state, observe_frame  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

CACHES = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_100_145_s03.pkl"}  # placeholder, fixed below
CACHES = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_40_100.pkl"}
PKG = ROOT / "outputs" / "pkg_live"
OUT = Path(__file__).resolve().parent
FAMS = ("reid_disagree", "votes_disagree", "refresh_disagree", "conflict_flag", "det_streak")


def _cc(box):
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


def _gt_check(snaps, t, box, old_tile, tol=0.45, px=45.0):
    if not snaps:
        return "no_gt", None
    tg = min(snaps.keys(), key=lambda x: abs(x - t))
    if abs(tg - t) > tol:
        return "no_gt", None
    cx, cy = _cc(box)
    best, bd = None, px
    for g in snaps[tg]:
        d = math.hypot(cx - float(g["cx"]), cy - float(g["cy"]))
        if d <= bd:
            bd, best = d, g
    if best is None:
        return "no_gt", None
    return ("correct" if str(best["tile"]) == str(old_tile) else "wrong"), str(best["tile"])


def audit(cache_name):
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads((PKG / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    snaps = L.gt_snapshots()
    r12_cfg = dict(R12_DEFAULT)
    r12_state = r12_new_state()
    hy_state = new_hygiene_state()
    hcfg = dict(HYGIENE_CONFIG)
    hcfg.setdefault("reid_disagree_share", r12_cfg["reid_disagree_share"])
    stats = {"released_total": 0, "handovers_row": 0, "handovers_det": 0, "released_events": [], "errors": 0}

    fam_trigger = Counter()
    fam_correct = {f: Counter() for f in FAMS}
    fam_reid_only = {"reid_only": 0, "reid_with_corrob": 0}
    reid_span_buckets = Counter()
    misrelease_hits = {"reid": Counter(), "all": Counter()}
    events = []
    long_reid_only = []

    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        hist = mem.history_rows()
        snap = {}
        for tr in list(mem._tracks.values()):
            snap[int(tr.track_id)] = {
                "label": tr.label, "votes": dict(tr.votes),
                "refresh_tile": getattr(tr, "refresh_tile", ""),
                "refresh_streak": getattr(tr, "refresh_streak", 0),
                "reid_hits": getattr(tr, "reid_hits", 0),
                "confirmed": tr.confirmed, "pending_association": tr.pending_association,
            }
        observe_frame(hist, rows_in, t, hy_state, hcfg)   # 因果更新 reid 连续性/跨度/self-agree
        dec = ml_r12_plan(hist, rows_in, t, cfg=r12_cfg, state=r12_state, tracks=snap)
        rows_by_tid = {int(r["track_id"]): r for r in hist if isinstance(r.get("track_id"), int)}
        for d in dec:
            tid = int(d["old_tid"])
            row = rows_by_tid.get(tid, {})
            ev = set(d.get("evidence") or ())
            internal = ev & {"reid_disagree", "votes_disagree", "refresh_disagree"}
            hits = int(row.get("hits") or 0)
            gt_state, gt_tile = _gt_check(snaps, t, row.get("box") or [0, 0, 0, 0], row.get("tile"))
            for f in ev:
                if f in FAMS:
                    fam_trigger[f] += 1
                    fam_correct[f][gt_state] += 1
            if "reid_disagree" in ev:
                if internal == {"reid_disagree"}:
                    fam_reid_only["reid_only"] += 1
                else:
                    fam_reid_only["reid_with_corrob"] += 1
                hs = hy_state["tid"].get(tid, {})
                first = hs.get("reid_first_t")
                span = (t - first) if first is not None else None
                if span is None:
                    reid_span_buckets["unknown"] += 1
                else:
                    for lo, hi in ((0, 3), (3, 6), (6, 9), (9, 12), (12, 10 ** 9)):
                        if lo <= span < hi:
                            reid_span_buckets[f"{lo}-{hi if hi < 10**8 else '+'}s"] += 1
                            break
            if gt_state == "correct":  # 误放（该行本来正确）
                misrelease_hits["all"][min(40, (hits // 10) * 10)] += 1
                if "reid_disagree" in ev:
                    misrelease_hits["reid"][min(40, (hits // 10) * 10)] += 1
            if "reid_disagree" in ev and internal == {"reid_disagree"} and hits >= 20:
                long_reid_only.append({"t": round(t, 3), "tid": tid, "hits": hits,
                                       "was": row.get("tile"), "new_tile": d.get("new_tile"),
                                       "gt": gt_state, "gt_tile": gt_tile,
                                       "reid_streak": hy_state["tid"].get(tid, {}).get("reid_streak")})
            events.append({"t": round(t, 3), "tid": tid, "evidence": sorted(ev), "hits": hits,
                           "was": row.get("tile"), "new_tile": d.get("new_tile"),
                           "gt": gt_state, "gt_tile": gt_tile,
                           "reid_first_t": hy_state["tid"].get(tid, {}).get("reid_first_t")})
        if dec:
            apply_decisions(mem, dec, t, cfg=r12_cfg, stats=stats)

    return {
        "released_total": stats["released_total"], "handovers_row": stats["handovers_row"],
        "handovers_det": stats["handovers_det"], "errors": stats["errors"],
        "family_trigger": dict(fam_trigger),
        "family_gt_correctness": {f: dict(c) for f, c in fam_correct.items()},
        "reid_only_vs_corrob": fam_reid_only,
        "reid_span_buckets": dict(reid_span_buckets),
        "misrelease_hits_all": {str(k): v for k, v in sorted(misrelease_hits["all"].items())},
        "misrelease_hits_reid": {str(k): v for k, v in sorted(misrelease_hits["reid"].items())},
        "long_reid_only_events": long_reid_only,
        "events": events[:200],
    }


def main():
    result = {"note": "R12 收紧默认释放画像；correct=该行本来正确(误放)", "caches": {}}
    with SL.safe_lock("ml_r13_audit", 3600):
        print("[safe_lock] acquired ml_r13_audit", flush=True)
        for name, cache in CACHES.items():
            r = audit(cache)
            result["caches"][name] = r
            print(f"[{name}] released={r['released_total']} fam={r['family_trigger']} "
                  f"reid_only={r['reid_only_vs_corrob']} span={r['reid_span_buckets']} "
                  f"long_reid_only={len(r['long_reid_only_events'])}", flush=True)
            print(f"    reid_correct={r['family_gt_correctness'].get('reid_disagree')} "
                  f"misrelease_reid_hits={r['misrelease_hits_reid']}", flush=True)
    (OUT / "ml_r13_evidence_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ml_r13_evidence_audit.json", flush=True)


if __name__ == "__main__":
    main()
