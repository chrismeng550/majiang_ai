# -*- coding: utf-8 -*-
"""ML R7 离线验证：生产同参回放 + 运行时 monkeypatch 接入独占绑定候选；只跑稠密+稀疏，不碰留出。

用法（持 safe_lock 后）：
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1226/ML_r7/ml_r7_eval.py --tag baseline
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1226/ML_r7/ml_r7_eval.py --tag cand_a --cfg '{"cover_tiles":0.35}'
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
HERE = ROOT / "outputs/handoff_1226/ML_r7"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "outputs/pkg_live"))

import dead_ledger_eval_lib as L  # noqa: E402
import ml_r7_forensics_lib as F  # noqa: E402
from mahjong import ml_r7_exclusive_bind_cand as C  # noqa: E402

MATCH_PX = 45.0


def _near_gt(t: float, box):
    """返回 (gt_tile, gt_center, 距离)；无 45px 内 GT 返回 None。"""
    c = C.box_center(box)
    if c is None:
        return None
    snaps = L.gt_snapshots()
    tg = min(snaps.keys(), key=lambda k: abs(k - t))
    if abs(tg - t) > 0.45:
        return None
    best, bd = None, MATCH_PX
    for g in snaps[tg]:
        d = math.hypot(c[0] - float(g["cx"]), c[1] - float(g["cy"]))
        if d <= bd:
            bd, best = d, g
    if best is None:
        return None
    return (str(best["tile"]), (float(best["cx"]), float(best["cy"])), bd)


def make_hook(cfg: dict, pre_det: bool = False):
    """返回 (before, after, stats_dict)；纯运行时包装，不改生产文件。"""
    state = C.ExclusiveBindState(cfg or {})
    stats = {
        "suppress_events": 0, "release_events": 0, "unique_suppressed_tracks": set(),
        "suppressed_gt_tiles": 0, "suppressed_gt_unique": set(),
        "adjacent_gt_misbound": 0, "release_reasons": Counter(), "suppress_reasons": Counter(),
        "pre_det_suppressed": 0, "pre_det_gt": 0, "pre_det_adjacent_gt_misbound": 0,
        "suppressed_samples": [],
    }

    def before(mem, t, rows_in, tw):
        acts = state.release_frame(list(mem._tracks.values()), rows_in, tw)
        for a in acts:
            tr = mem._tracks.get(a.track_id)
            if tr is not None:
                tr.pending_association = False
            stats["release_events"] += 1
            stats["release_reasons"][a.reason] += 1
        if pre_det:
            tracks = list(mem._tracks.values())
            for det in rows_in:
                if det.get("pending_association"):
                    continue
                for tr in tracks:
                    if tr.removed or tr.hidden or tr.pending_association:
                        continue
                    dd = C.pre_det_decision(tr, det, tw, state.cfg)
                    if dd.suppress_det:
                        det["pending_association"] = True
                        stats["pre_det_suppressed"] += 1
                        gt = _near_gt(t, det.get("box"))
                        if gt is not None:
                            stats["pre_det_gt"] += 1
                            sc = C.box_center(C.snapshot(tr)["box"])
                            if sc is None or math.hypot(sc[0] - gt[1][0], sc[1] - gt[1][1]) > MATCH_PX:
                                stats["pre_det_adjacent_gt_misbound"] += 1
                        break
        return acts

    def after(mem, t, rows_in, tw):
        tracks = list(mem._tracks.values())
        acts = state.suppress_frame(tracks, rows_in, tw)
        by_id = {int(tr.track_id): tr for tr in tracks}
        for a in acts:
            tr = mem._tracks.get(a.track_id)
            if tr is not None:
                tr.pending_association = True
            stats["suppress_events"] += 1
            stats["unique_suppressed_tracks"].add(a.track_id)
            stats["suppress_reasons"][a.reason] += 1
            weak = by_id.get(int(a.track_id))
            strong = by_id.get(int(a.strong_track_id)) if a.strong_track_id is not None else None
            wbox = C.snapshot(weak)["box"] if weak is not None else None
            sbox = C.snapshot(strong)["box"] if strong is not None else None
            gt = _near_gt(t, wbox) if wbox is not None else None
            is_gt = gt is not None
            if is_gt:
                stats["suppressed_gt_tiles"] += 1
                stats["suppressed_gt_unique"].add(a.track_id)
                # 强方离这张真牌的 GT 中心超过 45px：说明强方是另一张牌，弱方是被误抑制的相邻真牌
                if sbox is not None:
                    sc = C.box_center(sbox)
                    if sc is None or math.hypot(sc[0] - gt[1][0], sc[1] - gt[1][1]) > MATCH_PX:
                        stats["adjacent_gt_misbound"] += 1
            if len(stats["suppressed_samples"]) < 40:
                stats["suppressed_samples"].append({
                    "t": round(float(t), 3), "weak_tid": a.track_id, "strong_tid": a.strong_track_id,
                    "reason": a.reason, "dist_tiles": round(float(a.dist_tiles), 3),
                    "weak_box": [round(v, 1) for v in wbox] if wbox else None,
                    "strong_box": [round(v, 1) for v in sbox] if sbox else None,
                    "weak_gt_tile": gt[0] if gt else None,
                })
        return acts

    return before, after, stats


def extra_stats(frames, tw):
    """同 track_id 消失后 3s 内重现次数（同一 track_id 连续出现之间的空档）。"""
    ts = [float(f["t"]) for f in frames]
    steps = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    step = statistics.median(steps) if steps else 0.3
    by_tid: dict[int, list[float]] = defaultdict(list)
    for f in frames:
        for r in f["view"]:
            tid = r.get("track_id")
            if tid is not None:
                by_tid[int(tid)].append(float(f["t"]))
    revives = 0
    gaps = []
    for tid, arr in by_tid.items():
        arr = sorted(set(arr))
        for a, b in zip(arr, arr[1:]):
            if step * 1.25 < (b - a) <= 3.0 + 1e-6:
                revives += 1
                gaps.append(round(b - a, 3))
    return {
        "revive_within_3s": revives, "revive_gaps_sample": gaps[:20],
        "median_frame_step_s": round(step, 3), "tile_width": round(tw, 1),
    }


def summarize_stats(stats):
    return {
        "suppress_events": stats["suppress_events"],
        "release_events": stats["release_events"],
        "unique_suppressed_tracks": len(stats["unique_suppressed_tracks"]),
        "suppressed_gt_tiles": stats["suppressed_gt_tiles"],
        "suppressed_gt_unique": len(stats["suppressed_gt_unique"]),
        "adjacent_gt_misbound": stats["adjacent_gt_misbound"],
        "pre_det_suppressed": stats["pre_det_suppressed"],
        "pre_det_gt": stats["pre_det_gt"],
        "pre_det_adjacent_gt_misbound": stats["pre_det_adjacent_gt_misbound"],
        "release_reasons": dict(stats["release_reasons"]),
        "suppress_reasons": dict(stats["suppress_reasons"]),
        "suppressed_samples": stats["suppressed_samples"],
    }


def run_one(cache_name, seg, cfg, enabled, pre_det=False):
    before = after = None
    stats = None
    if enabled:
        before, after, stats = make_hook(cfg or {}, pre_det=pre_det)
    frames, tw = F.replay(cache_name, hook_before=before, hook_after=after)
    m = F.metrics(frames, seg)
    stale = F.stale_forensics(frames, tw)
    dup = F.dupbox_forensics(frames, tw)
    return {
        "cache": cache_name, "seg": list(seg), "enabled": bool(enabled), "cfg": cfg or {},
        "metrics": m, "stale": stale, "dupbox": {"n_cases": dup["n_cases"], "kinds": dup["kinds"]},
        "extra": extra_stats(frames, tw),
        "hook_stats": summarize_stats(stats) if stats else None,
        "frames": frames,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--enabled", action="store_true")
    ap.add_argument("--pre-det", action="store_true")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = json.loads(args.cfg)
    result = {"tag": args.tag, "enabled": args.enabled, "pre_det": args.pre_det, "cfg": cfg, "caches": {}}
    for name, (cache_name, seg) in F.CACHES.items():
        if name == "holdout":
            continue  # 严守纪律：不碰留出
        r = run_one(cache_name, seg, cfg, args.enabled, args.pre_det)
        frames = r.pop("frames")
        result["caches"][name] = r
        m = r["metrics"]
        kinds = r["stale"]["kinds"]
        print(f"[{args.tag}/{name}] P={m['P']} R={m['R']} Top1={m['Top1']} churn={m['churn']} "
              f"no_det={r['stale']['n_cases']} spawned={kinds.get('spawned_new_track',0)} "
              f"taken={kinds.get('taken_by_other_track',0)} "
              f"revive3s={r['extra']['revive_within_3s']}", flush=True)
        if r["hook_stats"]:
            hs = r["hook_stats"]
            print(f"    hook: suppress={hs['suppress_events']} release={hs['release_events']} "
                  f"suppressed_GT={hs['suppressed_gt_tiles']} adjacent_GT_misbound={hs['adjacent_gt_misbound']} "
                  f"pre_det={hs['pre_det_suppressed']}(GT {hs['pre_det_gt']}, mis {hs['pre_det_adjacent_gt_misbound']})", flush=True)
    out = Path(args.out) if args.out else HERE / f"ml_r7_{args.tag}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
