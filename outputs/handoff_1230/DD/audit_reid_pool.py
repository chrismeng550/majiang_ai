# -*- coding: utf-8 -*-
"""ML R14 取证：reid 票池构成审计（纯 pkl；不改生产、不剪票，只观察）。

在生产口径（严格锁 + white_fix + R12 reid_evidence_enabled=True）下逐帧维护每条轨迹的
reid 票"时间账本"（用候选的纯函数 update_reid_log/seed_log 观察，但不写回），对每条 R12 释放决策记录：
  family / t / tid / hits / GT 判定 / 异名 top 票的"票龄"(now - 该票最早入账时刻) / 该轨迹近期是否发生换绑大跳。
回答："89.5s 那次误放的污染票是哪一帧、经哪条通道进来的"。
红线：绝不读 cache_dyn_280_320；零 ONNX/视频/1x/LiveServer；safe_lock("ml_r14_audit")；输入=生产 _observe 可见行。
"""
from __future__ import annotations

import json
import math
import os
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
    DEFAULT_CONFIG as R12_DEFAULT, apply_decisions, install_ml_r12_release,
)
from mahjong.ml_r14_reid_pool_hygiene_cand import jump_tiles, seed_log, update_reid_log  # noqa: E402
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


def _cc(b):
    return (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5


def _gt_check(snaps, t, box, old_tile, tol=0.45, px=45.0):
    if not snaps:
        return "no_gt", None
    tg = min(snaps, key=lambda x: abs(x - t))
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
    apply_strict_lock_policy(mem)                 # 生产现状
    r12_stats = install_ml_r12_release(mem, enabled=True, config=dict(R12_DEFAULT))  # reid_evidence_enabled=True
    snaps = L.gt_snapshots()

    log: dict[int, dict] = {}     # tid -> {tile: [(t,w)]}
    prev: dict[int, dict] = {}
    lastbox: dict[int, list] = {}
    jumps: dict[int, list] = {}   # tid -> [t,...]
    decisions_log = []

    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        if os.environ.get("MAHJONG_WHITE_FIX", "1") not in ("0", "false", "off", "no", ""):
            rows, _ = _white_fixture_reject(rows)
        for tid, tr in mem._tracks.items():
            prev[int(tid)] = {k: float(v) for k, v in (getattr(tr, "reid_votes", {}) or {}).items()}
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        # 观察票账本（不写回）
        for tid, tr in mem._tracks.items():
            tid = int(tid)
            cur = {k: float(v) for k, v in (getattr(tr, "reid_votes", {}) or {}).items()}
            if tid not in log:
                log[tid] = seed_log(cur, t)
            else:
                log[tid] = update_reid_log(log.get(tid, {}), prev.get(tid, {}), cur, t)
            b = getattr(tr, "box", None)
            if b is not None:
                if lastbox.get(tid) is not None and jump_tiles(b, lastbox[tid]) > 0.9:
                    jumps.setdefault(tid, []).append(round(t, 3))
                lastbox[tid] = list(b)
        # 释放事件由 install_ml_r12_release 内部记录到 r12_stats.released_events（真实生效序列）
    # 从 r12_stats.released_events 取真实释放事件，回填票龄/通道
    released_events = r12_stats.get("released_events", [])
    reid_events = []
    for ev in released_events:
        tid = int(ev.get("old_tid", -1))
        evd = set(ev.get("evidence") or ())
        if "reid_disagree" not in evd:
            continue
        new_tile = str(ev.get("new_tile") or "")
        t = float(ev.get("t"))
        entries = log.get(tid, {}).get(new_tile, [])
        first = min((tt for tt, _w in entries), default=None)
        vote_age = (t - first) if first is not None else None
        jh = [jt for jt in jumps.get(tid, []) if jt <= t]
        last_jump = max(jh) if jh else None
        gt_state, gt_tile = _gt_check(snaps, t, ev.get("box") or [0, 0, 0, 0], ev.get("was"))
        reid_events.append({
            "t": round(t, 3), "tid": tid, "hits": ev.get("hits"), "was": ev.get("was"),
            "new_tile": new_tile, "mode": ev.get("mode"), "evidence": sorted(evd),
            "gt": gt_state, "gt_tile": gt_tile,
            "reid_vote_age_s": (round(vote_age, 2) if vote_age is not None else None),
            "last_jump_t": last_jump, "jump_age_s": (round(t - last_jump, 2) if last_jump is not None else None),
            "channel": ("transfer/rebind_jump" if (last_jump is not None and vote_age is not None and abs(last_jump - (t - vote_age)) < 1.5)
                        else "stale_accumulation" if (vote_age is not None and vote_age > 6.0)
                        else "recent_vote"),
        })
    age_buckets = Counter()
    for e in reid_events:
        a = e["reid_vote_age_s"]
        if a is None:
            age_buckets["unknown"] += 1
        else:
            for lo, hi in ((0, 3), (3, 6), (6, 9), (9, 12), (12, 10 ** 9)):
                if lo <= a < hi:
                    age_buckets[f"{lo}-{hi if hi < 10**8 else '+'}s"] += 1
                    break
    misrelease = [e for e in reid_events if e["gt"] == "correct"]
    return {
        "released_total": r12_stats.get("released_total", 0),
        "reid_events": reid_events,
        "reid_vote_age_buckets": dict(age_buckets),
        "channel_counts": dict(Counter(e["channel"] for e in reid_events)),
        "misrelease": misrelease,
        "misrelease_hits": dict(Counter(min(40, (int(e["hits"] or 0) // 10) * 10) for e in misrelease)),
        "errors": r12_stats.get("errors", 0),
    }


def main():
    os.environ["MAHJONG_WHITE_FIX"] = "1"
    result = {"note": "reid 票池构成审计（严格锁+white_fix+R12 reid on）；correct=该行本来正确(误放)", "caches": {}}
    with SL.safe_lock("ml_r14_audit", 3600):
        print("[safe_lock] acquired ml_r14_audit", flush=True)
        for name, cache in CACHES.items():
            r = audit(cache)
            result["caches"][name] = r
            print(f"[{name}] released={r['released_total']} reid_events={len(r['reid_events'])} "
                  f"age={r['reid_vote_age_buckets']} channel={r['channel_counts']} "
                  f"misrelease={len(r['misrelease'])} hits={r['misrelease_hits']}", flush=True)
            for e in r["reid_events"]:
                print("   ", json.dumps(e, ensure_ascii=False), flush=True)
    (OUT / "reid_pool_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved reid_pool_audit.json", flush=True)


if __name__ == "__main__":
    main()
