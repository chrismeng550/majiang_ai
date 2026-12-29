# -*- coding: utf-8 -*-
"""ML R12 释放事件诊断：每次释放对不对（GT 侧验证 + 证据类型分布），定位稠密过度释放的元凶。
诊断用 GT 仅用于评估归因，候选逻辑本身零 GT。"""
from __future__ import annotations
import json, math, os, pickle, sys
from collections import Counter
from pathlib import Path

ROOT = Path("D:/ai/majiang_ai")
for p in (str(ROOT), str(ROOT / "outputs/pkg_live"), str(ROOT / "outputs/handoff_1226"),
          str(ROOT / "outputs/handoff_1226/ML_r8"), str(ROOT / "outputs/mainline_1228")):
    sys.path.insert(0, p)
assert "280_320" not in sys.argv[0]
import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.ml_r12_stale_release_cand import install_ml_r12_release  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fix_enabled, _white_fixture_reject  # noqa: E402

os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = "0"
os.environ["MAHJONG_RECHECK_CONFLICT"] = "0"

def _cc(b): return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)

def diag(cache_name, cfg, seg=(40, 100)):
    items = pickle.loads((ROOT / "outputs/pkg_live" / cache_name).read_bytes())
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    stats = install_ml_r12_release(mem, enabled=True, config=cfg)
    snaps = {k: v for k, v in L.gt_snapshots().items() if seg[0] - 0.45 <= k <= seg[1] + 0.45}
    rows_at = {}
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        if _white_fix_enabled():
            rows, _ = _white_fixture_reject(rows)
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
    bad = []
    evtype = Counter()
    for ev in stats["released_events"]:
        tg = min(snaps, key=lambda x: abs(x - ev["t"]))
        if abs(tg - ev["t"]) > 0.45 or not ev.get("box"):
            continue
        glist = snaps[tg]
        c = _cc(ev["box"])
        near = [(math.hypot(c[0] - float(g["cx"]), c[1] - c[1] + float(g["cy"]) - c[1]) if False else
                 math.hypot(c[0] - float(g["cx"]), c[1] - float(g["cy"])), str(g["tile"])) for g in glist]
        d, gt = min(near, key=lambda x: x[0]) if near else (999, "")
        was = str(ev.get("was") or "")
        correct_release = not (d <= 45.0 and gt == was)   # 旧行在其位置上本来就是对的 → 错放
        for e0 in ev["evidence"]:
            evtype[e0] += 1
            if not correct_release:
                evtype["BAD::" + e0] += 1
        if not correct_release:
            bad.append({"t": ev["t"], "tid": ev["old_tid"], "was": was, "gt": gt,
                        "gt_dist": round(d, 1), "evidence": ev["evidence"], "mode": ev["mode"],
                        "new_tile": ev.get("new_tile")})
    print(f"== {cache_name} cfg={ {k: v for k, v in (cfg or {}).items()} } rel={stats['released_total']}")
    print("   证据分布:", dict(evtype))
    print(f"   错放(GT证明旧行本来对): {len(bad)}")
    for b in bad[:10]:
        print("   ", json.dumps(b, ensure_ascii=False))
    return {"evidence": dict(evtype), "bad": bad, "released": stats["released_total"]}

if __name__ == "__main__":
    out = {}
    for cache in ("cache_dyn_40_100_s3.pkl",):
        for arm, cfg in (("on", {}),
                         ("on_strict", {"min_det_streak": 3, "max_per_frame": 1, "votes_disagree_share": 0.8})):
            out[cache + "/" + arm] = diag(cache, cfg)
    (ROOT / "outputs/handoff_1229/ML/ml_r12_release_diag.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
