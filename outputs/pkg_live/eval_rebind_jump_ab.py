# -*- coding: utf-8 -*-
"""确定性离线口径 A 参数对比工具（生产同参：recheck budget=4, current, refresh_moved, strong_refresh, tent_min=0.30）。

函数 `run_cal_a(items, seg, extra_kw)` 供临时 sweep 脚本 import 复用；直接运行本文件则输出当前默认配置在
40-100s 稠密/稀疏上的基线（若 --seg-holdout 指定才跑留出段，默认不跑留出）。
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402


def run_cal_a(items, seg, extra_kw: dict | None = None, track_fixes: bool = False) -> dict:
    mem_kw = dict(row_box_mode="current", refresh_moved=True, strong_refresh=True)
    if extra_kw:
        mem_kw.update(extra_kw)
    mem = E.make_memory(**mem_kw)
    snaps = []
    label_fixes = []
    orig_fix = mem._add_fix

    def spy_fix(t, track, old, reason):
        if track_fixes and old != track.label:
            cx, cy = (track.box[0] + track.box[2]) / 2.0, (track.box[1] + track.box[3]) / 2.0
            label_fixes.append({"t": round(float(t), 2), "tid": track.track_id, "old": old, "new": track.label,
                                "src": track.label_source, "cx": round(cx), "cy": round(cy)})
        return orig_fix(t, track, old, reason)
    if track_fixes:
        mem._add_fix = spy_fix

    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        visible = [r for r in tracked if r.get("tile") != "?"
                   and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= 0.30)]
        snaps.append({"t": t, "rows": [{
            "tile": str(r.get("tile") or ""), "det": str(r.get("det_tile") or ""), "box": list(r.get("box") or []),
            "cx": (r["box"][0] + r["box"][2]) / 2.0 if len(r.get("box") or []) >= 4 else None,
            "cy": (r["box"][1] + r["box"][3]) / 2.0 if len(r.get("box") or []) >= 4 else None,
        } for r in visible]})
    r = E.eval_snaps(snaps, E.load_gt(), seg)
    out = {k: r[k] for k in ("all_correct_rate", "recall", "top1", "correct", "gt_total")}
    if track_fixes:
        out["label_fixes"] = label_fixes
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg-holdout", action="store_true")
    args = ap.parse_args()
    specs = [("dense_40_100", "cache_dyn_40_100_s3.pkl", (40, 100)),
             ("sparse_40_100", "cache_dyn_40_100.pkl", (40, 100))]
    if args.seg_holdout:
        specs.append(("holdout_280_320", "cache_dyn_280_320.pkl", (280, 320)))
    out = {}
    for tag, fname, seg in specs:
        items = pickle.loads((LIVE / fname).read_bytes())
        out[tag] = run_cal_a(items, seg)
        print(tag, out[tag], flush=True)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
