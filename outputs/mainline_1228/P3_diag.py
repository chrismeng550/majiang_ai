# -*- coding: utf-8 -*-
"""P3 诊断：use_stab=False 强基线下错误拆桶，定位真正可修的出血桶（纯 pkl，零模型/零 1x）。"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import COORD_paired_eval as CP  # noqa: E402
import P3_eval as PE  # noqa: E402
from P3_lock_anchor_policy import RECOMMENDED_CONFIG  # noqa: E402

DENSE = PE.DENSE_NAME


def main() -> None:
    items = PE.load_allowed_cache(DENSE)
    res = PE.replay_p3(items, p3_config=None, use_stab=False, collect_drift=True)
    u_frames = res["u_frames"]
    gm = CP.load_gt_snapshots()
    gm_dedup, _ = CP.dedup_gt_map(gm)
    seg = (40.0, 100.0)
    tgs = sorted(tg for tg in gm_dedup if seg[0] - 0.45 <= tg <= seg[1] + 0.45)

    # 桶统计：对每个 GT 点，找 45px 内最近的预测行 & 是否有锁定轨迹覆盖
    bucket = collections.Counter()
    examples = collections.defaultdict(list)
    for tg in tgs:
        gl = gm_dedup[tg]
        ft, rr = min(u_frames, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > 0.45:
            continue
        for g in gl:
            gcx, gcy = float(g["cx"]), float(g["cy"])
            gt_tile = str(g["tile"])
            # 找 45px 内最近预测行
            bp, bd = None, 45.0
            for p in rr:
                b = p["box"]
                d = math.hypot((b[0] + b[2]) / 2 - gcx, (b[1] + b[3]) / 2 - gcy)
                if d <= bd:
                    bd, bp = d, p
            if bp is None:
                bucket["FN_no_pred_45px"] += 1
                if len(examples["FN_no_pred_45px"]) < 5:
                    examples["FN_no_pred_45px"].append({"t": round(ft, 2), "gt": gt_tile, "gt_xy": [round(gcx), round(gcy)]})
            elif str(bp["tile"]) == gt_tile:
                bucket["TP"] += 1
            else:
                src = str(bp.get("label_source") or "")
                ts = str(bp.get("track_state") or "")
                key = f"WRONG_src={src}_state={ts}"
                bucket[key] += 1
                if len(examples[key]) < 4:
                    examples[key].append({"t": round(ft, 2), "gt": gt_tile, "pred": str(bp["tile"]),
                                          "dist": round(bd, 1), "track_id": bp.get("track_id"),
                                          "det_tile": bp.get("det_tile"), "cls_tile": bp.get("cls_tile"),
                                          "cls_conf": bp.get("cls_conf"), "conf": bp.get("conf"),
                                          "hits": bp.get("hits"), "first_t": bp.get("first_t")})

    # 预测行多余 FP（45px 内无 GT）
    for tg in tgs:
        gl = gm_dedup[tg]
        ft, rr = min(u_frames, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > 0.45:
            continue
        for p in rr:
            b = p["box"]
            px, py = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if min((math.hypot(px - float(g["cx"]), py - float(g["cy"])) for g in gl), default=999) > 45:
                key = f"FP_extra_src={str(p.get('label_source') or '')}_state={str(p.get('track_state') or '')}"
                bucket[key] += 1

    print("=== GT-point & FP buckets (use_stab=False, dedup_gt.m45) ===")
    for k, v in bucket.most_common(30):
        print(f"  {v:4d}  {k}")
    print("\n=== WRONG examples ===")
    for k, arr in examples.items():
        if not k.startswith("WRONG") and not k.startswith("FN"):
            continue
        print(" ", k)
        for e in arr[:3]:
            print("    ", json.dumps(e, ensure_ascii=False))

    # 锁后漂移统计
    drift = res.get("drift", {})
    locked = [d for d in drift.values() if d["lock_label"] not in ("", "?")]
    n_gt35 = sum(1 for d in locked if d["frac_gt35"] > 0.5)
    print(f"\n=== locked tracks={len(locked)}, frac_gt35>0.5: {n_gt35}, label_changed={sum(1 for d in locked if d['label_changed'])} ===")
    for d in sorted(locked, key=lambda x: -x["max_shift_px"])[:8]:
        print("   ", {k: d[k] for k in ("lock_t", "lock_label", "n_frames", "max_shift_px", "mean_shift_px", "frac_gt35", "label_changed")})

    out = {"buckets": dict(bucket), "examples": dict(examples),
           "locked_drift": {"n": len(locked), "n_gt35_half": n_gt35,
                            "n_label_changed": sum(1 for d in locked if d["label_changed"])}}
    (HERE / "P3_diag.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
