# -*- coding: utf-8 -*-
"""主线 W4 聚合：读 ab_r12_1x/pass_*.json 做均值 + 共同快照配对（不重跑真机）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
import COORD_paired_eval as CE  # noqa: E402

HERE = Path(__file__).resolve().parent
DIR = HERE / "ab_r12_1x"
START, END = 60.0, 100.0

PASSES = [
    (0, "rel"), (1, "rel_dr"), (2, "rel_r12"), (3, "rel_r12_nr"),
    (4, "rel_r12_nr"), (5, "rel_r12"), (6, "rel_dr"), (7, "rel"),
]
CHURN_KEYS = ("removed_events", "renamed_at_pos_events", "order_inversions")
KEYS = ("P", "R", "Top1", "pos_R", "pred_rows", "correct", "snaps", "n_raw_frames",
        "lag_mean", "river_unique_ids", "river_label_flip_tids")


def load():
    passes: dict[str, list[dict]] = {}
    for idx, mode in PASSES:
        p = DIR / f"pass_{idx:02d}_{mode}.json"
        passes.setdefault(mode, []).append(json.loads(p.read_text(encoding="utf-8")))
    return passes


def main():
    passes = load()
    agg = {}
    for m, plist in passes.items():
        agg[m] = {k: round(sum(p["summary"][k] for p in plist) / len(plist), 4) for k in KEYS}
        agg[m]["churn_mean"] = {
            c: round(sum(p["summary"]["churn"][c] for p in plist) / len(plist), 2) for c in CHURN_KEYS}
        agg[m]["per_pass"] = [{k: p["summary"][k] for k in ("P", "R", "Top1", "lag_mean", "n_raw_frames")}
                              | {"churn": {c: p["summary"]["churn"][c] for c in CHURN_KEYS}}
                              for p in plist]
    pairwise = {}
    order = ["rel", "rel_dr", "rel_r12", "rel_r12_nr"]
    for ia, a in enumerate(order):
        for b in order[ia + 1:]:
            diffs, nct = [], []
            for pa in passes[a]:
                for pb in passes[b]:
                    comp = CE.compare_arms(pa["frames"], pb["frames"], seg=(START, END))
                    d = comp["paired"]["dedup_gt"]["m45"]["delta"]
                    rw = comp["paired"]["raw_gt"]["m45"]["delta"]
                    diffs.append({
                        "dedup_dP_pp": d["dP_pp"], "dedup_dR_pp": d["dR_pp"], "dedup_dTop1_pp": d["dTop1_pp"],
                        "raw_dP_pp": rw["dP_pp"], "raw_dR_pp": rw["dR_pp"], "raw_dTop1_pp": rw["dTop1_pp"],
                        "n_common": comp["n_common_snaps"]})
                    nct.append(comp["n_common_snaps"])
            pairwise[f"{b} - {a}"] = {
                "n_pairs": len(diffs), "common_snaps_mean": round(sum(nct) / len(nct), 1),
                **{k: round(sum(x[k] for x in diffs) / len(diffs), 3) for k in diffs[0] if k != "n_common"}}

    result = {"tag": "MAIN_r10_ab_r12_1x", "seg": [START, END], "seq": [m for _, m in PASSES],
              "agg_mean_per_mode": agg, "pairwise_paired_delta": pairwise,
              "note": "pass0(rel) 为预热影响轮（n_raw_frames=39、lag 2.81），均值已含它；配对口径用共同快照，受该轮影响较小"}
    out = HERE / "ab_r12_1x_summary.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== agg ===")
    for m in order:
        a = agg[m]
        print(f"{m:12s} P={a['P']:.4f} R={a['R']:.4f} T1={a['Top1']:.4f} posR={a['pos_R']:.4f} "
              f"lag={a['lag_mean']:.2f} frames={a['n_raw_frames']:.0f} flip={a['river_label_flip_tids']} "
              f"churn={a['churn_mean']}")
    print("=== pairwise ===")
    for k, v in pairwise.items():
        print(f"{k:26s} dP={v['dedup_dP_pp']:+.2f} dR={v['dedup_dR_pp']:+.2f} dT1={v['dedup_dTop1_pp']:+.2f} "
              f"(raw dP={v['raw_dP_pp']:+.2f} dR={v['raw_dR_pp']:+.2f} dT1={v['raw_dTop1_pp']:+.2f}) snaps={v['common_snaps_mean']}")


if __name__ == "__main__":
    main()
