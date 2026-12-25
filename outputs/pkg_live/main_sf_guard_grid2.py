# -*- coding: utf-8 -*-
import sys, json, multiprocessing as mp
from pathlib import Path
sys.path.insert(0,'.'); sys.path.insert(0,'outputs/pkg_live')
import main_sf_guard_ab as M

def job(arg):
    name, v = arg
    rd = M.run_one("cache_dyn_40_100_s3.pkl", (40, 100), v)
    rs = M.run_one("cache_dyn_40_100.pkl", (40, 100), v)
    return name, v, rd, rs

if __name__ == "__main__":
    variants = []
    for g in (0.32, 0.34, 0.36, 0.38, 0.40, 0.42):
        variants.append((f"gate{g}", {"gate": g}))
        variants.append((f"gate{g}+sfd0.25", {"gate": g, "sf_max_delta": 0.25}))
        variants.append((f"gate{g}+mm14", {"gate": g, "max_misses": 14}))
    variants += [
        ("gate0.38_mm999", {"gate": 0.38, "max_misses": 999}),
        ("gate0.38_hand_none", {"gate": 0.38, "hand_mode": "none"}),
        ("gate0.38_mm16_hn", {"gate": 0.38, "max_misses": 16, "hand_mode": "none"}),
    ]
    res = {}
    with mp.Pool(4) as p:
        for name, v, rd, rs in p.imap_unordered(job, variants):
            res[name] = {"cfg": v, "dense": rd, "sparse": rs}
            print(f"{name:22s} | d: P={rd['precision']} R={rd['recall']} T={rd['top1']} 锁后改名={rd['locked_label_changes']} rm/ren/inv={rd['churn_removed']}/{rd['churn_renamed']}/{rd['churn_inv']} v3={rd['v3_all']} | s: P={rs['precision']} R={rs['recall']} T={rs['top1']} v3={rs['v3_all']} rm/ren={rs['churn_removed']}/{rs['churn_renamed']}", flush=True)
            Path("outputs/pkg_live/main_sf_guard_grid2.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
