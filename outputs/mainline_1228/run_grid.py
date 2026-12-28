# -*- coding: utf-8 -*-
"""阶段 A：严格锁名 v2「先认熟、再冻名」离线 A/B 网格（稠密+稀疏，留出只在定稿后终验一次）。"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay_official as R  # noqa: E402

GRID = [
    ("当前生产 v1(严格锁名+recheck0)", dict(mode="prod_v1")),
    ("生产构造·不严格锁·recheck0", dict(mode="prod_no_strict", recheck_n=0)),
    ("生产构造·不严格锁·recheck4", dict(mode="prod_no_strict", recheck_n=4)),
    ("v2 默认(6帧/2s/0.55/预算4)", dict(mode="v2", v2_kw={})),
    ("v2 严(8帧/3s/预算4)", dict(mode="v2", v2_kw={"min_hits": 8, "min_age_s": 3.0})),
    ("v2 松(5帧/1.5s/预算6)", dict(mode="v2", v2_kw={"min_hits": 5, "min_age_s": 1.5, "recheck_budget": 6})),
    ("v2 宽限但复核预算0(机理对照)", dict(mode="v2", v2_kw={"recheck_budget": 0})),
]


def main():
    t0 = time.time()
    d = R.dense_items()
    s = pickle.loads((R.LIVE / "cache_dyn_40_100.pkl").read_bytes())
    caches = {"dense": (d, "cache_dyn_40_100_s3.pkl"), "sparse": (s, "cache_dyn_40_100.pkl")}
    out = {}
    for name, kw in GRID:
        out[name] = {"kw": kw}
        for cn, (items, cname) in caches.items():
            res = R.run_replay(items, cname, **kw)
            m = R.summarize(res, (40, 100))
            out[name][cn] = m
            print(f"{name[:24]:26s} [{cn}] P={m['P']} R={m['R']} Top1={m['Top1']} pos_R={m['pos_R']} "
                  f"churn={m['churn']} lblChg={m['lblChg']} new={m['newTot']} over4={m['over4']} "
                  f"maxTile={m['max_tile']} ordViol={m['ord_viol']}", flush=True)
        (HERE / "stage_a_v2_grid.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("elapsed", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
