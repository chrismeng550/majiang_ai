# -*- coding: utf-8 -*-
"""确定性模拟（CPU，无需 1x）：用真实 1x 处理节奏（worker 不落后，chase=0，步进~0.3s+抖动）
复现 fast 判定，统计原式(含整秒桶) vs 修复式(去桶) 的 fast 触发与"整秒桶误触发"比例。"""
from __future__ import annotations
import sys, json, random
from pathlib import Path
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); sys.path.insert(0, str(ROOT))
from mahjong.live_server import _compute_fast, AUTO_FAST_LAG
OUT = ROOT / "outputs/handoff_1226/RT_r6"


def sim(step, jitter, afl, seed, dur=42.0):
    rng = random.Random(seed)
    run_ts = []
    t = 41.0
    while t < 41.0 + dur:
        run_ts.append(t)
        t += step + rng.uniform(-jitter, jitter)
    last_t_seen = None; last_bucket = None
    n = fast_off = fast_on = misfire = 0
    for run_t in run_ts:
        f_off = _compute_fast(0, last_t_seen, last_bucket, run_t, afl, bucket_fix=False)
        f_on = _compute_fast(0, last_t_seen, last_bucket, run_t, afl, bucket_fix=True)
        n += 1
        fast_off += int(f_off); fast_on += int(f_on)
        if f_off and not f_on:
            misfire += 1
        last_t_seen = run_t; last_bucket = int(run_t)
    return {"step": step, "jitter": jitter, "afl": afl, "n": n,
            "fast_off": fast_off, "fast_on": fast_on, "misfire": misfire,
            "fast_off_ratio": round(fast_off / max(1, n), 4), "misfire_ratio": round(misfire / max(1, n), 4)}


def main():
    rows = []
    for afl in (1.1, 1.8):
        for step, jit in [(0.31, 0.0), (0.31, 0.05), (0.38, 0.06), (0.28, 0.04)]:
            for seed in range(6):
                rows.append(sim(step, jit, afl, seed))
    # 汇总每个 (afl,step) 的平均误触发率
    agg = {}
    for r in rows:
        k = (r["afl"], r["step"], r["jitter"])
        agg.setdefault(k, []).append(r)
    print("AFL  step  jitter  平均fast_off%  平均误触发%(off且非on)")
    summary = []
    for k, rs in agg.items():
        fo = sum(x["fast_off_ratio"] for x in rs) / len(rs)
        mi = sum(x["misfire_ratio"] for x in rs) / len(rs)
        print(f"{k[0]}   {k[1]}   {k[2]}      {fo*100:5.1f}%        {mi*100:5.1f}%")
        summary.append({"afl": k[0], "step": k[1], "jitter": k[2], "avg_fast_off_ratio": round(fo, 4), "avg_misfire_ratio": round(mi, 4)})
    (OUT / "sim_fast_misfire.json").write_text(json.dumps({"auto_fast_lag_default": AUTO_FAST_LAG, "grid": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote sim_fast_misfire.json")


if __name__ == "__main__":
    main()
