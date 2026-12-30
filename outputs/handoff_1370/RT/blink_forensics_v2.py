# -*- coding: utf-8 -*-
"""RT 第十四轮 v2 深挖：blink 起点帧 vs 处理稀疏性（dt）/misses 增量/white 拒绝的对齐。

v1 结论：13 轮的"骤降/尖峰"判据在真机遥测上命中率仅 8.8%——blink 起点帧检测数正常
（中位 32 > 正常帧 20）、位移 p90 2.17px。真机 CPU 1x 的真实背景是处理帧间隔
dt=1.2–2.75s（lag 1.35s）：任何一次单帧漏检都会放大成 ≥dt 的视图消失。
v2 检验判据族：
  C1 dt 稀疏：本帧距上帧处理间隔 > 阈值（1.0/1.5/2.0s）；
  C2 misses 增量：delta_miss > 0（有轨迹漏检）且 dt > 阈值；
  C3 white 拒绝：本帧 white 门拒绝 > 0（手/杂物代理）；
  C4 帧间行数下探：n_rows 较上一处理帧下降 > 阈值。
自验口径：命中 ≥80% blink 起点帧、误报 ≤20% 正常帧。
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    d = json.loads((HERE / "blink_forensics.json").read_text(encoding="utf-8"))
    forensics = d["forensics"]
    lines = [json.loads(l) for l in (HERE / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    mem = [l for l in lines if l["kind"] == "mem_update"]
    white = [l for l in lines if l["kind"] == "white_gate"]
    # white 与 mem 按调用顺序 1:1 对齐（update 内每帧恰一次 analyze）
    for i, m in enumerate(mem):
        m["dt_prev"] = round(m["t"] - mem[i - 1]["t"], 3) if i else None
        m["n_white_before"] = white[i]["n_before"] if i < len(white) else None
        m["n_white_rej"] = (white[i]["n_before"] - white[i]["n_after"]) if i < len(white) else None
    ts = [m["t"] for m in mem]
    blink_starts = sorted(f["start_t"] for f in forensics)

    def nearest_mem(t: float) -> dict:
        return min(mem, key=lambda m: abs(m["t"] - t))

    # blink 起点帧特征表
    rows = []
    for f in forensics:
        m = nearest_mem(f["start_t"])
        i = ts.index(m["t"])
        prev = mem[i - 1] if i else None
        rows.append({
            "track_id": f["track_id"], "start_t": f["start_t"], "gap_s": f["gap_s"],
            "mem_t": m["t"], "mem_delay": round(m["t"] - f["start_t"], 3),
            "dt_prev": m["dt_prev"], "n_rows": m["n_rows"],
            "n_rows_prev": prev["n_rows"] if prev else None,
            "rows_drop": (prev["n_rows"] - m["n_rows"]) if prev else None,
            "delta_miss": m["delta_miss"], "occluded_mig": m["occluded_mig"],
            "new_tids": m["new_tids"], "white_rej": m["n_white_rej"],
            "fast": m["fast"],
        })
    gap_dist = sorted(r["gap_s"] for r in rows)
    dt_at_start = [r["dt_prev"] for r in rows if r["dt_prev"] is not None]
    dt_all = [m["dt_prev"] for m in mem if m["dt_prev"] is not None]
    print("blink gap_s: p25/p50/p75/p90 =", [round(gap_dist[int(len(gap_dist)*q)], 2) for q in (0.25, 0.5, 0.75, 0.9)])
    print("dt_prev at blink starts: p50 =", statistics.median(dt_at_start), "mean =", round(sum(dt_at_start)/len(dt_at_start), 2))
    print("dt_prev all frames: p50 =", statistics.median(dt_all), "p90 =", round(sorted(dt_all)[int(len(dt_all)*0.9)], 2))
    print("delta_miss>0 at starts:", sum(1 for r in rows if r["delta_miss"] > 0), "/", len(rows))
    print("white_rej>0 at starts:", sum(1 for r in rows if (r["white_rej"] or 0) > 0), "/", len(rows))
    print("fast at starts:", sum(1 for r in rows if r["fast"]), "/", len(rows))
    print("occluded_mig>0 at starts:", sum(1 for r in rows if r["occluded_mig"] > 0), "/", len(rows))
    print("rows_drop>0 at starts:", sum(1 for r in rows if (r["rows_drop"] or 0) > 0), "/", len(rows))

    # 判据网格：命中 = 起点帧 ±0.55s（一个处理周期的一半）内有判据帧；误报 = 其它帧
    def grid_eval(name, pred_fn):
        hit_starts = set()
        fp = 0
        total_pred = 0
        for m in mem:
            if not pred_fn(m):
                continue
            total_pred += 1
            if any(abs(m["t"] - s) <= 0.55 for s in blink_starts):
                hit_starts.add(round(m["t"], 2))
            else:
                fp += 1
        # 命中去重到 blink 级
        bl_hit = 0
        for s in blink_starts:
            if any(abs(m["t"] - s) <= 0.55 and pred_fn(m) for m in mem):
                bl_hit += 1
        n_norm_frames = len(mem) - len([m for m in mem if any(abs(m["t"] - s) <= 0.55 for s in blink_starts)])
        res = {"crit": name, "pred_frames": total_pred, "hit_blinks": bl_hit,
               "hit_rate": round(bl_hit / max(1, len(blink_starts)), 3),
               "fp_rate": round(fp / max(1, total_pred), 3)}
        print(json.dumps(res, ensure_ascii=False))
        return res

    print("---- criteria grid (blink-level hit; fp=判据帧中不邻 blink 的比例) ----")
    results = []
    for thr in (0.8, 1.0, 1.2, 1.5):
        results.append(grid_eval(f"C1_dt>{thr}", lambda m, th=thr: (m["dt_prev"] or 0) > th))
    for thr in (0.8, 1.0, 1.2):
        results.append(grid_eval(f"C2_dm>0&dt>{thr}",
                                 lambda m, th=thr: (m["delta_miss"] or 0) > 0 and (m["dt_prev"] or 0) > th))
    results.append(grid_eval("C3_white_rej>0", lambda m: (m["n_white_rej"] or 0) > 0))
    for thr in (5, 10, 15):
        results.append(grid_eval(f"C4_rows_drop>{thr}",
                                 lambda m, th=thr: m.get("_rows_drop", 0) > th))

    (HERE / "blink_forensics_v2.json").write_text(json.dumps({
        "blink_feature_rows": rows, "criteria_results": results,
        "blink_gap_quantiles": {"p25": round(gap_dist[int(len(gap_dist)*0.25)], 2),
                                 "p50": round(gap_dist[int(len(gap_dist)*0.5)], 2),
                                 "p75": round(gap_dist[int(len(gap_dist)*0.75)], 2),
                                 "p90": round(gap_dist[int(len(gap_dist)*0.9)], 2)},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved blink_forensics_v2.json")


if __name__ == "__main__":
    main()
