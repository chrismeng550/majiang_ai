# -*- coding: utf-8 -*-
"""闪烁归因分桶（主线，2026-12-30）：blink 事件 × 镜头平移 × 检测漏检。

回答 GPT 问题①「检测缺失要区分真实遮挡/检测漏检/调度未执行/后处理/时间对齐」：
- 镜头平移/几何失配：blink 窗口内，同帧保持 track_id 的行位移中位数 ≥20px（画面在动）；
- 纯检测漏检：同窗口全局位移 ≤8px（画面基本静止，牌却消失又出现）；
- 中间带：8–20px。

数据源：已有真机 pass JSON（生产臂 cpu_river_fast_rel），零新跑机。
输出：`blink_attribution.json`。只读分析，不改任何生产代码。
"""
from __future__ import annotations

import glob
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "handoff_1340" / "MAIN"

PAN_PX = 20.0        # 全局位移 ≥ 此值 → 归因镜头平移
MISS_PX = 8.0        # 全局位移 ≤ 此值 → 归因纯检测漏检
BLINK_GAP_S = 0.45   # tid 消失 ≥ 此秒数又出现 → 一次 blink

SOURCES = sorted(
    glob.glob(str(ROOT / "outputs" / "handoff_1310" / "RT" / "ab_stab_1x" / "pass_*rel_r12.json"))
    + glob.glob(str(ROOT / "outputs" / "handoff_1300" / "RT" / "ab_decay_1x" / "pass_*rel_r12.json"))
)


def _centers(rows):
    return {
        r["track_id"]: ((r["box"][0] + r["box"][2]) / 2.0, (r["box"][1] + r["box"][3]) / 2.0)
        for r in rows if r.get("track_id") is not None and r.get("box")
    }


def attribute_pass(frames) -> dict:
    trans: list[tuple[float, float]] = []   # (t_after, 同 tid 行位移中位数)
    prev: dict[int, tuple[float, float]] = {}
    for t, rows in frames:
        cur = _centers(rows)
        shifts = [
            ((cur[k][0] - prev[k][0]) ** 2 + (cur[k][1] - prev[k][1]) ** 2) ** 0.5
            for k in cur if k in prev
        ]
        if shifts:
            trans.append((float(t), st.median(shifts)))
        prev = cur
    tl: dict[int, list[float]] = defaultdict(list)
    for t, rows in frames:
        for r in rows:
            if r.get("track_id") is not None:
                tl[r["track_id"]].append(float(t))
    pan = miss = mid = 0
    gaps: list[float] = []
    for ts in tl.values():
        ts.sort()
        for a, b in zip(ts, ts[1:]):
            if b - a >= BLINK_GAP_S:
                gaps.append(b - a)
                w = [s for (t, s) in trans if a <= t <= b]
                mg = max(w) if w else 0.0
                if mg >= PAN_PX:
                    pan += 1
                elif mg <= MISS_PX:
                    miss += 1
                else:
                    mid += 1
    n = pan + miss + mid
    return {
        "blinks": n,
        "camera_pan": pan,
        "pure_miss": miss,
        "mid_band": mid,
        "pure_miss_frac": round(miss / n, 4) if n else 0.0,
        "gap_median_s": round(st.median(gaps), 3) if gaps else 0.0,
        "gap_p90_s": round(sorted(gaps)[int(len(gaps) * 0.9) - 1], 3) if gaps else 0.0,
    }


def main() -> None:
    per_pass = {}
    tot = defaultdict(int)
    for f in SOURCES:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        r = attribute_pass(d["frames"])
        key = f.split("pass_")[1].rsplit(".json")[0]
        tag = str(Path(f).parent.parent.name) + "/" + key
        per_pass[tag] = r
        for k in ("blinks", "camera_pan", "pure_miss", "mid_band"):
            tot[k] += r[k]
    n = tot["blinks"]
    result = {
        "note": "生产臂(cpu_river_fast_rel)真机 pass JSON 离线归因；PAN_PX=20/MISS_PX=8/BLINK_GAP_S=0.45",
        "per_pass": per_pass,
        "total": {**dict(tot), "pure_miss_frac": round(tot["pure_miss"] / n, 4) if n else 0.0},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blink_attribution.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["total"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
