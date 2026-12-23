# -*- coding: utf-8 -*-
"""离线缓存帧的“逐帧上限”分析：不经过 TableMemory，直接看单帧 analyze_frame(fast=False) 的行
与 GT 的配对情况（45px/90px），用于判断瓶颈在检测/分类还是轨迹记忆。"""
from __future__ import annotations
import json, math, pickle, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dynamic_ab import load_gt, MATCH_PX, TOL_S

def main():
    seg = tuple(float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "40:100").split(":"))
    cache = Path(sys.argv[2]) if len(sys.argv) > 2 else (ROOT / "outputs" / "pkg_live" / f"cache_dyn_{int(seg[0])}_{int(seg[1])}.pkl")
    items = pickle.loads(cache.read_bytes())
    gt = load_gt()
    stat = Counter()
    dist_bins = Counter()
    near_tile = Counter()
    miss_tile = Counter()
    wrong_pair = Counter()
    frames = 0
    for gt_t, grows in sorted(gt.items()):
        gt_s = gt_t / 1000.0
        if not (seg[0] <= gt_s <= seg[1]):
            continue
        best = min(items, key=lambda s: abs(s["t"] - gt_s))
        if abs(best["t"] - gt_s) > TOL_S:
            continue
        frames += 1
        rows = best["rows"]
        # 45px 一对一
        used = set()
        for g in grows:
            stat["total"] += 1
            gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
            bj, bd = None, MATCH_PX
            for j, r in enumerate(rows):
                if j in used:
                    continue
                b = r["box"]
                cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                d = math.hypot(cx - gx, cy - gy)
                if d <= bd:
                    bj, bd = j, d
            if bj is not None:
                used.add(bj)
                tile = str(rows[bj].get("tile") or "")
                if tile == gtile:
                    stat["ok"] += 1
                else:
                    stat["wrong"] += 1
                    wrong_pair[(gtile, tile)] += 1
            else:
                stat["miss"] += 1
                miss_tile[gtile] += 1
                # 最近行距离
                best_d = 1e9; best_r = None
                for r in rows:
                    b = r["box"]
                    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                    d = math.hypot(cx - gx, cy - gy)
                    if d < best_d:
                        best_d, best_r = d, r
                if best_d <= 90:
                    dist_bins["<=90"] += 1
                    near_tile[("same" if str(best_r.get("tile") or "") == gtile else "diff")] += 1
                elif best_d <= 200:
                    dist_bins["90-200"] += 1
                else:
                    dist_bins[">200"] += 1
    print(json.dumps({
        "frames": frames, "stat": dict(stat),
        "rate": round(stat["ok"] / max(stat["total"], 1), 4),
        "recall45": round((stat["ok"] + stat["wrong"]) / max(stat["total"], 1), 4),
        "top1": round(stat["ok"] / max(stat["ok"] + stat["wrong"], 1), 4),
        "miss_dist": dict(dist_bins), "miss_near": {str(k): v for k, v in near_tile.items()},
        "miss_tile": miss_tile.most_common(10),
        "wrong_pair": [[f"{a}->{b}", n] for (a, b), n in wrong_pair.most_common(12)],
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
