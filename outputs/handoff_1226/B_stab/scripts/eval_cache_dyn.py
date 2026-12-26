# -*- coding: utf-8 -*-
"""B_stab 离线口径：不重跑模型，用固定缓存 rows + labels_v4 测动态识别准确率（感知层上限）。

口径（写死在报告里）：
- GT：labels_v4.jsonl 中 40<=t<100 秒的点，剔除 zone=区域外，同秒内 45px 去重（denoise）。
- 命中窗口：GT 时刻 ±2.0s 内的缓存帧 rows。
- 位置命中：存在某 row 中心距 GT 中心 <=45px。
- 牌名正确：位置命中且该 row.tile == GT.tile。
输出各口径计数，不算任何“调 threshold”的东西。
"""
import json, pickle
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
CACHE = ROOT / "outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl"
LABELS = ROOT / "outputs/pkg_annot/labels_v4.jsonl"
MATCH_PX = 45.0
WIN_S = 2.0
T0, T1 = 40.0, 100.0

def center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0

def main():
    frames = pickle.load(open(CACHE, "rb"))
    gt_by_t = {}
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        t = r["t_ms"] / 1000.0
        if T0 <= t < T1 and str(r.get("zone")) != "区域外":
            gt_by_t.setdefault(int(t), []).append(r)
    gts = []
    for ts in sorted(gt_by_t):
        kept = []
        for g in gt_by_t[ts]:
            if any(h["tile"] == g["tile"] and
                   ((float(h["cx"]) - float(g["cx"])) ** 2 +
                    (float(h["cy"]) - float(g["cy"])) ** 2) ** 0.5 <= MATCH_PX
                   for h in kept):
                continue
            kept.append(g)
        gts.extend(kept)

    pos_hit = 0
    tile_ok = 0
    within_1s = 0
    wrong_names = []
    missed = []
    for g in gts:
        tc = g["t_ms"] / 1000.0
        best_row = None
        best_t = None
        for f in frames:
            if abs(f["t"] - tc) > WIN_S:
                continue
            for row in f.get("rows", []):
                cx, cy = center(row["box"])
                d = ((cx - float(g["cx"])) ** 2 + (cy - float(g["cy"])) ** 2) ** 0.5
                if d <= MATCH_PX and (best_t is None or f["t"] < best_t):
                    best_row, best_t = row, f["t"]
        if best_row is None:
            missed.append({"t": tc, "tile": g["tile"]})
            continue
        pos_hit += 1
        if str(best_row.get("tile")) == str(g["tile"]):
            tile_ok += 1
            if best_t <= tc + 1.0:
                within_1s += 1
        else:
            wrong_names.append({"t": tc, "gt": g["tile"], "pred": best_row.get("tile")})

    n = len(gts)
    out = {
        "cache": str(CACHE),
        "window_s": WIN_S,
        "match_px": MATCH_PX,
        "gt_points": n,
        "pos_hit": pos_hit,
        "pos_coverage": round(pos_hit / n, 4) if n else None,
        "tile_correct": tile_ok,
        "tile_acc_on_hit": round(tile_ok / pos_hit, 4) if pos_hit else None,
        "tile_correct_over_all": round(tile_ok / n, 4) if n else None,
        "correct_within_gt_plus_1s_over_all": round(within_1s / n, 4) if n else None,
        "wrong_name_cases": wrong_names,
        "missed_cases": missed,
    }
    (ROOT / "outputs/handoff_1226/B_stab/out/eval_cache_dyn_now.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("wrong_name_cases", "missed_cases")},
                     ensure_ascii=False, indent=2))
    print("wrong", len(wrong_names), "missed", len(missed))
    for w in wrong_names:
        print("WRONG", w)

if __name__ == "__main__":
    main()
