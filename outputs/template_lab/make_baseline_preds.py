# -*- coding: utf-8 -*-
"""对 outputs/eval_bench/frames/ 的 320 帧跑现有引擎，输出 baseline preds.jsonl（供 score.py 评分）。"""
import csv, json, os, sys, cv2, time
sys.path.insert(0, ".")
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine
rules = load_ruleset_config("hainan_mahjong")
eng = get_vision_engine(); eng.warmup()
rows = list(csv.DictReader(open("outputs/eval_bench/manifest.csv", encoding="utf-8-sig")))
out = open("outputs/eval_bench/preds_baseline.jsonl", "w", encoding="utf-8")
n = 0; t0 = time.time()
for r in rows:
    fp = os.path.join("outputs/eval_bench/frames", r["filename"])
    img = cv2.imread(fp)
    if img is None: continue
    res = eng.analyze_frame(img, rules)
    for row in res.get("table") or []:
        b = row["box"]; cx = (b[0]+b[2])/2.0; cy = (b[1]+b[3])/2.0
        rec = {"frame": r["filename"], "t_ms": int(float(r["t_ms"])), "tile": row.get("tile", ""),
               "tile_pred": row.get("tile", ""), "cx": round(cx,1), "cy": round(cy,1),
               "pts": None, "zone": row.get("zone", ""), "occluded": "", "orient": "",
               "score": round(float(row.get("conf") or 0.0), 3), "method": "baseline_engine"}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
    for row in res.get("hand") or []:
        b = row["box"]; cx = (b[0]+b[2])/2.0; cy = (b[1]+b[3])/2.0
        rec = {"frame": r["filename"], "t_ms": int(float(r["t_ms"])), "tile": row.get("tile", ""),
               "tile_pred": row.get("tile", ""), "cx": round(cx,1), "cy": round(cy,1),
               "pts": None, "zone": "我手牌", "occluded": "", "orient": "",
               "score": round(float(row.get("conf") or 0.0), 3), "method": "baseline_engine"}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
    if int(r["frame_idx"]) % 40 == 0:
        print(f"progress {r['frame_idx']}/320 rows={n} elapsed={time.time()-t0:.0f}s", flush=True)
out.close()
print("DONE rows", n, "elapsed", round(time.time()-t0,1))
