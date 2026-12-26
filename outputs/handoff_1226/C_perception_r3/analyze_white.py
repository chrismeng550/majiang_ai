# -*- coding: utf-8 -*-
"""候选A取证：真白板 vs 骰子盘白板FP 的 det_conf/face_score 分布，定阈值与 broken 估计。"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); sys.path.insert(0, str(ROOT))
LIVE = ROOT / "outputs/pkg_live"
LABELS = ROOT / "outputs/pkg_annot/labels_v4.jsonl"
MATCH_PX = 45.0
TABLE_ZONES = ("中间出牌区", "上家副露带", "下家副露带", "我副露带")

gt = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
gt_by_t: dict[float, list] = {}
for r in gt:
    gt_by_t.setdefault(round(float(r["t_ms"])/1000.0, 2), []).append(r)
gt_times = sorted(gt_by_t)

def match_gt(box, t):
    near = [tt for tt in gt_times if abs(tt - t) <= 0.6]
    if not near: return None
    tm = min(near, key=lambda x: abs(x-t))
    cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
    for g in gt_by_t[tm]:
        if str(g.get("zone")) in TABLE_ZONES and (float(g["cx"])-cx)**2+(float(g["cy"])-cy)**2 <= MATCH_PX**2:
            return str(g.get("tile"))
    return None

for cache_name in ("cache_dyn_40_100_s3_v5.pkl", "cache_dyn_40_100_v5.pkl"):
    items = pickle.loads((LIVE/cache_name).read_bytes())
    real_wb, fp_wb, real_all_lowdet = [], [], []
    for it in items:
        t = float(it["t"])
        for r in it.get("rows") or []:
            box = r.get("box") or []
            if len(box) < 4: continue
            tile = str(r.get("tile") or "")
            dc = float(r.get("det_conf") or 0.0); fs = float(r.get("face_score") or 0.0)
            g = match_gt(box, t)
            if tile == "白板":
                if g == "白板":
                    real_wb.append((dc, fs))
                elif g is None:
                    fp_wb.append((dc, fs))
                # g 是别的真牌名但被认成白板 → 也算错判FP类
                else:
                    fp_wb.append((dc, fs))
            if g and g != "?" and dc < 0.25:
                real_all_lowdet.append((g, dc, fs))
    # 通用规则评估（不限白板）：det<DT & face<FT 命中多少真牌行(broken) vs 非牌行(fixed)
    real_rows, fp_rows = [], []
    for it in items:
        t = float(it["t"])
        for r in it.get("rows") or []:
            box = r.get("box") or []
            if len(box) < 4: continue
            dc = float(r.get("det_conf") or 0.0); fs = float(r.get("face_score") or 0.0)
            g = match_gt(box, t)
            if g and g != "?":
                real_rows.append((dc, fs))
            elif g is None:
                fp_rows.append((dc, fs))
    rr = np.array(real_rows) if real_rows else np.zeros((0,2))
    fr = np.array(fp_rows) if fp_rows else np.zeros((0,2))
    rw = np.array(real_wb) if real_wb else np.zeros((0,2))
    fw = np.array(fp_wb) if fp_wb else np.zeros((0,2))
    print(f"\n=== {cache_name} ===")
    print(f"真白板行 n={len(rw)}  det_conf: min={rw[:,0].min() if len(rw) else '-'} p10={np.percentile(rw[:,0],10) if len(rw) else '-'} med={np.median(rw[:,0]) if len(rw) else '-'} max={rw[:,0].max() if len(rw) else '-'}")
    print(f"          face_score: min={rw[:,1].min() if len(rw) else '-'} p10={np.percentile(rw[:,1],10) if len(rw) else '-'} med={np.median(rw[:,1]) if len(rw) else '-'}")
    print(f"白板FP行 n={len(fw)}  det_conf: med={np.median(fw[:,0]) if len(fw) else '-'} max={fw[:,0].max() if len(fw) else '-'}  face_score med={np.median(fw[:,1]) if len(fw) else '-'} max={fw[:,1].max() if len(fw) else '-'}")
    # 阈值候选：det_conf<DT 且 face_score<FT → 判为白板FP
    for DT, FT in [(0.25,0.45),(0.30,0.45),(0.35,0.50),(0.30,0.55)]:
        fp_hit = int(((fw[:,0]<DT)&(fw[:,1]<FT)).sum()) if len(fw) else 0
        real_hit = int(((rw[:,0]<DT)&(rw[:,1]<FT)).sum()) if len(rw) else 0
        print(f"  规则 det<{DT}&face<{FT}: 拦白板FP {fp_hit}/{len(fw)}  误杀真白板 {real_hit}/{len(rw)}")
    print(f"  真牌但det_conf<0.25 的行数(潜在broken面): {len(real_all_lowdet)}  样例: {real_all_lowdet[:6]}")
    print(f"  通用规则(不限白板) det<DT&face<FT → 命中真牌行(broken) / 非牌行(fixed):")
    for DT, FT in [(0.25,0.40),(0.25,0.45),(0.30,0.45),(0.20,0.45)]:
        rb = int(((rr[:,0]<DT)&(rr[:,1]<FT)).sum()) if len(rr) else 0
        ff = int(((fr[:,0]<DT)&(fr[:,1]<FT)).sum()) if len(fr) else 0
        print(f"    det<{DT}&face<{FT}: broken真牌行 {rb}/{len(rr)}  fixed非牌行 {ff}/{len(fr)}")
