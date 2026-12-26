# -*- coding: utf-8 -*-
"""C_perc_r5 分桶（纯 CPU，读 v5 缓存 + labels_v4）：
漏检按原因（遮挡/挤牌/远处小牌/低det被滤/无框/其它），非牌FP按牌名+特征，剔除白板门(det<0.25&face<0.40)已治的白板。"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); LIVE = ROOT / "outputs/pkg_live"
OUT = ROOT / "outputs/handoff_1226/C_perception_r5"
LABELS = ROOT / "outputs/pkg_annot/labels_v4.jsonl"
MATCH_PX = 45.0
TABLE_ZONES = ("中间出牌区", "上家副露带", "下家副露带", "我副露带")
T_LO, T_HI = 40.0, 100.0
WHITE_DT, WHITE_FT = 0.25, 0.40  # 白板门（默认开）会丢的，FP 里剔除


def load_gt():
    gt = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    snaps = defaultdict(list)
    for r in gt:
        t = round(float(r["t_ms"]) / 1000.0, 2)
        if str(r.get("zone")) in TABLE_ZONES and str(r.get("tile")) not in ("", "未知", "None"):
            snaps[t].append(r)
    return snaps


def white_fix_caught(r):
    if str(r.get("tile") or "") != "白板" and str(r.get("cls_tile") or "") != "白板":
        return False
    return float(r.get("det_conf") or 0.0) < WHITE_DT and float(r.get("face_score") or 0.0) < WHITE_FT


def analyze(cache_name):
    items = pickle.loads((LIVE / cache_name).read_bytes())
    frames = [(float(it["t"]), it.get("rows") or []) for it in items]
    snaps = load_gt()
    snap_times = sorted(snaps)
    miss = Counter(); hit = 0; mislabel = 0; mislabel_pairs = Counter()
    miss_examples = defaultdict(list)
    fp = Counter(); fp_feats = defaultdict(list)
    tot_gt = 0
    for tg, glist in snaps.items():
        if not (T_LO <= tg <= T_HI):
            continue
        cand = [ft for ft, _ in frames if abs(ft - tg) <= 0.45]
        if not cand:
            continue
        ft = min(cand, key=lambda x: abs(x - tg))
        rows = dict(frames)[ft]
        # 位置匹配
        for g in glist:
            tot_gt += 1
            gx, gy = float(g["cx"]), float(g["cy"])
            pos_rows = []
            for r in rows:
                b = r.get("box") or []
                if len(b) < 4:
                    continue
                cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
                d = ((cx-gx)**2+(cy-gy)**2)**0.5
                pos_rows.append((d, r))
            pos_rows.sort(key=lambda x: x[0])
            if pos_rows and pos_rows[0][0] <= MATCH_PX:
                if str(pos_rows[0][1].get("tile") or "") == str(g["tile"]):
                    hit += 1
                else:
                    mislabel += 1
                    mislabel_pairs[f"{g['tile']}→{pos_rows[0][1].get('tile')}"] += 1
                continue
            # 漏检归因
            occ = str(g.get("occluded") or "")
            crowd = sum(1 for o in glist if o is not g and ((float(o["cx"])-gx)**2+(float(o["cy"])-gy)**2)**0.5 <= 70)
            nearest = pos_rows[0] if pos_rows else (None, None)
            nd = nearest[0] if nearest else 1e9
            nbr = nearest[1] if nearest else None
            nb = (nbr.get("box") or []) if nbr else []
            bw = (nb[2]-nb[0]) if len(nb) >= 4 else None
            if occ not in ("", "无") and crowd == 0:
                miss["遮挡(occluded)"] += 1; miss_examples["遮挡(occluded)"].append((tg, g["tile"]))
            elif crowd >= 1 and (nd <= 90):
                miss["挤牌重叠(邻牌+近框)"] += 1; miss_examples["挤牌重叠(邻牌+近框)"].append((tg, g["tile"], round(nd)))
            elif bw is not None and bw < 45:
                miss["远处小牌(近框窄)"] += 1; miss_examples["远处小牌(近框窄)"].append((tg, g["tile"], round(bw)))
            elif nd <= 90:
                miss["低det/位移被滤(近框>45)"] += 1; miss_examples["低det/位移被滤(近框>45)"].append((tg, g["tile"], round(nd), round(float(nbr.get("det_conf") or 0), 2)))
            else:
                miss["无检测框(检测漏检)"] += 1; miss_examples["无检测框(检测漏检)"].append((round(tg,2), g["tile"], round(gx), round(gy)))
    # FP：缓存行不与任何 GT 位置匹配（该帧有 GT 覆盖），剔除白板门已治的
    for ft, rows in frames:
        if not (T_LO <= ft <= T_HI):
            continue
        cand = [tg for tg in snap_times if abs(tg - ft) <= 0.45]
        if not cand:
            continue
        glist = snaps[min(cand, key=lambda x: abs(x - ft))]
        for r in rows:
            b = r.get("box") or []
            if len(b) < 4:
                continue
            if white_fix_caught(r):
                continue  # 白板门已处理，不计入待办 FP
            cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
            m = any(((float(g["cx"])-cx)**2+(float(g["cy"])-cy)**2)**0.5 <= MATCH_PX for g in glist)
            if m:
                continue
            tile = str(r.get("tile") or "")
            if tile in ("", "?"):
                continue
            fp[tile] += 1
            fp_feats[tile].append((float(r.get("det_conf") or 0), float(r.get("face_score") or 0),
                                   float(r.get("sharpness") or 0)))
    return {"cache": cache_name, "tot_gt": tot_gt, "hit": hit, "mislabel": mislabel,
            "miss": dict(miss), "miss_total": sum(miss.values()), "miss_rate": round(sum(miss.values())/max(1,tot_gt), 4),
            "mislabel_pairs": mislabel_pairs.most_common(10), "miss_examples": {k: v[:6] for k, v in miss_examples.items()},
            "fp_total": sum(fp.values()), "fp_by_tile": fp.most_common(15),
            "fp_feat_median": {k: [round(float(np.median([x[0] for x in v])),3), round(float(np.median([x[1] for x in v])),3), round(float(np.median([x[2] for x in v])),1)] for k, v in list(fp_feats.items())[:15]}}


def main():
    res = {}
    for cn in ("cache_dyn_40_100_s3_v5.pkl", "cache_dyn_40_100_v5.pkl"):
        r = analyze(cn)
        res[cn] = r
        print(f"\n=== {cn} ===  GT={r['tot_gt']} hit={r['hit']} mislabel={r['mislabel']} miss={r['miss_total']} (漏检率 {r['miss_rate']})")
        print("  漏检原因:", r["miss"])
        print("  漏检样例:", {k: v for k, v in list(r["miss_examples"].items())[:4]})
        print("  非牌FP总数(剔白板门):", r["fp_total"], " 按牌名:", r["fp_by_tile"])
        print("  FP特征[det,face,sharp]中位:", r["fp_feat_median"])
        print("  错名对:", r["mislabel_pairs"][:8])
    (OUT / "buckets.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\nwrote buckets.json")


if __name__ == "__main__":
    main()
