import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "outputs" / "pkg_live"))
import P2_gate_analysis as P2
import dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
import pickle

allr = json.loads(P2.OUT_ALL_ROWS.read_text(encoding="utf-8"))["rows"]
row_map = {(r["cache"], round(r["t"], 4), tuple(round(x, 1) for x in r["box"])): r for r in allr}
gt_snaps = {t: g for t, g in L.gt_snapshots().items() if 40 - L.TOL_S <= t <= 100 + L.TOL_S}

hi_rows, pos_rows = [], []
for cn, fname in (("dense", "cache_dyn_40_100_s3.pkl"), ("sparse", "cache_dyn_40_100.pkl")):
    items = pickle.loads((P2.LIVE / fname).read_bytes())
    ts = [float(it["t"]) for it in items]
    for tg, glist in sorted(gt_snaps.items()):
        i = min(range(len(ts)), key=lambda k: abs(ts[k] - tg))
        if abs(ts[i] - tg) > L.TOL_S:
            continue
        t = ts[i]
        raw = [r for r in items[i]["rows"]
               if str(r.get("tile") or "") not in ("", "?") and len(r.get("box") or []) >= 4
               and not meld_zone_of_box(r["box"], 1920, 1080)]
        matched, _ = P2.match_greedy_45(raw, glist, L.MATCH_PX)
        m_idx = {ri for ri, _, _ in matched}
        for ri, r in enumerate(raw):
            full = row_map.get((cn, round(t, 4), tuple(round(x, 1) for x in r["box"])))
            if not full:
                continue
            b = r["box"]
            item = {
                "t": round(t, 2), "cache": cn, "tile": r.get("tile"),
                "det_tile": r.get("det_tile"), "cls_tile": r.get("cls_tile"), "cls_conf": r.get("cls_conf"),
                "conf": r.get("conf"), "bw": round(b[2] - b[0], 1), "bh": round(b[3] - b[1], 1),
                "face": full["face_score"], "sharp": round(r["sharpness"], 0), "bright": round(r["brightness"], 0),
                "contrast": round(r["contrast"], 0),
            }
            if ri in m_idx:
                pos_rows.append(item)
            elif P2.nearest_gt_dist(b, glist) > 60 and full["face_score"] >= 0.6:
                hi_rows.append(item)

# 去重展示
seen = set()
uniq = []
for r in hi_rows:
    k = (r["cache"], r["t"], r["bw"], r["bh"])
    if k not in seen:
        seen.add(k)
        uniq.append(r)

print(f"pos median bw/bh: {np.median([r['bw'] for r in pos_rows]):.1f} x {np.median([r['bh'] for r in pos_rows]):.1f}, "
      f"aspect med={np.median([r['bw']/r['bh'] for r in pos_rows]):.2f}")
print(f"N2_high count={len(uniq)}, median bw/bh: {np.median([r['bw'] for r in uniq]):.1f} x {np.median([r['bh'] for r in uniq]):.1f}, "
      f"aspect med={np.median([r['bw']/r['bh'] for r in uniq]):.2f}")
print(f"N2_high 面积中位 vs pos 面积中位: {np.median([r['bw']*r['bh'] for r in uniq]):.0f} vs {np.median([r['bw']*r['bh'] for r in pos_rows]):.0f}")
print("逐条明细（未匹配 GT>60px 且 face>=0.6）：")
for r in uniq:
    asp = r['bw'] / r['bh']
    print(f"  {r['cache'][:4]} t={r['t']:6.2f} {r['bw']:5.1f}x{r['bh']:4.1f} (ar={asp:4.2f}) tile={r['tile']} det={r['det_tile']} cls={r['cls_tile']}/{r['cls_conf']} face={r['face']} sh={r['sharp']:.0f} br={r['bright']:.0f} ct={r['contrast']:.0f}")
