# -*- coding: utf-8 -*-
"""diag_gap 明细：打印“单帧对、记忆错/漏”的具体轨迹状态。"""
from __future__ import annotations
import math, pickle, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dynamic_ab import load_gt, make_memory, _strip_cls, MATCH_PX, TOL_S

def main():
    seg = tuple(float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "40:100").split(":"))
    mode = sys.argv[2] if len(sys.argv) > 2 else "all"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    cache = ROOT / "outputs" / "pkg_live" / f"cache_dyn_{int(seg[0])}_{int(seg[1])}.pkl"
    items = pickle.loads(cache.read_bytes()); gt = load_gt()
    from mahjong.vision_auto import _box_in_known
    mem = make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True)
    snaps = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        if mode == "all":
            ids = mem.pick_recheck_ids(t, 999); known = []
        else:
            b = int(mode.split(":")[1]); ids = mem.pick_recheck_ids(t, b); known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [_strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        trs = {tid: dict(label=tr.label, src=tr.label_source, moving=tr.moving, moved=tr.moved, reid=tr.reid_active,
                         hits=tr.hits, misses=tr.misses, settled=tr.settled, zone=tr.zone, state=tr.state,
                         refresh=(tr.refresh_tile, tr.refresh_streak, round(tr.refresh_weight, 2)),
                         votes=dict(sorted(tr.votes.items(), key=lambda kv: -kv[1])[:3]) if tr.votes else {})
               for tid, tr in mem._tracks.items()}
        vis = [r for r in tracked if r.get("tile") != "?" and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= 0.30)]
        snaps.append({"t": t, "raw": rows, "visible": vis, "all": tracked, "trs": trs})
    n = 0
    for gt_t, grows in sorted(gt.items()):
        s = gt_t / 1000.0
        if not (seg[0] <= s <= seg[1]): continue
        snap = min(snaps, key=lambda x: abs(x["t"] - s))
        if abs(snap["t"] - s) > TOL_S: continue
        raw = [((r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2, str(r.get("tile") or ""), r) for r in snap["raw"]]
        vis = [((r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2, str(r.get("tile") or ""), r) for r in snap["visible"]]
        used = set(); pv = {}
        for j, g in enumerate(grows):
            gx, gy = float(g["cx"]), float(g["cy"]); bj, bd = None, MATCH_PX
            for i, p in enumerate(vis):
                if i in used: continue
                d = math.hypot(p[0] - gx, p[1] - gy)
                if d <= bd: bj, bd = i, d
            if bj is not None: used.add(bj); pv[j] = bj
        usedr = set(); pr = {}
        for j, g in enumerate(grows):
            gx, gy = float(g["cx"]), float(g["cy"]); bj, bd = None, MATCH_PX
            for i, p in enumerate(raw):
                if i in usedr: continue
                d = math.hypot(p[0] - gx, p[1] - gy)
                if d <= bd: bj, bd = i, d
            if bj is not None: usedr.add(bj); pr[j] = bj
        for j, g in enumerate(grows):
            gtile = str(g["tile"])
            raw_ok = j in pr and raw[pr[j]][2] == gtile
            vis_ok = j in pv and vis[pv[j]][2] == gtile
            if not (raw_ok and not vis_ok): continue
            n += 1
            if n > limit: continue
            if j in pv:
                r = vis[pv[j]][3]; tr = snap["trs"].get(r.get("track_id"), {})
                print(f"[WRONG] t={snap['t']:.1f} gt={gtile}({g['cx']},{g['cy']}) out={r.get('tile')} det={r.get('det_tile')} cls={r.get('cls_tile')}/{r.get('cls_conf')} skipped={r.get('cls_skipped')} tid={r.get('track_id')} src={r.get('source')} | tr={tr}")
            else:
                gx, gy = float(g["cx"]), float(g["cy"])
                cand = sorted([(math.hypot(p[0]-gx, p[1]-gy), p[2], p[3].get("tile"), p[3].get("tentative"), p[3].get("track_id")) for p in vis])[:1]
                allc = sorted([(math.hypot(p[0]-gx, p[1]-gy), p[2], p[3].get("tile"), p[3].get("tentative"), p[3].get("track_id"), p[3].get("det_conf")) for p in [((r["box"][0]+r["box"][2])/2,(r["box"][1]+r["box"][3])/2,str(r.get("tile") or ""),r) for r in snap["all"]]])[:2]
                print(f"[MISS ] t={snap['t']:.1f} gt={gtile}({g['cx']},{g['cy']}) nearest_vis={[(round(d),t2,t3,tent,tid) for d,t2,t3,tent,tid in cand]} all={[(round(d),t2,t3,tent,tid,dc) for d,t2,t3,tent,tid,dc in allc]}")
    print("total raw_ok_vis_bad:", n)

if __name__ == "__main__":
    main()
