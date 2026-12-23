# -*- coding: utf-8 -*-
"""对比“单帧分类上限”与“经过 TableMemory 后的输出”，定位记忆层丢分在哪：
  - 单帧对、记忆错：锁定牌名与当前分类不一致（旧牌名/错误 reid/refresh）
  - 单帧对、记忆漏：行被过滤（tentative/?/zone 合并）或框位置偏离 >45px
  - 单帧漏、记忆对：轨迹跨帧补回（移动中的牌）
用法：python diag_gap.py 40:100 [variant]
"""
from __future__ import annotations
import math, pickle, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dynamic_ab import load_gt, make_memory, _strip_cls, MATCH_PX, TOL_S

def _pair(preds, gts):
    """preds: list[(cx,cy,tile,extra)], gts: list[dict] -> dict gt_idx->pred_idx"""
    used = set(); out = {}
    for j, g in enumerate(gts):
        gx, gy = float(g["cx"]), float(g["cy"])
        bj, bd = None, MATCH_PX
        for i, p in enumerate(preds):
            if i in used: continue
            d = math.hypot(p[0] - gx, p[1] - gy)
            if d <= bd: bj, bd = i, d
        if bj is not None:
            used.add(bj); out[j] = bj
    return out

def main():
    seg = tuple(float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "40:100").split(":"))
    variant = sys.argv[2] if len(sys.argv) > 2 else "G"
    mode = sys.argv[3] if len(sys.argv) > 3 else "budget:4"
    strong = (sys.argv[4] if len(sys.argv) > 4 else "0") == "1"
    tent_min = float(sys.argv[5]) if len(sys.argv) > 5 else 999.0
    cache = ROOT / "outputs" / "pkg_live" / f"cache_dyn_{int(seg[0])}_{int(seg[1])}.pkl"
    items = pickle.loads(cache.read_bytes())
    gt = load_gt()
    from mahjong.vision_auto import _box_in_known
    mem = make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=strong)
    snaps = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        if mode == "all":
            ids = mem.pick_recheck_ids(t, 999)
            known = []
        else:
            b = int(mode.split(":")[1]) if mode.startswith("budget:") else 0
            ids = mem.pick_recheck_ids(t, b) if b > 0 else []
            known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = []
        for r in rows:
            rows_in.append(_strip_cls(r) if _box_in_known(r["box"], known) else dict(r))
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        visible = [r for r in tracked if r.get("tile") != "?"
                   and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= tent_min)]
        snaps.append({"t": t, "raw": rows, "visible": visible, "all": tracked,
                      "tracks": {tid: (tr.label, tr.label_source, tr.locked if hasattr(tr,'locked') else None,
                                       tr.moving, tr.moved, tr.reid_active, tr.hits, tr.misses, tr.state)
                                 for tid, tr in mem._tracks.items()}})
    c = Counter(); why = Counter(); miss_why = Counter(); wrong_pairs = Counter()
    for gt_t, grows in sorted(gt.items()):
        s = gt_t / 1000.0
        if not (seg[0] <= s <= seg[1]): continue
        snap = min(snaps, key=lambda x: abs(x["t"] - s))
        if abs(snap["t"] - s) > TOL_S: continue
        raw = [((r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2, str(r.get("tile") or ""), r) for r in snap["raw"]]
        vis = [((r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2, str(r.get("tile") or ""), r) for r in snap["visible"]]
        allr = [((r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2, str(r.get("tile") or ""), r) for r in snap["all"]]
        pr = _pair(raw, grows); pv = _pair(vis, grows); pa = _pair(allr, grows)
        for j, g in enumerate(grows):
            gtile = str(g["tile"])
            raw_ok = j in pr and raw[pr[j]][2] == gtile
            vis_ok = j in pv and vis[pv[j]][2] == gtile
            if raw_ok and vis_ok:
                c["both_ok"] += 1
            elif raw_ok and not vis_ok:
                if j in pv:
                    c["raw_ok_vis_wrong"] += 1
                    r = vis[pv[j]][3]
                    wrong_pairs[(gtile, vis[pv[j]][2])] += 1
                    why[(str(r.get("source")), bool(r.get("locked")), bool(r.get("cls_skipped")), r.get("label_source"))] += 1
                else:
                    if j in pa:
                        c["raw_ok_filtered"] += 1
                        r = allr[pa[j]][3]
                        miss_why[(r.get("tentative"), r.get("tile"), r.get("zone"), r.get("source"))] += 1
                    else:
                        c["raw_ok_vis_miss"] += 1
                        # 最近 visible 行距离
                        gx, gy = float(g["cx"]), float(g["cy"])
                        if vis:
                            d = min(math.hypot(p[0] - gx, p[1] - gy) for p in vis)
                            miss_why[("nearest>45", "<=90" if d <= 90 else ">90")] += 1
                        else:
                            miss_why[("no_rows",)] += 1
            elif not raw_ok and vis_ok:
                c["raw_miss_vis_ok"] += 1
            else:
                c["both_bad"] += 1
    print("variant", variant, dict(c))
    print("raw_ok_vis_wrong by (source,locked,cls_skipped,label_source):", why.most_common(12))
    print("raw_ok_filtered why:", miss_why.most_common(12))
    print("wrong pairs:", [[f"{a}->{b}", n] for (a, b), n in wrong_pairs.most_common(12)])

if __name__ == "__main__":
    main()
