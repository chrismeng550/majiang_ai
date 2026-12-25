# -*- coding: utf-8 -*-
"""第二轮视图层精调：exit_s=0（信任生产内部 8 帧 stale 淘汰，不外挂复活迟滞）+
稳定槽位顺序锚点 + 可选遮挡态隐藏 + 可选牌名防抖（窗口内多数决，非永久 sticky）。"""
from __future__ import annotations
import json, math, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L
from mahjong.table_memory import warp_box

DATA = pickle.loads((LIVE / "main_view_cands.pkl").read_bytes())


def simulate(frames, p):
    match_px = p.get("match_px", 28.0)
    rebind_px = p.get("rebind_px", 22.0)
    rebind_s = p.get("rebind_s", 20.0)
    hide_occluded = p.get("hide_occluded", False)
    label_window = p.get("label_window", 1)  # 1 = follow; 3 = 最近 3 次观测中众数（>=2 才改）
    slots = []
    anchors = []
    next_order = 1
    next_lid = 1
    out = []
    for f in frames:
        t = f["t"]
        motion = f.get("motion")
        cands = []
        for r in f["prod"]:
            if r.get("meld") or r.get("claimed") or r.get("predeal"):
                continue
            if hide_occluded and r.get("track_state") == "occluded":
                continue
            tile = str(r.get("tile") or "")
            b = r.get("box") or []
            if tile in ("", "?") or len(b) < 4:
                continue
            cands.append({"track_id": r.get("track_id"), "tile": tile, "box": [float(v) for v in b],
                          "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0})
        for s in slots:
            if motion is not None:
                wb = warp_box(s["box"], motion)
                if wb:
                    s["box"] = wb
                    s["cx"] = (wb[0] + wb[2]) / 2.0
                    s["cy"] = (wb[1] + wb[3]) / 2.0

        pairs = []
        for si, s in enumerate(slots):
            for ci, c in enumerate(cands):
                d = math.hypot(s["cx"] - c["cx"], s["cy"] - c["cy"])
                if d <= match_px:
                    pairs.append((d, si, ci))
        pairs.sort(key=lambda x: x[0])
        used_s, used_c = set(), set()
        matched_now = set()
        for _, si, ci in pairs:
            if si in used_s or ci in used_c:
                continue
            used_s.add(si); used_c.add(ci)
            s, c = slots[si], cands[ci]
            matched_now.add(si)
            s["box"] = list(c["box"]); s["cx"], s["cy"] = c["cx"], c["cy"]
            s["track_id"] = c["track_id"]
            if label_window <= 1:
                s["tile"] = c["tile"]
            else:
                s["recent"].append(c["tile"])
                s["recent"] = s["recent"][-label_window:]
                # majority among recent: only switch if top label has > len/2 votes
                from collections import Counter
                top, cnt = Counter(s["recent"]).most_common(1)[0]
                if cnt * 2 > len(s["recent"]):
                    s["tile"] = top

        still = []
        for si, s in enumerate(slots):
            if si not in matched_now:
                anchors.append((s["cx"], s["cy"], s["order"], t))
            else:
                still.append(s)
        slots = still
        anchors[:] = [a for a in anchors if t - a[3] <= rebind_s]

        for ci, c in enumerate(cands):
            if ci in used_c:
                continue
            ord_val = None
            best_a, bda = None, rebind_px
            for a in anchors:
                da = math.hypot(a[0] - c["cx"], a[1] - c["cy"])
                if da <= bda:
                    bda, best_a = da, a
            if best_a is not None:
                ord_val = best_a[2]
                anchors.remove(best_a)
            else:
                ord_val = next_order
                next_order += 1
            slots.append({
                "lid": next_lid, "order": ord_val, "tile": c["tile"],
                "box": list(c["box"]), "cx": c["cx"], "cy": c["cy"],
                "track_id": c["track_id"], "recent": [c["tile"]],
            })
            next_lid += 1

        slots_out = sorted(slots, key=lambda s: (s["order"], s["lid"]))
        out.append((t, [{"tile": s["tile"], "box": list(s["box"]), "track_id": s["track_id"]} for s in slots_out]))
    return out


def summarize(res):
    summary = {}
    for (cache_name, seg, tag) in L.CACHE_SPECS:
        r = L.eval_frames(res[cache_name], seg)
        summary[tag] = {
            "P": r["precision"], "R": r["recall"], "top1": r["top1"],
            "correct": r["correct"], "pred": r["pred_rows"],
            "rm": r["churn"]["removed_events"], "rn": r["churn"]["renamed_at_pos_events"],
            "inv": r["churn"]["order_inversions"],
        }
    return summary


def main():
    results = {}
    for hide_occluded in (False, True):
        for match_px in (22.0, 28.0, 36.0):
            for label_window in (1, 3):
                for rebind_px in (15.0, 25.0):
                    cfg = {"hide_occluded": hide_occluded, "match_px": match_px,
                           "label_window": label_window, "rebind_px": rebind_px}
                    name = f"occ{int(hide_occluded)}_mp{int(match_px)}_lw{label_window}_rb{int(rebind_px)}"
                    res = {cn: simulate(DATA[cn], dict(cfg)) for cn, _, _ in L.CACHE_SPECS}
                    s = summarize(res)
                    results[name] = s
                    d, sp, h = s["40-100 dense"], s["40-100 sparse"], s["280-320 holdout"]
                    print(f"{name:30s} D P={d['P']:.4f} R={d['R']:.4f} rm={d['rm']:2d} rn={d['rn']:2d} inv={d['inv']:2d} | "
                          f"S P={sp['P']:.4f} R={sp['R']:.4f} rm={sp['rm']:2d} rn={sp['rn']:2d} inv={sp['inv']:2d} | "
                          f"H P={h['P']:.4f} R={h['R']:.4f} rm={h['rm']:2d} rn={h['rn']:2d} inv={h['inv']:2d}", flush=True)
    (LIVE / "main_view_policy_sweep2.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
