# -*- coding: utf-8 -*-
"""分级准入 + 固定槽位顺序 + exit_s=0（不复活已淘汰轨迹）：
高质量候选立即显示（保召回），低质量候选需 2 次确认（挡一次性幽灵），槽位顺序固定。
"""
from __future__ import annotations
import math, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(LIVE))
import dead_ledger_eval_lib as L
from mahjong.table_memory import warp_box

DATA = pickle.loads((LIVE / "main_view_cands.pkl").read_bytes())

def sim(frames, *, match_px=38.0, hide_occluded=False, fast_fn=None, slow_min_n=2, enter_win_s=2.5):
    slots, pending = [], []
    next_order, next_lid = 1, 1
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
                          "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0, "raw": r})
        for s in slots:
            if motion is not None:
                wb = warp_box(s["box"], motion)
                if wb:
                    s["box"] = wb; s["cx"] = (wb[0]+wb[2])/2; s["cy"] = (wb[1]+wb[3])/2
        pairs = []
        for si, s in enumerate(slots):
            for ci, c in enumerate(cands):
                d = math.hypot(s["cx"] - c["cx"], s["cy"] - c["cy"])
                if d <= match_px:
                    pairs.append((d, si, ci))
        pairs.sort(key=lambda x: x[0])
        used_s, used_c = set(), set()
        for _, si, ci in pairs:
            if si in used_s or ci in used_c: continue
            used_s.add(si); used_c.add(ci)
            s, c = slots[si], cands[ci]
            s["box"] = list(c["box"]); s["cx"], s["cy"] = c["cx"], c["cy"]
            s["tile"] = c["tile"]; s["track_id"] = c["track_id"]; s["last_t"] = t
        slots = [s for si, s in enumerate(slots) if si in used_s]  # exit_s = 0: only matched survive

        unmatched = [cands[ci] for ci in range(len(cands)) if ci not in used_c]
        # match pending 1:1
        pp = []
        for pi, pd in enumerate(pending):
            for ui, c in enumerate(unmatched):
                d = math.hypot(pd["cx"]-c["cx"], pd["cy"]-c["cy"])
                if d <= match_px: pp.append((d, pi, ui))
        pp.sort(key=lambda x: x[0])
        up, uu, hit_u = set(), set(), set()
        for d, pi, ui in pp:
            if pi in up or ui in uu: continue
            up.add(pi); uu.add(ui); hit_u.add(ui)
            pd, c = pending[pi], unmatched[ui]
            if t - pd["last_t"] <= enter_win_s:
                pd["n"] += 1
            else:
                pd["n"] = 1
            pd["last_t"] = t
            pd["box"] = list(c["box"]); pd["cx"], pd["cy"] = c["cx"], c["cy"]
            pd["tile"] = c["tile"]; pd["track_id"] = c["track_id"]; pd["raw"] = c["raw"]
        for ui, c in enumerate(unmatched):
            if ui in uu: continue
            pending.append({"n": 1, "last_t": t, "box": list(c["box"]), "cx": c["cx"], "cy": c["cy"],
                            "tile": c["tile"], "track_id": c["track_id"], "order": next_order, "raw": c["raw"]})
            next_order += 1
        keep_p = []
        for pd in pending:
            is_fast = bool(fast_fn(pd["raw"])) if fast_fn is not None else False
            if is_fast or pd["n"] >= slow_min_n:
                slots.append({"lid": next_lid, "order": pd["order"], "tile": pd["tile"],
                              "box": list(pd["box"]), "cx": pd["cx"], "cy": pd["cy"], "track_id": pd["track_id"]})
                next_lid += 1
            elif t - pd["last_t"] <= enter_win_s:
                keep_p.append(pd)
        pending = keep_p
        slots_out = sorted(slots, key=lambda s: (s["order"], s["lid"]))
        out.append((t, [{"tile": s["tile"], "box": list(s["box"]), "track_id": s["track_id"]} for s in slots_out]))
    return out

PREDs = {
    "none": None,
    "locked": lambda r: bool(r.get("locked")),
    "stable_or_locked": lambda r: bool(r.get("locked")) or r.get("track_state") == "stable",
    "hits4_or_locked": lambda r: int(r.get("hits") or 0) >= 4 or bool(r.get("locked")),
    "hits3": lambda r: int(r.get("hits") or 0) >= 3,
    "hits2": lambda r: int(r.get("hits") or 0) >= 2,
}
for occ in (False, True):
    for pname, pfn in PREDs.items():
        for mp in (30.0, 42.0):
            for slow_n in (2, 3):
                res = {cn: sim(DATA[cn], match_px=mp, hide_occluded=occ, fast_fn=pfn, slow_min_n=slow_n)
                       for cn, _, _ in L.CACHE_SPECS}
                vals = []
                for cn, seg, tag in L.CACHE_SPECS:
                    r = L.eval_frames(res[cn], seg)
                    ch = r["churn"]
                    vals.append(f"P={r['precision']:.4f} R={r['recall']:.4f} rm={ch['removed_events']:2d} rn={ch['renamed_at_pos_events']:2d} inv={ch['order_inversions']:2d}")
                print(f"occ={int(occ)} fast={pname:18s} mp={int(mp):2d} slowN={slow_n} | D {vals[0]} | S {vals[1]} | H {vals[2]}", flush=True)
