# -*- coding: utf-8 -*-
"""纯展示顺序稳定器（修正版）：每行携带锚点 key，matched 行按上一帧 key 顺序排列（保证持久行相对顺序不变 -> inv~0），
新行追加到末尾（按 x 或 y 不重要，追加不改变已有行的相对顺序）。"""
from __future__ import annotations
import math, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(LIVE))
import dead_ledger_eval_lib as L

DATA = pickle.loads((LIVE / "main_view_cands.pkl").read_bytes())

def stabilize_order(frames, *, hide_occluded=False, hide_states=(), match_px=35.0, new_pos="end"):
    key_pos = {}  # anchor key -> (cx, cy, last_t)
    prev_keys = []  # ordered list of keys in previous output
    next_key = 1
    out = []
    for f in frames:
        t = f["t"]
        cands = []
        for r in f["prod"]:
            if r.get("meld") or r.get("claimed") or r.get("predeal"):
                continue
            ts = str(r.get("track_state") or "")
            if (hide_occluded and ts == "occluded") or ts in hide_states:
                continue
            tile = str(r.get("tile") or "")
            b = r.get("box") or []
            if tile in ("", "?") or len(b) < 4:
                continue
            cands.append({"tile": tile, "box": [float(v) for v in b],
                          "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0})
        pairs = []
        for k, (ax, ay, lt) in key_pos.items():
            if t - lt > 6.0:
                continue
            for ci, c in enumerate(cands):
                d = math.hypot(ax - c["cx"], ay - c["cy"])
                if d <= match_px:
                    pairs.append((d, k, ci))
        pairs.sort(key=lambda x: x[0])
        used_k, used_c, cand_key = set(), set(), {}
        for d, k, ci in pairs:
            if k in used_k or ci in used_c:
                continue
            used_k.add(k); used_c.add(ci)
            cand_key[ci] = k
            key_pos[k] = (cands[ci]["cx"], cands[ci]["cy"], t)
        # unmatched candidates get new key
        for ci, c in enumerate(cands):
            if ci not in cand_key:
                cand_key[ci] = -next_key
                key_pos[cand_key[ci]] = (c["cx"], c["cy"], t)
                next_key += 1
        key_pos = {k: v for k, v in key_pos.items() if t - v[2] <= 6.0}
        # order by prev_keys position for matched keys; new keys appended (never reorders surviving keys)
        prev_rank = {k: i for i, k in enumerate(prev_keys)}
        # negative placeholder to know new keys
        ks = [cand_key[ci] for ci in range(len(cands))]
        matched_sorted = sorted([k for k in ks if k in prev_rank], key=lambda k: prev_rank[k])
        if new_pos == "end":
            ordered_keys = matched_sorted + [k for k in ks if k not in prev_rank]
        else:
            ordered_keys = sorted(ks, key=lambda k: prev_rank.get(k, len(prev_keys) + (ks.index(k) * 1e-3)))
        by_key = {cand_key[ci]: cands[ci] for ci in range(len(cands))}
        result = [{"tile": by_key[k]["tile"], "box": by_key[k]["box"]} for k in ordered_keys]
        prev_keys = list(ordered_keys)
        out.append((t, result))
    return out

for label, kw in [
    ("order_only_mp35_end", dict(hide_occluded=False, match_px=35.0, new_pos="end")),
    ("order_only_mp35_end2", dict(hide_occluded=False, match_px=35.0, new_pos="end")),
    ("hide_occ_order_mp35_end", dict(hide_occluded=True, match_px=35.0, new_pos="end")),
    ("order_only_mp25_end", dict(hide_occluded=False, match_px=25.0, new_pos="end")),
    ("hide_occ_order_mp25_end", dict(hide_occluded=True, match_px=25.0, new_pos="end")),
]:
    if label == "order_only_mp35_end2":
        kw["new_pos"] = "x"
    res = {cn: stabilize_order(DATA[cn], **kw) for cn, _, _ in L.CACHE_SPECS}
    print(label)
    for cn, seg, tag in L.CACHE_SPECS:
        r = L.eval_frames(res[cn], seg)
        ch = r["churn"]
        print(f"  {tag:18s} P={r['precision']:.4f} R={r['recall']:.4f} top1={r['top1']:.4f} correct={r['correct']} pred={r['pred_rows']} "
              f"rm={ch['removed_events']} rn={ch['renamed_at_pos_events']} inv={ch['order_inversions']}")
