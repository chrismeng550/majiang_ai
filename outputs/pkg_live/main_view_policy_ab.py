# -*- coding: utf-8 -*-
"""基于缓存的 TableMemory 轨迹行做毫秒级视图层策略 A/B：
A. 无状态行过滤（按 track_state / locked / hits 过滤高污染行）；
B. 幂等迟滞槽位视图（自检：enter_min_n=1 & exit_s=0 & label_mode=follow 必须精确复现基线 P/R/correct，
   且 order_inversions == 0）。
"""
from __future__ import annotations
import json, math, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L
from mahjong.table_memory import warp_box
from mahjong.table_regions import meld_zone_of_box

DATA = pickle.loads((LIVE / "main_view_cands.pkl").read_bytes())


def base_filter(rows):
    out = []
    for r in rows:
        if r.get("meld") or r.get("claimed") or r.get("predeal"):
            continue
        out.append(r)
    return out


def pass_clean(frames, pred):
    out = []
    for f in frames:
        rows = []
        for r in base_filter(f["prod"]):
            if pred is not None and not pred(r):
                continue
            rows.append({"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")})
        out.append((f["t"], rows))
    return out


def _mul_affine(m_acc, m):
    import numpy as np
    a = np.asarray(m_acc, dtype=np.float64)
    if a.shape == (2, 3):
        a = np.vstack([a, [0.0, 0.0, 1.0]])
    b = np.asarray(m, dtype=np.float64)
    if b.shape == (2, 3):
        b = np.vstack([b, [0.0, 0.0, 1.0]])
    c = b @ a  # m_acc maps last_seen->now_prev, m maps prev->now => m @ m_acc
    return c if np.asarray(m_acc).shape == (3, 3) else c[:2, :]


def simulate(frames, p):
    match_px = p.get("match_px", 38.0)
    enter_min_n = p.get("enter_min_n", 1)
    enter_win_s = p.get("enter_win_s", 2.5)
    exit_s = p.get("exit_s", 0.0)
    label_mode = p.get("label_mode", "follow")
    filter_pred = p.get("filter_pred")
    update_pos = p.get("update_pos", True)

    slots = []       # active display slots (including not-yet-expired missing ones)
    pending = []     # candidate clusters not yet admitted
    anchors = []     # retired slots' (cx, cy, order, retire_t) for order reuse on re-admission
    rebind_px = p.get("rebind_px", 30.0)
    rebind_s = p.get("rebind_s", 20.0)
    next_order = 0
    next_lid = 1
    out = []
    for f in frames:
        t = f["t"]
        motion = f.get("motion")
        cands = []
        for r in base_filter(f["prod"]):
            if filter_pred is not None and not filter_pred(r):
                continue
            b = list(r["box"])
            cands.append({
                "track_id": r.get("track_id"), "tile": str(r.get("tile") or ""),
                "box": b, "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0,
                "locked": bool(r.get("locked")),
            })

        # warp unmatched slots from their last warp time to now
        for s in slots:
            if motion is not None and s["last_t"] < t - 1e-6:
                wb = warp_box(s["box"], motion)
                if wb:
                    s["box"] = wb
                    s["cx"] = (wb[0] + wb[2]) / 2.0
                    s["cy"] = (wb[1] + wb[3]) / 2.0
            s["last_t"] = t

        # 1:1 greedy match slots <-> candidates: pure nearest distance (ties prefer same track_id)
        pairs = []
        for si, s in enumerate(slots):
            for ci, c in enumerate(cands):
                d = math.hypot(s["cx"] - c["cx"], s["cy"] - c["cy"])
                if d <= match_px:
                    same_tid = 0 if (s["track_id"] is not None and s["track_id"] == c["track_id"]) else 1
                    pairs.append((round(d, 3), same_tid, si, ci))
        pairs.sort(key=lambda x: (x[0], x[1]))
        used_s, used_c = set(), set()
        matched_slot_now = set()
        for _, _, si, ci in pairs:
            if si in used_s or ci in used_c:
                continue
            used_s.add(si); used_c.add(ci)
            s, c = slots[si], cands[ci]
            s["miss_since"] = None
            s["last_seen_t"] = t
            matched_slot_now.add(si)
            if update_pos:
                s["box"] = list(c["box"])
                s["cx"], s["cy"] = c["cx"], c["cy"]
            if label_mode == "follow" or (label_mode == "sticky_until_locked" and not s.get("label_pinned")):
                s["tile"] = c["tile"]
                if label_mode == "sticky_until_locked" and c["locked"]:
                    s["label_pinned"] = True
            s["track_id"] = c["track_id"]

        # unmatched slots: set miss_since or expire
        still = []
        for si, s in enumerate(slots):
            if si not in matched_slot_now:
                if s.get("miss_since") is None:
                    s["miss_since"] = t
                if exit_s <= 0.0 or (t - s["miss_since"]) > exit_s:
                    anchors.append((s["cx"], s["cy"], s["order"], t))
                    continue
            still.append(s)
        slots = still

        # unmatched candidates -> pending clusters (strict 1:1 per frame so two tiles never merge into one slot)
        unmatched_c = [cands[ci] for ci in range(len(cands)) if ci not in used_c]
        ppairs = []
        for pi, pd in enumerate(pending):
            for ci, c in enumerate(unmatched_c):
                d = math.hypot(pd["cx"] - c["cx"], pd["cy"] - c["cy"])
                if d <= match_px:
                    ppairs.append((d, pi, ci))
        ppairs.sort(key=lambda x: x[0])
        used_p, used_uc = set(), set()
        for d, pi, ci in ppairs:
            if pi in used_p or ci in used_uc:
                continue
            used_p.add(pi); used_uc.add(ci)
            pd, c = pending[pi], unmatched_c[ci]
            pd["times"].append(t)
            pd["box"] = list(c["box"])
            pd["cx"], pd["cy"] = c["cx"], c["cy"]
            pd["tile"] = c["tile"]
            pd["track_id"] = c["track_id"]
        for ci, c in enumerate(unmatched_c):
            if ci in used_uc:
                continue
            ord_val = None
            anchors[:] = [a for a in anchors if t - a[3] <= rebind_s]
            best_a, bda = None, rebind_px
            for a in anchors:
                da = math.hypot(a[0] - c["cx"], a[1] - c["cy"])
                if da <= bda:
                    bda, best_a = da, a
            if best_a is not None:
                ord_val = best_a[2]
            else:
                ord_val = next_order
                next_order += 1
            pending.append({
                "cx": c["cx"], "cy": c["cy"], "box": list(c["box"]), "tile": c["tile"],
                "times": [t], "order": ord_val, "track_id": c["track_id"],
                "label_pinned": False,
            })

        # expire pending outside window & admit those meeting enter_min_n
        remain_p = []
        for pd in pending:
            pd["times"] = [x for x in pd["times"] if t - x <= enter_win_s]
            if len(pd["times"]) >= enter_min_n:
                slots.append({
                    "lid": next_lid, "order": pd["order"], "tile": pd["tile"],
                    "box": list(pd["box"]), "cx": pd["cx"], "cy": pd["cy"],
                    "track_id": pd["track_id"], "miss_since": None, "last_t": t, "last_seen_t": t,
                    "label_pinned": bool(label_mode == "sticky_until_locked" and pd["times"]),
                })
                next_lid += 1
            else:
                remain_p.append(pd)
        pending = remain_p

        # display order: fixed slot order (with anchor reuse on re-admission), never re-sorted by t/seq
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
    # 0) identity check for simulate
    ident = {cn: simulate(DATA[cn], {"enter_min_n": 1, "exit_s": 0.0, "label_mode": "follow", "match_px": 45.0})
             for cn, _, _ in L.CACHE_SPECS}
    isum = summarize(ident)
    print("IDENTITY simulate:", json.dumps(isum), flush=True)
    for cn, seg, _ in L.CACHE_SPECS:
        bf = L.baseline_frames(cn)
        ifr = ident[cn]
        assert len(bf) == len(ifr)
        for (tb, rb), (ti, ri) in zip(bf, ifr):
            assert abs(tb - ti) < 1e-6
            mb = sorted((r["tile"], tuple(round(x, 2) for x in r["box"])) for r in L.filter_output_rows(rb))
            mi = sorted((r["tile"], tuple(round(x, 2) for x in r["box"])) for r in L.filter_output_rows(ri))
            assert mb == mi, (tb, mb, mi)

    experiments = []
    # A. stateless filters
    experiments.append(("st_no_occluded", pass_clean, lambda r: r.get("track_state") != "occluded"))
    experiments.append(("st_no_occ_unk", pass_clean, lambda r: r.get("track_state") not in ("occluded", "unknown")))
    experiments.append(("st_no_occ_col", pass_clean, lambda r: r.get("track_state") not in ("occluded", "collision")))
    experiments.append(("st_only_locked", pass_clean, lambda r: bool(r.get("locked"))))
    experiments.append(("st_hits4", pass_clean, lambda r: int(r.get("hits") or 0) >= 4))
    experiments.append(("st_locked_hits4", pass_clean, lambda r: bool(r.get("locked")) and int(r.get("hits") or 0) >= 4))
    experiments.append(("st_no_occ_locked", pass_clean, lambda r: r.get("track_state") != "occluded" and bool(r.get("locked"))))

    print("\n=== A. stateless filters on prod ===", flush=True)
    for name, _, pred in experiments:
        res = {cn: pass_clean(DATA[cn], pred) for cn, _, _ in L.CACHE_SPECS}
        print(name, json.dumps(summarize(res)), flush=True)

    print("\n=== B. hysteresis slots ===", flush=True)
    grids = []
    for enter_min_n in (1, 2, 3):
        for exit_s in (0.0, 1.0, 2.0, 4.0):
            for label_mode in ("follow", "sticky"):
                for match_px in (32.0, 42.0):
                    grids.append((f"h_n{enter_min_n}_ex{exit_s}_{label_mode}_mp{int(match_px)}", {
                        "enter_min_n": enter_min_n, "exit_s": exit_s, "label_mode": label_mode, "match_px": match_px,
                    }))
    # also combine best stateless pre-filter with hysteresis
    for enter_min_n in (1, 2):
        for exit_s in (1.0, 2.0, 4.0):
            for label_mode in ("follow", "sticky"):
                grids.append((f"hocc_n{enter_min_n}_ex{exit_s}_{label_mode}", {
                    "enter_min_n": enter_min_n, "exit_s": exit_s, "label_mode": label_mode, "match_px": 38.0,
                    "filter_pred": lambda r: r.get("track_state") != "occluded",
                }))
    results = {}
    for name, cfg in grids:
        res = {cn: simulate(DATA[cn], dict(cfg)) for cn, _, _ in L.CACHE_SPECS}
        s = summarize(res)
        results[name] = s
        b_d = s["40-100 dense"]; b_s = s["40-100 sparse"]; b_h = s["280-320 holdout"]
        print(f"{name:34s} D P={b_d['P']:.4f} R={b_d['R']:.4f} rm={b_d['rm']:3d} rn={b_d['rn']:3d} inv={b_d['inv']:3d} | "
              f"S P={b_s['P']:.4f} R={b_s['R']:.4f} inv={b_s['inv']:2d} | "
              f"H P={b_h['P']:.4f} R={b_h['R']:.4f} rm={b_h['rm']:3d} rn={b_h['rn']:3d}", flush=True)
    (LIVE / "main_view_policy_ab.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
