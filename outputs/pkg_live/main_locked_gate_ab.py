# -*- coding: utf-8 -*-
"""只收紧已锁名静止轨迹关联门控（locked_gate）的离线 A/B，保护运动轨迹跟踪能力。"""
from __future__ import annotations
import json, multiprocessing as mp, pickle, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L
import eval_dynamic_ab as E
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.table_memory import TableMemory
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

OUT = LIVE / "main_locked_gate_ab.json"
_ORIG_MS = TableMemory._match_score
_ITEMS = {}
_GT = None


def make_ms(v):
    g_locked = v.get("locked_gate")
    only_settled = bool(v.get("only_settled", False))
    not_moved = v.get("not_moved", False)

    def _ms(self, box, ref, tr=None):
        if g_locked is not None and tr is not None and getattr(tr, "label", None) is not None:
            ok = True
            if not bool(getattr(tr, "moving", False)):
                pass
            else:
                ok = False
            if only_settled and not bool(getattr(tr, "settled", False)):
                ok = False
            if not_moved and bool(getattr(tr, "moved", False)):
                ok = False
            if ok:
                old = self.gate
                self.gate = float(g_locked)
                try:
                    return _ORIG_MS(self, box, ref, tr)
                finally:
                    self.gate = old
        return _ORIG_MS(self, box, ref, tr)
    return _ms


def make_sf(v):
    sf_max_delta = v.get("sf_max_delta")
    if sf_max_delta is None:
        return None
    orig_sf_fn = TableMemory._maybe_refresh_label

    def _sf(self, tr, d, t, delta):
        orig = self.strong_refresh
        try:
            if float(delta) > float(sf_max_delta):
                self.strong_refresh = False
            orig_sf_fn(self, tr, d, t, delta)
        finally:
            self.strong_refresh = orig
    return _sf


def run_one(cache_name: str, seg: tuple[float, float], v: dict) -> dict:
    global _GT
    items = pickle.loads((LIVE / cache_name).read_bytes())
    orig_ms = TableMemory._match_score
    orig_sf = TableMemory._maybe_refresh_label
    TableMemory._match_score = make_ms(v)
    sf_fn = make_sf(v)
    if sf_fn is not None:
        TableMemory._maybe_refresh_label = sf_fn
    try:
        mem = E.make_memory(
            row_box_mode="current", refresh_moved=True, strong_refresh=True,
            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
            meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
        )
        hud_frames, phase_frames = [], []
        prev_locked, locked_chg = {}, 0
        for it in items:
            t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
            ids = mem.pick_recheck_ids(t, 4)
            known = mem.locked_boxes(motion, exclude_ids=ids)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
            vis = [r for r in tracked if r.get("tile") != "?"
                   and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= 0.30)]
            phase_frames.append({"t": float(t), "rows": [
                {"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []), "det": "",
                 "cx": round((r["box"][0] + r["box"][2]) / 2.0, 1),
                 "cy": round((r["box"][1] + r["box"][3]) / 2.0, 1)} for r in vis if len(r.get("box") or []) >= 4
            ]})
            h = mem.history_rows()
            cur_locked = {r["track_id"]: str(r.get("tile") or "") for r in h if r.get("locked")}
            locked_chg += sum(1 for tid, tl in cur_locked.items() if tid in prev_locked and prev_locked[tid] != tl)
            prev_locked = cur_locked
            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            h2 = _drop_stale_occluded_history(h, all_tr, max_misses=8)
            h2 = _filter_hand_band_history(h2, [], 1920, 1080)
            h2 = [r for r in h2 if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
            hud_frames.append((float(t), [{"tile": str(r.get("tile") or ""), "box": r["box"]} for r in h2]))
    finally:
        TableMemory._match_score = orig_ms
        TableMemory._maybe_refresh_label = orig_sf

    if _GT is None:
        _GT = E.load_gt()
    r_hud = L.eval_frames(hud_frames, seg)
    r_hud.pop("per_snapshot", None)
    r_ph = E.eval_snaps(phase_frames, _GT, seg)
    r_hud["locked_label_changes"] = locked_chg
    r_hud["v3_all"] = r_ph["all_correct_rate"]
    r_hud["v3_recall"] = r_ph["recall"]
    r_hud["v3_top1"] = r_ph["top1"]
    r_hud["rm"], r_hud["rn"], r_hud["inv"] = r_hud["churn"]["removed_events"], r_hud["churn"]["renamed_at_pos_events"], r_hud["churn"]["order_inversions"]
    r_hud.pop("churn", None)
    return r_hud


def _job(arg):
    tag, v = arg[0], arg[1]
    seg_mode = arg[2] if len(arg) > 2 else 'tune'
    if seg_mode == "holdout":
        return tag, v, None, None, run_one("cache_dyn_280_320.pkl", (280, 320), v)
    if len(arg) == 2:
        tag, v = arg
    return tag, v, run_one("cache_dyn_40_100_s3.pkl", (40, 100), v), run_one("cache_dyn_40_100.pkl", (40, 100), v), None


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="tune")
    ap.add_argument("--configs", default="")
    args = ap.parse_args()
    if args.mode == "tune":
        jobs = []
        for g in (0.34, 0.30, 0.26):
            jobs.append((f"locked_g{g}", {"locked_gate": g}))
            jobs.append((f"locked_g{g}+sfd0.25", {"locked_gate": g, "sf_max_delta": 0.25}))
        for g in (0.34, 0.30):
            jobs.append((f"locked_settled_g{g}", {"locked_gate": g, "only_settled": True}))
        jobs.append(("sfd0.25_only", {"sf_max_delta": 0.25}))
        jobs.append(("base", {}))
        res = {}
        with mp.Pool(4) as p:
            for tag, v, rd, rs, _ in p.imap_unordered(_job, jobs):
                res[tag] = {"cfg": v, "dense": rd, "sparse": rs}
                print(f"{tag:22s} | d P={rd['precision']} R={rd['recall']} T={rd['top1']} 改名={rd['locked_label_changes']} rm/ren/inv={rd['rm']}/{rd['rn']}/{rd['inv']} v3={rd['v3_all']} | s P={rs['precision']} R={rs['recall']} T={rs['top1']} v3={rs['v3_all']} rm/ren/inv={rs['rm']}/{rs['rn']}/{rs['inv']}", flush=True)
                OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        cfgs = json.loads(args.configs)
        jobs = [(name, v, "holdout") for name, v in cfgs]
        out = {}
        with mp.Pool(min(4, len(jobs))) as p:
            for tag, v, _, _, rh in p.map(_job, jobs):
                out[tag] = rh
                print(f"[HOLDOUT] {tag:20s} P={rh['precision']} R={rh['recall']} T={rh['top1']} 改名={rh['locked_label_changes']} rm/ren/inv={rh['rm']}/{rh['rn']}/{rh['inv']} v3={rh['v3_all']}", flush=True)
        (LIVE / "main_locked_gate_holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
