# -*- coding: utf-8 -*-
"""统一 A/B：no_dsl（纯生产过滤链） vs cur_dsl（当前默认账本） vs v2（新原型）。"""
from __future__ import annotations

import collections
import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
sys.path.insert(0, str(HERE))

import numpy as np

import eval_dynamic_ab as E
import replay_baseline as RB
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.dead_slots import DeadSlotLedger
from mahjong.fp_filter_cand import apply_fp_filter
from mahjong.glasses import load_ruleset_config
from mahjong.live_correct import _exclude_meldzone_ledger_rows
from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.rules import get_tile_spec
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known
from proto_v2 import DeadSlotLedgerV2


def load_holdout(step: float = 0.9) -> list[dict]:
    return pickle.loads((LIVE / "cache_dyn_280_320.pkl").read_bytes())


def make_live_track_states(mem) -> list[dict]:
    out = []
    for tr in list(mem._tracks.values()):
        lbl = tr.label or (mem._top(tr)[0] if tr.votes else "")
        out.append({
            "track_id": tr.track_id, "tile": lbl, "box": list(tr.box) if tr.box else None,
            "locked": tr.label is not None, "tentative": tr.state == "tentative",
            "occluded": tr.state == "occluded", "misses": tr.misses, "removed": tr.removed,
            "hidden": tr.hidden, "claimed": tr.claimed, "meld_id": tr.meld_id,
            "predeal": bool(mem._is_predeal(tr)), "user": tr.user_fixed,
            "first_t": tr.first_t, "seq": tr.seq,
        })
    return out


def run_one(items: list[dict], mode: str, ledger_kw=None) -> dict:
    rules = load_ruleset_config("hainan_mahjong")
    spec = get_tile_spec(rules)
    copies_map = {str(k): int(v) for k, v in spec.copies.items()}
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    ledger = None
    if mode == "cur_dsl":
        ledger = DeadSlotLedger()
    elif mode == "v2":
        ledger = DeadSlotLedgerV2(**(ledger_kw or {}))

    frames = []
    max_counts: dict[str, int] = {}
    over4_frames = 0
    peak_total = 0
    dead_snapshots = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        tracked = mem.rows()
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
        h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
        if ledger is not None:
            kw = dict(
                turn=mem.summary(), melds=[dict(m) for m in mem.melds[-6:]],
                copies=copies_map, own_hand=list(hand) if (hand and len(hand) >= 10) else (),
            )
            if mode == "v2":
                kw["motion"] = motion
                kw["live_tracks"] = make_live_track_states(mem)
            h = ledger.update(h, float(t), **kw)
        unowned = [
            r for r in h
            if not r.get("meld") and not r.get("predeal") and not r.get("claimed")
            and str(r.get("tile") or "") not in ("", "?")
            and not (r.get("tentative") and not r.get("confirmed"))
        ]
        cnt = collections.Counter(str(r["tile"]) for r in unowned)
        for k, v in cnt.items():
            max_counts[k] = max(max_counts.get(k, 0), v)
        if any(v > 4 for v in cnt.values()):
            over4_frames += 1
        peak_total = max(peak_total, len(unowned))
        frames.append((float(t), unowned))

    # churn: 相邻帧移除 / 改名 / 顺序反转
    prev = None
    rem = ren = inv = trans = 0
    for _, rr in frames:
        cur = [((r["box"][0]+r["box"][2])/2, (r["box"][1]+r["box"][3])/2, str(r["tile"])) for r in rr]
        if prev is not None:
            trans += 1
            used = set()
            pairs = []
            for i, (px, py, pt) in enumerate(prev):
                bj, bd = None, 45.0
                for j, (cx, cy, ct) in enumerate(cur):
                    if j in used:
                        continue
                    d = math.hypot(px-cx, py-cy)
                    if d <= bd:
                        bd, bj = d, j
                if bj is None:
                    rem += 1
                else:
                    used.add(bj)
                    pairs.append((i, bj))
                    if prev[i][2] != cur[bj][2]:
                        ren += 1
            now_seq = [b for _, b in sorted(pairs)]
            inv += sum(1 for a in range(len(now_seq)) for b in range(a+1, len(now_seq)) if now_seq[a] > now_seq[b])
        prev = cur

    return {
        "frames": frames,
        "gt_64_99": RB.eval_gt(frames, 64, 99),
        "gt_120": RB.eval_gt(frames, 119.5, 120.5),
        "gt_280_320": RB.eval_gt(frames, 280, 320),
        "over4_frames": over4_frames,
        "peak_total": peak_total,
        "max_counts_top8": dict(sorted(max_counts.items(), key=lambda kv: -kv[1])[:8]),
        "max_over4": {k: v for k, v in max_counts.items() if v > 4},
        "churn_per_100": {
            "removed": round(rem * 100.0 / max(1, trans), 1),
            "renamed": round(ren * 100.0 / max(1, trans), 1),
            "inversions": round(inv * 100.0 / max(1, trans), 1),
        },
    }


def compact(r):
    return {k: v for k, v in r.items() if k != "frames"}


def main():
    res = {}
    items_dense = RB.load_items(0.3)
    items_09 = RB.load_items(0.9)
    items_hold = load_holdout()

    configs = [
        ("dense0.3_40_145", items_dense, ["no_dsl", "cur_dsl", "v2"]),
        ("cadence0.9_40_145", items_09, ["no_dsl", "cur_dsl", "v2"]),
    ]
    for seg_name, items, modes in configs:
        for m in modes:
            r = run_one(items, m)
            res[f"{seg_name}/{m}"] = compact(r)
            print(f"\n=== {seg_name} / {m} ===")
            print(json.dumps(compact(r), ensure_ascii=False, indent=2), flush=True)
        # holdout 280-320 只做参考检验，不据其调参
        for m in ["no_dsl", "cur_dsl", "v2"]:
            r = run_one(items_hold, m)
            res[f"holdout_280_320/{m}"] = compact(r)
            print(f"\n=== holdout_280_320 / {m} (仅验证不调参) ===")
            print(json.dumps({k: r[k] for k in ("gt_280_320", "over4_frames", "peak_total", "max_counts_top8", "churn_per_100")}, ensure_ascii=False, indent=2), flush=True)

    (HERE / "ab_compare_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved ab_compare_result.json")


if __name__ == "__main__":
    main()
