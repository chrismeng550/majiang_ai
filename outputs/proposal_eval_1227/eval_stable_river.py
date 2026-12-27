# -*- coding: utf-8 -*-
"""StableRiverLedger 原型评测：稳定性硬指标 + 官方 L.eval_frames P/R/Top1 + 4张红线。"""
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

import dead_ledger_eval_lib as L
import eval_dynamic_ab as E
import replay_baseline as RB
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter
from mahjong.glasses import load_ruleset_config
from mahjong.live_correct import _exclude_meldzone_ledger_rows
from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.rules import get_tile_spec
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known
from proto_stable_river import StableRiverLedger


def make_live_track_states(mem) -> list[dict]:
    out = []
    for tr in list(mem._tracks.values()):
        lbl = tr.label or (mem._top(tr)[0] if tr.votes else "")
        out.append({
            "track_id": tr.track_id, "tile": lbl, "locked_tile": tr.label,
            "confirmed": tr.confirmed,
            "box": list(tr.box) if tr.box else None,
            "locked": tr.label is not None, "tentative": tr.state == "tentative",
            "occluded": tr.state == "occluded", "misses": tr.misses, "removed": tr.removed,
            "hidden": tr.hidden, "retracted": tr.retracted, "claimed": tr.claimed,
            "meld_id": tr.meld_id, "predeal": bool(mem._is_predeal(tr)), "user": tr.user_fixed,
            "first_t": tr.first_t, "seq": tr.seq, "state": tr.state, "hits": tr.hits,
            "collision": tr.collision, "pending_association": tr.pending_association,
        })
    return out


def run_mem_filter(items: list[dict], use_stable: bool, kw=None, use_official_meldzone=True):
    rules = load_ruleset_config("hainan_mahjong")
    spec = get_tile_spec(rules)
    copies_map = {str(k): int(v) for k, v in spec.copies.items()}
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    led = StableRiverLedger(**(kw or {})) if use_stable else None
    frames = []
    raw_list_seq = []   # (t, [(track_id, tile, slot_id, box)]) for strict stability metrics
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
        h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
        if led is not None:
            h = led.update(
                h, t, turn=mem.summary(), melds=[dict(m) for m in mem.melds[-6:]],
                copies=copies_map, own_hand=list(hand) if (hand and len(hand) >= 10) else (),
                motion=motion, live_tracks=make_live_track_states(mem),
            )
        frames.append((t, h))
        u = [
            r for r in h
            if not r.get("meld") and not r.get("predeal") and not r.get("claimed")
            and str(r.get("tile") or "") not in ("", "?")
            and not (r.get("tentative") and not r.get("confirmed"))
        ]
        raw_list_seq.append((t, [(r["track_id"], str(r["tile"])) for r in u], u))
    return frames, raw_list_seq


def stability_metrics(seq):
    lens = []
    shrink_events = 0
    shrink_amount = 0
    grew_events = 0
    ever_seen = set()
    gone_set = set()
    reentry = 0
    prev_ids = set()
    label_changes = 0
    prev_map = {}
    mid_inserts = 0
    new_items_total = 0
    order_violations = 0
    for t, pairs, _ in seq:
        ids = [p[0] for p in pairs]
        cur_set = set(ids)
        lens.append(len(ids))
        if prev_ids:
            prev_len = len(prev_ids)
            if len(ids) < prev_len:
                shrink_events += 1
                shrink_amount += (prev_len - len(ids))
            elif len(ids) > prev_len:
                grew_events += 1
            # 相对顺序：前后都存在的 track_id，顺序是否变化
            common_prev = [i for i in prev_ids_list if i in cur_set]
            common_cur = [i for i in ids if i in prev_ids]
            if common_prev != common_cur:
                order_violations += 1
            # 新出现项的位置：必须都排在所有留存项之后（纯尾部追加）
            retained = [i for i, x in enumerate(ids) if x in prev_ids]
            added_pos = [i for i, x in enumerate(ids) if x not in prev_ids]
            if added_pos and retained and min(added_pos) < max(retained):
                mid_inserts += 1
            new_items_total += len(added_pos)
            for tid in cur_set - prev_ids:
                if tid in gone_set:
                    reentry += 1
            gone_set |= (prev_ids - cur_set)
        prev_ids_list = ids
        prev_ids = cur_set
        cur_map = dict(pairs)
        for tid in (cur_set & set(prev_map)):
            if cur_map[tid] != prev_map[tid]:
                label_changes += 1
        prev_map = cur_map
    return {
        "len_mean": round(sum(lens) / max(1, len(lens)), 2),
        "len_min": min(lens) if lens else 0, "len_max": max(lens) if lens else 0,
        "shrink_events": shrink_events, "shrink_amount": shrink_amount, "grew_events": grew_events,
        "reentry": reentry, "label_changes": label_changes,
        "mid_insert_frames": mid_inserts, "order_violation_frames": order_violations,
        "new_items_total": new_items_total,
    }


def summary_metrics(frames, seg):
    r = L.eval_frames(frames, seg)
    ch = r["churn"]
    over4 = 0
    max_c = 0
    for _, h in frames:
        cnt = collections.Counter(str(x.get("tile")) for x in h if x.get("tile") not in ("", "?", None) and not x.get("meld") and not x.get("claimed"))
        mc = max(cnt.values()) if cnt else 0
        max_c = max(max_c, mc)
        if mc > 4:
            over4 += 1
    return {
        "P": r["precision"], "R": r["recall"], "pos_R": r["pos_recall"], "Top1": r["top1"],
        "snaps": r["snap_times"], "over4": over4, "max_tile": max_c,
        "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
    }


def main():
    out = {}
    # 1) 40–145s 稳定性与 GT
    for step_name, step, seg in (("0.9s", 0.9, (64, 99)), ("0.3s", 0.3, (64, 99))):
        items = RB.load_items(step)
        for mode, use_s in (("OFF_chain", False), ("StableRiver", True)):
            frames, seq = run_mem_filter(items, use_s)
            m = {
                "gt_64_99": RB.eval_gt(frames, 64, 99),
                "gt_120": RB.eval_gt(frames, 119.5, 120.5),
                "stability": stability_metrics(seq),
            }
            out[f"40_145_{step_name}/{mode}"] = m
            print(f"\n=== 40_145 {step_name} {mode} ===")
            print(json.dumps(m, ensure_ascii=False, indent=2), flush=True)

    # 2) 官方三缓存 L.eval_frames 口径
    for cname, seg, label in (
        ("cache_dyn_40_100_s3.pkl", (40, 100), "official_dense_0.3"),
        ("cache_dyn_40_100_v5.pkl", (40, 100), "official_sparse_0.9"),
        ("cache_dyn_280_320.pkl", (280, 320), "official_holdout"),
    ):
        items = pickle.loads((LIVE / cname).read_bytes())
        for mode, use_s in (("OFF_chain", False), ("StableRiver", True)):
            frames, seq = run_mem_filter(items, use_s)
            m = summary_metrics(frames, seg)
            m["stability"] = stability_metrics(seq)
            out[f"{label}/{mode}"] = m
            print(f"\n=== {label} {mode} ===")
            print(json.dumps(m, ensure_ascii=False, indent=2), flush=True)

    (HERE / "stable_river_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
