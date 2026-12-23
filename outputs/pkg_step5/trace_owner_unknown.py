# -*- coding: utf-8 -*-
"""Step 5B-R3 根因追踪（只读、确定性）：对已知归属的 GT 出牌事件，
在回放缓存上跑当前配置，记录匹配行的归属状态与当时链状态，聚合 unknown 的卡点原因。

零 ONNX、零视频解码。输出 outputs/pkg_step5/owner_unknown_trace.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live_audit"))
sys.path.insert(0, str(HERE))

from mahjong.table_memory import TableMemory  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402
from track_metrics_lib import load_owner_gt  # noqa: E402
import ab_step5b as ab  # noqa: E402

COPIES = {t: 4 for t in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]
ZONES = {"我", "下家", "对家", "上家"}
CACHE = ROOT / "outputs" / "pkg_step4" / "replay_detection_cache.jsonl"
GT = HERE / "owner_events_gt.jsonl"


def replay(seg: str, flags: dict):
    recs = [json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()]
    origin = ab._load_origin()
    mem = TableMemory(
        COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我",
        lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
        quality_weighting=True, live_tracking=True, live_turn_recovery=True,
        turn_recover_streak=2, assoc_margin=0.20, occlude_after=4,
        meld_zone_lookup=lambda b: meld_zone_of_box(b, 1920, 1080),
        **flags,
    )
    frames = []  # (t, {tid: row}, chain_state)
    prev_hand = None
    for rec in recs:
        if rec["seg"] != seg:
            continue
        t = float(rec["t"])
        rows = ab._enrich(rec.get("rows") or [], seg, t, origin)
        cur_hand = rec.get("hand") or None
        mem.update(t, rows, fast=False,
                   hand_tiles=cur_hand if cur_hand else HAND,
                   hand_discard=ab._hand_diff_discard(prev_hand, cur_hand))
        if cur_hand:
            prev_hand = cur_hand
        snap = {}
        for r in mem.rows():
            snap[r["track_id"]] = r
        frames.append((t, snap, {
            "last_player": mem._last_player, "turn_certain": mem._turn_certain,
            "meld_override": mem._meld_override, "next_override": mem._next_override,
        }))
    return mem, frames


def trace(flags: dict) -> dict:
    gt = load_owner_gt(GT)
    known = [e for e in gt if e.get("action") == "discard" and str(e.get("player") or "") in ZONES
             and e.get("tile") not in ("", "unknown")]
    out = {"events": [], "reasons": Counter(), "states": Counter()}
    cache_by_seg = {}
    for e in sorted(known, key=lambda x: x["t"]):
        seg = e.get("segment") or ("40-100s" if e["t"] <= 100 else "280-320s")
        if seg not in ("40-100s", "280-320s"):
            continue
        if seg not in cache_by_seg:
            cache_by_seg[seg] = replay(seg, flags)
        mem, frames = cache_by_seg[seg]
        # 找 t±1.5s 内、同 track_id（有绑定时）或同牌名 45px 的行
        row = None
        at = None
        for t, snap, _cs in frames:
            if abs(t - e["t"]) > 1.5:
                continue
            for tid, r in snap.items():
                if str(r.get("tile")) != str(e["tile"]):
                    continue
                if e.get("track_id") is not None and tid != e["track_id"]:
                    if e.get("cx") is None or math.hypot(
                            (r["box"][0] + r["box"][2]) / 2 - e["cx"],
                            (r["box"][1] + r["box"][3]) / 2 - e["cy"]) > 45:
                        continue
                row, at = r, t
                break
            if row is not None:
                break
        if row is None:
            out["states"]["no_row"] += 1
            continue
        zone = str(row.get("zone") or "")
        unc = bool(row.get("zone_uncertain"))
        if zone in ZONES and not unc:
            state = "correct" if zone == e["player"] else "wrong"
        elif zone:
            state = "uncertain_with_zone"
        else:
            state = "empty"
        out["states"][state] += 1
        if state in ("uncertain_with_zone", "empty"):
            src = str(row.get("zone_source") or "")
            flags_hit = []
            if row.get("collision"):
                flags_hit.append("collision")
            if row.get("pending_association"):
                flags_hit.append("pending")
            if row.get("origin_ambiguous"):
                flags_hit.append("origin_ambiguous")
            reason = src or ("collision" if "collision" in flags_hit else "other")
            out["reasons"][f"{state}:{reason}"] += 1
            out["events"].append({
                "t": e["t"], "tile": e["tile"], "player": e["player"],
                "pred_zone": zone, "src": src, "unc": unc, "state": state,
                "flags": flags_hit, "at": at,
            })
    out["reasons"] = dict(out["reasons"].most_common())
    out["states"] = dict(out["states"])
    return out


def main():
    flags = {"live_meld_turn": True, "live_ambiguity_pass": True,
             "live_flag_release_hits": 3, "origin_weak_mode": True,
             "meld_recall_v2": True, "meld_pending_pairs": True}
    r = trace(flags)
    p = HERE / "owner_unknown_trace.json"
    p.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"states": r["states"], "reasons": r["reasons"]}, ensure_ascii=False, indent=2))
    print("events:", len(r["events"]))
    for ev in r["events"][:20]:
        print(" ", json.dumps(ev, ensure_ascii=False))


if __name__ == "__main__":
    main()
