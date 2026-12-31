# -*- coding: utf-8 -*-
"""DD R20（第十六轮）：hand 锚解耦接线后的离线 ABBA 验收。

对照 r22 模拟（outputs/handoff_1380/DD/hand_anchor_ab.json）预期线：
  稠密 cache_dyn_40_100_s3：A 基线 0.5714 → B(hand 锚) ≥ 0.689，hand 锚槽率 ≥ 4.9%
  稀疏 cache_dyn_40_100  ：A 基线 0.5000 → B(hand 锚) ≥ 0.756，hand 锚槽率 ≥ 8.3%

与 r22 模拟的差异（本脚本独立重算，不誊写旧数字）：
- A 臂：hand_discard=None（等价旧默认：MAHJONG_HAND_DISCARD_LABEL_HINT=0 时代）；
- B 臂：hand_discard 由生产同款 HandStabilizer 实时算出并喂 memory.update（等价解耦后现网）；
- 两臂 hand_tiles 完全一致，仅差 hand_discard → 干净隔离锚效应；
- TableMemory(ownership=True)，参数=live_sync._ensure_table_memory 口径。

红线：assert "280_320" not in cache_name（禁读 holdout）；零 1x/ONNX/视频/LiveServer；不造假 GT。
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1350" / "DD")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import owner_chain_eval as OCE
import eval_dynamic_ab as E
from mahjong.vision_auto import _box_in_known
from mahjong.tm_hand_lock import HandStabilizer

PKG = ROOT / "outputs" / "pkg_live"
ZONES = OCE.ZONES
PHASES = [40.0, 50.0, 60.0]


def replay(cache_name: str, start_t: float, *, inject: bool):
    """回放一个相位。inject=False → A 臂（hand_discard=None）；True → B 臂（生产同款算 discard）。"""
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads((PKG / cache_name).read_bytes())
    items = [it for it in items if float(it["t"]) >= start_t - 1e-9]
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, ownership=True)
    hs = HandStabilizer()   # 生产同款（tm_hand_lock.HandStabilizer，stable_min=2/min_hand=10）
    tl = defaultdict(list)
    meta = {}
    n_frames = n_discard_detected = 0
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it.get("hand"), it.get("motion")
        n_frames += 1
        hand = hand or []
        hs_res = hs.update(t, hand, observe=True)
        eff = hs_res.get("discard") if inject else None
        if eff:
            n_discard_detected += 1
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, ri, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=eff)
        for r in mem.history_rows():
            seq = r.get("seq")
            if not isinstance(seq, int):
                continue
            tl[seq].append((t, str(r.get("zone") or ""), str(r.get("owner_source") or r.get("zone_source") or ""),
                            float(r.get("owner_conf") or 0.0), bool(r.get("owner_unknown"))))
            if seq not in meta:
                meta[seq] = {"seq": seq, "tile": str(r.get("tile") or ""),
                             "first_box": list(r.get("box") or []), "track_ids": set()}
            if r.get("track_id") is not None:
                meta[seq]["track_ids"].add(int(r["track_id"]))
    slots = []
    n_hand_anchor_slots = 0
    for seq in sorted(tl):
        timeline = sorted(tl[seq], key=lambda x: x[0])
        s = OCE.settle_info(timeline)
        has_hand = any(x[2] == "hand" for x in timeline)
        if has_hand:
            n_hand_anchor_slots += 1
        slots.append({
            "seq": seq, "tile": meta[seq]["tile"], "first_box": meta[seq]["first_box"],
            "blink": len(meta[seq]["track_ids"]) > 1,
            "settled_owner": (s or {}).get("settled_owner"), "settle_source": (s or {}).get("settle_source"),
            "settle": s, "timeline": timeline, "has_hand_src": has_hand,
            "owner_ambiguous": s is None,
        })
    stats = {"n_frames": n_frames, "n_discard": n_discard_detected, "n_slots": len(slots),
             "n_hand_anchor_slots": n_hand_anchor_slots}
    return slots, stats


def arm_eval(cache_name: str, *, inject: bool) -> dict:
    phase_slots, stats_by_phase = {}, {}
    for ph in PHASES:
        slots, st = replay(cache_name, ph, inject=inject)
        phase_slots[ph] = slots
        stats_by_phase[ph] = st
    cs = OCE.cross_phase_consistency(phase_slots)
    tot_slots = sum(s["n_slots"] for s in stats_by_phase.values())
    tot_hand = sum(s["n_hand_anchor_slots"] for s in stats_by_phase.values())
    cs_overall = cs["overall_consistency"] if cs["overall_consistency"] is not None else 0.0
    return {
        "cache": cache_name, "inject": inject,
        "cross_phase_consistency": cs_overall, "compared": cs["compared"],
        "pairs": {k: (round(v["consistency"], 4) if v.get("consistency") is not None else None)
                  for k, v in cs["pairs"].items()},
        "hand_anchor": {
            "discard_total": sum(s["n_discard"] for s in stats_by_phase.values()),
            "hand_anchor_slot_rate": round(tot_hand / tot_slots, 4) if tot_slots else None,
            "per_phase": {str(k): v for k, v in stats_by_phase.items()},
        },
    }


def main():
    out = {"phases": PHASES,
           "expect": {"dense": {"A": 0.5714, "B_min": 0.689, "slot_rate_min": 0.049},
                      "sparse": {"A": 0.5000, "B_min": 0.756, "slot_rate_min": 0.083}},
           "arms": {}, "verdict": {}}
    for cache, key in ((OCE.DENSE, "dense"), (OCE.SPARSE, "sparse")):
        a = arm_eval(cache, inject=False)
        b = arm_eval(cache, inject=True)
        out["arms"][key] = {"A_baseline": a, "B_hand_anchor": b}
        ex = out["expect"][key]
        ok_b = b["cross_phase_consistency"] >= ex["B_min"] - 1e-9
        ok_rate = (b["hand_anchor"]["hand_anchor_slot_rate"] or 0.0) >= ex["slot_rate_min"] - 1e-9
        out["verdict"][key] = {
            "A_matches_sim": abs(a["cross_phase_consistency"] - ex["A"]) <= 0.02,
            "B_meets_line": ok_b, "slot_rate_meets_line": ok_rate,
            "delta": round(b["cross_phase_consistency"] - a["cross_phase_consistency"], 4),
        }
        print(f"[{key}] A={a['cross_phase_consistency']:.4f} (sim {ex['A']}) | "
              f"B={b['cross_phase_consistency']:.4f} (line {ex['B_min']}) Δ={out['verdict'][key]['delta']} | "
              f"slot_rate={b['hand_anchor']['hand_anchor_slot_rate']} (line {ex['slot_rate_min']}) | "
              f"verdict={out['verdict'][key]}", flush=True)
    (HERE / "hand_anchor_abba_1390.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved hand_anchor_abba_1390.json", flush=True)


if __name__ == "__main__":
    main()
