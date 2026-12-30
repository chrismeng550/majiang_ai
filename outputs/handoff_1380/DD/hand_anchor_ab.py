# -*- coding: utf-8 -*-
"""DD R19（第十五轮）：hand 锚 A/B 离线模拟 —— 预验证主线「归属证据解耦」是否值得接线。

不碰生产、不跑真机、禁 git 写。
背景：live_server.py:1051 把 hand_discard 当牌名提示默认关（MAHJONG_HAND_DISCARD_LABEL_HINT=0），
      连带把「归属证据」用途一起短路（_hand_hint 永不设 → zone_source 永不为 hand → hand 强锚 0 触发）。
主线计划：解耦——牌名用途继续受开关门控，但把 hand_discard 作为归属相位证据喂 update。
本脚本用生产同款 HandStabilizer 从缓存 hand 字段算 discard，A/B 两臂只差 hand_discard 注入，
隔离 hand 锚对跨相位一致率的影响，并做锚密度扫描找过 0.8 的密度阈值。
复用 R16 纯函数（settle_info/aggregate/align_slots/cross_phase_consistency/anatomy）。
红线：绝不读 cache_dyn_280_320；零 1x/ONNX/视频/LiveServer；不造假 GT。
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "mainline_1228"),
           str(ROOT / "outputs" / "handoff_1350" / "DD")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import owner_chain_eval as OCE  # R16 纯函数 + 常量
import eval_dynamic_ab as E
from mahjong.vision_auto import _box_in_known
from mahjong.table_regions import meld_zone_of_box
from mahjong.tm_hand_lock import HandStabilizer

PKG = ROOT / "outputs" / "pkg_live"
ZONES = OCE.ZONES
PHASES = [40.0, 50.0, 60.0]


def replay(cache_name: str, start_t: float, *, inject: bool, step: int = 1):
    """回放一个相位。inject=True 时按 tm_hand_lock 条件注入 hand_discard（step 控制锚密度）。
    返回 (slots, stats)。"""
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads((PKG / cache_name).read_bytes())
    items = [it for it in items if float(it["t"]) >= start_t - 1e-9]
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
                        ownership=True)
    hs = HandStabilizer()  # 生产同款本家手牌稳定器
    tl = defaultdict(list)
    meta = {}
    n_frames = n_hand_frames = n_discard_detected = n_discard_injected = 0
    detected_i = 0
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it.get("hand"), it.get("motion")
        n_frames += 1
        hand = hand or []
        if len(hand) > 0:
            n_hand_frames += 1
        # 生产同款：从相邻帧手牌集合变化算「我打了哪张」
        hs_res = hs.update(t, hand, observe=True)
        discard = hs_res.get("discard")
        if discard:
            n_discard_detected += 1
            detected_i += 1
        # 注入策略：A 臂不注入；B 臂按 step 抽稀（step=1 全注入）
        eff = None
        if inject and discard and (detected_i % step == 0):
            eff = discard
            n_discard_injected += 1
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, ri, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=eff)
        for r in mem.history_rows():
            seq = r.get("seq")
            if not isinstance(seq, int):
                continue
            zone = str(r.get("zone") or "")
            src = str(r.get("owner_source") or r.get("zone_source") or "")
            conf = float(r.get("owner_conf") or 0.0)
            unk = bool(r.get("owner_unknown"))
            tl[seq].append((t, zone, src, conf, unk))
            if seq not in meta:
                meta[seq] = {"seq": seq, "tile": str(r.get("tile") or ""),
                             "first_box": list(r.get("box") or []), "track_ids": set()}
            tid = r.get("track_id")
            if tid is not None:
                meta[seq]["track_ids"].add(int(tid))
    slots = []
    n_hand_anchor_slots = 0
    for seq in sorted(tl):
        timeline = sorted(tl[seq], key=lambda x: x[0])
        s = OCE.settle_info(timeline)
        m = meta[seq]
        has_hand_src = any(x[2] == "hand" for x in timeline)
        if has_hand_src:
            n_hand_anchor_slots += 1
        slots.append({
            "seq": seq, "tile": m["tile"], "first_box": m["first_box"],
            "blink": len(m["track_ids"]) > 1,
            "settled_owner": (s or {}).get("settled_owner"),
            "settle_source": (s or {}).get("settle_source"),
            "settle": s, "timeline": timeline,
            "has_hand_src": has_hand_src,
            "owner_ambiguous": bool(s is None),
            "origin_ambiguous": any(bool(x[2] == "origin_ambiguous") for x in timeline),
        })
    stats = {"n_frames": n_frames, "n_hand_frames": n_hand_frames,
             "n_discard_detected": n_discard_detected, "n_discard_injected": n_discard_injected,
             "n_slots": len(slots), "n_hand_anchor_slots": n_hand_anchor_slots,
             "owner_source_dist": dict(Counter(sl["settle_source"] for sl in slots if sl["settle"]))}
    return slots, stats


def arm_eval(cache_name: str, *, inject: bool, step: int = 1) -> dict:
    phase_slots, stats_by_phase = {}, {}
    for ph in PHASES:
        slots, st = replay(cache_name, ph, inject=inject, step=step)
        phase_slots[ph] = slots
        stats_by_phase[ph] = st
    cs = OCE.cross_phase_consistency(phase_slots)
    # 汇总 hand 锚统计（取各相位均值/合计）
    tot_det = sum(s["n_discard_detected"] for s in stats_by_phase.values())
    tot_inj = sum(s["n_discard_injected"] for s in stats_by_phase.values())
    tot_slots = sum(s["n_slots"] for s in stats_by_phase.values())
    tot_hand = sum(s["n_hand_anchor_slots"] for s in stats_by_phase.values())
    return {
        "cache": cache_name, "inject": inject, "step": step,
        "cross_phase_consistency": cs["overall_consistency"], "compared": cs["compared"],
        "pairs": {k: v["consistency"] for k, v in cs["pairs"].items()},
        "hand_anchor": {
            "discard_detected_total": tot_det, "discard_injected_total": tot_inj,
            "hand_anchor_slot_rate": round(tot_hand / tot_slots, 4) if tot_slots else None,
            "per_phase_stats": {str(k): v for k, v in stats_by_phase.items()},
        },
    }


def main():
    result = {"phases": PHASES, "note": "A=hand_discard None(对齐现网)；B=注入 hand_discard(模拟解耦)",
              "arms": {}, "density_sweep": {}}
    for cache in (OCE.DENSE, OCE.SPARSE):
        a = arm_eval(cache, inject=False)
        b = arm_eval(cache, inject=True, step=1)
        result["arms"][cache] = {"A_baseline": a, "B_hand_anchor": b}
        print(f"[{cache}] A 基线 cross={a['cross_phase_consistency']} (vs R16 0.571) | "
              f"B hand锚 cross={b['cross_phase_consistency']} "
              f"detected={b['hand_anchor']['discard_detected_total']} "
              f"anchor_slot_rate={b['hand_anchor']['hand_anchor_slot_rate']} "
              f"B_src={b['hand_anchor']['per_phase_stats']['40.0']['owner_source_dist']}", flush=True)
    # 密度扫描（稠密缓存）：step 1/2/4 → 锚密度 ~1.0/0.5/0.25
    for step in (1, 2, 4, 8):
        sw = arm_eval(OCE.DENSE, inject=True, step=step)
        result["density_sweep"][f"step{step}"] = {
            "approx_density": round(1.0 / step, 3),
            "cross_phase_consistency": sw["cross_phase_consistency"],
            "discard_injected": sw["hand_anchor"]["discard_injected_total"],
            "hand_anchor_slot_rate": sw["hand_anchor"]["hand_anchor_slot_rate"],
        }
        print(f"[density step={step}] 密度~{1.0/step:.2f} cross={sw['cross_phase_consistency']} "
              f"injected={sw['hand_anchor']['discard_injected_total']} "
              f"anchor_slot_rate={sw['hand_anchor']['hand_anchor_slot_rate']}", flush=True)
    (HERE / "hand_anchor_ab.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved hand_anchor_ab.json", flush=True)


if __name__ == "__main__":
    main()
