# -*- coding: utf-8 -*-
"""DD 主线 r22 接线后离线验收：hand 出牌锚归属解耦（方案①）在生产接线版本上的 A/B 复跑。

基线：outputs/handoff_1380/DD/hand_anchor_ab.py（审阅已通过，A 臂 0.5714 / B 臂 0.6889、
      稀疏 A 0.5000 / B 0.7561、槽率 4.9%/8.3%）。
本驱动在生产接线版本上复跑：memory 装 install_hand_anchor_hint（live_server 同款包装，
归属常开喂锚 + MAHJONG_HAND_LABEL_HINT=0 牌名门控回滚）后，A/B 两臂只差 hand_discard 注入。
验收口径（设计稿 v5 §0 / 审阅 r22 §1）：
  - 稠密 40_100_s3：A 0.571 → B 全 hand 锚 ≥ 0.689（复现 +0.118）
  - 稀疏 40_100：A 0.500 → B 全 hand 锚 ≥ 0.756（复现 +0.256）
  - hand 锚槽率 / settle 源分布 hand 项出现（归属锚真触发）
红线：cache 名 assert 含 "280_320" 不得出现（留出段禁调参）。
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
from mahjong.hand_anchor_hint import install_hand_anchor_hint  # 生产接线包装（归属常开+牌名门控）
from mahjong.vision_auto import _box_in_known
from mahjong.table_regions import meld_zone_of_box
from mahjong.tm_hand_lock import HandStabilizer

PKG = ROOT / "outputs" / "pkg_live"
PHASES = [40.0, 50.0, 60.0]


def replay(cache_name: str, start_t: float, *, inject: bool, label_hint: bool = False, step: int = 1):
    """生产接线版回放一个相位。inject=True 时按 tm_hand_lock 条件注入 hand_discard（step 抽稀）。

    label_hint=False：装 install_hand_anchor_hint(enabled=False)——归属常开、牌名门控回滚（默认）。
    label_hint=True：enabled=True——discard 牌名可写（= 旧 MAHJONG_HAND_DISCARD_LABEL_HINT=1 对照）。
    """
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads((PKG / cache_name).read_bytes())
    items = [it for it in items if float(it["t"]) >= start_t - 1e-9]
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
                        ownership=True)
    install_hand_anchor_hint(mem, enabled=label_hint)   # 生产接线包装
    hs = HandStabilizer()  # 生产同款本家手牌稳定器
    tl = defaultdict(list)
    meta = {}
    n_frames = n_discard_detected = n_discard_injected = 0
    detected_i = 0
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it.get("hand"), it.get("motion")
        n_frames += 1
        hand = hand or []
        hs_res = hs.update(t, hand, observe=True)
        discard = hs_res.get("discard")
        if discard:
            n_discard_detected += 1
            detected_i += 1
        eff = discard if (inject and discard and detected_i % step == 0) else None
        if eff:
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
    stats = {"n_frames": n_frames,
             "n_discard_detected": n_discard_detected, "n_discard_injected": n_discard_injected,
             "n_slots": len(slots), "n_hand_anchor_slots": n_hand_anchor_slots,
             "owner_source_dist": dict(Counter(sl["settle_source"] for sl in slots if sl["settle"]))}
    return slots, stats


def arm_eval(cache_name: str, *, inject: bool, label_hint: bool = False, step: int = 1) -> dict:
    phase_slots, stats_by_phase = {}, {}
    for ph in PHASES:
        slots, st = replay(cache_name, ph, inject=inject, label_hint=label_hint, step=step)
        phase_slots[ph] = slots
        stats_by_phase[ph] = st
    cs = OCE.cross_phase_consistency(phase_slots)
    tot_det = sum(s["n_discard_detected"] for s in stats_by_phase.values())
    tot_inj = sum(s["n_discard_injected"] for s in stats_by_phase.values())
    tot_slots = sum(s["n_slots"] for s in stats_by_phase.values())
    tot_hand = sum(s["n_hand_anchor_slots"] for s in stats_by_phase.values())
    return {
        "cache": cache_name, "inject": inject, "label_hint": label_hint,
        "cross_phase_consistency": cs["overall_consistency"], "compared": cs["compared"],
        "pairs": {k: v["consistency"] for k, v in cs["pairs"].items()},
        "hand_anchor": {
            "discard_detected_total": tot_det, "discard_injected_total": tot_inj,
            "hand_anchor_slot_rate": round(tot_hand / tot_slots, 4) if tot_slots else None,
            "per_phase_stats": {str(k): v for k, v in stats_by_phase.items()},
        },
    }


def main():
    result = {"phases": PHASES,
              "note": "生产接线版(install_hand_anchor_hint)离线验收: A=不注入(对齐旧行为) B=全注入(归属常开+牌名门控回滚)",
              "arms": {}, "density": {}}
    for cache in (OCE.DENSE, OCE.SPARSE):
        a = arm_eval(cache, inject=False)
        b = arm_eval(cache, inject=True, label_hint=False)   # 默认:归属常开+牌名不剧透
        b_label = arm_eval(cache, inject=True, label_hint=True)  # 对照:牌名也写(旧开关=1语义)
        result["arms"][cache] = {"A_baseline": a, "B_wired_default": b, "B_label_on": b_label}
        print(f"[{cache}] A={a['cross_phase_consistency']} B_wired_default={b['cross_phase_consistency']} "
              f"B_label_on={b_label['cross_phase_consistency']} "
              f"detected={b['hand_anchor']['discard_detected_total']} "
              f"slot_rate={b['hand_anchor']['hand_anchor_slot_rate']}", flush=True)
    # 密度扫描（稠密缓存）：step 1/2/4/8 → 锚密度 ~1.0/0.5/0.25/0.125（复现低密度净负预警）
    for step in (1, 2, 4, 8):
        sw = arm_eval(OCE.DENSE, inject=True, label_hint=False, step=step)
        # 抽稀：临时改 replay 的步进逻辑（简化：用 step 直接跑，注入量由 detected_i%step 控制）
        result["density"][f"step{step}"] = {
            "approx_density": round(1.0 / step, 3),
            "cross_phase_consistency": sw["cross_phase_consistency"],
            "discard_injected": sw["hand_anchor"]["discard_injected_total"],
        }
        print(f"[density step={step}] cross={sw['cross_phase_consistency']}", flush=True)
    (HERE / "hand_anchor_wired_ab.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved hand_anchor_wired_ab.json", flush=True)


if __name__ == "__main__":
    main()
