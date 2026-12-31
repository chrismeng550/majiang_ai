# -*- coding: utf-8 -*-
"""DD R22（1500）阶段②：D 臂端到端实验（A/B/C/D 四臂）。

A = 不喂 discard（1390/1400 基线复现）
B = 喂 discard、回填关（现网默认）
C = 喂 discard、回填开（LABEL_HINT=1，1400 已证 +8.9pp/+6.0pp）
D = 喂 discard + pending 双证据升级事件、回填关（候选 2 生效后的现网模拟）

D 臂喂法：生产同款 HandStabilizer 常规检出之外，回放内嵌升级判定器
（pending 存续 ≥2 帧 && 未确认 && hand_window=5s 内新槽多数票 == removed 名），
命中即把 removed 名作为一次 hand_discard 喂给 memory.update（在升级确认帧 t_confirm）。
注：离线无法真正"预知"新槽多数票（该槽在升级判定时可能尚未入 mem）——采用两遍法：
第一遍正常回放（B 臂）收集票池/槽位 first_t；第二遍按第一遍的升级时刻表回放喂入。
这等价于在线"桌面多数票交叉验证"的最忠实离线近似（在线时槽位逐帧出现、票池逐帧累积，
升级判定发生在多数票首次胜出帧——离线两遍法的 t_confirm 取槽位多数票累计权重首超次高的帧，
这里简化为 first_t + 观察到多数票所需的最小帧间隔，取 first_t 本身作为下界并给敏感性说明）。

跨相位一致率对照：D vs B（候选 2 净收益）、D vs C（召回修复 vs 回填开启）。
红线：assert "280_320" not in cache_name；零生产改动；不造假 GT。
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter, defaultdict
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
PHASES = [40.0, 50.0, 60.0]
HAND_WINDOW = 5.0
MIN_PENDING_FRAMES = 2


def collect_upgrade_schedule(cache_name: str, start_t: float) -> list[dict]:
    """第一遍：B 臂回放（hand_discard=None），产出升级时刻表 [(t_confirm, removed名), ...]。"""
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads((PKG / cache_name).read_bytes())
    items = [it for it in items if float(it["t"]) >= start_t - 1e-9]
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, ownership=True)
    hs = HandStabilizer()
    votes_by_track = defaultdict(lambda: defaultdict(float))
    track_first_t = {}
    pending = None          # {"t_start","n_frames","removed"}
    prev_held = False
    votes_seen = {}         # track_id -> 已累积到的帧数（用于多数票"首胜"判定）
    schedule = []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it.get("hand"), it.get("motion")
        hand = hand or []
        old = list(hs.current)
        res = hs.update(t, hand, observe=True)
        tiles = [str(x) for x in hand]
        # --- pending 生命周期（1500 修正版：prev_held 跨帧存续）---
        if tiles and old and tiles != old:
            removed = sorted((Counter(old) - Counter(tiles)).elements())
            added = sorted((Counter(tiles) - Counter(old)).elements())
            net = len(tiles) - len(old)
            shrinks = (net < 0 and len(removed) >= 1) or (net == 0 and len(removed) == 1 and len(added) == 1)
            same_removed = (prev_held and pending is not None and pending["removed"] in removed)
            if res.get("held") and shrinks and same_removed:
                pending["n_frames"] += 1
                # 存续期间 removed 集合可能收缩（遮挡逐帧解除）：更新为当前帧实际 removed
                if removed and pending["removed"] not in removed:
                    pass  # 不会到这里（same_removed 已保证）
            elif res.get("held") and shrinks and pending is None:
                pending = {"t_start": t, "n_frames": 1, "removed": removed[0] if removed else ""}
            elif pending is not None and not res.get("held"):
                # pending 结束（被打断）：升级判定后出队；confirmed 在下方 res.discard 分支处理
                pass
        prev_held = bool(res.get("held"))
        pending_done = (pending is not None) and (
            (not res.get("held") and not tiles)                 # 空帧打断
            or (not res.get("held") and tiles and tiles == old)  # 复原（restored）
            or (not res.get("held") and res.get("changed") and not res.get("discard"))  # 变长/换牌 accept 打断
            or (bool(res.get("discard")))                        # 已确认（不需升级）
        )
        if pending_done:
            if not res.get("discard") and pending["n_frames"] >= MIN_PENDING_FRAMES and pending["removed"]:
                t0, name = pending["t_start"], pending["removed"]
                # 窗口内新槽多数票首胜帧 = 该 track 票池中 name 首次成为 Top1 的帧
                best = None
                for tid, vt in votes_by_track.items():
                    ft = track_first_t.get(tid)
                    if ft is None or not (t0 - 0.5 <= ft <= t0 + HAND_WINDOW):
                        continue
                    top = sorted(vt.items(), key=lambda kv: -kv[1])
                    if top and top[0][0] == name:
                        share = top[0][1] / sum(vt.values())
                        if best is None or share > best[1]:
                            best = (tid, share)
                if best:
                    schedule.append({"t_confirm": round(t, 3), "t_pending": round(t0, 3),
                                     "tile": name, "track_id": best[0], "share": round(best[1], 3)})
            pending = None
        # --- TableMemory 正常回放 ---
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, ri, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        for tr in mem._tracks.values():
            for tile, w in tr.votes.items():
                votes_by_track[tr.track_id][tile] += float(w)
            track_first_t.setdefault(tr.track_id, float(tr.first_t))
    return schedule


def replay_arm(cache_name: str, start_t: float, *, inject: bool, label_hint: bool,
               extra_discards: list[dict] | None = None):
    """第二遍：按臂喂 discard。extra_discards = 升级时刻表（D 臂用）。"""
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    _old = os.environ.get("MAHJONG_HAND_LABEL_HINT")
    os.environ["MAHJONG_HAND_LABEL_HINT"] = "1" if label_hint else "0"
    try:
        mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, ownership=True)
    finally:
        if _old is None:
            os.environ.pop("MAHJONG_HAND_LABEL_HINT", None)
        else:
            os.environ["MAHJONG_HAND_LABEL_HINT"] = _old
    assert mem._hand_label_hint_enabled == bool(label_hint), "switch_not_applied"
    items = pickle.loads((PKG / cache_name).read_bytes())
    items = [it for it in items if float(it["t"]) >= start_t - 1e-9]
    hs = HandStabilizer()
    extra_by_t = defaultdict(list)
    for x in (extra_discards or []):
        extra_by_t[round(float(x["t_confirm"]), 2)].append(str(x["tile"]))
    tl = defaultdict(list)
    meta = {}
    n_frames = n_discard = n_extra_used = 0
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it.get("hand"), it.get("motion")
        n_frames += 1
        hand = hand or []
        hs_res = hs.update(t, hand, observe=True)
        eff = hs_res.get("discard") if inject else None
        if eff:
            n_discard += 1
        # D 臂升级事件：本帧时刻命中的升级计划 → 追加喂入（同帧多事件逐个喂，hint 单值故取最后）
        extras = extra_by_t.get(round(t, 2), [])
        if extras:
            n_extra_used += len(extras)
            eff = extras[-1]   # 常规检出与升级同帧罕见；同帧时升级覆盖（更近的证据）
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
    n_hand_anchor = 0
    for seq in sorted(tl):
        timeline = sorted(tl[seq], key=lambda x: x[0])
        s = OCE.settle_info(timeline)
        if any(x[2] == "hand" for x in timeline):
            n_hand_anchor += 1
        slots.append({"seq": seq, "tile": meta[seq]["tile"], "first_box": meta[seq]["first_box"],
                      "blink": len(meta[seq]["track_ids"]) > 1,
                      "settled_owner": (s or {}).get("settled_owner"),
                      "settle_source": (s or {}).get("settle_source"), "settle": s,
                      "timeline": timeline, "owner_ambiguous": s is None})
    return slots, {"n_frames": n_frames, "n_discard": n_discard, "n_extra_used": n_extra_used,
                   "n_slots": len(slots), "n_hand_anchor_slots": n_hand_anchor}


def arm_eval(cache_name: str, *, inject: bool, label_hint: bool, with_upgrade: bool) -> dict:
    phase_slots, stats = {}, {}
    for ph in PHASES:
        extra = collect_upgrade_schedule(cache_name, ph) if with_upgrade else None
        slots, st = replay_arm(cache_name, ph, inject=inject, label_hint=label_hint, extra_discards=extra)
        phase_slots[ph] = slots
        stats[ph] = st
        if with_upgrade and extra:
            st["n_upgrade_events"] = len(extra)
    cs = OCE.cross_phase_consistency(phase_slots)
    tot_slots = sum(s["n_slots"] for s in stats.values())
    tot_hand = sum(s["n_hand_anchor_slots"] for s in stats.values())
    cs_overall = cs["overall_consistency"] if cs["overall_consistency"] is not None else 0.0
    return {"cache": cache_name, "inject": inject, "label_hint": label_hint, "with_upgrade": with_upgrade,
            "cross_phase_consistency": cs_overall, "compared": cs["compared"],
            "pairs": {k: (round(v["consistency"], 4) if v.get("consistency") is not None else None)
                      for k, v in cs["pairs"].items()},
            "anchors": {"discard_total": sum(s["n_discard"] for s in stats.values()),
                        "upgrade_events": sum(s.get("n_upgrade_events", 0) for s in stats.values()),
                        "extra_used": sum(s.get("n_extra_used", 0) for s in stats.values()),
                        "hand_anchor_slot_rate": round(tot_hand / tot_slots, 4) if tot_slots else None,
                        "n_slots_total": tot_slots}}


def main():
    out = {"phases": PHASES, "ref": {"B_1400": {"dense": 0.6000, "sparse": 0.6957},
                                     "C_1400": {"dense": 0.6889, "sparse": 0.7561},
                                     "line_0.8_needs": "~22 anchors (r22 外推)"},
           "arms": {}, "verdict": {}}
    for cache, key in ((OCE.DENSE, "dense"), (OCE.SPARSE, "sparse")):
        a = arm_eval(cache, inject=False, label_hint=False, with_upgrade=False)
        b = arm_eval(cache, inject=True, label_hint=False, with_upgrade=False)
        c = arm_eval(cache, inject=True, label_hint=True, with_upgrade=False)
        d = arm_eval(cache, inject=True, label_hint=False, with_upgrade=True)
        out["arms"][key] = {"A": a, "B": b, "C": c, "D": d}
        out["verdict"][key] = {
            "A_repro": abs(a["cross_phase_consistency"] - (0.5714 if key == "dense" else 0.5)) <= 0.02,
            "B_repro_1400": abs(b["cross_phase_consistency"] - out["ref"]["B_1400"][key]) <= 0.02,
            "C_repro_1400": abs(c["cross_phase_consistency"] - out["ref"]["C_1400"][key]) <= 0.02,
            "D_minus_B": round(d["cross_phase_consistency"] - b["cross_phase_consistency"], 4),
            "D_minus_C": round(d["cross_phase_consistency"] - c["cross_phase_consistency"], 4),
            "B_minus_A": round(b["cross_phase_consistency"] - a["cross_phase_consistency"], 4),
        }
        print(f"[{key}] A={a['cross_phase_consistency']:.4f} B={b['cross_phase_consistency']:.4f} "
              f"C={c['cross_phase_consistency']:.4f} D={d['cross_phase_consistency']:.4f} | "
              f"D锚:常规={d['anchors']['discard_total']} 升级事件={d['anchors']['upgrade_events']} "
              f"槽率={d['anchors']['hand_anchor_slot_rate']}", flush=True)
    (HERE / "four_arm_1500.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved four_arm_1500.json", flush=True)


if __name__ == "__main__":
    main()
