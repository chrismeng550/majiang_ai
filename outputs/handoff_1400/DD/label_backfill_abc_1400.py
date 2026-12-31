# -*- coding: utf-8 -*-
"""DD R21（第十七轮/1400）：牌名回填权衡量化 —— 三臂 A/B/C + 剧透代价。

背景（主线 r24 审阅更正）：1390 B 臂低于 r22 线的差异 = 牌名回填开/关（主线 LABEL_HINT=1
重跑 B 臂逐对复现 r22：稠密 0.6889 / 稀疏 0.7561）。回填对跨相位身份稳定有 ~9pp（稠密）贡献。

三臂（复用 1390 ABBA 驱动口径，同驱动同缓存，只差 hand_discard 注入与回填开关）：
  A = 不喂 discard（hand_discard=None）               —— 1390 基线复现（驱动忠实性校验）
  B = 喂 discard、回填关（MAHJONG_HAND_LABEL_HINT=0） —— 现网默认线
  C = 喂 discard、回填开（MAHJONG_HAND_LABEL_HINT=1） —— 回填收益线

任务①剧透代价测量（C vs B）：
  a) 错锁率：回填锁定名(label_source=="hand") 与后帧分类多数票(终锁名/refresh 改判后)不一致占比，
     按 det_conf 分桶（<0.5 / 0.5-0.7 / 0.7-0.9 / >=0.9）；
  b) 翻名次数：C 臂 fixes 中 from==回填名 的改判次数（reason 含 refresh/reid/strong）；
  c) 暴露时刻：回填发生在该槽第几帧、对应 det_conf（未翻亮先锁名的窗口）。

净收益结论：身份稳定 +Δpp(C−B) − 错锁/剧透代价 → 给主线建议。

红线：assert "280_320" not in cache_name（禁读 holdout）；零 1x/ONNX/视频/LiveServer；
不改 mahjong/ 与 tests/（开关经环境变量驱动，tm_init 每次实例化时读取）。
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
ZONES = OCE.ZONES
PHASES = [40.0, 50.0, 60.0]

DET_CONF_BUCKETS = ((0.0, 0.5, "<0.5"), (0.5, 0.7, "0.5-0.7"), (0.7, 0.9, "0.7-0.9"), (0.9, 2.0, ">=0.9"))


def _bucket(det_conf: float) -> str:
    for lo, hi, name in DET_CONF_BUCKETS:
        if lo <= det_conf < hi:
            return name
    return ">=0.9"


def replay(cache_name: str, start_t: float, *, inject: bool, label_hint: bool):
    """回放一个相位。

    inject=False → A 臂；True → B/C 臂（生产同款 HandStabilizer 算 discard）。
    label_hint   → MAHJONG_HAND_LABEL_HINT 开关（仅 C 臂 True）。
    开关在 TableMemory 实例化时读 env（tm_init.py:281-284），必须在 make_memory 前设置；
    每次回放用独立的 make_memory → 实例级隔离，臂间无残留。
    逐帧采样 mem._tracks 的回填痕迹（回填帧号/det_conf/label_source）与 fixes（翻名次数）。
    """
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
    tl = defaultdict(list)
    meta = {}
    n_frames = n_discard_detected = 0
    # 剧透代价观测（跨臂只采集，不影响判定）
    fills = {}        # track_id -> {"seq","frame_idx","t","tile","det_conf"}
    fixes_all = []    # (t, track_id, from, to, reason)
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
        # 采样回填痕迹：label_source=="hand" 的新轨迹
        for tid, tr in mem._tracks.items():
            if getattr(tr, "label_source", "") == "hand" and tid not in fills:
                fills[tid] = {
                    "seq": tr.seq, "frame_idx": n_frames - 1, "t": round(t, 3),
                    "tile": str(tr.label or ""), "det_conf": round(float(tr.det_conf or 0.0), 3),
                    "first_t": round(float(tr.first_t), 3),
                }
        for fx in getattr(mem, "fixes", []):
            key = (round(float(fx.get("t", 0)), 3), fx.get("track_id"), fx.get("from"), fx.get("to"), fx.get("reason"))
            if key not in {(round(a, 3), b, c, d, e) for a, b, c, d, e in fixes_all}:
                fixes_all.append(key)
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
    # 终局采样：终锁名（轨迹最终 label）+ 回填名是否被改
    final_labels = {}
    for tid, tr in mem._tracks.items():
        final_labels[tid] = str(tr.label or "")
    # 回填轨迹的错锁判定：回填名 vs 终锁名（终锁名含分类多帧票/refresh/reid/strong_refresh 全链路结果）
    wrong_lock = []
    flip_count = 0
    expose = []
    for tid, f in fills.items():
        final = final_labels.get(tid, "")
        rec = {"seq": f["seq"], "filled_tile": f["tile"], "final_tile": final,
               "det_conf": f["det_conf"], "frame_idx": f["frame_idx"],
               "bucket": _bucket(f["det_conf"]), "wrong": bool(f["tile"] and final and f["tile"] != final)}
        wrong_lock.append(rec)
        if rec["wrong"]:
            flip_count += 1
        expose.append(rec)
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
             "n_hand_anchor_slots": n_hand_anchor_slots,
             "n_fill": len(fills), "n_fixes": len(fixes_all)}
    aux = {"wrong_lock": wrong_lock, "expose": expose, "fixes": fixes_all}
    return slots, stats, aux


def arm_eval(cache_name: str, *, inject: bool, label_hint: bool) -> dict:
    phase_slots, stats_by_phase, aux_by_phase = {}, {}, {}
    for ph in PHASES:
        slots, st, aux = replay(cache_name, ph, inject=inject, label_hint=label_hint)
        phase_slots[ph] = slots
        stats_by_phase[ph] = st
        aux_by_phase[ph] = aux
    cs = OCE.cross_phase_consistency(phase_slots)
    tot_slots = sum(s["n_slots"] for s in stats_by_phase.values())
    tot_hand = sum(s["n_hand_anchor_slots"] for s in stats_by_phase.values())
    cs_overall = cs["overall_consistency"] if cs["overall_consistency"] is not None else 0.0
    # 剧透代价汇总
    all_wrong = [w for aux in aux_by_phase.values() for w in aux["wrong_lock"]]
    bucket_stat = defaultdict(lambda: {"n": 0, "wrong": 0})
    for w in all_wrong:
        b = bucket_stat[w["bucket"]]
        b["n"] += 1
        b["wrong"] += int(w["wrong"])
    expose_frames = [w["frame_idx"] for w in all_wrong] or []
    fixes = [f for aux in aux_by_phase.values() for f in aux["fixes"]]
    flip_fixes = [f for f in fixes if f[4] and ("改判" in f[4] or "刷新" in f[4])]
    return {
        "cache": cache_name, "inject": inject, "label_hint": label_hint,
        "cross_phase_consistency": cs_overall, "compared": cs["compared"],
        "pairs": {k: (round(v["consistency"], 4) if v.get("consistency") is not None else None)
                  for k, v in cs["pairs"].items()},
        "hand_anchor": {
            "discard_total": sum(s["n_discard"] for s in stats_by_phase.values()),
            "hand_anchor_slot_rate": round(tot_hand / tot_slots, 4) if tot_slots else None,
            "per_phase": {str(k): v for k, v in stats_by_phase.items()},
        },
        "spoiler_cost": {
            "n_filled_tracks": len(all_wrong),
            "n_wrong_lock": sum(int(w["wrong"]) for w in all_wrong),
            "wrong_lock_rate": round(sum(int(w["wrong"]) for w in all_wrong) / len(all_wrong), 4) if all_wrong else 0.0,
            "wrong_lock_detail": all_wrong,
            "by_det_conf_bucket": {k: {"n": v["n"], "wrong": v["wrong"],
                                       "rate": round(v["wrong"] / v["n"], 4) if v["n"] else 0.0}
                                   for k, v in sorted(bucket_stat.items())},
            "expose_frame_idx": sorted(expose_frames),
            "expose_det_conf": sorted([w["det_conf"] for w in all_wrong], reverse=True),
            "n_label_fixes_total": len(fixes),
            "n_label_fixes_flip": len(flip_fixes),
            "fix_examples": flip_fixes[:12],
        },
    }


def main():
    out = {"phases": PHASES,
           "ref_1390": {"dense": {"A": 0.5714, "B": 0.6000}, "sparse": {"A": 0.5000, "B": 0.6957},
                        "mainline_LABEL_HINT1_rerun": {"dense": 0.6889, "sparse": 0.7561}},
           "arms": {}, "verdict": {}}
    for cache, key in ((OCE.DENSE, "dense"), (OCE.SPARSE, "sparse")):
        a = arm_eval(cache, inject=False, label_hint=False)
        b = arm_eval(cache, inject=True, label_hint=False)
        c = arm_eval(cache, inject=True, label_hint=True)
        out["arms"][key] = {"A_no_discard": a, "B_discard_nofill": b, "C_discard_fill": c}
        out["verdict"][key] = {
            "A_repro_1390": abs(a["cross_phase_consistency"] - out["ref_1390"][key]["A"]) <= 0.02,
            "B_repro_1390": abs(b["cross_phase_consistency"] - out["ref_1390"][key]["B"]) <= 0.02,
            "delta_C_minus_B": round(c["cross_phase_consistency"] - b["cross_phase_consistency"], 4),
            "delta_C_minus_A": round(c["cross_phase_consistency"] - a["cross_phase_consistency"], 4),
        }
        print(f"[{key}] A={a['cross_phase_consistency']:.4f} | B={b['cross_phase_consistency']:.4f} | "
              f"C={c['cross_phase_consistency']:.4f} | Δ(C−B)={out['verdict'][key]['delta_C_minus_B']} | "
              f"spoiler: n_fill={c['spoiler_cost']['n_filled_tracks']} wrong={c['spoiler_cost']['n_wrong_lock']} "
              f"rate={c['spoiler_cost']['wrong_lock_rate']} flips={c['spoiler_cost']['n_label_fixes_flip']} "
              f"buckets={c['spoiler_cost']['by_det_conf_bucket']}", flush=True)
    (HERE / "label_backfill_abc_1400.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved label_backfill_abc_1400.json", flush=True)


if __name__ == "__main__":
    main()
