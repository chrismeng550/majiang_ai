# -*- coding: utf-8 -*-
"""DD R15：打牌归属（谁打的）影子原型 —— 纯离线、零生产接线。

红线：不 import 也不改 TableMemory/live_server；只读真机 pass JSON（行=tile/box/track_id/seq）；
归属一律锚定 **seq 槽位**（blink 会换 track_id，绝不用 track_id）；不造假 GT（labels_v4 无 player）。

五阶段对应函数：
 ① build_slots / rotation_owners —— 按 seq 排牌河出牌事件链 + 轮转链分配（庄家=turn_order[0]；
    pass 行无 meld 标记 → 纯轮转并记 meld_uncertain）。
 ② entry_side_owner / agreement_report —— first_box（该 seq 最早帧 box）象限判进入侧→独立玩家预测，
    与轮转链对比给 agreement（录制从 t=60 中段起、绝对轮相位未知 → 用 best_phase 对齐，同时报未对齐原始值）。
 ③ align_slots / cross_pass_consistency —— 同视频多趟按 (tile, 位置) 对齐槽位，算跨趟归属一致率
    （= 「会不会重新识别」的直接度量）。
 ④ anatomy —— agreement 低槽位归因（副露断链 / blink 换槽 / 首帧太晚看不到进入侧 / 象限贴边）。

用法：
  python outputs/handoff_1340/DD/owner_shadow.py --passes "outputs/handoff_1310/RT/ab_stab_1x/pass_*_rel_r12.json" \
      --out outputs/handoff_1340/DD/owner_shadow_result.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

TURN_ORDER = ("我", "下家", "对家", "上家")   # 与 mahjong 默认一致；下家=右、上家=左、对家=上、我=下
SIDE_TO_PLAYER = {"bottom": "我", "right": "下家", "top": "对家", "left": "上家"}


def center(box: Sequence[float]) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def build_slots(frames: Sequence[Sequence[Any]]) -> list[dict]:
    """按 seq 聚合帧快照 → 槽位。slot.seq 为牌河槽；first_t/first_box 取该 seq 最早出现帧。"""
    acc: dict[int, list] = defaultdict(list)
    for t, rows in frames:
        for r in rows or ():
            seq = r.get("seq")
            if not isinstance(seq, int):
                continue
            acc[seq].append((float(t), r.get("track_id"), list(r.get("box") or []), str(r.get("tile") or "")))
    slots: list[dict] = []
    for seq in sorted(acc):
        obs = sorted(acc[seq], key=lambda x: x[0])
        tiles = Counter(t for _tt, _tid, _b, t in obs if t and t != "?")
        tile = tiles.most_common(1)[0][0] if tiles else ""
        tids = sorted({tid for _tt, tid, _b, _t in obs if tid is not None})
        fb = obs[0][2]
        slots.append({
            "seq": seq, "tile": tile, "first_t": round(obs[0][0], 3), "first_box": fb,
            "last_seen_t": round(obs[-1][0], 3), "n_frames": len(obs),
            "n_track_ids": len(tids), "track_ids": tids,
            "blink": len(tids) > 1,
        })
    return slots


def river_centroid(slots: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    cs = [center(s["first_box"]) for s in slots if s.get("first_box") and len(s["first_box"]) >= 4]
    if not cs:
        return (960.0, 450.0)
    xs = sorted(c[0] for c in cs)
    ys = sorted(c[1] for c in cs)
    return (xs[len(xs) // 2], ys[len(ys) // 2])


def entry_side_owner(box: Sequence[float], centroid: tuple[float, float],
                     *, dead_zone: float = 40.0) -> tuple[str, str]:
    """first_box 相对牌河质心的主方向 → 进入侧 → 玩家。偏移太小判 'unknown'（贴边/居中）。"""
    if not box or len(box) < 4:
        return ("unknown", "no_box")
    cx, cy = center(box)
    dx, dy = cx - centroid[0], cy - centroid[1]
    if abs(dx) <= dead_zone and abs(dy) <= dead_zone:
        return ("unknown", "center")
    if abs(dx) >= abs(dy):
        side = "right" if dx > 0 else "left"
    else:
        side = "bottom" if dy > 0 else "top"
    return (SIDE_TO_PLAYER[side], side)


def rotation_owners(slots: Sequence[Mapping[str, Any]], *, turn_order: Sequence[str] = TURN_ORDER,
                    phase: int = 0) -> list[str]:
    """纯轮转：第 idx 个弃牌槽 → turn_order[(idx+phase)%4]。pass 无 meld 标记 → 全部 meld_uncertain。"""
    n = len(turn_order)
    return [turn_order[(i + phase) % n] for i in range(len(slots))]


def best_phase(slots: Sequence[Mapping[str, Any]], *, turn_order: Sequence[str] = TURN_ORDER) -> tuple[int, float, list[float]]:
    """绝对轮相位未知（录制从中段起）→ 选与进入侧证据 agreement 最高的相位。返回 (phase, 最佳agreement, 各相位agreement)。"""
    cent = river_centroid(slots)
    sides = [entry_side_owner(s["first_box"], cent)[0] for s in slots]
    known = [i for i, o in enumerate(sides) if o != "unknown"]
    n = len(turn_order)
    ags: list[float] = []
    for ph in range(n):
        rot = rotation_owners(slots, turn_order=turn_order, phase=ph)
        hit = sum(1 for i in known if rot[i] == sides[i])
        ags.append(round(hit / len(known), 4) if known else 0.0)
    ph = max(range(n), key=lambda k: ags[k]) if known else 0
    return ph, (ags[ph] if known else 0.0), ags


def agreement_report(slots: Sequence[Mapping[str, Any]], *, turn_order: Sequence[str] = TURN_ORDER) -> dict:
    """②：进入侧独立证据 vs 轮转链预测的 agreement（含 best_phase 对齐与未对齐原始值）。"""
    cent = river_centroid(slots)
    sides = [entry_side_owner(s["first_box"], cent) for s in slots]
    side_owner = [o for o, _sd in sides]
    ph, ag_best, ags = best_phase(slots, turn_order=turn_order)
    rot_aligned = rotation_owners(slots, turn_order=turn_order, phase=ph)
    rot_raw = rotation_owners(slots, turn_order=turn_order, phase=0)
    known = [i for i, o in enumerate(side_owner) if o != "unknown"]
    raw_hit = sum(1 for i in known if rot_raw[i] == side_owner[i])
    per_slot = []
    for i, s in enumerate(slots):
        per_slot.append({
            "seq": s["seq"], "tile": s["tile"], "first_t": s["first_t"],
            "blink": s["blink"], "n_frames": s["n_frames"], "n_track_ids": s["n_track_ids"],
            "side": sides[i][1], "side_owner": side_owner[i],
            "rotation_owner": rot_aligned[i], "agree": bool(side_owner[i] != "unknown" and rot_aligned[i] == side_owner[i]),
            "meld_uncertain": True,   # pass 行无 meld 标记
        })
    return {
        "n_slots": len(slots), "n_side_known": len(known),
        "n_side_unknown": len(slots) - len(known),
        "best_phase": ph, "agreement_aligned": ag_best,
        "agreement_raw_phase0": round(raw_hit / len(known), 4) if known else 0.0,
        "agreement_by_phase": ags, "per_slot": per_slot,
    }


def align_slots(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]],
                *, tile_match: bool = True, pos_tol: float = 90.0) -> list[tuple[int, int]]:
    """跨趟槽位对齐：同 tile 且 first_box 中心距 ≤ pos_tol，一对一贪心（按距离升序）。"""
    ca = {i: center(s["first_box"]) for i, s in enumerate(a) if s.get("first_box") and len(s["first_box"]) >= 4}
    cb = {j: center(s["first_box"]) for j, s in enumerate(b) if s.get("first_box") and len(s["first_box"]) >= 4}
    cands = []
    for i, pci in ca.items():
        for j, pcj in cb.items():
            if tile_match and a[i].get("tile") and b[j].get("tile") and a[i]["tile"] != b[j]["tile"]:
                continue
            d = _dist(pci, pcj)
            if d <= pos_tol:
                cands.append((d, i, j))
    cands.sort()
    ui, uj, out = set(), set(), []
    for _d, i, j in cands:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); out.append((i, j))
    return out


def cross_pass_consistency(passes_slots: Sequence[Sequence[Mapping[str, Any]]],
                           *, turn_order: Sequence[str] = TURN_ORDER) -> dict:
    """③：多趟各自算归属（rotation@best_phase + entry_side），以第一趟为参照按槽位对齐，
    算跨趟归属一致率（同一物理槽在多趟是否判给同一玩家）。"""
    if len(passes_slots) < 2:
        return {"n_passes": len(passes_slots), "note": "need >=2 passes"}
    ref = passes_slots[0]
    ref_rot = rotation_owners(ref, turn_order=turn_order, phase=best_phase(ref, turn_order=turn_order)[0])
    ref_cent = river_centroid(ref)
    ref_side = [entry_side_owner(s["first_box"], ref_cent)[0] for s in ref]
    rot_match = rot_tot = side_match = side_tot = 0
    slot_rows = []
    for j in range(len(ref)):
        owners_r, owners_s = [ref_rot[j]], [ref_side[j]]
        for other in passes_slots[1:]:
            pairs = align_slots(ref, other)
            mp = {i: jj for i, jj in pairs}
            if j not in mp:
                continue
            o = other[mp[j]]
            orot = rotation_owners(other, turn_order=turn_order, phase=best_phase(other, turn_order=turn_order)[0])
            ocent = river_centroid(other)
            oside = entry_side_owner(o["first_box"], ocent)[0]
            owners_r.append(orot[mp[j]])
            owners_s.append(oside)
        if len(owners_r) >= 2:
            rot_tot += 1
            rot_match += int(len(set(owners_r)) == 1)
            ss = [x for x in owners_s if x != "unknown"]
            if ss:
                side_tot += 1
                side_match += int(len(set(ss)) == 1)
        slot_rows.append({"seq": ref[j]["seq"], "tile": ref[j]["tile"],
                          "owners_rotation": owners_r, "owners_side": owners_s,
                          "rotation_stable": bool(len(owners_r) >= 2 and len(set(owners_r)) == 1)})
    return {
        "n_passes": len(passes_slots), "ref_slots": len(ref),
        "rotation_consistency": round(rot_match / rot_tot, 4) if rot_tot else None,
        "side_consistency": round(side_match / side_tot, 4) if side_tot else None,
        "rot_compared": rot_tot, "side_compared": side_tot,
        "per_slot": slot_rows,
    }


def anatomy(rep: Mapping[str, Any]) -> dict:
    """④：agreement 低槽位归因。"""
    per = rep["per_slot"]
    n = len(per) or 1
    dis = [p for p in per if not p["agree"]]
    reasons = Counter()
    for p in dis:
        if p["side"] in ("center", "no_box"):
            reasons["首帧贴中心/无框(看不到进入侧)"] += 1
        elif p["n_frames"] <= 1:
            reasons["首帧太晚/仅一帧(证据不足)"] += 1
        elif p["blink"]:
            reasons["blink换槽(多track_id)"] += 1
        else:
            reasons["疑似副露断链(轮转被吃碰打乱)"] += 1
    return {
        "n_slots": len(per), "n_disagree": len(dis),
        "disagree_rate": round(len(dis) / n, 4),
        "reason_breakdown": {k: {"count": v, "pct": round(v / n, 4)} for k, v in reasons.items()},
        "n_blink_slots": sum(1 for p in per if p["blink"]),
        "n_side_unknown": sum(1 for p in per if p["side_owner"] == "unknown"),
        "meld_uncertain_all": True,
    }


def run_pass(path: str, *, turn_order: Sequence[str] = TURN_ORDER) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    slots = build_slots(d["frames"])
    rep = agreement_report(slots, turn_order=turn_order)
    return {"path": path, "n_slots": len(slots), "agreement": rep, "anatomy": anatomy(rep), "slots": slots}


def main() -> None:
    ap = argparse.ArgumentParser(description="DD R15 打牌归属影子原型（纯离线）")
    ap.add_argument("--passes", default="outputs/handoff_1310/RT/ab_stab_1x/pass_*_rel_r12.json",
                    help="pass JSON glob（同一视频多趟）")
    ap.add_argument("--out", default="outputs/handoff_1340/DD/owner_shadow_result.json")
    ap.add_argument("--turn-order", default=",".join(TURN_ORDER))
    args = ap.parse_args()
    to = tuple(x.strip() for x in args.turn_order.split(",") if x.strip())
    paths = sorted(glob.glob(args.passes))
    result: dict[str, Any] = {"turn_order": list(to), "passes": [], "note": "pass 行无 meld 标记→纯轮转+meld_uncertain"}
    all_slots = []
    for p in paths:
        r = run_pass(p, turn_order=to)
        result["passes"].append({"path": r["path"], "n_slots": r["n_slots"],
                                 "agreement": {k: v for k, v in r["agreement"].items() if k != "per_slot"},
                                 "per_slot": r["agreement"]["per_slot"], "anatomy": r["anatomy"]})
        all_slots.append(r["slots"])
        print(f"[{Path(p).name}] slots={r['n_slots']} agree_aligned={r['agreement']['agreement_aligned']} "
              f"raw={r['agreement']['agreement_raw_phase0']} best_phase={r['agreement']['best_phase']} "
              f"side_unknown={r['anatomy']['n_side_unknown']} blink={r['anatomy']['n_blink_slots']}", flush=True)
    if len(all_slots) >= 2:
        result["cross_pass"] = cross_pass_consistency(all_slots, turn_order=to)
        cp = result["cross_pass"]
        print(f"[cross_pass] passes={cp['n_passes']} rotation_consistency={cp.get('rotation_consistency')} "
              f"side_consistency={cp.get('side_consistency')}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", str(out), flush=True)


if __name__ == "__main__":
    main()
