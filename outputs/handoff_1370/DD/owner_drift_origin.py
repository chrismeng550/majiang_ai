# -*- coding: utf-8 -*-
"""DD R18（第十四轮）：归属相位漂移解剖 + origin 锚定可行性（纯离线，读已有 pass JSON）。

不碰生产、不跑真机。五阶段：
 ① 漂移形态：17 对齐槽 owner 错位是否为"均匀 ±1 平移"；给 shift 分布 + 最佳单一全局相位一致率。
 ② origin 锚可行性：origin_side→玩家 的判别力（同行一致率）、区域方案上限、钉相位最少需几个锚。
 ④ 加锚模拟：baseline 0.353 → 最佳全局相位 / origin 覆盖 / 混合，各自跨趟一致率（纯函数模拟）。
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
R17 = ROOT = HERE.parents[1] / "handoff_1360" / "DD"
TURN = ("我", "下家", "对家", "上家")
ATTRIB = ("turn", "turn_recovered", "hand", "origin", "meld_takeover")
# 标准方位→玩家（下家=右、上家=左、对家=上、我=下）
SIDE2PLAYER = {"left": "上家", "right": "下家", "top": "对家", "bottom": "我"}


def _rows(pass_json):
    out = []
    for t, rs in pass_json["frames"]:
        for r in rs:
            out.append((float(t), r))
    return out


def slot_view(pass_json):
    """seq -> {attrib_owner, attrib_src, origin_side(众数,conf>0), origin_src_count}"""
    tl = defaultdict(list)
    for t, r in _rows(pass_json):
        tl[int(r["seq"])].append((t, r))
    view = {}
    for s, v in tl.items():
        v.sort()
        owner = src = None
        for t, r in v:
            if r["owner"] in TURN and r["owner_source"] in ATTRIB:
                owner, src = r["owner"], r["owner_source"]
                break
        sides = Counter(r["origin_side"] for t, r in v if r.get("origin_side") and r.get("origin_conf", 0) > 0)
        view[s] = {"owner": owner, "src": src, "origin_side": (sides.most_common(1)[0][0] if sides else None),
                   "n_origin_rows": sum(sides.values())}
    return view


def shift_distribution(v0, v1):
    common = sorted(set(v0) & set(v1))
    shift = Counter()
    detail = []
    for s in common:
        a, b = v0[s]["owner"], v1[s]["owner"]
        if a is None or b is None:
            continue
        d = (TURN.index(b) - TURN.index(a)) % 4
        shift[d] += 1
        detail.append({"seq": s, "p0": a, "p1": b, "shift": d,
                       "src0": v0[s]["src"], "src1": v1[s]["src"],
                       "oside0": v0[s]["origin_side"], "oside1": v1[s]["origin_side"]})
    return shift, detail


def best_single_phase_agreement(shift):
    """把整条 pass1 链统一平移 g 后与 pass0 对齐的最大一致率（=shift 分布的最大桶/总数）。"""
    tot = sum(shift.values())
    if not tot:
        return None, 0, 0
    best_g = max(shift, key=lambda g: shift[g])
    return round(shift[best_g] / tot, 4), best_g, tot


def origin_discriminability(pass_json):
    """同行 origin_side 与 owner 的一致率（canonical map）+ 每侧 owner 熵（判别力）。"""
    side_owner = defaultdict(Counter)
    agree = tot = 0
    for t, r in _rows(pass_json):
        sd = r.get("origin_side")
        ow = r.get("owner")
        if not sd or r.get("origin_conf", 0) <= 0 or ow not in TURN:
            continue
        tot += 1
        side_owner[sd][ow] += 1
        if SIDE2PLAYER.get(sd) == ow:
            agree += 1
    per_side = {}
    for sd, c in side_owner.items():
        n = sum(c.values())
        top, topn = c.most_common(1)[0]
        per_side[sd] = {"rows": n, "dominant_owner": top, "dominant_share": round(topn / n, 3),
                        "owner_dist": dict(c)}
    return {"rows_with_origin": tot, "agree_canonical": round(agree / tot, 4) if tot else None,
            "side_dist": dict(Counter(r.get("origin_side") for t, r in _rows(pass_json)
                                      if r.get("origin_side") and r.get("origin_conf", 0) > 0)),
            "per_side": per_side}


def simulate_anchoring(v0, v1, shift):
    """④：几种加锚策略下的跨趟一致率（纯模拟）。"""
    common = sorted(set(v0) & set(v1))
    both = [s for s in common if v0[s]["owner"] and v1[s]["owner"]]

    def consistency(get_owner):
        m = t = 0
        for s in both:
            a, b = get_owner(s, v0), get_owner(s, v1)
            if a and b:
                t += 1
                m += int(a == b)
        return round(m / t, 4) if t else None, t

    # baseline：轮转 attrib owner
    base, nb = consistency(lambda s, v: v[s]["owner"])
    # 策略A：最佳单一全局相位（把 p1 平移 best_g）
    best_g = max(shift, key=lambda g: shift[g]) if shift else 0
    def phase_fixed(s, v, is_p1):
        o = v[s]["owner"]
        if o is None:
            return None
        if is_p1:
            o = TURN[(TURN.index(o) - best_g) % 4]
        return o
    pf = 0
    for s in both:
        a = v0[s]["owner"]
        b = v1[s]["owner"]
        if a and b:
            pf += int(a == TURN[(TURN.index(b) - best_g) % 4])
    phase_align = round(pf / len(both), 4) if both else None
    # 策略B：origin 覆盖（有 origin_side 用 SIDE2PLAYER，否则轮转）
    def with_origin(s, v):
        sd = v[s]["origin_side"]
        return SIDE2PLAYER.get(sd) if sd else v[s]["owner"]
    wo_m = wo_t = 0
    for s in both:
        a, b = with_origin(s, v0), with_origin(s, v1)
        if a and b:
            wo_t += 1
            wo_m += int(a == b)
    origin_override = round(wo_m / wo_t, 4) if wo_t else None
    # origin 覆盖槽数（两趟都有 origin 的）
    n_origin_both = sum(1 for s in both if v0[s]["origin_side"] and v1[s]["origin_side"])
    return {
        "baseline_attrib": {"consistency": base, "compared": nb},
        "best_single_phase_shift": {"shift": best_g, "consistency": phase_align,
                                    "note": "把整条 pass1 统一平移 best_g 后的一致率"},
        "origin_override": {"consistency": origin_override, "n_origin_both": n_origin_both,
                            "note": "有 origin 的槽用 origin_side 直接判，其余轮转"},
    }


def main():
    p0 = json.loads((R17 / "pass_00_owner.json").read_text(encoding="utf-8"))
    p1 = json.loads((R17 / "pass_01_owner.json").read_text(encoding="utf-8"))
    v0, v1 = slot_view(p0), slot_view(p1)
    shift, detail = shift_distribution(v0, v1)
    bsa, best_g, tot = best_single_phase_agreement(shift)
    result = {
        "stage1_drift": {
            "n_common": tot, "shift_dist_mod4": {str(k): v for k, v in sorted(shift.items())},
            "uniform_shift_hypothesis": bool(max(shift.values(), default=0) == tot),
            "best_single_phase_agreement": bsa, "best_global_shift": best_g,
            "detail": detail,
        },
        "stage2_origin": {
            "pass0": origin_discriminability(p0), "pass1": origin_discriminability(p1),
        },
        "stage4_simulate": simulate_anchoring(v0, v1, shift),
    }
    print("=== ① 漂移 ===")
    print(" shift 分布(mod4):", result["stage1_drift"]["shift_dist_mod4"])
    print(" 均匀平移假设成立?", result["stage1_drift"]["uniform_shift_hypothesis"],
          " 最佳单一相位一致率:", bsa, "(best shift", best_g, ")")
    print("=== ② origin 判别力 ===")
    for k in ("pass0", "pass1"):
        o = result["stage2_origin"][k]
        print(f" {k}: rows_with_origin={o['rows_with_origin']} agree_canonical={o['agree_canonical']} side_dist={o['side_dist']}")
        for sd, d in o["per_side"].items():
            print(f"    {sd}: dominant={d['dominant_owner']}({d['dominant_share']}) dist={d['owner_dist']}")
    print("=== ④ 加锚模拟 ===")
    print(" ", json.dumps(result["stage4_simulate"], ensure_ascii=False))
    (HERE / "owner_drift_origin.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved owner_drift_origin.json")


if __name__ == "__main__":
    main()
