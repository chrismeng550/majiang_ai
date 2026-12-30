# -*- coding: utf-8 -*-
"""主线独立复核（R22/第十五轮）：从落盘 JSON 重算 DD hand 锚 A/B 关键数字。只读，不改任何交付。"""
import json
import itertools
from fractions import Fraction

ROOT = r"D:/ai/majiang_ai"
dd = json.loads(open(ROOT + "/outputs/handoff_1380/DD/hand_anchor_ab.json", encoding="utf-8").read())

print("== per-arm cross sums ==")
for cache, arms in dd["arms"].items():
    for name, arm in arms.items():
        ha = arm["hand_anchor"]
        pp = ha["per_phase_stats"]
        tot_slots = sum(v["n_slots"] for v in pp.values())
        tot_hand = sum(v["n_hand_anchor_slots"] for v in pp.values())
        tot_det = sum(v["n_discard_detected"] for v in pp.values())
        tot_inj = sum(v["n_discard_injected"] for v in pp.values())
        rate = tot_hand / tot_slots
        print(cache, name,
              "cross=", arm["cross_phase_consistency"], "compared=", arm["compared"],
              "| det json=", ha["discard_detected_total"], "sum=", tot_det,
              "| inj json=", ha["discard_injected_total"], "sum=", tot_inj,
              "| hand_slots=", tot_hand, "/", tot_slots, "=", round(rate, 4),
              "(json", ha["hand_anchor_slot_rate"], ")")
        for ph, v in pp.items():
            s = v["owner_source_dist"]
            ok = sum(s.values()) == v["n_slots"]
            print("   phase", ph, "src_dist", s, "sum==n_slots:", ok)
    a = arms["A_baseline"]
    b = arms["B_hand_anchor"]
    print("   delta B-A =", round(b["cross_phase_consistency"] - a["cross_phase_consistency"], 4))


def solve_pairs(pairs, total):
    fr = {k: Fraction(v).limit_denominator(100) for k, v in pairs.items()}
    ks = list(pairs)
    out = []
    for den in itertools.product(range(5, 46), repeat=3):
        if sum(den) != total:
            continue
        nums = [fr[k] * dn for k, dn in zip(ks, den)]
        if all(n.denominator == 1 for n in nums):
            overall = sum(nums) / total
            out.append((den, [int(n) for n in nums], float(overall)))
    return out


print()
print("== weighted-pair recompute ==")
for cache in ("cache_dyn_40_100_s3.pkl", "cache_dyn_40_100.pkl"):
    for name in ("A_baseline", "B_hand_anchor"):
        arm = dd["arms"][cache][name]
        sols = solve_pairs(arm["pairs"], arm["compared"])
        matches = [s for s in sols if abs(s[2] - arm["cross_phase_consistency"]) < 5e-4]
        print(cache, name, "solutions:", sols[:8], "| overall matches json:", len(matches) > 0,
              "json overall=", arm["cross_phase_consistency"])

print()
print("== density sweep consistency ==")
sw = dd["density_sweep"]
dense_a = dd["arms"]["cache_dyn_40_100_s3.pkl"]["A_baseline"]
for k in ("step1", "step2", "step4", "step8"):
    v = sw[k]
    print(k, "inj=", v["discard_injected"], "density=", v["approx_density"],
          "cross=", v["cross_phase_consistency"], "rate=", v["hand_anchor_slot_rate"])
same = sw["step8"]["cross_phase_consistency"] == dense_a["cross_phase_consistency"]
print("step8(inj=0) == A baseline:", same)
(x1, y1), (x2, y2) = (3, 0.5143), (15, 0.6889)
slope1 = (y2 - y1) / (x2 - x1)
need1 = 15 + (0.8 - y2) / slope1
(x1, y1), (x2, y2) = (6, 0.589), (15, 0.6889)
slope2 = (y2 - y1) / (x2 - x1)
need2 = 15 + (0.8 - y2) / slope2
print(f"slope(3->15)={slope1:.4f} per-anchor -> anchors for 0.8: {need1:.1f}")
print(f"slope(6->15)={slope2:.4f} per-anchor -> anchors for 0.8: {need2:.1f}")
print()
print("== report claims vs JSON ==")
checks = [
    ("dense A 0.5714", dd["arms"]["cache_dyn_40_100_s3.pkl"]["A_baseline"]["cross_phase_consistency"] == 0.5714),
    ("dense B 0.6889", dd["arms"]["cache_dyn_40_100_s3.pkl"]["B_hand_anchor"]["cross_phase_consistency"] == 0.6889),
    ("sparse A 0.5", dd["arms"]["cache_dyn_40_100.pkl"]["A_baseline"]["cross_phase_consistency"] == 0.5),
    ("sparse B 0.7561", dd["arms"]["cache_dyn_40_100.pkl"]["B_hand_anchor"]["cross_phase_consistency"] == 0.7561),
    ("dense rate 0.0488", dd["arms"]["cache_dyn_40_100_s3.pkl"]["B_hand_anchor"]["hand_anchor"]["hand_anchor_slot_rate"] == 0.0488),
    ("sparse rate 0.0833", dd["arms"]["cache_dyn_40_100.pkl"]["B_hand_anchor"]["hand_anchor"]["hand_anchor_slot_rate"] == 0.0833),
    ("dense det 15", dd["arms"]["cache_dyn_40_100_s3.pkl"]["B_hand_anchor"]["hand_anchor"]["discard_detected_total"] == 15),
    ("sparse det 6", dd["arms"]["cache_dyn_40_100.pkl"]["B_hand_anchor"]["hand_anchor"]["discard_detected_total"] == 6),
    ("dense B src40 turn32/recov2/hand2",
     dd["arms"]["cache_dyn_40_100_s3.pkl"]["B_hand_anchor"]["hand_anchor"]["per_phase_stats"]["40.0"]["owner_source_dist"]
     == {"turn": 32, "turn_recovered": 2, "hand": 2}),
    ("sweep 3->0.5143", sw["step4"]["cross_phase_consistency"] == 0.5143),
    ("sweep 6->0.589", sw["step2"]["cross_phase_consistency"] == 0.589),
    ("sweep 15->0.6889", sw["step1"]["cross_phase_consistency"] == 0.6889),
]
for label, ok in checks:
    print(("PASS " if ok else "FAIL ") + label)
