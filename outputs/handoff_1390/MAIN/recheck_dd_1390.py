# -*- coding: utf-8 -*-
"""主线独立复核（r24/第十六轮）：DD R20 hand 锚解耦 ABBA。

两部分（不誊写报告，全部独立重算）：
①从落盘 JSON 重算配对加权总一致率、槽率、verdict 口径；
②归因实验：假设——r22 模拟的 0.689/0.756 是在「label 回填开着」的 TableMemory 语义下测的
  （旧门控在 live_server 调用方，模拟脚本直接喂 hand_discard 时回填无条件生效）；
  本轮 B 臂默认关回填 → 低的是"真实默认配置"的数字。
  实验：MAHJONG_HAND_LABEL_HINT=1 重跑 B 臂（复用 DD 落盘脚本的 arm_eval，不改其代码），
  若稠密回到 ≈0.689、稀疏回到 ≈0.756，则回归归因于回填关闭（而非生产代码演进）。
红线：只读；assert 禁读 280_320（脚本内已有）；不写 mahjong/。
"""
from __future__ import annotations

import json
import os
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

new_p = ROOT / "outputs" / "handoff_1390" / "DD" / "hand_anchor_abba_1390.json"
old_p = ROOT / "outputs" / "handoff_1380" / "DD" / "hand_anchor_ab.json"
new = json.loads(new_p.read_text(encoding="utf-8"))
old = json.loads(old_p.read_text(encoding="utf-8"))

print("== ① JSON 落盘重算（配对加权 → overall）==")
ok_all = True
for key in ("dense", "sparse"):
    for arm in ("A_baseline", "B_hand_anchor"):
        a = new["arms"][key][arm]
        pairs = a["pairs"]
        # 用 compared 数与整数解验证 overall：overall = sum(p_i * n_i) / sum(n_i)，
        # 这里改用分数反推每个 pair 的对比槽数（分母 5..46），与 1380 复核同款方法。
        fr = {k: Fraction(v).limit_denominator(200) for k, v in pairs.items()}
        sols = []
        import itertools
        for dens in itertools.product(range(5, 47), repeat=3):
            if sum(dens) != a["compared"]:
                continue
            nums = [fr[k] * d for k, d in zip(pairs, dens)]
            if all(n.denominator == 1 for n in nums):
                sols.append((dens, [int(n) for n in nums], sum(nums) / a["compared"]))
        match = [s for s in sols if abs(float(s[2]) - a["cross_phase_consistency"]) < 5e-4]
        pp = a["hand_anchor"]["per_phase"]
        tot_slots = sum(v["n_slots"] for v in pp.values())
        tot_hand = sum(v["n_hand_anchor_slots"] for v in pp.values())
        rate = round(tot_hand / tot_slots, 4) if tot_slots else None
        rate_ok = rate == a["hand_anchor"]["hand_anchor_slot_rate"]
        ok = bool(match) and rate_ok
        ok_all &= ok
        print(f"{key} {arm}: overall={a['cross_phase_consistency']} "
              f"pair整数解匹配={len(match)>0} (sols={sols[:3]}) | "
              f"槽率重算={rate} json={a['hand_anchor']['hand_anchor_slot_rate']} 一致={rate_ok}")
print("verdict 口径复核:", json.dumps(new["verdict"], ensure_ascii=False))
print("① 全部一致:", ok_all)

print()
print("== ①b A 臂与 r22 落盘逐对比对（驱动忠实性）==")
old_key = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_40_100.pkl"}
for key in ("dense", "sparse"):
    for arm in ("A_baseline", "B_hand_anchor"):
        n = new["arms"][key][arm]["pairs"]
        o = old["arms"][old_key[key]][arm]["pairs"]
        same = {k: (n.get(k), o.get(k)) for k in set(n) | set(o)}
        diffs = {k: v for k, v in same.items() if abs((v[0] or 0) - (v[1] or 0)) > 1e-9}
        print(f"{key} {arm}: pairs 新={n} 旧={o} 差异对={diffs or '无'}")

print()
print("== ② 归因实验：MAHJONG_HAND_LABEL_HINT=1 重跑 B 臂 ==")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import importlib.util
spec = importlib.util.spec_from_file_location(
    "dd_abba", ROOT / "outputs" / "handoff_1390" / "DD" / "hand_anchor_abba_1390.py")
dd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dd)

os.environ["MAHJONG_HAND_LABEL_HINT"] = "1"
out = {"backfill_on_rerun": {}}
for cache, key in ((dd.OCE.DENSE, "dense"), (dd.OCE.SPARSE, "sparse")):
    b_on = dd.arm_eval(cache, inject=True)
    a_on = dd.arm_eval(cache, inject=False)
    recorded_b = new["arms"][key]["B_hand_anchor"]["cross_phase_consistency"]
    recorded_a = new["arms"][key]["A_baseline"]["cross_phase_consistency"]
    r22_b = old["arms"][old_key[key]]["B_hand_anchor"]["cross_phase_consistency"]
    out["backfill_on_rerun"][key] = {
        "B_backfill_on": b_on["cross_phase_consistency"], "B_pairs": b_on["pairs"],
        "B_slot_rate": b_on["hand_anchor"]["hand_anchor_slot_rate"],
        "A_backfill_on": a_on["cross_phase_consistency"],
        "recorded_B_default_off": recorded_b, "recorded_A": recorded_a, "r22_B": r22_b,
    }
    print(f"[{key}] B(回填=1 重跑)={b_on['cross_phase_consistency']:.4f} pairs={b_on['pairs']} | "
          f"A(回填=1 重跑,应不变)={a_on['cross_phase_consistency']:.4f} | "
          f"本轮落盘B(默认关)={recorded_b} r22 B={r22_b}")
(HERE / "recheck_dd_1390_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved recheck_dd_1390_result.json")
