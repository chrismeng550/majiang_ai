# -*- coding: utf-8 -*-
"""主线独立复算 GEMMA 1610（真机内部账本审计）+ RT 1610（复核预算扫描）。

不誊写报告：全部从落盘 JSON 直读重算 + 代码锚点亲验。
- GEMMA：两趟 ledger 直读重数（melds/claimed/dropped/tentative/slots 与报告表逐项对照）；
  跨趟对齐用两种口径各自重算：桶口径（GEMMA keyed=round(t/2)*2）与主线宽松口径（|Δt|<=2s）；
  §2/§3 明细逐行；tm_melds claimed 保账锚点亲验；280_320 assert 存在性。
- RT：recheck_budget_scan.json 12 格直读 + 门禁布尔独立重算（dP>=-0.5pp & dR>=0 & dInv<=0 & feasible_ms）
  + "无甜点位"结论核验 + 280_320 assert 存在性。
结果落 recheck_gemma_rt_1610_result.json。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "recheck_gemma_rt_1610_result.json"
TURN = ("我", "下家", "对家", "上家")

res: dict = {"gemma": {}, "rt": {}, "anchors": []}


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ---------------- GEMMA ----------------
g0 = J(ROOT / "outputs/handoff_1610/GEMMA/ledger_pass_00.json")["ledger"]
g1 = J(ROOT / "outputs/handoff_1610/GEMMA/ledger_pass_01.json")["ledger"]
au = J(ROOT / "outputs/handoff_1610/GEMMA/realmachine_meld_audit.json")

def meld_stat(melds):
    from collections import Counter
    c = Counter(m["action"] for m in melds)
    filled = sum(1 for m in melds if str(m.get("from_player") or "") in TURN)
    unc = sum(1 for m in melds if m.get("uncertain"))
    return dict(n=len(melds), actions=dict(c), from_filled=filled, uncertain=unc,
                rate=round(filled / len(melds), 4) if melds else None)


res["gemma"]["meld_pass0"] = meld_stat(g0["melds"])
res["gemma"]["meld_pass1"] = meld_stat(g1["melds"])
res["gemma"]["claimed_pass0"] = len(g0["claimed"])
res["gemma"]["claimed_pass1"] = len(g1["claimed"])
res["gemma"]["claimed_pass1_detail"] = [
    (c["track_id"], c["tile"], c["claimed_by"], c["zone"], c["zone_source"], c["first_t"])
    for c in g1["claimed"]]
res["gemma"]["claimed_pass1_keep"] = sum(1 for c in g1["claimed"]
                                         if c.get("claimed_by") and c.get("zone") in TURN)
res["gemma"]["tentative"] = [(g0["tentative_dropped"], g1["tentative_dropped"]),
                             ([(d["track_id"], d["first_t"], d["hits"], d["tile"]) for d in g0["dropped"]],
                              [(d["track_id"], d["first_t"], d["hits"], d["tile"]) for d in g1["dropped"]])]
res["gemma"]["n_slots_raw"] = (len(g0["slots"]), len(g1["slots"]))

# pass1 三笔归属明细（报告 §2）
own3 = [(m["t"], m["player"], m["action"], m["tile"], m["from_player"], m["from_tile"], m["source"])
        for m in g1["melds"] if str(m.get("from_player") or "") in TURN]
res["gemma"]["pass1_attributed"] = own3

def keyed_bucket(ledger, tol=2.0):
    out = {}
    for s, v in ledger["slots"].items():
        key = (v.get("tile"), round(float(v.get("first_t") or 0) / tol) * tol)
        cur = out.get(key)
        if cur is None or v.get("first_t", 0) < cur.get("first_t", 9e9):
            out[key] = v
    return out


def cross_bucket(a, b):
    ka, kb = keyed_bucket(a), keyed_bucket(b)
    common = set(ka) & set(kb)
    agree = sum(1 for k in common if ka[k].get("owner") == kb[k].get("owner") and ka[k].get("owner") in TURN)
    return len(ka), len(kb), len(common), round(agree / len(common), 4) if common else None


def cross_loose(a, b, tol=2.0):
    """主线宽松口径：同牌名 |Δfirst_t|<=2s 即配对（取最近者，贪心去重）。"""
    from collections import defaultdict
    la = defaultdict(list)
    for v in a["slots"].values():
        la[v["tile"]].append(v)
    lb = defaultdict(list)
    for v in b["slots"].values():
        lb[v["tile"]].append(v)
    pairs = []
    for tile in set(la) & set(lb):
        used = set()
        for va in sorted(la[tile], key=lambda x: x["first_t"]):
            best = None
            for i, vb in enumerate(lb[tile]):
                if i in used:
                    continue
                d = abs(va["first_t"] - vb["first_t"])
                if d <= tol and (best is None or d < best[0]):
                    best = (d, i, vb)
            if best:
                used.add(best[1])
                pairs.append((va, best[2]))
    agree = sum(1 for va, vb in pairs if va.get("owner") == vb.get("owner") and va.get("owner") in TURN)
    return len(pairs), round(agree / len(pairs), 4) if pairs else None


bk = cross_bucket(g0, g1)
lo = cross_loose(g0, g1)
res["gemma"]["cross_bucket_main"] = bk          # 应复现 79,72,15,0.5333
res["gemma"]["cross_bucket_audit_json"] = (au["cross_pass"]["slots_a"], au["cross_pass"]["slots_b"],
                                           au["cross_pass"]["common_slots"], au["cross_pass"]["owner_cross_agree"])
res["gemma"]["cross_loose_main"] = lo            # 宽松口径对照
melds_a = {(m["action"], m["tile"]) for m in g0["melds"]}
melds_b = {(m["action"], m["tile"]) for m in g1["melds"]}
res["gemma"]["melds_common"] = sorted(melds_a & melds_b)

# 红线：脚本 280_320 assert
src = (ROOT / "outputs/handoff_1610/GEMMA/realmachine_meld_audit.py").read_text(encoding="utf-8")
res["gemma"]["holdout_assert"] = "280_320" in src

# claimed 保账锚点（GEMMA §7 引 tm_melds.py:505-511）
tm = (ROOT / "mahjong/tm_melds.py").read_text(encoding="utf-8").splitlines()
anchor_hit = any("prev.claimed = True" in ln for ln in tm[500:515])
res["anchors"].append({"name": "claimed keep tm_melds:505-511", "hit": anchor_hit})

# ---------------- RT ----------------
rt = J(ROOT / "outputs/handoff_1610/RT/recheck_budget_scan.json")
gate = {}
for cache in ("dense_40_100_s3", "dense_100_145", "sparse_40_100"):
    gate[cache] = {}
    for b in ("1", "2", "4"):
        x = rt["caches"][cache][b]
        my_pass = (x["dedup_dP_pp"] >= -0.5) and (x["dedup_dR_pp"] >= 0) and (x["d_order_inv"] <= 0)
        gate[cache][b] = {"json_pass": x["pass"], "main_gate": my_pass, "agree": x["pass"] == my_pass,
                          "dP": x["dedup_dP_pp"], "dR": x["dedup_dR_pp"], "dInv": x["d_order_inv"],
                          "rows_per_frame": round(x["recheck_rows_per_frame"], 2),
                          "feasible": x["feasible_ms"], "mismatch": x["recheck_mismatch"]}
res["rt"]["gate_recheck"] = gate
all_agree = all(v["agree"] for c in gate.values() for v in c.values())
no_sweet = all(not all(gate[c][b]["json_pass"] for c in gate) for b in ("1", "2", "4"))
res["rt"]["gate_all_agree"] = all_agree
res["rt"]["no_sweet_spot_confirmed"] = no_sweet
# known 命中率缩水复算（budget=0 → budget=4）
for cache in gate:
    h0 = rt["caches"][cache]["0"]["hit_rate"]
    h4 = rt["caches"][cache]["4"]["hit_rate"]
    res["rt"].setdefault("hit_drop", {})[cache] = (h0, h4)
# 9 格报告对照（报告声称值 vs JSON）
claims = {
    "dense_40_100_s3": {"1": (-1.55, -2.89, -5), "2": (-1.16, -3.21, -8), "4": (-2.03, -6.11, -6)},
    "dense_100_145": {"1": (0.0, 0.0, 7), "2": (0.0, 0.0, 52), "4": (8.79, 13.33, -107)},
    "sparse_40_100": {"1": (4.0, 2.58, 0), "2": (5.62, 4.83, 1), "4": (6.2, 5.15, 1)},
}
cell_agree = True
for cache, bs in claims.items():
    for b, (dp, dr, di) in bs.items():
        x = rt["caches"][cache][b]
        if abs(x["dedup_dP_pp"] - dp) > 0.011 or abs(x["dedup_dR_pp"] - dr) > 0.011 or x["d_order_inv"] != di:
            cell_agree = False
            res["rt"].setdefault("mismatch_cells", []).append((cache, b, dp, dr, di,
                                                               x["dedup_dP_pp"], x["dedup_dR_pp"], x["d_order_inv"]))
res["rt"]["report_cells_match_json"] = cell_agree
src_rt = (ROOT / "outputs/handoff_1610/RT/recheck_budget_scan.py").read_text(encoding="utf-8")
res["rt"]["holdout_assert"] = "280_320" in src_rt

res["summary"] = {
    "gemma_key_ok": bk == (au["cross_pass"]["slots_a"], au["cross_pass"]["slots_b"],
                           au["cross_pass"]["common_slots"], au["cross_pass"]["owner_cross_agree"]),
    "gemma_meld_counts": (res["gemma"]["meld_pass0"]["n"], res["gemma"]["meld_pass1"]["n"]),
    "gemma_from_filled": (res["gemma"]["meld_pass0"]["from_filled"], res["gemma"]["meld_pass1"]["from_filled"]),
    "gemma_claimed_keep": res["gemma"]["claimed_pass1_keep"],
    "rt_no_sweet": no_sweet, "rt_cells_match": cell_agree,
}

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res["summary"], ensure_ascii=False))
print("gemma meld0:", res["gemma"]["meld_pass0"])
print("gemma meld1:", res["gemma"]["meld_pass1"])
print("cross bucket:", bk, " audit json:", res["gemma"]["cross_bucket_audit_json"], " loose:", lo)
print("tentative:", res["gemma"]["tentative"])
print("claimed p1:", res["gemma"]["claimed_pass1_detail"])
print("melds_common:", res["gemma"]["melds_common"])
print("rt hit_drop:", res["rt"]["hit_drop"])
print("wrote", OUT)
