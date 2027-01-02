# -*- coding: utf-8 -*-
"""DS R11#1：on0→combo 逐条对账（"0 误杀"证伪/证实 + 重复匹配/owner 口径/边界效应分类）。

判据预声明（先于实跑）：
- 重放口径与 r10_p1_combo_probe.replay_hs 完全一致（同喂法同缓存），但 dump 全量明细：
  每档 off/on0/combo 各自的 obs_river 行集 + 每 hint 的命中明细（命中 obs 行 t/tile/Δt）。
- 真值锚主口径沿用 R9/R10：**off_ctrl 档 obs_river**（关态 river，不随 hint 喂锚变化）；
  另附"自身档 obs_river"锚的差异行（喂锚影响 river 行集的自证）。
- 逐条分类表（判据先行）：
  * 误杀候选：TILE_CHECK 杀且 on0 同 (t, tile) 判真（±0.05s 对齐）——"0 误杀"证伪证据；
  * 真杀：杀且 on0 同 (t, tile) 判假；
  * 重复匹配：同一 obs_river (t, tile) 行被同档 ≥2 条 hint 命中（HS 抖动重复触发同一真值）；
  * owner 口径存疑：命中的真值锚若为 GT 判定表 owner≠"我" 事件（hint 语义=本家打出，
    他家 river 行不应作本家 hint 真值锚）；GT 未覆盖区域标 gt_uncovered；
  * 边界效应：|Δt| ∈ (1.2, 1.3] 的命中或险些命中（R10 发现 4万@100.0 vs 四萬@98.77 Δ=1.230）。
- GT 判定表 = outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json
  （用户第七~十轮帧条盲判校对；11 独立事件，我打牌 6 次；unknown 行不参与 owner 对账）。
- 留出段 280-320 assert 封存；argparse 防呆：无 --run 只打印判据。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r11_on0_combo_reconcile.py --run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "handoff_1610" / "DD"))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
sys.path.insert(0, str(HERE))

OUT = HERE / "r11_on0_combo_reconcile.json"
SEGS = ["dense_100_145", "dense_40_100"]
GT_PATH = ROOT / "outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json"
WIN = 1.2
CRITERIA = {
    "真值锚": "off_ctrl 档 obs_river（关态 river，ever_seen 口径）；另附自身档锚差异行",
    "误杀候选": "TILE_CHECK 杀且 on0 同(t,tile)±0.05s 判真 → '0误杀'证伪证据",
    "真杀": "杀且 on0 同(t,tile) 判假",
    "重复匹配": "同一 obs_river (t,tile) 行被同档 ≥2 条 hint 命中",
    "owner口径存疑": "命中锚对应 GT 事件 owner≠我（hint 语义=本家打出）；gt_uncovered=GT 未覆盖",
    "边界效应": "|Δt|∈(1.2,1.3] 的命中或险些未命中",
    "不预判": "分类只给事实，裁决归大脑",
}


def load_gt() -> list[dict]:
    d = json.loads(GT_PATH.read_text(encoding="utf-8"))
    evs = []
    for k, v in d["passes"].items():
        for e in v["events"]:
            evs.append({"t": float(e["t"]), "tile": str(e["tile"]),
                        "owner": str(e["owner"]), "src": str(e.get("owner_source") or ""),
                        "conf": str(e.get("conf") or ""), "pass": k})
    evs.sort(key=lambda x: x["t"])
    return evs


def hits_detail(hints, obs_river, win=WIN):
    """每条 hint 的命中明细（可多命中：±win 内全部同名 obs 行）。"""
    out = []
    for h in hints:
        hs = [o for o in obs_river if h["tile"] == o["tile"] and abs(h["t"] - o["t"]) <= win]
        hs.sort(key=lambda o: abs(h["t"] - o["t"]))
        out.append({**h, "hits": [{"t": o["t"], "dt": round(h["t"] - o["t"], 3)}
                                  for o in hs[:4]]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="R11#1 on0→combo 逐条对账（无 --run 不实跑）")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    print("判据预声明：")
    print(json.dumps(CRITERIA, ensure_ascii=False, indent=1))
    if not args.run:
        print("\n[防呆] 未加 --run，不实跑。实跑：")
        print(f"  .venv/Scripts/python.exe -X utf8 {Path(__file__).relative_to(ROOT)} --run")
        return

    import reconcile_1720 as R
    from r10_p1_combo_probe import replay_hs

    gt = load_gt()
    out = {"criteria": CRITERIA, "gt_table": gt, "segs": {}}
    for seg in SEGS:
        path = R.CACHES[seg]
        off = replay_hs(path, None, False)
        on0 = replay_hs(path, 0, False)
        combo = replay_hs(path, 0, True)
        # 自身档锚差异（喂锚是否改变 river 行集）
        def keyset(rows):
            return {(round(r["t"], 2), r["tile"]) for r in rows}
        ks_off, ks_on0, ks_combo = keyset(off["obs_river"]), keyset(on0["obs_river"]), keyset(combo["obs_river"])
        seg_out = {
            "duration_s": round(off["t1"] - off["t0"], 1),
            "n_obs_river_off_on0_combo": [len(off["obs_river"]), len(on0["obs_river"]), len(combo["obs_river"])],
            "anchor_diff_on0_vs_off": sorted(ks_on0 - ks_off)[:20],
            "anchor_diff_combo_vs_off": sorted(ks_combo - ks_off)[:20],
            "on0_hints_detail": hits_detail(on0["hints"], off["obs_river"]),
            "combo_hints_detail": hits_detail(combo["hints"], off["obs_river"]),
            "combo_rejected_detail": [],
        }
        # rejected 逐条：on0 对应位命中情况（误杀判定核心）
        on0_key = {(round(h["t"], 2), h["tile"]): h for h in on0["hints"]}
        on0_hits = {**{id(h): h for h in seg_out["on0_hints_detail"]}}
        on0_by_key = {(round(h["t"], 2), h["tile"]): seg_out["on0_hints_detail"][i]
                      for i, h in enumerate(on0["hints"])}
        for rj in combo["rejected"]:
            k = (round(rj["t"], 2), rj["tile"])
            corr = on0_by_key.get(k)
            seg_out["combo_rejected_detail"].append({
                **rj,
                "on0_verdict": ("true" if corr and corr["hits"] else
                                "false" if corr else "absent_in_on0"),
                "on0_hits": corr["hits"] if corr else [],
                "gt_nearby": [{ "t": g["t"], "tile": g["tile"], "owner": g["owner"],
                                "src": g["src"], "conf": g["conf"],
                                "dt": round(rj["t"] - g["t"], 3)}
                               for g in gt if abs(rj["t"] - g["t"]) <= 1.5],
            })
        # 重复匹配：同档多条 hint 命中同一 obs 行
        def dup_check(hints_detail):
            usage = {}
            for h in hints_detail:
                for hit in h["hits"]:
                    usage.setdefault((round(hit["t"], 2),), []).append(
                        {"hint": (h["t"], h["tile"]), "dt": hit["dt"]})
            return {str(k): v for k, v in usage.items() if len(v) >= 2}
        seg_out["dup_hits_on0"] = dup_check(seg_out["on0_hints_detail"])
        seg_out["dup_hits_combo"] = dup_check(seg_out["combo_hints_detail"])
        # combo true 行的 owner 口径（GT join）
        seg_out["combo_true_owner_check"] = []
        for h in seg_out["combo_hints_detail"]:
            if not h["hits"]:
                continue
            g_near = [{"t": g["t"], "tile": g["tile"], "owner": g["owner"], "src": g["src"],
                       "conf": g["conf"], "dt": round(h["t"] - g["t"], 3)}
                      for g in gt if abs(h["t"] - g["t"]) <= 1.5]
            seg_out["combo_true_owner_check"].append({**h, "gt_nearby": g_near,
                                                      "gt_covered": bool(g_near)})
        out["segs"][seg] = seg_out
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    # 控制台摘要
    for seg, s in out["segs"].items():
        print(f"== {seg} obs_river off/on0/combo = {s['n_obs_river_off_on0_combo']}")
        print("  anchor diff on0-vs-off:", s["anchor_diff_on0_vs_off"])
        print("  anchor diff combo-vs-off:", s["anchor_diff_combo_vs_off"])
        print("  on0 hints:")
        for h in s["on0_hints_detail"]:
            print(f"    t={h['t']:7.2f} {h['tile']:3s} hits={h['hits']}")
        print("  combo hints:")
        for h in s["combo_hints_detail"]:
            print(f"    t={h['t']:7.2f} {h['tile']:3s} hits={h['hits']}")
        print("  combo rejected (误杀判定):")
        for r in s["combo_rejected_detail"]:
            print(f"    t={r['t']:7.2f} {r['tile']:3s} reason={r['reason']:12s} "
                  f"on0={r['on0_verdict']:13s} on0_hits={r['on0_hits']} gt_nearby={r['gt_nearby']}")
        print("  dup on0:", s["dup_hits_on0"])
        print("  dup combo:", s["dup_hits_combo"])
        print("  combo true owner check:")
        for h in s["combo_true_owner_check"]:
            print(f"    t={h['t']:7.2f} {h['tile']:3s} gt_covered={h['gt_covered']} gt_nearby={h['gt_nearby']}")
    print("落盘:", OUT)


if __name__ == "__main__":
    main()
