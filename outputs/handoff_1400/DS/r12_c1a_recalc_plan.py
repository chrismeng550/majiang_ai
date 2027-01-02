# -*- coding: utf-8 -*-
"""DS R12#1：C1a 新口径复算预案（线 A 线值表 + 线 B 计数；GT 定版前只预案不出达线结论）。

判据预声明（先于实跑；GT 未定版=第 33 条待用户仲裁前一切数字为预案数）：
- **线 A**：线值 = 60% × 本段 GT 我打密度（我打事件数/段长秒×100×0.6）。线值表随 GT
  动态：GT 判定表事件数变化（第 33 条仲裁、扩充段）→ 线值重算，不写死。
- **线 B 计数口径**（四修正叠加，缺一不可）：
  1) 事件去重：hint 对 GT 我打事件事件级 join（每 GT 事件至多计 1，重复 hint/重复锚行
     不放大）；
  2) 别名归一：四萬=4万（别名表扩展位 ALIAS，R11 边界效应修正）；
  3) obs_river 重复行去重：join 在事件级天然去重（1 的子集），行级数字只作对照并报；
  4) 窗口 1.3s：R11 边界效应修正（4万@100.0 vs 四萬@98.77 Δ1.230）。
- **GT 定版门**：派工单纪律——GT 未定版（第 33 条待仲裁）前**不判达线、不出结论**，
  数字一律冠"预案"；定版检测 = 本轮实探：当前产物 11 事件 0 unverified 0 arb 非空，
  但派工单声明第 33 条仲裁在途，以 `--run --final` 显式确认定版后才输出"达线/不达线"
  字样（缺 --final 只打印预案数）。
- 达线对象 = combo 档（HS_STABLE_MIN=0 + HAND_HINT_TILE_CHECK=1，P1 组合预案基线；
  离线重放 r10_p1_combo_probe.replay_hs 同喂法）。
- 留出段 280-320 assert 封存；argparse 防呆：无 --run 只打印判据。
运行：
  预案（本轮）：.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r12_c1a_recalc_plan.py --run
  定版后实跑：  … --run --final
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

OUT = HERE / "r12_c1a_recalc_plan.json"
GT_PATH = ROOT / "outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json"
SEGS = {"dense_100_145": (100.0, 145.0), "dense_40_100": (40.0, 100.0)}
ALIAS = {
    "一萬": "1万",
    "二萬": "2万",
    "三萬": "3万",
    "四萬": "4万",
    "五萬": "5万",
    "六萬": "6万",
    "七萬": "7万",
    "八萬": "8万",
    "九萬": "9万",
    "東風": "东风",
    "南風": "南风",
    "西風": "西风",
    "北風": "北风",
    "發財": "发财",
    "紅中": "红中",
}   # R11 别名归一（扩展位：三萬=3万 类推按需追加）
WIN = 1.3                 # R11 边界效应修正（原 1.2）
LINE_A_RATIO = 0.60
CRITERIA = {
    "线A": "线值 = 60% × 本段 GT 我打密度（事件数/段长×100×0.6）",
    "线B计数": "事件级 join（每 GT 我打事件至多计1）+ 别名归一(四萬=4万) + 重复行去重(事件级天然) + 窗1.3s",
    "达线对象": "combo 档（HS_STABLE_MIN=0 + HAND_HINT_TILE_CHECK=1 离线重放）",
    "GT定版门": "第33条仲裁在途——无 --final 只出预案数不判达线；--final 显式确认定版后才出达线结论",
    "不预判": "预案数非首个数；定版后实跑同脚本一键复算",
}


def load_gt_mine() -> list[tuple[float, str]]:
    d = json.loads(GT_PATH.read_text(encoding="utf-8"))
    seen = {}
    for k, v in d["passes"].items():
        for e in v["events"]:
            if str(e.get("owner")) != "我":
                continue
            key = (round(float(e["t"]), 1), str(e["tile"]))
            seen.setdefault(key, float(e["t"]))
    return sorted((t, tile) for (t1, tile), t in seen.items())


def main() -> None:
    ap = argparse.ArgumentParser(description="R12#1 C1a 新口径复算预案（无 --run 不实算；无 --final 只预案）")
    ap.add_argument("--run", action="store_true", help="实算（重放 combo 档两段）")
    ap.add_argument("--final", action="store_true",
                    help="显式声明 GT 已定版（第33条仲裁已落）——才允许输出达线结论")
    args = ap.parse_args()
    print("判据预声明：")
    print(json.dumps(CRITERIA, ensure_ascii=False, indent=1))
    if not args.run:
        print("\n[防呆] 未加 --run，不实算。预案：… --run ；定版后：… --run --final")
        return
    plan_mode = not args.final
    if plan_mode:
        print("\n[GT 定版门] 未加 --final：本轮输出全部为**预案数**，不判达线不出结论"
              "（第 33 条待用户仲裁）。")

    import reconcile_1720 as R
    from r10_p1_combo_probe import replay_hs

    gt_mine_all = load_gt_mine()
    out = {"criteria": CRITERIA, "plan_mode": plan_mode, "gt_mine": gt_mine_all, "segs": {}}
    verdict_block = []
    for seg, (lo, hi) in SEGS.items():
        assert not (280.0 <= lo <= 320.0 or 280.0 <= hi <= 320.0), "留出段封存"
        gt_mine = [(t, tl) for t, tl in gt_mine_all if lo <= t <= hi]
        dur = hi - lo
        density = len(gt_mine) / dur * 100
        line_a = density * LINE_A_RATIO
        combo = replay_hs(R.CACHES[seg], 0, True)
        # 线 B 计数：事件级 join + 别名归一 + 窗 1.3
        joined = []
        for gt_t, gt_tile in gt_mine:
            cands = [(abs(h["t"] - gt_t), h["t"], h["tile"])
                     for h in combo["hints"]
                     if ALIAS.get(h["tile"], h["tile"]) == ALIAS.get(gt_tile, gt_tile)
                     and abs(h["t"] - gt_t) <= WIN]
            if cands:
                cands.sort()
                joined.append({"gt_t": gt_t, "gt_tile": gt_tile,
                               "hint_t": cands[0][1], "hint_tile": cands[0][2],
                               "dt": round(cands[0][1] - gt_t, 3)})
        eff = len(joined) / dur * 100
        row = {
            "duration_s": dur, "gt_mine_n": len(gt_mine),
            "gt_mine_density_per_100s": round(density, 2),
            "line_a_value_per_100s": round(line_a, 2),
            "combo_raw_n": len(combo["hints"]),
            "combo_rejected_n": len(combo["rejected"]),
            "line_b_effective_n": len(joined),
            "line_b_effective_per_100s": round(eff, 2),
            "line_b_join_detail": joined,
            "line_b_meets_line_a": bool(eff >= line_a),
        }
        out["segs"][seg] = row
        verdict_block.append((seg, row["line_b_meets_line_a"], eff, line_a))
        print(f"\n== {seg} [预案] dur={dur} GT我打={len(gt_mine)} 密度={density:.2f} "
              f"线A={line_a:.2f} | combo 原始={len(combo['hints'])} "
              f"线B有效={len(joined)} ({eff:.2f}/百秒) join明细={joined}")
    if plan_mode:
        print("\n[预案声明] 以上为预案数——GT 定版（第 33 条仲裁落）后加 --final 复跑，"
              "方出达线结论；本轮不写任何'达线/不达线'结论字样。")
        out["verdict"] = "预案数（GT 未定版，第 33 条仲裁在途）——不出达线结论"
    else:
        print("\n[定版实跑] GT 已定版（--final 声明），达线结论：")
        for seg, ok, eff, la in verdict_block:
            print(f"  {seg}: 线B {eff:.2f} vs 线A {la:.2f} → {'达线' if ok else '不达线'}")
        out["verdict"] = {seg: ("达线" if ok else "不达线") for seg, ok, _, _ in verdict_block}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("落盘:", OUT)


if __name__ == "__main__":
    main()
