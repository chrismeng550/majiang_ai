# -*- coding: utf-8 -*-
"""GEMMA GT 扩段预标构建脚本 —— gt_v2（滚动版；gt_v1 首段规则继承 + 扩段口径）。

用途：从主线 r30 60-360s 两趟帧快照（outputs/handoff_1610/MAIN/lh_pass_00_base.json /
lh_pass_01_hint.json）生成 160-260s 与 260-360s 扩段打牌事件预标。

gt_v2 相对 gt_v1 的变更（滚动记录）：
1. 数据源换为 MAIN 帧快照（账本 ledger 只覆盖 60-160s，扩段无账本）；
   meld 排除在帧快照口径下用 owner_source/zone_source ∈ {meld, meld_zone}；
2. 新增留出段剔除：first_t ∈ [280.0, 320.0] 的事件一律不进入预标（声明计数随文件落盘）；
3. 去重/settle/置信分档规则与 gt_v1 一致（同(打牌者,牌名)±2s 留最早；high=hand 锚，
   med=turn/turn_recovered，low=其余）；
4. 样本口径纠正：独立事件数 = 校对后两趟对齐（牌名, t±2s）一对一带 used 匹配的去重结果，
   预标条数不是独立事件数，不做预估。

留出段纪律：本脚本不引用任何 pickle，不读 cache_dyn_280_320.pkl；
280-320s 事件剔除逻辑见 build_events 的 HOLDOUT 段判断（可 grep '280' 验证）。

复现命令：
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1610/GEMMA/gt_prelabel_ext_build.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "handoff_1350" / "DD"))
sys.path.insert(0, str(HERE))

import owner_chain_eval as OC  # noqa: E402  （纯函数 settle_info，只读）

GT_VERSION = "gt_v2"
MELD_SRC = {"meld", "meld_zone"}
HOLDOUT = (280.0, 320.0)          # 留出段，封存不标不调
SEGS = [("160-260", 160.0, 260.0), ("260-360", 260.0, 360.0)]
PASSES = [("pass_00", HERE / ".." / ".." / "handoff_1610" / "MAIN" / "lh_pass_00_base.json"),
          ("pass_01", HERE / ".." / ".." / "handoff_1610" / "MAIN" / "lh_pass_01_hint.json")]


def load_settles(path: Path) -> dict:
    d = json.loads(path.resolve().read_text(encoding="utf-8"))
    tl: dict = {}
    meta: dict = {}
    for t, rows in d["frames"]:
        for r in rows:
            seq = r["seq"]
            owner = r["owner"]
            unk = (owner not in OC.ZONES) or (r["owner_conf"] <= 0.0 and not r["owner_locked"])
            tl.setdefault(seq, []).append((float(t), owner, r["owner_source"],
                                           float(r["owner_conf"]), bool(unk)))
            if seq not in meta:
                meta[seq] = {"tile": str(r.get("tile") or ""),
                             "first_t": r.get("first_t") or float(t),
                             "src": str(r.get("owner_source") or r.get("zone_source") or "")}
    settles: dict = {}
    for seq, timeline in tl.items():
        s = OC.settle_info(sorted(timeline, key=lambda x: x[0]))
        m = meta[seq]
        settles[seq] = {"tile": m["tile"], "first_t": round(float(m["first_t"]), 2), "src": m["src"],
                        "settled_owner": s["settled_owner"] if s else "",
                        "settle_source": s.get("settle_source", "") if s else "",
                        "settled": bool(s)}
    return settles


def build_events(settles: dict, lo: float, hi: float) -> tuple[list[dict], int]:
    events: list[dict] = []
    seen: list[tuple[float, tuple[str, str]]] = []
    n_holdout = 0
    for s in sorted(settles.values(), key=lambda v: v["first_t"]):
        ft = s["first_t"]
        if ft < lo or ft >= hi:
            continue
        if HOLDOUT[0] <= ft <= HOLDOUT[1]:   # 留出段剔除
            n_holdout += 1
            continue
        if s["src"] in MELD_SRC:
            continue
        key = (s["settled_owner"], s["tile"])
        if any(key == k0 and abs(ft - t0) < 2.0 for t0, k0 in seen):
            continue
        seen.append((ft, key))
        src = s["settle_source"]
        conf = "high" if src == "hand" else ("med" if src in ("turn", "turn_recovered") else "low")
        events.append({
            "t": ft, "tile": s["tile"], "owner": s["settled_owner"],
            "owner_source": src, "conf": conf,
            "needs_tile": s["tile"] in ("?", ""),
            "needs_owner_check": src not in ("hand", "turn", "turn_recovered"),
        })
    return events, n_holdout


def main() -> None:
    out = {
        "gt_version": GT_VERSION,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "video": "麻将素材1.mp4",
        "inherits": "gt_v1 去重/settle/置信规则；数据源换 MAIN 帧快照；新增留出段剔除",
        "protocol": "半自动预标+用户校对 v2；只标打牌事件(时间,打牌者,牌名)；每事件=一次打牌",
        "dedup_rule": "同(打牌者,牌名,first_t差<2s)只留最早；owner_source in {meld,meld_zone} 排除",
        "holdout_rule": "first_t ∈ [280.0, 320.0] 的事件剔除并计数声明（留出段封存）",
        "independent_event_rule": "独立事件数=校对后两趟(牌名,t±2s)一对一带used匹配去重结果，"
                                  "预标条数≠独立事件数，不预估",
        "segs": {}, "passes": {},
    }
    settles = {name: load_settles(p) for name, p in PASSES}
    for seg_name, lo, hi in SEGS:
        seg_entry = {}
        for pass_name, _ in PASSES:
            evs, n_holdout = build_events(settles[pass_name], lo, hi)
            seg_entry[pass_name] = {"events": evs, "n": len(evs), "holdout_removed": n_holdout}
        out["segs"][seg_name] = seg_entry
    # 顶层校对清单友好结构：按 pass×seg 平铺
    for pass_name, _ in PASSES:
        out["passes"][pass_name] = {seg: out["segs"][seg][pass_name] for seg, _, _ in SEGS}

    out_path = HERE / f"gt_prelabel_ext_{GT_VERSION}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = ["pass,seg,t_s,tile,owner,owner_source,conf,needs_tile,needs_owner_check,用户判定(留/删/改),改后值"]
    for seg_name, _, _ in SEGS:
        for pass_name, _ in PASSES:
            for e in out["segs"][seg_name][pass_name]["events"]:
                rows.append(",".join([pass_name, seg_name, str(e["t"]), e["tile"], e["owner"],
                                      e["owner_source"], e["conf"],
                                      "Y" if e["needs_tile"] else "",
                                      "Y" if e["needs_owner_check"] else "", "", ""]))
    csv_path = HERE / f"gt_prelabel_ext_{GT_VERSION}_校对清单.csv"
    csv_path.write_text("\n".join(rows), encoding="utf-8-sig")

    for seg_name, _, _ in SEGS:
        for pass_name, _ in PASSES:
            x = out["segs"][seg_name][pass_name]
            print(seg_name, pass_name, "| 事件", x["n"], "| 剔除留出槽", x["holdout_removed"],
                  "| conf", dict(Counter(e["conf"] for e in x["events"])),
                  "| 待补名", sum(1 for e in x["events"] if e["needs_tile"]))
    print("written", out_path)
    print("written", csv_path)


if __name__ == "__main__":
    main()
