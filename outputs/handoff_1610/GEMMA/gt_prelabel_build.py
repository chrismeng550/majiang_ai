# -*- coding: utf-8 -*-
"""GEMMA GT 预标构建脚本 —— gt_v1（冻结版，改版升版本号）。

用途：从真机内部账本 ledger_pass_00/01.json 生成 60-160s 打牌事件预标。
输入（只读）：outputs/handoff_1610/GEMMA/ledger_pass_00.json / ledger_pass_01.json
输出：gt_prelabel_60_160_v1.json + gt_prelabel_60_160_v1_校对清单.csv

预标规则（gt_v1 冻结）：
1. 只标打牌事件（时间, 打牌者, 牌名），不标帧；
2. owner_source in {meld, meld_zone} 的槽排除：那是桌上已有牌进账本，不是新打牌；
3. 去重键 = (打牌者, 牌名)，first_t 差 <2s 只留最早（副露三张/重复框/换 track）；
4. 置信分档：high=hand 锚（本家打牌基本可信）、med=turn 链（待抽查）、low=det/collision（必校对）；
5. '?' 空牌名打 needs_tile 标记，非 turn/hand 来源打 needs_owner_check 标记。

纪律：禁读留出段 cache_dyn_280_320.pkl（本脚本不引用任何 pickle）；只读账本，不跑模型；
不改生产代码。复现命令：
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1610/GEMMA/gt_prelabel_build.py
"""
from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GT_VERSION = "gt_v1"
MELD_SRC = {"meld", "meld_zone"}


def build_events(ledger: dict) -> list[dict]:
    slots = sorted(ledger["slots"].values(), key=lambda v: v["first_t"])
    events: list[dict] = []
    seen: list[tuple[float, tuple[str, str]]] = []
    for s in slots:
        if s.get("owner_source") in MELD_SRC:
            continue
        key = (str(s.get("owner") or ""), str(s.get("tile") or ""))
        if any(key == k0 and abs(float(s["first_t"]) - t0) < 2.0 for t0, k0 in seen):
            continue
        seen.append((float(s["first_t"]), key))
        src = str(s.get("owner_source") or "")
        tile = str(s.get("tile") or "")
        events.append({
            "t": round(float(s["first_t"]), 2),
            "tile": tile,
            "owner": str(s.get("owner") or ""),
            "owner_source": src,
            "conf": "high" if src == "hand" else ("med" if src in ("turn", "turn_recovered") else "low"),
            "needs_tile": tile in ("?", ""),
            "needs_owner_check": src not in ("hand", "turn", "turn_recovered"),
        })
    return events


def main() -> None:
    passes = {}
    for name in ("pass_00", "pass_01"):
        g = json.loads((HERE / f"ledger_{name}.json").read_text(encoding="utf-8"))["ledger"]
        passes[name] = {"events": build_events(g)}
        passes[name]["n"] = len(passes[name]["events"])

    out = {
        "gt_version": GT_VERSION,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "video": "麻将素材1.mp4",
        "seg": [60.0, 160.0],
        "protocol": "半自动预标+用户校对；只标打牌事件(时间,打牌者,牌名)；每事件=一次打牌",
        "dedup_rule": "同(打牌者,牌名,first_t差<2s)只留最早；owner_source in {meld,meld_zone} 排除"
                      "(桌上已有牌进账本，非新打牌)",
        "conf_levels": {"high": "hand锚=本家打牌基本可信", "med": "turn链=待抽查",
                        "low": "det/collision=必校对"},
        "user_tasks": ["补 ? 牌名(needs_tile)", "核对 low 档归属",
                       "删除非打牌事件(多标)", "补漏(少标的打牌)"],
        "passes": passes,
    }
    out_path = HERE / f"gt_prelabel_60_160_{GT_VERSION}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = ["pass,t_s,tile,owner,owner_source,conf,needs_tile,needs_owner_check,用户判定(留/删/改),改后值"]
    for k in ("pass_00", "pass_01"):
        for e in out["passes"][k]["events"]:
            rows.append(",".join([k, str(e["t"]), e["tile"], e["owner"], e["owner_source"],
                                  e["conf"], "Y" if e["needs_tile"] else "",
                                  "Y" if e["needs_owner_check"] else "", "", ""]))
    csv_path = HERE / f"gt_prelabel_60_160_{GT_VERSION}_校对清单.csv"
    csv_path.write_text("\n".join(rows), encoding="utf-8-sig")

    for k in ("pass_00", "pass_01"):
        evs = out["passes"][k]["events"]
        print(k, len(evs), "| conf:", dict(Counter(e["conf"] for e in evs)),
              "| 待补牌名:", sum(1 for e in evs if e["needs_tile"]),
              "| 待核归属:", sum(1 for e in evs if e["needs_owner_check"]))
    print("written", out_path)
    print("written", csv_path)


if __name__ == "__main__":
    main()
