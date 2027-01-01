# -*- coding: utf-8 -*-
"""第三轮 GEMMA 先校脚本：半盲校（同源不同径）+ 与预标对齐出分歧清单 + 独立事件计数。

隔离措施（作者=校对者身份冲突的等价隔离手段）：
- 不看预标 owner/conf 判定字段；用"先收后筛"三判规则链独立重推（与预标"先筛后收"不同径）；
- melds/claimed 交叉证据强制 owner；判定顺序与去重顺序均与 gt_v1 构建脚本不同。
声明：先校=证据链重推校，非人眼视频校；用户终审（看视频）只看分歧条目。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEGS_KEYS = ("pass_00", "pass_01")


def load_ledger(name: str) -> dict:
    return json.loads((HERE / f"ledger_{name}.json").read_text(encoding="utf-8"))["ledger"]


def half_blind_check(g: dict) -> list[dict]:
    slots = sorted(g["slots"].values(), key=lambda v: v["first_t"])
    melds = [(m["t"], m["tile"]) for m in g["melds"]]
    claimed = g.get("claimed", [])

    # 判1：meld 源槽 ±3s 无 turn/hand 同牌 → 可能是副露完成瞬间，暂留
    surv1 = []
    for s in slots:
        if s.get("owner_source") in ("meld", "meld_zone"):
            has_live = any(o.get("owner_source") not in ("meld", "meld_zone") and o["tile"] == s["tile"]
                           and abs(o["first_t"] - s["first_t"]) <= 3.0 for o in slots)
            if has_live:
                continue
        surv1.append(s)
    # 判2：同 (owner,tile) ±2s 簇留最早
    kept, seen = [], []
    for s in sorted(surv1, key=lambda v: v["first_t"]):
        key = (str(s.get("owner") or ""), str(s.get("tile") or ""))
        if any(key == k0 and abs(s["first_t"] - t0) < 2.0 for t0, k0 in seen):
            continue
        seen.append((s["first_t"], key))
        kept.append(s)
    # 判3：claimed 覆盖 → owner 强制
    for c in claimed:
        match = [s for s in kept if s["tile"] == c["tile"] and abs(s["first_t"] - c["first_t"]) <= 2.0]
        if match:
            match[0]["owner"] = c["zone"]
            match[0]["owner_source"] = "claimed"
    # 判6（终版修正）：meld 源槽无 claimed 覆盖 → 一律删（副露桌上已有牌，非新打牌）；
    # 有 claimed 覆盖的保留（被吸收打牌，owner 已被判3强制为 claimed.zone）。
    survivors = []
    for s in kept:
        if str(s.get("owner_source") or "") in ("meld", "meld_zone"):
            has_claim = any(c["tile"] == s["tile"] and abs(c["first_t"] - s["first_t"]) <= 2.0
                            for c in claimed)
            if not has_claim:
                continue
        survivors.append(s)
    return survivors


def load_prelabel() -> dict:
    d = json.loads((HERE / "gt_prelabel_60_160_gt_v1.json").read_text(encoding="utf-8"))
    return {k: v["events"] for k, v in d["passes"].items()}


def diff_against_prelabel(name: str, mine: list[dict], pre: list[dict]) -> dict:
    """预标条 vs 先校判定逐条对齐（used 匹配，键=(牌名, t±2s)），出分歧清单。"""
    used_m = set()
    rows = []
    for p in pre:
        cands = []
        for i, m in enumerate(mine):
            if i in used_m:
                continue
            if m["tile"] == p["tile"] and abs(m["first_t"] - p["t"]) <= 2.0:
                cands.append((abs(m["first_t"] - p["t"]), i))
        if not cands:
            rows.append({"pass": name, "t_pre": p["t"], "tile": p["tile"], "owner_pre": p["owner"],
                         "verdict_pre": "keep?", "mine": "无对应先校事件(建议删)",
                         "kind": "pre_only"})
            continue
        _, i = min(cands)
        used_m.add(i)
        m = mine[i]
        owner_m = str(m.get("owner") or "")
        d_owner = (owner_m != p["owner"])
        rows.append({"pass": name, "t_pre": p["t"], "t_mine": round(m["first_t"], 2),
                     "tile": p["tile"], "owner_pre": p["owner"], "owner_mine": owner_m,
                     "src_mine": m.get("owner_source", ""), "owner_conflict": d_owner,
                     "kind": "matched"})
    for i, m in enumerate(mine):
        if i not in used_m:
            rows.append({"pass": name, "t_mine": round(m["first_t"], 2), "tile": m["tile"],
                         "owner_mine": str(m.get("owner") or ""), "src_mine": m.get("owner_source", ""),
                         "kind": "mine_only(预标漏标候选)"})
    return rows


def independent_events(mine_by_pass: dict[str, list]) -> tuple[int, int]:
    """两趟存活事件 (牌名, t±2s) 一对一 used 匹配 → 独立事件数（合并+单趟独有）。"""
    a, b = mine_by_pass["pass_00"], mine_by_pass["pass_01"]
    used = set()
    both = 0
    for x in a:
        best, best_dt = None, None
        for i, y in enumerate(b):
            if i in used:
                continue
            if y["tile"] == x["tile"] and abs(y["first_t"] - x["first_t"]) <= 2.0:
                dt = abs(y["first_t"] - x["first_t"])
                if best_dt is None or dt < best_dt:
                    best, best_dt = i, dt
        if best is not None:
            used.add(best)
            both += 1
    return both + (len(a) - both) + (len(b) - used.__len__()), both


def main() -> None:
    mine = {name: half_blind_check(load_ledger(name)) for name in SEGS_KEYS}
    for name in SEGS_KEYS:
        (HERE / f"work_gemma_r2pass/r2check_{name}.json").write_text(
            json.dumps(mine[name], ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(name, "| 先校存活", len(mine[name]),
              "| owner:", dict(Counter(str(s.get("owner") or "") for s in mine[name])),
              "| src:", dict(Counter(str(s.get("owner_source") or "") for s in mine[name])))

    pre = load_prelabel()
    all_rows = []
    for name in SEGS_KEYS:
        all_rows.extend(diff_against_prelabel(name, mine[name], pre[name]))
    (HERE / "work_gemma_r2pass/分歧清单_先校vs预标.json").write_text(
        json.dumps(all_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    n_owner = sum(1 for r in all_rows if r.get("owner_conflict"))
    n_pre_only = sum(1 for r in all_rows if r["kind"] == "pre_only")
    n_mine_only = sum(1 for r in all_rows if r["kind"].startswith("mine_only"))
    print(f"分歧清单: {len(all_rows)} 行 | owner 冲突 {n_owner} | 预标独有(疑多标) {n_pre_only} | 先校独有(疑漏标) {n_mine_only}")

    n_indep, n_both = independent_events(mine)
    print(f"独立事件数(两趟used匹配实算): {n_indep} | 两趟共同 {n_both} | pass_00独有 {len(mine['pass_00']) - n_both} | pass_01独有 {len(mine['pass_01']) - n_both}")


if __name__ == "__main__":
    main()
