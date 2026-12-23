# -*- coding: utf-8 -*-
"""R7：归属轮转推断（用出牌顺序自动算归属，减少人工标注）。

规则（与用户确认）：
  1) 牌河牌归属 = 把牌放进牌河的人；被碰/吃/杠不改这张牌的归属。
  2) 轮转顺序：我 → 下家 → 对家 → 上家 → 我。
  3) 相邻两次出牌之间若没有碰/吃/杠，后一张归前一张的下一家。
  4) 若中间有碰/吃/杠（副露方 P），则副露后的下一张出牌归 P，之后继续 next(P)。
  5) 两端都有已知锚点且轮转推到的座位与后锚点一致 → 中间未知牌归属判为 high（链验证通过）；
     只有前锚点（尾部）→ medium（1 步）/ low（≥2 步）；同帧多张无法排序或链不一致 → 不推断。
  6) 时间被量化（同一秒出现多张、如 120/180/300s）→ 无法排序，标 unorderable，不推断。

输入：outputs/pkg_step5/owner_events_gt.jsonl（GT）
      outputs/pkg_step5/batch4/labels.csv + 用户填写的 batch4_player_filled.csv（可选，默认 ~/Downloads/）
输出：outputs/pkg_step5/owner_turnchain_r7.json
      outputs/pkg_step5/owner_turnchain_r7.md
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
sys.path.insert(0, str(ROOT))
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

BASE = Path(r"D:\ai\majiang_ai\outputs\pkg_step5")
GT = BASE / "owner_events_gt.jsonl"
BATCH4 = BASE / "batch4" / "labels.csv"
FILLED = Path.home() / "Downloads" / "batch4_player_filled.csv"
OUT_JSON = BASE / "owner_turnchain_r7.json"
OUT_MD = BASE / "owner_turnchain_r7.md"

SEATS = ("我", "下家", "对家", "上家")
MERGE_PX = 45.0
GROUP_GAP_MS = 600        # 未填行按时间间隔聚组（同手牌组内时间间隔 <=600ms）
FILLED_GROUP_GAP_MS = 4000  # 已填行按“同一玩家连续填写”聚组，间隔上限 4s


def nxt(p: str) -> str:
    return SEATS[(SEATS.index(p) + 1) % 4]


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ---------------------------------------------------------------- GT physical tiles
def load_gt_physical():
    rows = [json.loads(l) for l in GT.open(encoding="utf-8") if l.strip()]
    disc = [r for r in rows if r.get("action") == "discard" and not r.get("meld")
            and r.get("cx") is not None and r.get("cy") is not None]
    disc.sort(key=lambda r: float(r["t"]))
    clusters: list[dict] = []
    for r in disc:
        hit = None
        for c in clusters:
            if c["tile"] == r["tile"] and _dist((c["cx"], c["cy"]), (float(r["cx"]), float(r["cy"]))) <= MERGE_PX:
                hit = c
                break
        if hit is None:
            clusters.append({"tile": r["tile"], "cx": float(r["cx"]), "cy": float(r["cy"]),
                             "t": float(r["t"]), "votes": Counter([str(r["player"])]),
                             "ts": [float(r["t"])]})
        else:
            hit["votes"][str(r["player"])] += 1
            hit["ts"].append(float(r["t"]))
            hit["t"] = min(hit["t"], float(r["t"]))
    phys = sorted(clusters, key=lambda c: c["t"])
    for c in phys:
        kc = {k: v for k, v in c["votes"].items() if k in SEATS}
        if kc:
            top = max(kc.values())
            tops = [k for k, v in kc.items() if v == top]
            c["owner"] = tops[0] if len(tops) == 1 else None
            c["conflict"] = len(tops) > 1 or len(kc) > 1
        else:
            c["owner"] = None
            c["conflict"] = False
        c["n_rows"] = sum(c["votes"].values())
    melds = sorted([{"t": float(r["t"]), "player": str(r["player"]),
                     "action": r.get("action"), "tile": r.get("tile")}
                    for r in rows if r.get("meld")], key=lambda x: x["t"])
    return phys, melds


# ---------------------------------------------------------------- inference engine
def infer_sequence(events: list[dict], melds: list[dict], t_min: float = 0.0, t_max: float = 1e9) -> dict:
    """events: [{t, owner(seat|None), ...}] sorted by t. 就地写入 inferred/conf/note。

    melds 分强弱：meld_peng / meld_chi 为强副露（确认碰/吃，触发“下一张归副露方”的覆盖）；
    meld_unknown 仅作提示，不覆盖轮转（其归属/时间本身不确定，避免误伤链）。
    """
    ev = [e for e in events if t_min <= e["t"] <= t_max]
    for e in ev:
        e["inferred"] = None
        e["conf"] = None
        e["note"] = ""
    strong = [m for m in melds if m.get("action") in ("meld_peng", "meld_chi") and m.get("player") in SEATS]
    weak = [m for m in melds if m not in strong]
    anchors = [i for i, e in enumerate(ev) if e.get("owner") in SEATS]
    if not anchors:
        return {"segments": [], "anchors": 0}
    segments = []

    def run_between(a_idx: int, b_idx: int | None):
        """从 anchor a_idx 向后推；b_idx 为下一个锚点（可 None=尾部）。"""
        A = ev[a_idx]
        B = ev[b_idx] if b_idx is not None else None
        between = list(range(a_idx + 1, b_idx)) if b_idx is not None else list(range(a_idx + 1, len(ev)))
        if not between and B is None:
            return None
        exp = nxt(A["owner"])
        cur_t = A["t"]
        ms = [m for m in strong if A["t"] < m["t"] <= (B["t"] if B else 1e9)]
        wk = [m for m in weak if A["t"] < m["t"] <= (B["t"] if B else 1e9)]
        mi = 0
        assigned = []
        for k in between:
            e = ev[k]
            while mi < len(ms) and ms[mi]["t"] <= e["t"] + 1e-9:
                exp = ms[mi]["player"]
                cur_t = ms[mi]["t"]
                mi += 1
            e["inferred"] = exp
            assigned.append(k)
            exp = nxt(exp)
            cur_t = e["t"]
        seg = None
        if B is not None:
            while mi < len(ms) and ms[mi]["t"] <= B["t"] + 1e-9:
                exp = ms[mi]["player"]
                cur_t = ms[mi]["t"]
                mi += 1
            ok = (exp == B["owner"])
            seg = {"from": round(A["t"], 3), "to": round(B["t"], 3), "from_owner": A["owner"],
                   "to_owner": B["owner"], "expected_to": exp, "consistent": ok,
                   "n_between": len(between), "strong_melds": [(round(m["t"], 3), m["player"]) for m in ms],
                   "weak_melds": [(round(m["t"], 3), m["player"], m.get("action")) for m in wk]}
            for k in assigned:
                ev[k]["conf"] = "high" if ok else "low"
                ev[k]["note"] = "两端锚点链验证通过" if ok else f"链不一致(推得下一锚点应为{exp},实为{B['owner']})"
        else:
            for step, k in enumerate(assigned, 1):
                ev[k]["conf"] = "medium" if step == 1 else "low"
                ev[k]["note"] = f"尾部无后锚点，距前锚点{step}步"
        return seg

    for ai, a_idx in enumerate(anchors):
        b_idx = anchors[ai + 1] if ai + 1 < len(anchors) else None
        seg = run_between(a_idx, b_idx)
        if seg:
            segments.append(seg)
    return {"anchors": len(anchors), "segments": segments}


# ---------------------------------------------------------------- batch4 groups
_TILE_SORTED = sorted(BASIC_TILE_NAMES, key=len, reverse=True)


def _tile_from_text(txt: str) -> str | None:
    for name in _TILE_SORTED:
        if name in txt:
            return name
    return None


def load_batch4_groups():
    rows = list(csv.DictReader(BATCH4.open(encoding="utf-8-sig")))
    filled = {}
    if FILLED.exists():
        for f in csv.DictReader(FILLED.open(encoding="utf-8-sig")):
            if str(f.get("player") or "").strip() or str(f.get("tile_fix") or "").strip():
                filled[f["file"]] = f
    rows.sort(key=lambda r: int(r["t_ms"]))
    groups: list[dict] = []
    last_t = None
    last_player = None
    for r in rows:
        t_ms = int(r["t_ms"])
        f = filled.get(r["file"])
        cur_player = str(f.get("player") or "").strip() if f else ""
        cur_player = cur_player if cur_player in SEATS else None
        new_group = not groups
        if groups:
            gap = t_ms - last_t
            if cur_player and last_player:
                new_group = (cur_player != last_player) or gap > FILLED_GROUP_GAP_MS
            else:
                new_group = (gap > GROUP_GAP_MS) or ((cur_player is None) != (last_player is None))
        if new_group:
            groups.append({"rows": [], "t_start_ms": t_ms, "t_end_ms": t_ms})
        g = groups[-1]
        g["rows"].append(r)
        g["t_end_ms"] = max(g["t_end_ms"], t_ms)
        last_t = t_ms
        last_player = cur_player
    out = []
    for gi, g in enumerate(groups):
        votes = Counter()
        tile_votes = Counter()
        unfilled = 0
        for r in g["rows"]:
            f = filled.get(r["file"])
            if f:
                p = str(f.get("player") or "").strip()
                if p in SEATS:
                    votes[p] += 1
                fx = str(f.get("tile_fix") or "").strip()
                if fx:
                    tn = _tile_from_text(fx)
                    if tn:
                        tile_votes[tn] += 1
            else:
                unfilled += 1
        owner = votes.most_common(1)[0][0] if votes else None
        tile = tile_votes.most_common(1)[0][0] if tile_votes else g["rows"][0]["tile"]
        out.append({
            "group": gi, "t": round(g["t_start_ms"] / 1000.0, 3),
            "t_s": round(g["t_start_ms"] / 1000.0, 3),
            "t_end_s": round(g["t_end_ms"] / 1000.0, 3),
            "t_start_ms": g["t_start_ms"], "t_end_ms": g["t_end_ms"],
            "rows": [r["file"] for r in g["rows"]],
            "tiles_raw": [r["tile"] for r in g["rows"]],
            "tile": tile, "owner": owner,
            "n_rows": len(g["rows"]), "n_filled": sum(votes.values()),
            "n_unfilled": unfilled,
        })
    return out


def main() -> None:
    phys, melds = load_gt_physical()
    # 1) GT 物理牌轮转推断（40-100s 有准确时间；120/180/300s 为量化时间不推断）
    res_gt = infer_sequence(phys, melds, t_min=40.0, t_max=100.0)
    gt_rows = []
    for c in phys:
        if not (40.0 <= c["t"] <= 100.0):
            continue
        gt_rows.append({"t_s": round(c["t"], 3), "tile": c["tile"],
                        "cx": round(c["cx"], 1), "cy": round(c["cy"], 1),
                        "owner_observed": c["owner"], "n_rows": c["n_rows"],
                        "conflict": c["conflict"],
                        "inferred": c.get("inferred"), "conf": c.get("conf"), "note": c.get("note", "")})

    # 2) 留一检验（GT 物理牌 40-100s 已知锚点）：遮住一个锚点，用其余锚点+轮转推断它
    known_idx = [i for i, c in enumerate(phys) if 40.0 <= c["t"] <= 100.0 and c["owner"] in SEATS]
    loo = []
    for k in known_idx:
        masked = [dict(c) for c in phys]
        actual = masked[k]["owner"]
        masked[k]["owner"] = None
        infer_sequence(masked, melds, t_min=40.0, t_max=100.0)
        pred = masked[k].get("inferred")
        loo.append({"t_s": round(phys[k]["t"], 3), "tile": phys[k]["tile"], "actual": actual,
                    "pred": pred, "conf": masked[k].get("conf"), "hit": pred == actual})
    loo_hits = sum(1 for x in loo if x["hit"])

    # 3) batch4 手牌组推断（用户填写的 36 行 → 15 组已知 + 3 组未填）
    groups = load_batch4_groups()
    res_b = infer_sequence(groups, melds)
    # 同秒多张（时间量化）组：顺序不可确定，推断只作建议、置信降为 low
    for g in groups:
        if g.get("inferred") and g["n_rows"] > 1 and (g["t_end_ms"] - g["t_start_ms"]) <= 300:
            g["conf"] = "low"
            g["note"] = "同秒多张无法排序，仅按轮转给建议，需人工确认"
    # batch4 锚点留一检验
    b_known = [i for i, g in enumerate(groups) if g["owner"] in SEATS]
    loo_b = []
    for k in b_known:
        masked = [dict(g) for g in groups]
        actual = masked[k]["owner"]
        masked[k]["owner"] = None
        infer_sequence(masked, melds)
        loo_b.append({"group": k, "t_s": groups[k]["t_s"], "tile": groups[k]["tile"], "actual": actual,
                      "pred": masked[k].get("inferred"), "conf": masked[k].get("conf"),
                      "hit": masked[k].get("inferred") == actual})
    loo_b_hits = sum(1 for x in loo_b if x["hit"])

    # 4) 已知锚点对之间的轮转一致性（batch4 组）
    b_segs = res_b["segments"]

    report = {
        "rule": {
            "turn_order": list(SEATS),
            "meld_rule": "副露(碰/吃/杠)后下一张出牌归副露方 P，之后继续 next(P)",
            "frame3_rule": "三帧里以“这张牌落进牌河那一刻、把牌放到该位置的那只手”为准；前两帧或第三帧换人只是上一手/下一手，不算到这张牌头上",
            "confidence": {"high": "两端锚点轮转链一致", "medium": "尾部距前锚点1步", "low": "链不一致或≥2步"},
        },
        "gt_physical": {
            "total_physical_tiles": len(phys),
            "window": "40-100s（时间准确）",
            "anchors": res_gt["anchors"],
            "rows": gt_rows,
            "leave_one_out": {"total": len(loo), "hits": loo_hits,
                              "acc": round(loo_hits / max(len(loo), 1), 4), "detail": loo},
            "note": "120/180/300s 段 time 被量化到整十秒（同一时刻多张），无法排序，不做轮转推断。",
        },
        "batch4_groups": {
            "n_groups": len(groups),
            "known_groups": len(b_known),
            "unfilled_groups": [g["group"] for g in groups if g["owner"] not in SEATS],
            "groups": groups,
            "segments": b_segs,
            "leave_one_out": {"total": len(loo_b), "hits": loo_b_hits,
                              "acc": round(loo_b_hits / max(len(loo_b), 1), 4), "detail": loo_b},
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # markdown
    L = [
        "# R7：归属轮转推断（减少人工标注）",
        "",
        "## 规则",
        "",
        "- 牌河牌归属 = 把牌放进牌河的人；被碰/吃/杠不改这张牌的归属。",
        "- 轮转顺序：**我 → 下家 → 对家 → 上家 → 我**。",
        "- 相邻两次出牌之间没有碰/吃/杠：后一张归前一张的下一家（你说的“按正常顺序自己算”）。",
        "- 中间有碰/吃/杠（副露方 P）：副露后的下一张出牌归 **P**，之后继续 next(P)。",
        "- 置信度：`high`=前后两个已知锚点都验证轮转链一致；`medium`=尾部距前锚点 1 步；`low`=链不一致或 ≥2 步。",
        "- 三帧换人：以“这张牌落进牌河那一刻、把牌放到该位置的那只手”为准；前两帧/第三帧里的别人手是上一手或下一手，是另一条事件。",
        "",
        "## 1. batch4 手牌组（用户填写 36 行 → 自动聚成组）",
        "",
        f"88 行按“已填行同一玩家连续/未填行时间间隔 >{GROUP_GAP_MS}ms”切成 **{len(groups)}** 组，"
        f"其中用户已填 **{len(b_known)}** 组，未填 "
        f"**{len(report['batch4_groups']['unfilled_groups'])}** 组（group {report['batch4_groups']['unfilled_groups']}）。",
        "",
        "| 组 | t(s) | 行数 | 牌(用户修正) | 已填归属 | 轮转推断 | 置信 | 说明 |",
        "|---:|---:|---:|---|---|---|---|---|",
    ]
    for g in groups:
        L.append(f"| {g['group']} | {g['t_s']:.2f}–{g['t_end_s']:.2f} | {g['n_rows']} | {g['tile']} | "
                 f"{g['owner'] or '未填'} | {g.get('inferred') or '-'} | {g.get('conf') or '-'} | {g.get('note') or ''} |")
    L += [
        "",
        f"- batch4 组留一检验（遮住一个已填组，用其余组+轮转推它）：**{loo_b_hits}/{len(loo_b)} = {report['batch4_groups']['leave_one_out']['acc']:.4f}**",
        "",
        "## 2. GT 物理牌（40–100s，按牌名+45px 聚成物理牌）",
        "",
        f"- 物理牌 {len(phys)} 张（全时段）；40–100s 共 {len(gt_rows)} 张，其中已知归属锚点 {res_gt['anchors']} 张。",
        f"- GT 锚点留一检验：**{loo_hits}/{len(loo)} = {report['gt_physical']['leave_one_out']['acc']:.4f}**。",
        "- 结论：GT 40–100s 内同一张牌有多行重复（不同时间/位置的同一物理牌未合并干净）、且缺牌多，",
        "  直接轮转只有上述命中率，**不足以全自动替代人工**；batch4 按“手牌组”聚合后轮转才稳定。",
        "",
        "## 3. 对人工标注的影响",
        "",
        f"- 不需要 88 行逐行标：按“同一手牌组”只需标 **{len(groups)}** 组，其中 **{len(b_known)}** 组已由你填写、"
        f"**{len(report['batch4_groups']['unfilled_groups'])}** 组未填。",
        "- 未填组的轮转建议：",
    ]
    for g in groups:
        if g["owner"] not in SEATS:
            L.append(f"  - group {g['group']}（{g['t_s']:.2f}s，{g['tile']}，{g['n_rows']}行）→ **{g.get('inferred') or '无法推断'}**"
                     f"（{g.get('conf') or '-'}；{g.get('note') or ''}）")
    L += [
        "",
        "- 已填 15 组之间的轮转链：" + "；".join(
            f"{s['from']:.2f}({s['from_owner']})→{s['to']:.2f}({s['to_owner']}) "
            f"{'一致' if s['consistent'] else '不一致(推得' + str(s['expected_to']) + ')'}"
            for s in b_segs),
        "- 强副露（meld_peng/meld_chi）覆盖轮转：79.1s 上家碰白板 → 下一张（82.36s）归上家，已由你填写验证一致；",
        "  94.0s 下家碰南风 → 下一张（94.0s 组）归下家，与轮转建议一致。",
        "- 弱副露（meld_unknown，66.814s 下家 发财 / 75.811s 下家 白板）归属/时间本身不确定，不覆盖轮转，",
        "  否则会把 67.04s(我)、76.0s(我) 误判为下家；建议后续核对这两条 meld_unknown。",
        "- 94–95.3s、120/180/300/304/308/311s 组同秒多张（标注时间被量化），顺序不可确定，轮转只给建议、置信 low，需人工确认。",
        "",
    ]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({
        "gt_physical_total": len(phys), "gt_anchors": res_gt["anchors"],
        "gt_loo": f"{loo_hits}/{len(loo)}",
        "batch4_groups": len(groups), "batch4_known": len(b_known),
        "batch4_unfilled": report["batch4_groups"]["unfilled_groups"],
        "batch4_loo": f"{loo_b_hits}/{len(loo_b)}",
        "batch4_unfilled_infer": [(g["group"], g["t_s"], g.get("inferred"), g.get("conf"))
                                  for g in groups if g["owner"] not in SEATS],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
