# -*- coding: utf-8 -*-
"""定性预填（Qwen 1810 第十三轮任务①）：按 prediction_matrix 对 19 新行/11 失行/8 对逐条给**建议标签**+置信度+判别证据引用。

性质声明（硬性）：
  - 本产物是**预填（prefill）**：规则先行的确定性打分，供大脑抽查加速，
    **待大脑抽查、不进生产处置**；每条 prefilled=true、pending_review=true。
  - GT 未定版（第33条待仲裁）：一切 GT 相关判别位按前缀规范标注【预案数·GT未定版】，
    打分中的 GT 权重只作排序参考、单独列示。

打分规则（先于数据写死，逐条可复算）：
  对 **probe 8 对**（每对独立打分，A/B/C 三分值）：
    C: 门关同 lid 映射 +0.35；IoU∈[0.20,0.55) 灰带 +0.25；生死互补
       (|A.t_last − B.first_t|≤3.0s 或 |B.t_last − A.first_t|≤3.0s，且生命周期不重叠>50%) +0.25；
       两侧 first_t 全等 +0.10
    A: 任一侧牌名稳定性破裂(tiles 多键) +0.30；rename/supersedes 链触达 +0.30；
       单侧瞬态(f≤2 或 c=0)而另一侧持久(f≥10) +0.20；IoU<0.05 几何互斥 +0.15；
       该牌名 GT 全段无匹配(预案数) +0.15
    B: 两侧均持久(c≥2) +0.30；两侧牌名稳定 +0.15；GT 近邻覆盖两侧时刻(预案数) +0.30；
       first_t 差 ≥0.5s(独立放牌) +0.15；两侧均无改名链 +0.10
  对 **新增/消失行**（每行独立打分）：
    A: tiles 多键(异常帧占比≥25% +0.40, 否则 +0.20)；瞬态 f=1&c=0 +0.25；
       账本 first_t 与 track 出生差 ≥3.0s(证据挂链异常) +0.25；牌名属已知错牌簇(9筒) +0.20
    B: f≥10 且 c≥2 +0.35；tiles 稳定 +0.20；GT 近邻(预案数) +0.30；无改名链 +0.10
    C: f=1&c=0(挂靠残迹) +0.20；链触达(alias/claim) +0.15；同名±2s 存在另一 active 行 +0.25
  标签=argmax；置信度=该分值/三分值之和；分级 high≥0.65 / med≥0.40 / low<0.40；
  并列或最高<0.35 → 标签="undecided"（如实交仲裁，不硬猜）。

红线：只读 qualitative_evidence_pack.json；holdout 280-320 禁入（数据段断言）；
不跑真机；不改 flags。GT 未定版：provisional=true 继承。

用法:
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/qualitative_prefill.py [--dry-run]
产物: outputs/handoff_1810/QWEN/qualitative_prefill.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK = HERE / "qualitative_evidence_pack.json"
OUT = HERE / "qualitative_prefill.json"

KNOWN_WRONG_TILE_CLUSTERS = {"9筒"}   # 第八/九/十轮反复证伪的错牌簇（预案数支撑）


def _dur(row: dict) -> dict:
    return row.get("durability") or {}


def _stable(row: dict) -> bool:
    return len(_dur(row).get("tiles") or {}) <= 1


def _transient(row: dict) -> bool:
    d = _dur(row)
    return d.get("frames", 0) <= 2 or d.get("confirmed_frames", 0) == 0


def _persistent(row: dict) -> bool:
    d = _dur(row)
    return d.get("frames", 0) >= 10 and d.get("confirmed_frames", 0) >= 2


def _chain(row: dict) -> bool:
    return any(l["kind"] in ("rename_supersedes", "supersedes") for l in row.get("links") or [])


def score_pair(p: dict, gt_tag: str) -> dict:
    a, b = p["side_a"], p["side_b"]
    iou = p["iou"]
    ev: list[str] = []
    sc = {"A": 0.0, "B": 0.0, "C": 0.0}
    # --- C ---
    go = p["gateoff_same_identity"]
    if go["a"] is not None and go["a"] == go["b"]:
        sc["C"] += 0.35; ev.append(f"C:门关同lid={go['a']}（一行被门开拆两行）")
    if iou is not None and 0.20 <= iou < 0.55:
        sc["C"] += 0.25; ev.append(f"C:IoU={iou} 灰带")
    da, db = _dur(a), _dur(b)
    comp = None
    if da and db:
        gap_ab = abs(da["t_last"] - float(p["t_b"]))
        gap_ba = abs(db["t_last"] - float(p["t_a"]))
        if min(gap_ab, gap_ba) <= 3.0:
            ov = min(da["t_last"], db["t_last"]) - max(da["t_first"], db["t_first"])
            span = max(da["t_last"], db["t_last"]) - min(da["t_first"], db["t_first"])
            if span <= 0 or ov / span <= 0.5:
                comp = min(gap_ab, gap_ba)
                sc["C"] += 0.25; ev.append(f"C:生死互补 gap={comp:.2f}s 重叠≤50%")
    if abs(float(p["t_a"]) - float(p["t_b"])) < 1e-3:
        sc["C"] += 0.10; ev.append("C:两侧 first_t 全等")
    # --- A ---
    broken = [t for t, d_ in ((a, da), (b, db)) if not _stable(t)]
    if broken:
        sc["A"] += 0.30
        det = [f"trk{t['track_id']} {d_.get('tiles')}" for t, d_ in ((a, da), (b, db)) if not _stable(t)]
        ev.append(f"A:牌名稳定性破裂 {'; '.join(det)}")
    if _chain(a) or _chain(b):
        sc["A"] += 0.30
        ch = [l["kind"] for r in (a, b) for l in r.get("links") or [] if l["kind"] in ("rename_supersedes", "supersedes")]
        ev.append(f"A:改名链触达 {sorted(set(ch))}")
    if (_transient(a) and _persistent(b)) or (_transient(b) and _persistent(a)):
        sc["A"] += 0.20; ev.append("A:单侧瞬态而另一侧持久")
    if iou is not None and iou < 0.05:
        sc["A"] += 0.15; ev.append(f"A:IoU={iou} 几何互斥")
    if p.get("_tile_gt_zero"):
        sc["A"] += 0.15; ev.append(f"A:该牌名 GT 全段无匹配{gt_tag}")
    # --- B ---
    if _persistent(a) and _persistent(b):
        sc["B"] += 0.30; ev.append("B:两侧均持久(≥10帧且≥2确认)")
    if _stable(a) and _stable(b):
        sc["B"] += 0.15; ev.append("B:两侧牌名全程稳定")
    if a.get("gt_near_provisional") and b.get("gt_near_provisional"):
        sc["B"] += 0.30; ev.append(f"B:GT 近邻覆盖两侧{gt_tag}")
    if abs(float(p["t_a"]) - float(p["t_b"])) >= 0.5:
        sc["B"] += 0.15; ev.append(f"B:first_t 差 {abs(float(p['t_a'])-float(p['t_b'])):.2f}s(独立放牌)")
    if not _chain(a) and not _chain(b):
        sc["B"] += 0.10; ev.append("B:两侧均无改名链")
    return {"scores": {k: round(v, 3) for k, v in sc.items()}, "evidence": ev, "comp_gap": comp}


def score_row(r: dict, same_tile_other: bool, gt_tag: str) -> dict:
    ev: list[str] = []
    sc = {"A": 0.0, "B": 0.0, "C": 0.0}
    d = _dur(r)
    tiles = d.get("tiles") or {}
    if len(tiles) > 1:
        tot = sum(tiles.values())
        anom = tot - max(tiles.values())
        frac = anom / tot if tot else 0
        sc["A"] += 0.40 if frac >= 0.25 else 0.20
        ev.append(f"A:牌名稳定性破裂 trk{r['track_id']} {tiles} 异常帧占比 {frac:.0%}")
    if d.get("frames") == 1 and d.get("confirmed_frames") == 0:
        sc["A"] += 0.25; ev.append("A:瞬态(1帧0确认)")
        sc["C"] += 0.20; ev.append("C:瞬态=门关 alias 挂靠残迹")
    if d and abs(d["t_first"] - float(r["first_t"])) >= 3.0:
        sc["A"] += 0.25
        ev.append(f"A:账本 first_t={r['first_t']} 与 track 出生 {d['t_first']} 差 {abs(d['t_first']-float(r['first_t'])):.2f}s(证据挂链异常)")
    if str(r["tile"]) in KNOWN_WRONG_TILE_CLUSTERS:
        sc["A"] += 0.20; ev.append(f"A:牌名属已知错牌簇 {r['tile']}（第八/九/十轮证伪链）【预案数】")
    if _persistent(r):
        sc["B"] += 0.35; ev.append(f"B:持久 f={d.get('frames')} c={d.get('confirmed_frames')}")
    if len(tiles) <= 1:
        sc["B"] += 0.20; ev.append("B:牌名全程稳定")
    if r.get("gt_near_provisional"):
        sc["B"] += 0.30
        g = r["gt_near_provisional"]
        ev.append(f"B:GT 近邻 dt={g['dt']}@{g['gt_t']}({g['gt_owner']}){gt_tag}")
    if not _chain(r):
        sc["B"] += 0.10; ev.append("B:无改名链")
    if any(l["kind"] in ("alias_of", "claim") for l in r.get("links") or []):
        sc["C"] += 0.15
        ev.append(f"C:链触达 {[l['kind'] for l in r.get('links') or []]}")
    if same_tile_other:
        sc["C"] += 0.25; ev.append("C:同名±2s 存在另一 active 行")
    return {"scores": {k: round(v, 3) for k, v in sc.items()}, "evidence": ev}


def pick(scores: dict) -> tuple[str, float, str]:
    total = sum(scores.values())
    if total == 0:
        return "undecided", 0.0, "low"
    best = max(scores, key=lambda k: (scores[k], k != "C"))
    conf = scores[best] / total
    if scores[best] < 0.35 or list(scores.values()).count(scores[best]) > 1:
        # undecided：最高分未过 0.35 线或并列——如实交仲裁；置信度改报"未决强度=最高分绝对值"
        return "undecided", round(scores[best], 3), "undecided"
    band = "high" if conf >= 0.65 else ("med" if conf >= 0.40 else "low")
    return best, round(conf, 3), band


def main() -> None:
    ap = argparse.ArgumentParser(description="定性预填（规则先行，待大脑抽查，不进生产处置）")
    ap.add_argument("--dry-run", action="store_true", help="只校验输入存在，不打分")
    ap.add_argument("--gt-final", action="store_true",
                    help="GT 定版措辞（第33条终判留 7筒/我，新3 ce52795）：GT 位引用改【定版GT】，"
                         "产物名 qualitative_prefill_finalgt.json；默认=派工时点预案数措辞")
    args = ap.parse_args()
    if args.dry_run:
        print(json.dumps({"input": str(PACK), "exists": PACK.exists()}, ensure_ascii=False))
        print("DRY RUN OK（未实算）")
        return
    assert PACK.exists(), f"输入缺失: {PACK}"

    pack = json.loads(PACK.read_text(encoding="utf-8"))
    assert pack.get("provisional") is True, "证据包缺 provisional 标记"

    # 数据段断言（继承证据包红线）
    all_ts = ([r["first_t"] for r in pack["new_rows"]] + [r["first_t"] for r in pack["gone_rows"]]
              + [p["t_a"] for p in pack["probe_pairs"]] + [p["t_b"] for p in pack["probe_pairs"]])
    assert 60.0 <= min(all_ts) and max(all_ts) <= 160.0, f"段越界 {min(all_ts)}-{max(all_ts)}（holdout 禁入）"

    gt_tag = "【定版GT·第33条终判留7筒/我·新3 ce52795】" if args.gt_final else "【预案数·GT未定版】"
    out_file = HERE / ("qualitative_prefill_finalgt.json" if args.gt_final else "qualitative_prefill.json")
    out = {"prefill": True, "pending_review": True, "provisional": not args.gt_final,
           "gt_status": "finalized" if args.gt_final else "unfinalized(item33 pending)",
           # R14 升格落档：GT 已定版（sha16 7e876951792313d2）→ 默认(预案措辞)版作废存档，
           # 正式版=--gt-final 版。默认分支重跑仍带作废标记，避免覆盖落档标注。
           **({} if args.gt_final else {
               "archived_deprecated": True,
               "deprecate_note": "R14 首数升格批准(GT定版 sha16 7e876951792313d2)：预案措辞作废存档；正式版=qualitative_prefill_finalgt.json；见 GT前缀升格落档_20270102.md",
               "superseded_by": "qualitative_prefill_finalgt.json"}),
           "disclaimer": ("AI 预填：规则先行的确定性打分（规则全文见脚本 docstring），仅供抽查提速；"
                          "不进生产处置、不构成定性结论；大脑可逐条推翻；undecided 条目如实交仲裁。"),
           "rules_version": "r13-r1", "gt_tag": gt_tag, "pairs": [], "new_rows": [], "gone_rows": []}

    tile_gt_any: dict[str, bool] = {}
    for sec in ("new_rows", "gone_rows"):
        for r in pack[sec]:
            if r.get("gt_near_provisional"):
                tile_gt_any[str(r["tile"])] = True

    for p in pack["probe_pairs"]:
        p2 = dict(p)
        p2["_tile_gt_zero"] = not tile_gt_any.get(str(p["tile"]), False)
        s = score_pair(p2, gt_tag)
        lab, conf, band = pick(s["scores"])
        out["pairs"].append({"tile": p["tile"], "t_a": p["t_a"], "t_b": p["t_b"], "iou": p["iou"],
                             "lids": (p["side_a"]["lid"], p["side_b"]["lid"]),
                             "label": lab, "confidence": conf, "band": band,
                             "scores": s["scores"], "evidence": s["evidence"],
                             "comp_gap": s["comp_gap"]})

    for sec, key in (("new_rows", "new_rows"), ("gone_rows", "gone_rows")):
        rows = pack[sec]
        for r in rows:
            same_other = any(str(o["tile"]) == str(r["tile"])
                             and abs(float(o["first_t"]) - float(r["first_t"])) <= 2.0
                             and o is not r for o in rows)
            s = score_row(r, same_other, gt_tag)
            lab, conf, band = pick(s["scores"])
            out[key].append({"lid": r["lid"], "tile": r["tile"], "first_t": r["first_t"],
                             "track_id": r["track_id"],
                             "label": lab, "confidence": conf, "band": band,
                             "scores": s["scores"], "evidence": s["evidence"]})

    from collections import Counter
    for sec in ("pairs", "new_rows", "gone_rows"):
        out[sec + "_label_tally"] = dict(Counter(x["label"] for x in out[sec]))
    out_file.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {out_file}  gt_status={out['gt_status']}")
    for sec in ("pairs", "new_rows", "gone_rows"):
        print(sec, out[sec + "_label_tally"])


if __name__ == "__main__":
    main()
