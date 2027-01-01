# -*- coding: utf-8 -*-
"""双人校对支持（新3 · gt_review v1）—— 两份独立校对结果对比、分歧列表、仲裁落盘、一致率统计。

匹配协议（与 GEMMA 20261231_2036 报告一致）
------------------------------------------
- 原始预标条目：两人都从同一 GEMMA 清单 init，直接按 (pass_id, src_index) 一一对齐。
- 补漏条目（src_index=None）：按 (牌名, t±2s) 一对一贪心最近匹配、带 used 标记（GEMMA 报告
  §待验证.2 口径："（牌名, t±2s）一对一带 used 匹配"）；牌名同为 "?" 的补漏条目允许互配。
- 统计口径：owner/tile 一致率的分母 = 双方都保留（keep/edit）且对齐成功的条目对；
  事件级一致率的分母 = 全部对齐的原始条目。样本量小时输出会标注"小样本仅参考"。

用法
----
    对比+统计:  python tools/gt_review/dual_review.py compare --a A.json --b B.json [--report out.json]
    仲裁落盘:   python tools/gt_review/dual_review.py arbitrate --a A.json --b B.json --out <dir> [--pick a|b] [--reviewer 名字]
                交互模式（不加 --pick）逐条分歧选 a/b/custom；仲裁产物再产出 gt_v2 候选三件套。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gt_review import ReviewSession, VERDICT_CN  # noqa: E402  复用导出三件套逻辑

MATCH_WINDOW_S = 2.0


def _final(it: dict) -> dict:
    """条目的最终值（edit 生效后）。"""
    return {"t": it["t_s"],
            "tile": it["edited"].get("tile", it["tile"]) if it["verdict"] == "edit" else it["tile"],
            "owner": it["edited"].get("owner", it["owner"]) if it["verdict"] == "edit" else it["owner"]}


def _kept(it: dict) -> bool:
    return it.get("verdict") in ("keep", "edit")


def _load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if "items" not in doc:
        raise SystemExit(f"[FAIL] {path} 不是 reviewer 全量导出（缺 items 字段）。请用 gt_review.py export 的 .json 产物。")
    return doc


def _match_adds(adds_a: list, adds_b: list) -> list:
    """补漏条目 (牌名, t±2s) 一对一贪心最近匹配，带 used 标记（禁多对一）。"""
    pairs = []
    used_b = set()
    for ia, a in enumerate(adds_a):
        best, best_dt = None, None
        for ib, b in enumerate(adds_b):
            if ib in used_b:
                continue
            if a["tile"] != b["tile"]:      # '?' 也只与 '?' 配（== 相等即配）
                continue
            dt = abs(a["t_s"] - b["t_s"])
            if dt <= MATCH_WINDOW_S and (best_dt is None or dt < best_dt):
                best, best_dt = ib, dt
        if best is not None:
            used_b.add(best)
            pairs.append((a, adds_b[best]))
    return pairs


def compare_docs(a_path: str, b_path: str) -> dict:
    """核心对比：返回分歧列表 + 一致率统计（owner/tile 分字段）。纯函数，selfcheck 直接调用。"""
    A, B = _load(a_path), _load(b_path)
    items_a, items_b = A["items"], B["items"]

    # 1) 原始条目按 (pass_id, src_index) 对齐
    b_by_key = {(it["pass_id"], it["src_index"]): it
                for it in items_b if it.get("src_index") is not None}
    orig_pairs, orig_unmatched = [], []
    for it in items_a:
        if it.get("src_index") is None:
            continue
        key = (it["pass_id"], it["src_index"])
        if key in b_by_key:
            orig_pairs.append((it, b_by_key.pop(key)))
        else:
            orig_unmatched.append(it)
    orig_unmatched.extend(b_by_key.values())

    # 2) 补漏条目 (牌名, t±2s) used 匹配
    adds_a = [it for it in items_a if it.get("src_index") is None]
    adds_b = [it for it in items_b if it.get("src_index") is None]
    add_pairs = _match_adds(adds_a, adds_b)
    add_unmatched_a = [a for a, _ in [] ]  # 占位，下面统一算
    matched_a = {id(a) for a, _ in add_pairs}
    matched_b = {id(b) for _, b in add_pairs}
    add_unmatched = ([a for a in adds_a if id(a) not in matched_a]
                     + [b for b in adds_b if id(b) not in matched_b])

    # 3) 分歧判定
    disagreements = []
    agree_event = 0
    for ia, ib in orig_pairs:
        if ia["verdict"] == ib["verdict"]:
            agree_event += 1
        fa, fb = _final(ia), _final(ib)
        reasons = []
        if ia["verdict"] != ib["verdict"]:
            reasons.append(f"判定不同: A={VERDICT_CN.get(ia['verdict'], '未校')} vs B={VERDICT_CN.get(ib['verdict'], '未校')}")
        if _kept(ia) and _kept(ib):
            if fa["owner"] != fb["owner"]:
                reasons.append(f"owner 不同: A={fa['owner']} vs B={fb['owner']}")
            if fa["tile"] != fb["tile"]:
                reasons.append(f"tile 不同: A={fa['tile']} vs B={fb['tile']}")
        if reasons:
            disagreements.append({"kind": "original", "pass_id": ia["pass_id"],
                                  "src_index": ia["src_index"], "t_s": ia["t_s"],
                                  "a": {"verdict": ia["verdict"], "final": fa},
                                  "b": {"verdict": ib["verdict"], "final": fb},
                                  "reasons": reasons})
    for a, b in add_pairs:
        reasons = []
        if _final(a)["owner"] != _final(b)["owner"]:
            reasons.append(f"补漏 owner 不同: A={_final(a)['owner']} vs B={_final(b)['owner']}")
        if _final(a)["tile"] != _final(b)["tile"]:
            reasons.append(f"补漏 tile 不同: A={_final(a)['tile']} vs B={_final(b)['tile']}")
        if abs(a["t_s"] - b["t_s"]) > 0.5:
            reasons.append(f"补漏时间差较大: A={a['t_s']:g}s vs B={b['t_s']:g}s")
        disagreements.append({"kind": "added", "pass_id": a["pass_id"], "t_s": a["t_s"],
                              "a": {"verdict": "add", "final": _final(a)},
                              "b": {"verdict": "add", "final": _final(b)},
                              "reasons": reasons})
    for it in add_unmatched:
        side = "A" if it in adds_a else "B"
        disagreements.append({"kind": "added_only_" + side, "pass_id": it["pass_id"],
                              "t_s": it["t_s"], "a": {"final": _final(it)} if side == "A" else {},
                              "b": {"final": _final(it)} if side == "B" else {},
                              "reasons": [f"仅 {side} 侧补漏，另一侧无此条（{MATCH_WINDOW_S:g}s 内无同牌名可配）"]})

    # 4) 一致率统计（owner/tile 分字段）
    both_kept = [(ia, ib) for ia, ib in orig_pairs if _kept(ia) and _kept(ib)]
    owner_same = sum(1 for ia, ib in both_kept if _final(ia)["owner"] == _final(ib)["owner"])
    tile_same = sum(1 for ia, ib in both_kept if _final(ia)["tile"] == _final(ib)["tile"])
    n_both_kept = len(both_kept)
    stats = {
        "original_aligned": len(orig_pairs),
        "original_unmatched": len(orig_unmatched),
        "added_matched_pairs": len(add_pairs),
        "added_unmatched": len(add_unmatched),
        "event_agreement": {"same": agree_event, "total": len(orig_pairs),
                            "rate": round(agree_event / len(orig_pairs), 4) if orig_pairs else None},
        "owner_agreement": {"same": owner_same, "total": n_both_kept,
                            "rate": round(owner_same / n_both_kept, 4) if n_both_kept else None,
                            "denominator_note": "分母=双方都保留(keep/edit)且对齐的条目对"},
        "tile_agreement": {"same": tile_same, "total": n_both_kept,
                           "rate": round(tile_same / n_both_kept, 4) if n_both_kept else None,
                           "denominator_note": "分母=双方都保留(keep/edit)且对齐的条目对"},
        "small_sample_note": ("样本量小（<30 对），一致率仅作参考，不作为结论性数字"
                              if n_both_kept < 30 else ""),
        "disagreement_count": len(disagreements),
    }
    return {"a": a_path, "b": b_path, "stats": stats, "disagreements": disagreements}


def cmd_compare(args) -> None:
    result = compare_docs(os.path.abspath(args.a), os.path.abspath(args.b))
    s = result["stats"]
    print(f"[对比] A={args.a}")
    print(f"       B={args.b}")
    print(f"原始条目对齐 {s['original_aligned']}（未对齐 {s['original_unmatched']}），"
          f"补漏配对 {s['added_matched_pairs']}（单侧补漏 {s['added_unmatched']}）")
    ea, oa, ta = s["event_agreement"], s["owner_agreement"], s["tile_agreement"]
    print(f"事件级判定一致率: {ea['same']}/{ea['total']} = {ea['rate']}")
    print(f"owner 一致率:     {oa['same']}/{oa['total']} = {oa['rate']}  ({oa['denominator_note']})")
    print(f"tile 一致率:      {ta['same']}/{ta['total']} = {ta['rate']}")
    if s["small_sample_note"]:
        print(f"[小样本] {s['small_sample_note']}")
    print(f"分歧条目 {s['disagreement_count']} 条:")
    for i, d in enumerate(result["disagreements"], 1):
        loc = f"{d['pass_id']}#{d.get('src_index')}" if d.get("src_index") is not None else "补漏"
        print(f"  {i}. [{loc}] t={d['t_s']:g}s :: " + "; ".join(d["reasons"]))
    if args.report:
        with open(os.path.abspath(args.report), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        print(f"[OK] 对比报告落盘: {args.report}")


# ---------------------------------------------------------------------------
# 仲裁
# ---------------------------------------------------------------------------

def arbitrate_docs(a_path: str, b_path: str, out_dir: str, pick: str = "",
                   reviewer: str = "") -> list:
    """仲裁：分歧条目逐条定 a/b/custom（pick 非空时全按该侧），非分歧条目取 A 侧为准。
    落盘 <out_dir>/arbitrated.json（全量+仲裁changelog）并复用 export 三件套。纯交互由 CLI 包。"""
    cmp_result = compare_docs(a_path, b_path)
    A, B = _load(a_path), _load(b_path)
    merged = [dict(it) for it in A["items"]]          # 默认 A 侧
    arb_changelog = []

    # 分歧索引映射：(pass_id, src_index) -> 原始分歧；补漏用 (tile,t) 近似定位
    disp_orig = {(d["pass_id"], d["src_index"]): d
                 for d in cmp_result["disagreements"] if d["kind"] == "original"}
    disp_adds = [d for d in cmp_result["disagreements"] if d["kind"].startswith("added")]

    for it in merged:
        key = (it["pass_id"], it.get("src_index"))
        if key in disp_orig:
            d = disp_orig[key]
            chosen = pick or "a"
            if chosen == "b":
                ib = next(x for x in B["items"]
                          if (x["pass_id"], x.get("src_index")) == key)
                it["verdict"], it["edited"] = ib["verdict"], dict(ib.get("edited", {}))
            arb_changelog.append({"pass_id": it["pass_id"], "src_index": it["src_index"],
                                  "t_s": it["t_s"], "action": "arbitrate",
                                  "chosen": chosen,
                                  "reasons": d["reasons"], "at": datetime.now().isoformat(timespec="seconds"),
                                  "reviewer": reviewer})
    # 补漏分歧：仅单侧补漏的 B 侧条目并入（交互/ pick=b 时）；A 侧保持
    add_a_keys = {(it["pass_id"], round(it["t_s"], 2), it["tile"]) for it in merged if it.get("src_index") is None}
    for it in B["items"]:
        if it.get("src_index") is not None:
            continue
        near = any(k0 == it["pass_id"] and abs(k1 - it["t_s"]) <= MATCH_WINDOW_S and k2 == it["tile"]
                   for k0, k1, k2 in add_a_keys)
        if not near and (pick == "b" or not pick):
            merged.append(dict(it))
            arb_changelog.append({"pass_id": it["pass_id"], "src_index": None,
                                  "t_s": it["t_s"], "action": "arbitrate_add_from_b",
                                  "chosen": "b", "at": datetime.now().isoformat(timespec="seconds"),
                                  "reviewer": reviewer})

    os.makedirs(out_dir, exist_ok=True)
    counts = {"total": len(merged)}
    for v in ("keep", "delete", "edit"):
        counts[v] = sum(1 for it in merged if it["verdict"] == v)
    counts["added"] = sum(1 for it in merged if it.get("src_index") is None)
    arb_doc = {"tool": "tools/gt_review dual arbitrate v1", "reviewer": reviewer,
               "arbitrated_at": datetime.now().isoformat(timespec="seconds"),
               "sources": {"a": a_path, "b": b_path}, "counts": counts,
               "items": merged, "changelog": arb_changelog,
               "stats": cmp_result["stats"], "disagreements": cmp_result["disagreements"]}
    arb_path = os.path.join(out_dir, "arbitration_decision.json")
    with open(arb_path, "w", encoding="utf-8") as f:
        json.dump(arb_doc, f, ensure_ascii=False, indent=1)

    # 复用 gt_review 导出三件套：把 merged 写成临时 work 目录再 export
    work_dir = os.path.join(out_dir, "_arb_work")
    os.makedirs(work_dir, exist_ok=True)
    with open(os.path.join(work_dir, "gt_items.json"), "w", encoding="utf-8") as f:
        json.dump({"src_meta": A["src_meta"], "video": A.get("video", ""), "items": merged},
                  f, ensure_ascii=False, indent=1)
    sess = ReviewSession(work_dir, video=A.get("video", ""))
    paths = sess.export(os.path.join(out_dir, "arbitrated"), reviewer=reviewer or "仲裁")
    return [arb_path] + paths


def cmd_arbitrate(args) -> None:
    if args.pick and args.pick not in ("a", "b"):
        raise SystemExit("[FAIL] --pick 只能是 a 或 b")
    paths = arbitrate_docs(os.path.abspath(args.a), os.path.abspath(args.b),
                           os.path.abspath(args.out), pick=args.pick, reviewer=args.reviewer)
    cmp_result = compare_docs(os.path.abspath(args.a), os.path.abspath(args.b))
    print(f"[OK] 仲裁落盘（分歧 {cmp_result['stats']['disagreement_count']} 条，"
          f"处理方式: {'全按' + args.pick + ' 侧' if args.pick else '全按 A 侧，B 侧单侧补漏并入'}）:")
    for p in paths:
        print(f"     {p}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="双人校对：对比/分歧列表/一致率统计/仲裁落盘")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compare", help="两份 reviewer 导出 JSON 对比 + 一致率统计（owner/tile 分字段）")
    p.add_argument("--a", required=True, help="校对人 A 的导出 <prefix>.json")
    p.add_argument("--b", required=True, help="校对人 B 的导出 <prefix>.json")
    p.add_argument("--report", default="", help="对比报告 JSON 落盘路径（可选）")
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("arbitrate", help="仲裁落盘：分歧逐条定 a/b（--pick 全按一侧），产出仲裁版 gt_v2 候选")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--out", required=True, help="仲裁产物目录")
    p.add_argument("--pick", default="", help="非交互：全按 a 或 b 侧仲裁（selfcheck 用；缺省=按 A + 并入 B 单侧补漏）")
    p.add_argument("--reviewer", default="")
    p.set_defaults(fn=cmd_arbitrate)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
