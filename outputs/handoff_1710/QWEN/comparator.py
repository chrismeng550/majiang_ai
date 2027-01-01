# -*- coding: utf-8 -*-
"""影子 vs 现行贪心链同段对比器（Qwen 1710）：五条过线判据逐项数字。

判据（GT 未到位前用一致率/覆盖率代理口径，主线 2026-12-31 口径）：
1. 锚覆盖率 = 带 hand 锚的 discard 行 / 全部 discard 行        （目标 ≥15%）
2. 错锚率   = 锚牌名 ≠ 行牌名的锚行数 / 锚行数                 （目标 ≤5%）
3. 静默丢失 = 贪心链终态有行而影子无任何对应行（牌名+首刻±3s） （目标 =0）
4. 重复     = 影子 discard/unknown 行中同牌名+首刻<1s 出现 ≥2 行（目标 =0）
5. 缺席原因码覆盖 = unknown 行中带 reason_code 的比例           （目标 100%）
用法: .venv/Scripts/python.exe -X utf8 outputs/handoff_1710/QWEN/comparator.py
前置: 先跑 replay_shadow.py 产出 shadow_tables_*.json / greedy_rows_*.json。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ["dense_40_100", "sparse_40_100", "dense_100_145"]
MATCH_DT_S = 3.0      # 贪心行 ↔ 影子行 首刻匹配窗口
DUP_DT_S = 1.0        # 影子内部重复判定窗口


def compare(name: str) -> dict:
    tables = json.loads((HERE / f"shadow_tables_{name}.json").read_text(encoding="utf-8"))
    greedy = json.loads((HERE / f"greedy_rows_{name}.json").read_text(encoding="utf-8"))
    rows = tables["ledger_rows"]
    discard = [r for r in rows if r["kind"] == "discard"]
    unknown = [r for r in rows if r["kind"] == "unknown"]
    meld = [r for r in rows if r["kind"] == "meld"]

    # 1) 锚覆盖率（双口径）
    #    窄口径：行带 HS hand_hint 锚（anchor_oid）。
    #    宽口径：窄 ∪ 手侧差分证据并入该行（provenance→证据候选 / supersedes→行 lid），
    #           即"多重集守恒差分 + 桌面确认"也算手锚（与主线"距最近 hand 锚"口径对应）。
    anchored = [r for r in discard if r.get("anchor_oid")]
    links = tables["track_links"]
    prov_ceids = {l["right"][1] for l in links if l["kind"] == "provenance" and l["right"][0] == "candidate"}
    prov_lids = {l["right"][1] for l in links if l["kind"] == "supersedes" and l["right"][0] == "ledger"}
    wide = [r for r in discard if r.get("anchor_oid")
            or any(e in prov_ceids for e in (r.get("evidence") or []))
            or r["lid"] in prov_lids]
    anchor_cov = (len(anchored) / len(discard)) if discard else 0.0
    anchor_cov_wide = (len(wide) / len(discard)) if discard else 0.0

    # 2) 错锚率（代理：锚 tile 与行 tile 不一致）
    wrong_anchor = [r for r in anchored if r.get("anchor_tile") and r["tile"] != r["anchor_tile"]]
    wrong_rate = (len(wrong_anchor) / len(anchored)) if anchored else 0.0

    # 3) 静默丢失：贪心终态每行必须在影子（discard/unknown/meld 全表）找到对应
    # greedy_rows_*.json 形状 = [t, [[tile, track_id, first_t], ...]]（末帧快照）
    if len(greedy) == 2 and not isinstance(greedy[0], list):
        greedy_rows = greedy[1]
    else:
        greedy_rows = greedy
    def shadow_matches(tile: str, first_t: float) -> bool:
        for r in rows:
            if str(r["tile"]) == str(tile) and abs(float(r["first_t"]) - float(first_t)) <= MATCH_DT_S:
                return True
        return False
    lost = [g for g in greedy_rows if not shadow_matches(g[0], g[2])]

    # 4) 重复：影子 discard/unknown 行 同牌名 + 首刻差 < DUP_DT_S
    dup_pairs = []
    flat = sorted(discard + unknown, key=lambda r: (str(r["tile"]), float(r["first_t"])))
    for a, b in zip(flat, flat[1:]):
        if str(a["tile"]) == str(b["tile"]) and abs(float(a["first_t"]) - float(b["first_t"])) < DUP_DT_S:
            dup_pairs.append((a["lid"], b["lid"], a["tile"], a["first_t"], b["first_t"]))

    # 5) 缺席原因码覆盖
    coded = [r for r in unknown if r.get("reason_code")]
    code_cov = (len(coded) / len(unknown)) if unknown else 1.0

    # 附加盘点
    greedy_tiles = {}
    for tile, _tid, ft in greedy_rows:
        greedy_tiles.setdefault(str(tile), 0)
        greedy_tiles[str(tile)] += 1
    reason_breakdown = {}
    for r in unknown:
        reason_breakdown[r["reason_code"] or "<无>"] = reason_breakdown.get(r["reason_code"] or "<无>", 0) + 1

    return {
        "cache": name,
        "rows_discard": len(discard),
        "rows_unknown": len(unknown),
        "rows_meld": len(meld),
        "anchor_rows": len(anchored),
        "c1_anchor_coverage": round(anchor_cov, 4),
        "c1_anchor_coverage_wide": round(anchor_cov_wide, 4),
        "c1_target_ge_0.15": anchor_cov >= 0.15,
        "c1_target_ge_0.15_wide": anchor_cov_wide >= 0.15,
        "c2_wrong_anchor_rows": len(wrong_anchor),
        "c2_wrong_anchor_rate": round(wrong_rate, 4),
        "c2_target_le_0.05": wrong_rate <= 0.05,
        "c3_greedy_terminal_rows": len(greedy_rows),
        "c3_silent_lost_rows": len(lost),
        "c3_lost_detail": [g[0] for g in lost],
        "c3_target_eq_0": len(lost) == 0,
        "c4_duplicate_pairs": len(dup_pairs),
        "c4_dup_detail": dup_pairs[:20],
        "c4_target_eq_0": len(dup_pairs) == 0,
        "c5_unknown_coded": len(coded),
        "c5_reason_coverage": round(code_cov, 4),
        "c5_target_eq_1": code_cov == 1.0,
        "reason_breakdown": reason_breakdown,
    }


def main() -> None:
    out = {}
    for name in NAMES:
        res = compare(name)
        out[name] = res
        print(f"== {name} ==")
        print(f"  rows d/u/m = {res['rows_discard']}/{res['rows_unknown']}/{res['rows_meld']}")
        print(f"  C1 锚覆盖率      = {res['c1_anchor_coverage']:.2%} (窄口径, 目标≥15%) -> {'PASS' if res['c1_target_ge_0.15'] else 'FAIL'} | 宽口径(含手侧差分旁证) = {res['c1_anchor_coverage_wide']:.2%} -> {'PASS' if res['c1_target_ge_0.15_wide'] else 'FAIL'}")
        print(f"  C2 错锚率        = {res['c2_wrong_anchor_rate']:.2%} ({res['c2_wrong_anchor_rows']}行, 目标≤5%) -> {'PASS' if res['c2_target_le_0.05'] else 'FAIL'}")
        print(f"  C3 静默丢失      = {res['c3_silent_lost_rows']}/{res['c3_greedy_terminal_rows']} (目标=0) -> {'PASS' if res['c3_target_eq_0'] else 'FAIL'} {res['c3_lost_detail'][:8]}")
        print(f"  C4 重复对        = {res['c4_duplicate_pairs']} (目标=0) -> {'PASS' if res['c4_target_eq_0'] else 'FAIL'}")
        print(f"  C5 原因码覆盖    = {res['c5_reason_coverage']:.2%} (目标100%) -> {'PASS' if res['c5_target_eq_1'] else 'FAIL'}")
        print(f"  unknown 原因分布 = {res['reason_breakdown']}")
    (HERE / "comparator_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {HERE / 'comparator_report.json'}")


if __name__ == "__main__":
    main()
