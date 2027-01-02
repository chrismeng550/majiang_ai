# -*- coding: utf-8 -*-
"""Qwen 1810 R15：owner 归属显示数据层——离线量化（真机影子表 → owner_display_v1）。

口径：
- 输入 = 既有趟影子五表 dump（真机 60–160 trace1x_on + 三缓存回归段），不跑新趟
  （派工：扩段真机趟并入统一窗口不单独跑；holdout 280–320 禁入 assert）；
- build_owner_display(t_view=段末) 全量因果口径 → tier 分布（settled/provisional/unresolved）；
- GT join（±2.0s 同牌，口径同 comparator_v2 GT_DT_S）：settled 行计入 agree 分母，
  provisional 行单列"推断对照"（不算 agree，防把 0.5 置信推断冒充已定）；
- 7筒@115.03 考古数字随行（GT 我 vs dense lid51 轮转下家、lid48 hand_inferred unknown）。

denom 小样本声明（强制随报）：定版 GT 存活 11 条 / owner 非 unknown 8 条，
join 命中 n≤3 ≪ 60 无统计意义，不构成显示层质量结论、不外推。

运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/owner_display_offline_quant.py
      [--out outputs/handoff_1810/QWEN/owner_display_offline_quant_report.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.owner_display import build_owner_display, inputs_from_tables  # noqa: E402

GT_PATH = ROOT / "outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json"
GT_SHA16_EXPECT = "7e876951792313d2"
GT_DT = 2.0          # 同 comparator_v2 GT_DT_S
TABLES = [
    ("live_60_160", ROOT / "outputs/handoff_1810/QWEN/trace1x_on/shadow_tables_on.json"),
    ("cache_dense_40_100", ROOT / "outputs/handoff_1810/QWEN/shadow_tables_v2_dense_40_100.json"),
    ("cache_dense_100_145", ROOT / "outputs/handoff_1810/QWEN/shadow_tables_v2_dense_100_145.json"),
    ("cache_sparse_40_100", ROOT / "outputs/handoff_1810/QWEN/shadow_tables_v2_sparse_40_100.json"),
]


def gt_events() -> list[dict]:
    sha16 = hashlib.sha256(GT_PATH.read_bytes()).hexdigest()[:16]
    assert sha16 == GT_SHA16_EXPECT, f"GT sha16 {sha16} != {GT_SHA16_EXPECT}（定版快照变更须新版本）"
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    out: list[dict] = []
    for k, v in gt["passes"].items():
        for it in (v.get("events") if isinstance(v, dict) else v):
            out.append({**it, "pass": k})
    out.sort(key=lambda x: float(x.get("t") or 0))
    return out


def quant_one(label: str, tables: dict, gts: list[dict]) -> dict:
    ins = inputs_from_tables(tables)
    max_ft = max((float(r["first_t"]) for r in ins["rows"]), default=0.0)
    # join 用全量因果口径（limit 放大是冻结 API 的合法参数，非改接口）；显示默认仍 8
    disp = build_owner_display(ins, t_view=max_ft, limit=10**6)
    rows = disp["shown_rows"]
    tier_counts = disp["tier_counts"]

    # GT join：settled 计入 agree；provisional/unresolved 单列
    join_settled: list[dict] = []
    join_provisional: list[dict] = []
    agree = 0
    for g in gts:
        gt_t, gt_tile, gt_owner = float(g.get("t") or 0), str(g.get("tile")), str(g.get("owner"))
        hits = [r for r in rows if r["tile"] == gt_tile and abs(r["first_t"] - gt_t) <= GT_DT]
        if not hits or gt_owner in ("", "unknown"):
            continue
        r = min(hits, key=lambda x: abs(x["first_t"] - gt_t))
        rec = {"gt_t": gt_t, "gt_tile": gt_tile, "gt_owner": gt_owner, "pass": g["pass"],
               "row_key": r["row_key"], "row_t": r["first_t"], "dt": round(abs(r["first_t"] - gt_t), 3),
               "tier": r["tier"], "display_owner": r["owner"], "source": r["owner_source"],
               "confidence": r["confidence"]}
        if r["tier"] == "settled":
            join_settled.append(rec)
            agree += 1 if r["owner"] == gt_owner else 0
        else:
            join_provisional.append(rec)
    return {
        "label": label,
        "tier_counts": tier_counts,
        "contradiction_count": disp["contradiction_count"],
        "total_rows": disp["total_rows"],
        "truncated": disp["truncated"],
        "gt_join_settled": join_settled,
        "gt_join_settled_denom": len(join_settled),
        "gt_join_settled_agree": agree,
        "gt_join_provisional": join_provisional,
        "owner_dist": {tier: {} for tier in tier_counts},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="owner_display v1 离线量化（不跑新趟）")
    ap.add_argument("--out", default=str(ROOT / "outputs/handoff_1810/QWEN/owner_display_offline_quant_report.json"))
    ap.add_argument("--dry-run", action="store_true", help="只打印输入清单与 GT 校验，不产出")
    args = ap.parse_args()

    gts = gt_events()
    if args.dry_run:
        for label, p in TABLES:
            print(label, p.exists(), p)
        print(f"GT 定版 {len(gts)} 条 sha16={GT_SHA16_EXPECT}（非 unknown {sum(1 for g in gts if str(g.get('owner')) not in ('', 'unknown'))}）")
        return 0

    sections: dict[str, dict] = {}
    for label, p in TABLES:
        assert p.exists(), f"缺输入 {p}"
        tables = json.loads(p.read_text(encoding="utf-8"))
        # holdout 禁入：这些既有 dump 段名不含 holdout；再查 rows first_t 不越 60–160/40–145 已知界外的 280–320
        for r in tables.get("ledger_rows") or []:
            ft = float(r.get("first_t") or 0)
            assert not (280.0 <= ft <= 320.0), f"holdout 行混入 {label} lid={r.get('lid')} first_t={ft}"
        sections[label] = quant_one(label, tables, gts)
        # owner 分布（tier 内按 owner 计数）
        ins = inputs_from_tables(tables)
        max_ft = max((float(r["first_t"]) for r in ins["rows"]), default=0.0)
        disp = build_owner_display(ins, t_view=max_ft)
        dist = {"settled": {}, "provisional": {}, "unresolved": {}}
        for r in disp["shown_rows"]:
            o = r["owner"] or "未决"
            dist[r["tier"]][o] = dist[r["tier"]].get(o, 0) + 1
        sections[label]["owner_dist"] = dist

    report = {
        "version": "owner_display_offline_quant_v1",
        "generated_for": "Qwen 1810 第十五轮（接口冻结 §6-6）",
        "based_on_commit_note": "影子 dump 只读，不跑新趟；扩段真机趟并入统一窗口",
        "gt_file": str(GT_PATH.relative_to(ROOT)),
        "gt_sha256_16": GT_SHA16_EXPECT,
        "gt_note": "定版 GT（第33条终判留7筒/我）；引用注 sha16，变更须新版本",
        "gt_total": len(gts),
        "gt_owner_nonunknown": sum(1 for g in gts if str(g.get("owner")) not in ("", "unknown")),
        "denom_small_sample_declaration": (
            "join 命中与 tier 计数为显示口径小样本（定版 GT 11 条/非 unknown 8 条，settled join n<=3 << 60），"
            "无统计意义、不构成显示层或 owner 求解质量结论、不外推；分母扩大依赖扩段 GT（360–460 队列，待排期）。"),
        "sections": sections,
        "arch_7tong_11503": {
            "gt": {"t": 115.03, "tile": "7筒", "owner": "我", "source": "hand", "conf": "high",
                   "edited_fields": ["owner", "tile"],
                   "prelabel_note": "GEMMA A 预标 东风/我/hand；B 改 7筒/我（owner 我全程未变，tile 东风→7筒）；校对判定 keep/edit 分歧（compare_分层_r14）"},
            "dense_lid48_unknown": {"tile": "7筒", "first_t": 113.8, "kind": "unknown",
                                    "reason": "hand_inferred_no_track", "obs_frames": 3, "confirmed_names": 0,
                                    "meaning": "影子看见 7筒 离开我手（113.5 含/113.8 不含）但未接上桌行"},
            "dense_lid51_discard": {"tile": "7筒", "first_t": 115.3, "track": 149,
                                    "resolution_hist": "115.9 rotation 我 → 116.2 unresolved → 116.5 rotation 下家（最终）；127.6 下家 contra",
                                    "anchors": "近邻固定锚= meld_relay 下家 lid32@106.0 与 meld_relay 下家 lid59@121.0，gap 段行数非 4 整倍 → 正反轮转相位冲突（owner_phase_offset 特征）"},
            "live_compare": {"note": "live 趟 115.03 无 7筒 桌行（9筒@115.62 代）；我手 7筒 117.094 仍在、117.813 消失并出 hint → lid95 7筒@117.81 hand_anchor 我 settled；GT join ±2s 落空 dt=2.78（不在 agree 3/3 亦不在 disagree）"},
            "display_tiers": {"lid51(dense)": "provisional ~下家(轮转 0.50)", "lid48": "unresolved", "lid95(live)": "settled →我(手锚硬)"},
            "hypotheses": ["K1 手证据未接桌行（absorb 可救向）", "K2 行身份错位（GT join 的行非我打）", "K3 跑次感知漂移（115s 窗 7筒/9筒 不稳定）"],
        },
    }
    out = Path(args.out)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (v if not isinstance(v, dict) or k == "denom_small_sample_declaration" else "...")
                      for k, v in report.items()}, ensure_ascii=False, indent=1)[:1200])
    for label, s in sections.items():
        print(f"\n[{label}] tiers={s['tier_counts']} contra={s['contradiction_count']} "
              f"settled-join {s['gt_join_settled_agree']}/{s['gt_join_settled_denom']} "
              f"provisional-join={len(s['gt_join_provisional'])}")
        for rec in s["gt_join_settled"]:
            print("  settled:", json.dumps(rec, ensure_ascii=False))
        for rec in s["gt_join_provisional"]:
            print("  provisional:", json.dumps(rec, ensure_ascii=False))
    print("\nREPORT:", out)
    print(report["denom_small_sample_declaration"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
