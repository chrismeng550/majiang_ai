# -*- coding: utf-8 -*-
"""复现“手牌顺序乱”：用今天 1x GPU 回放保存的 res（含带 box 的 hand_rows 与输出 hand_tiles）统计。"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")


def cx(r):
    b = r.get("box") or []
    return (float(b[0]) + float(b[2])) / 2.0 if len(b) >= 4 else float(r.get("_idx", 0))


def is_box_row(r):
    return isinstance(r, dict) and isinstance(r.get("box"), (list, tuple)) and len(r.get("box") or []) >= 4


report = {"sources": []}
examples = []

for p in sorted((ROOT / "outputs/handoff_1226/B_stab/out").glob("run*_raw.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    res_list = d.get("results") or []
    stats = Counter()
    first_examples = []
    for r in res_list:
        if not isinstance(r, dict):
            continue
        ht = [str(x) for x in (r.get("hand_tiles") or []) if str(x)]
        hrows = r.get("hand_rows")
        if hrows is None:
            hrows = [x for x in (r.get("hand") or []) if isinstance(x, dict)]
        hrows = [dict(x, _idx=i) for i, x in enumerate(hrows or []) if isinstance(x, dict)]
        valid_box_rows = [x for x in hrows if is_box_row(x)]
        t = float(r.get("input_t") or r.get("t") or 0)
        locked = bool(r.get("hand_locked"))
        if not ht:
            stats["hand_tiles_empty"] += 1
            continue
        stats["frames_with_hand_tiles"] += 1
        if locked:
            stats["locked"] += 1
        if not hrows:
            stats["no_hand_rows_res_hand_cleared"] += 1
            continue
        if len(hrows) != len(ht):
            stats["row_count_ne_ht"] += 1
            continue
        if len(valid_box_rows) != len(ht):
            stats["box_missing_partial"] += 1
            continue
        stats["aligned_rows_available"] += 1
        box_sorted = sorted(valid_box_rows, key=lambda x: (cx(x), x["_idx"]))
        box_order = [str(x.get("tile")) for x in box_sorted]
        stats["box_order_sample_n"] += 0
        if box_order == ht:
            stats["order_match"] += 1
        else:
            stats["order_mismatch"] += 1
            if Counter(box_order) == Counter(ht):
                stats["mismatch_same_multiset_pure_order"] += 1
                cause = "same_multiset_pure_order(lock/prev_order/append)"
            else:
                stats["mismatch_diff_multiset_leftover_appended"] += 1
                cause = "diff_multiset_leftover_appended(误认/新增牌堆到右端)"
            if len(examples) < 12 and len(first_examples) < 3:
                item = {"file": p.name, "t": t, "hand_locked": locked,
                        "output_hand_tiles": ht, "box_x_sorted_rows": box_order, "cause": cause}
                examples.append(item)
                first_examples.append(item)
    n_eval = stats["order_match"] + stats["order_mismatch"]
    summary = {
        "file": p.name,
        "stats": dict(stats),
        "evaluable_frames": n_eval,
        "order_mismatch_rate": round(stats["order_mismatch"] / n_eval, 4) if n_eval else None,
        "first_mismatch_examples": first_examples,
    }
    report["sources"].append(summary)
    print(f"[{p.name}] 有手牌帧={stats['frames_with_hand_tiles']} 无hand_rows(res['hand']被清空)={stats['no_hand_rows_res_hand_cleared']} "
          f"行数不等={stats['row_count_ne_ht']} 可对齐帧={n_eval} 顺序不一致={stats['order_mismatch']} "
          f"不一致率={summary['order_mismatch_rate']} (纯顺序不同={stats['mismatch_same_multiset_pure_order']}, "
          f"多重集不同导致新增堆右端={stats['mismatch_diff_multiset_leftover_appended']})")

report["examples"] = examples
(ROOT / "outputs/handoff_1226/A_hud_r2/repro_order_stats.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("examples sample:")
for e in examples[:5]:
    print(" t=%.2f locked=%s" % (e["t"], e["hand_locked"]), "原因:", e["cause"])
    print("   当前输出 hand_tiles:", " ".join(e["output_hand_tiles"]))
    print("   画面左→右 box_x   :", " ".join(e["box_x_sorted_rows"]))
