# -*- coding: utf-8 -*-
"""RT 第十六轮任务①：refine 行计数口径钉死（只读诊断，不改生产）。

四个计数的真实语义（源码位置）：
  refine_all_rows  wrapped_stage_refine（frame_budget_1x.py:138）在 _stage_table_refine
                   入口记 len(table_rows)——进 refine 包装层的全部桌面行。
  refine_known_hit wrapped_stage_refine 同处记 _box_in_known 命中行——known_boxes 且
                   非 debug 分支下会被标 cls_skipped 并被过滤出 todo 的行。
  refine_rows_in   wrapped_refine（frame_budget_1x.py:115-123）在 _refine_table_rows
                   **每次调用**入口记 len(rows)。该函数在 cluster_duplicates=True 且存在
                   同牌重复簇时**自我递归一次**（vision_classify.py:225，只传代表框 reps），
                   因此同一行会被计入两次：主调用 todo 行 + 递归 reps 行。
  refine_rows_skipped wrapped_refine 里数 rows 中已带 cls_skipped 的行。cls_skipped 是
                   _stage_table_refine 标的、且标完立即被 [r for r in ... if not
                   cls_skipped] 过滤出 todo——进入 _refine_table_rows 的行必然没有该标记，
                   所以 rows_skipped 恒 0 是结构必然，不是统计错误。

每帧等式（99 个有 refine 行的帧）：
  无 cluster 递归帧（88 帧）：all == hit + rows_in，rows_in == todo。
  有 cluster 递归帧（11 帧）：rows_in == todo + reps，即 all == hit + rows_in - reps。
  总账：1261 = 883 + 378 + 0；443 = 378 + 65（65 = 11 帧递归重入的 reps 重复计数）。

“送复核行数”唯一正确口径 = all - hit = 378（3.78 行/帧）。
本脚本复算落盘 JSON 输出逐帧证据与汇总。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FB = ROOT / "outputs" / "handoff_1380" / "RT" / "frame_budget.json"
OUT = Path(__file__).resolve().parent / "count_probe_result.json"


def main() -> None:
    frames = json.loads(FB.read_text(encoding="utf-8"))["frames"]
    rows = []
    s_all = s_hit = s_rin = s_skip = 0
    n_refine = n_eq = n_recur = 0
    for i, f in enumerate(frames):
        a = f.get("refine_all_rows", 0)
        h = f.get("refine_known_hit", 0)
        rin = f.get("refine_rows_in", 0)
        rs = f.get("refine_rows_skipped", 0)
        s_all += a
        s_hit += h
        s_rin += rin
        s_skip += rs
        if not a:
            continue
        n_refine += 1
        todo = a - h
        recur = rin - todo
        if recur == 0:
            n_eq += 1
        else:
            n_recur += 1
        rows.append({
            "idx": i, "t": f.get("t"), "all": a, "hit": h, "todo": todo,
            "rows_in": rin, "recur_extra": recur,
            "eq_ok": recur == 0,
            "cls_refine_calls": f.get("cls_ms__table_refine_n"),
            "cls_tensors": f.get("cls_n_tensors"),
        })
    result = {
        "semantics": {
            "refine_all_rows": "_stage_table_refine 入口 table_rows 总数（包装层）",
            "refine_known_hit": "known_boxes 命中行（非 debug 分支会被跳过 cls）",
            "refine_rows_in": "_refine_table_rows 每次调用入口行数（含 cluster 递归重入）",
            "refine_rows_skipped": "进 _refine 的行中已标 cls_skipped 的行——结构上恒 0（标记行被过滤在 todo 外）",
        },
        "totals": {
            "sum_all": s_all, "sum_hit": s_hit, "sum_todo": s_all - s_hit,
            "sum_rows_in": s_rin, "sum_skipped": s_skip,
            "sum_recur_extra": s_rin - (s_all - s_hit),
            "recur_extra_note": "443 - 378 = 65 = 11 个 cluster 递归帧的 reps 重复计数",
        },
        "frame_equation": {
            "n_frames_with_refine": n_refine,
            "n_eq_ok_no_recur": n_eq,
            "n_with_cluster_recur": n_recur,
            "equation": "all == hit + rows_in - cluster_recur_extra",
        },
        "correct_metric": {
            "sent_to_refine_rows": s_all - s_hit,
            "per_frame": round((s_all - s_hit) / 100.0, 2),
            "note": "送复核行数唯一正确口径 = all - hit = 378（3.78 行/帧）；443 是被 cluster 递归重复计入的口径，单行成本应以 378 行折算",
        },
        "per_frame": rows,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_frame"}, ensure_ascii=False, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
