# -*- coding: utf-8 -*-
"""回收 FP 目检结果并重算真实检测精度。

用法：用户在 review.html 点“导出 CSV”得到 fp_review_filled.csv（放 downloads 或本目录），跑：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_step5/merge_fp_review.py [filled_csv路径]
作用：
  1) 把 real_tile 合并回 fp_review.csv
  2) 统计：真误报(0) / 漏标注真牌(牌名) / 粘连(M) 占比
  3) 用“漏标注真牌”修正审计里的检测 P/R（GT 补上这些真牌后重算）
"""
import csv
import json
import sys
from pathlib import Path

BASE = Path(r"D:\ai\majiang_ai\outputs\pkg_step5")
FP = BASE / "fp_review" / "fp_review.csv"
AUDIT = BASE / "model_fit_audit.json"


def main():
    filled = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if filled is None or not filled.exists():
        cand = list(Path.home().glob("Downloads/fp_review_filled.csv")) + \
               list((BASE / "fp_review").glob("fp_review_filled.csv"))
        if not cand:
            print("没找到 fp_review_filled.csv，先导出再跑")
            return
        filled = cand[0]
    marks = {}
    for r in csv.DictReader(filled.open(encoding="utf-8-sig")):
        f = str(r.get("file") or "").strip()
        v = str(r.get("real_tile") or "").strip()
        if f and v:
            marks[f.replace("\\", "/").split("/")[-1]] = v
    rows = list(csv.DictReader(FP.open(encoding="utf-8-sig")))
    n0 = ntile = nm = nun = 0
    for r in rows:
        key = str(r["file"]).replace("\\", "/").split("/")[-1]
        v = marks.get(key, "")
        r["real_tile"] = v
        if v == "":
            nun += 1
        elif v == "0":
            n0 += 1
        elif v.upper() == "M":
            nm += 1
        else:
            ntile += 1
    with FP.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    total = len(rows)
    labeled = total - nun
    print(f"回收 {labeled}/{total} 条；未标 {nun}")
    if labeled:
        print(f"  真误报(0)：{n0} ({n0/labeled:.1%})")
        print(f"  漏标注真牌(牌名)：{ntile} ({ntile/labeled:.1%})")
        print(f"  粘连/看不清(M)：{nm} ({nm/labeled:.1%})")
        d = json.loads(AUDIT.read_text(encoding="utf-8"))["detection"]
        tp, fp, fn = d["tp"], d["fp"], d["fn"]
        # 漏标注真牌 → 其实是 TP（GT 补全）；M 记半对；0 才是真 FP
        adj_tp = tp + ntile + 0.5 * nm
        adj_fp = fp - ntile - nm
        adj_p = adj_tp / max(1.0, adj_tp + max(0, adj_fp))
        print(f"  修正后检测 Precision ≈ {adj_p:.3f}（原 {d['precision']}，"
              f"按漏标注真牌补入 GT 口径）")
        (BASE / "fp_review_summary.json").write_text(json.dumps({
            "total": total, "labeled": labeled, "true_fp": n0, "missed_real": ntile,
            "merged": nm, "unlabeled": nun, "orig_precision": d["precision"],
            "adj_precision": round(adj_p, 4),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已写 fp_review_summary.json")


if __name__ == "__main__":
    main()
