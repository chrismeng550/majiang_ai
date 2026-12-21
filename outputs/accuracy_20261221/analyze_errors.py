# -*- coding: utf-8 -*-
"""对 outputs/temporal_vote_recovery 的最终预测做错例拆解，输出 errors.csv / error_breakdown.md。

用法：.venv/Scripts/python.exe -X utf8 outputs/accuracy_20261221/analyze_errors.py
只读 labels.jsonl、preds_final.jsonl、新 dump（offset=0）；只写本目录。
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "outputs" / "eval_bench"
REC = ROOT / "outputs" / "temporal_vote_recovery"
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(EVAL))
import score as score_mod  # noqa: E402


def read_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> int:
    labels = score_mod.read_jsonl(EVAL / "labels.jsonl")
    preds = read_jsonl(REC / "preds_final.jsonl")
    dump = read_jsonl(EVAL / "dump" / "labeled_recovery_off-500_-250_0_250_500.jsonl")
    dump0 = {fr["frame"]: fr for fr in dump if int(fr.get("offset_ms", 0)) == 0}

    res = score_mod.score(labels, preds)
    s = res["summary"]
    matched, missed, fp = score_mod.match_labels_preds(labels, preds)
    p_by_l = {i: j for i, j, d in matched}
    wrong = [(i, p_by_l[i]) for i in p_by_l if labels[i]["tile"] != preds[p_by_l[i]]["tile_pred"]]

    rows = []
    for i, j in wrong:
        L = labels[i]
        P = preds[j]
        # 在 offset=0 dump 里找最近 table/hand 行，带出 det/cls 信息
        info = {"det_tile": "", "det_conf": "", "cls_tile": "", "cls_conf": ""}
        fr = dump0.get(L["frame"]) or {}
        best = None
        for r in (fr.get("table") or []) + (fr.get("hand") or []):
            b = r["box"]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            d = ((cx - L["cx"]) ** 2 + (cy - L["cy"]) ** 2) ** 0.5
            if d <= 45 and (best is None or d < best[0]):
                best = (d, r)
        if best:
            r = best[1]
            info = {"det_tile": r.get("det_tile", ""), "det_conf": r.get("det_conf", ""),
                    "cls_tile": r.get("cls_tile", ""), "cls_conf": r.get("cls_conf", "")}
        rows.append({
            "kind": "wrong", "frame": L["frame"], "t_ms": L["t_ms"], "tile": L["tile"],
            "orient": L["orient"], "zone": L["zone"], "occluded": L["occluded"],
            "pred": P["tile_pred"], "pred_score": P.get("score"), "method": P.get("method"),
            "source": "hand" if L["zone"] == "我手牌" else "table", **info,
        })
    for i in missed:
        L = labels[i]
        rows.append({"kind": "missed", "frame": L["frame"], "t_ms": L["t_ms"], "tile": L["tile"],
                     "orient": L["orient"], "zone": L["zone"], "occluded": L["occluded"],
                     "pred": "", "pred_score": "", "method": "", "source": "", "det_tile": "",
                     "det_conf": "", "cls_tile": "", "cls_conf": ""})

    fields = ["kind", "frame", "t_ms", "tile", "orient", "zone", "occluded", "pred", "pred_score",
              "method", "source", "det_tile", "det_conf", "cls_tile", "cls_conf"]
    with (HERE / "errors.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    conf = Counter((labels[i]["tile"], preds[j]["tile_pred"]) for i, j in wrong)
    lines = []
    lines.append("# 改进后错例拆解（2026-12-21）")
    lines.append("")
    lines.append(f"- 结果：**{s['correct']}/294 = {s['top1'] * 100:.1f}%**（matched={s['matched']}，missed={s['missed']}，wrong={len(wrong)}）")
    lines.append("- 数据来源：`outputs/eval_bench/labels.jsonl`、`outputs/temporal_vote_recovery/preds_final.jsonl`、`outputs/eval_bench/dump/labeled_recovery_off-500_-250_0_250_500.jsonl`（offset=0）")
    lines.append("")
    lines.append("## 分层")
    lines.append("")
    for kind in ("orient", "occluded", "zone"):
        parts = [f"{k} {v['correct']}/{v['labels']}" for k, v in sorted(res["strata"][kind].items())]
        lines.append(f"- **{kind}**：" + "；".join(parts))
    lines.append("")
    lines.append("## 错误构成")
    lines.append("")
    lines.append(f"- 漏检 {len(missed)} 条（" + "、".join(f"{k} {v}" for k, v in Counter(labels[i]['zone'] for i in missed).most_common()) + "）")
    lines.append(f"- 错判 {len(wrong)} 条：来源 " + "、".join(f"{k} {v}" for k, v in Counter('hand' if labels[i]['zone'] == '我手牌' else 'table' for i, _ in wrong).most_common()))
    lines.append("")
    lines.append("### 混淆对 Top15")
    lines.append("")
    lines.append("| 真值 → 预测 | 条数 |")
    lines.append("|---|---:|")
    for (a, b), n in conf.most_common(15):
        lines.append(f"| {a} → {b} | {n} |")
    lines.append("")
    lines.append("### 漏检明细")
    lines.append("")
    for i in missed:
        L = labels[i]
        lines.append(f"- {L['frame'][:5]} t={L['t_ms']} **{L['tile']}** / {L['orient']} / {L['zone']} / 遮挡={L['occluded']}")
    lines.append("")
    lines.append("明细见 `errors.csv`。")
    lines.append("")
    (HERE / "error_breakdown.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"correct={s['correct']}/294 ({s['top1'] * 100:.1f}%) missed={len(missed)} wrong={len(wrong)}")
    print("top confusion:", [(f"{a}->{b}", n) for (a, b), n in conf.most_common(8)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
