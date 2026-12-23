# -*- coding: utf-8 -*-
"""动态牌名识别 95% 专项：当前动态基准错例分解（只读 bench_p6_r5*.json + labels_v3）。

分解：
  1) 总账：GT 行 = 正确 + 错判 + 漏检；recall / top1 / 全量正确率。
  2) 漏检（GT 没配上预测）：按区域/牌名；看同帧最近预测距离（<90px 近失 / <200px / 无）。
  3) 错判（配上但牌名错）：混淆对 Top；按牌名/区域；
     并按预测行属性归因：det_tile 是否已等于 GT（=检测名对但最终被记忆改错/锁错）vs det_tile 也错（分类器/检测名错）。
  4) 误检（预测没配上 GT）：行数、来源、是否 locked。
输出：outputs/pkg_live/report_tile95_errors.md / tile95_errors.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
MATCH_PX = 45.0


def load_gt(path=LABELS):
    by_t = defaultdict(list)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") == "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue
        by_t[int(r["t_ms"])].append(r)
    return by_t


def analyze(bench_path: Path, gt: dict) -> dict:
    d = json.loads(bench_path.read_text(encoding="utf-8"))
    out = {"bench": bench_path.name, "tag": d.get("tag"), "segments": []}
    for seg in d.get("segments", []):
        dump = seg.get("results_dump") or []
        ok = matched = gt_total = pred_total = 0
        wrong_pairs = Counter()
        wrong_by_tile = Counter()
        miss_by_tile = Counter()
        miss_by_zone = Counter()
        miss_near = Counter()
        pred_fp = 0
        fp_src = Counter()
        fp_locked = 0
        wrong_attr = Counter()
        wrong_attr_tile = Counter()
        rows_wrong_detail = []
        frames = 0
        frame_full = 0
        for snap in dump:
            st = snap.get("input_t", snap.get("t"))
            key = None
            for t_ms in gt:
                if abs(t_ms / 1000.0 - st) <= 0.45:
                    key = t_ms
                    break
            if key is None:
                continue
            frames += 1
            grows = gt[key]
            rows = snap.get("rows") or []
            used = set()
            frame_ok = 0
            for r in rows:
                px, py = r.get("cx"), r.get("cy")
                if px is None or py is None:
                    continue
                pt = str(r.get("tile") or "")
                best, best_d = None, MATCH_PX
                for j, g in enumerate(grows):
                    if j in used:
                        continue
                    dd = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
                    if dd <= best_d:
                        best, best_d = j, dd
                if best is None:
                    pred_fp += 1
                    fp_src[str(r.get("src") or "")] += 1
                    if r.get("locked"):
                        fp_locked += 1
                    continue
                used.add(best)
                matched += 1
                gt_tile = str(grows[best]["tile"])
                if pt == gt_tile:
                    ok += 1
                    frame_ok += 1
                else:
                    wrong_pairs[(gt_tile, pt)] += 1
                    wrong_by_tile[gt_tile] += 1
                    det = str(r.get("det") or "")
                    if det == gt_tile:
                        attr = "det_right_final_wrong"
                    elif det == pt:
                        attr = "det_wrong_same_as_final"
                    elif det:
                        attr = "det_wrong_other"
                    else:
                        attr = "no_det"
                    wrong_attr[attr] += 1
                    wrong_attr_tile[(attr, gt_tile)] += 1
                    if len(rows_wrong_detail) < 40:
                        rows_wrong_detail.append({"t": round(st, 2), "gt": gt_tile, "pred": pt,
                                                  "det": det, "src": r.get("src"),
                                                  "locked": r.get("locked"), "cc": r.get("cc"),
                                                  "top3": r.get("top3")})
            # 漏检
            pred_total += len(rows)
            for j, g in enumerate(grows):
                if j in used:
                    continue
                miss_by_tile[str(g["tile"])] += 1
                miss_by_zone[str(g.get("zone") or "")] += 1
                best = min((math.hypot(float(r["cx"]) - float(g["cx"]), float(r["cy"]) - float(g["cy"]))
                            for r in rows if r.get("cx") is not None), default=9999)
                if best <= 90:
                    miss_near["<90px"] += 1
                elif best <= 200:
                    miss_near["90-200px"] += 1
                else:
                    miss_near[">200px/无"] += 1
            if frame_ok == len(grows):
                frame_full += 1
        # 修正 gt_total：应为所有命中帧的 GT 行总数
        gt_total = 0
        for snap in dump:
            st = snap.get("input_t", snap.get("t"))
            for t_ms in gt:
                if abs(t_ms / 1000.0 - st) <= 0.45:
                    gt_total += len(gt[t_ms])
                    break
        seg_report = {
            "segment": seg.get("segment"),
            "frames_with_gt": frames,
            "frames_all_correct": frame_full,
            "gt_total": gt_total,
            "matched": matched,
            "correct": ok,
            "wrong": matched - ok,
            "missed": gt_total - matched,
            "gt_recall": round(matched / max(gt_total, 1), 4),
            "gt_top1": round(ok / max(matched, 1), 4),
            "all_correct_rate": round(ok / max(gt_total, 1), 4),
            "pred_rows_total": pred_total,
            "pred_fp": pred_fp,
            "pred_precision": round(matched / max(pred_total, 1), 4),
            "wrong_top": [[f"{a}->{b}", n] for (a, b), n in wrong_pairs.most_common(15)],
            "wrong_by_gt_tile": wrong_by_tile.most_common(12),
            "miss_by_tile": miss_by_tile.most_common(12),
            "miss_by_zone": dict(miss_by_zone),
            "miss_nearest_pred": dict(miss_near),
            "wrong_attribution": dict(wrong_attr),
            "wrong_attribution_top": [[f"{a}:{t}", n] for (a, t), n in wrong_attr_tile.most_common(10)],
            "fp_by_src": dict(fp_src),
            "fp_locked": fp_locked,
            "wrong_samples": rows_wrong_detail,
        }
        out["segments"].append(seg_report)
    return out


def main() -> None:
    gt = load_gt()
    files = [LIVE / "bench_p6_r5.json", LIVE / "bench_p6_r5b.json"]
    res = [analyze(f, gt) for f in files if f.exists()]
    (LIVE / "tile95_errors.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    L = ["# 动态牌名识别 95% 专项：当前错例分解", "",
         "口径：`bench_dynamic.py` 同款（GT=labels_v3 桌面行，45px 一对一，|dt|≤0.45s）；",
         "`all_correct_rate = correct/gt_total`（含漏检与错判），`gt_top1 = correct/matched`。", ""]
    for r in res:
        L.append(f"## {r['bench']}（tag={r['tag']}）")
        L.append("")
        L.append("| 段 | GT行 | 正确 | 错判 | 漏检 | 全量正确率 | 配对召回 | 配对Top1 | 预测行 | 误检行 | 精确率 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in r["segments"]:
            L.append(f"| {s['segment']} | {s['gt_total']} | {s['correct']} | {s['wrong']} | {s['missed']} | "
                     f"{s['all_correct_rate']:.4f} | {s['gt_recall']:.4f} | {s['gt_top1']:.4f} | "
                     f"{s['pred_rows_total']} | {s['pred_fp']} | {s['pred_precision']:.4f} |")
        L.append("")
        for s in r["segments"]:
            L += [f"### {s['segment']} 段明细", "",
                  f"- 有 GT 的结果帧 {s['frames_with_gt']} 帧，其中全对 {s['frames_all_correct']} 帧。",
                  f"- 错判归因：{s['wrong_attribution']}（det_right_final_wrong=检测名对但最终输出被改错/锁错；det_wrong_same_as_final=检测/分类名就错）",
                  f"- 错判混淆 Top：{s['wrong_top']}",
                  f"- 漏检牌名 Top：{s['miss_by_tile']}；区域：{s['miss_by_zone']}",
                  f"- 漏检同帧最近预测距离：{s['miss_nearest_pred']}",
                  f"- 误检行来源：{s['fp_by_src']}（其中 locked={s['fp_locked']}）",
                  ""]
    (LIVE / "report_tile95_errors.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
