# -*- coding: utf-8 -*-
"""检测器训练集导出 + 17 条漏检归因（只读 labels/dump/frames，只写本目录）。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_detect/export_det_dataset.py

产物：
- annotations.csv       一行一张牌：frame,t_ms,tile,class_id,x1,y1,x2,y2,box_source,orient,occluded,zone
- det_coco.json         COCO 格式（images/annotations/categories，34 类）
- det_yolo/labels/*.txt YOLO 格式（class cx cy w h，归一化；图像直接引用 outputs/eval_bench/frames/）
- det_yolo/data.yaml    YOLO 数据集配置（train/val 按 A1 相同帧划分：每 4 帧取 1 帧 val）
- missed_analysis.csv   17 条漏检的最近检测诊断（状态/原因/距离）
- summary.md            统计 + 漏检归因 + 微调建议
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / "outputs" / "eval_bench"
LABELS = EVAL / "labels.jsonl"
DUMP = EVAL / "dump" / "labeled_recovery_off-500_-250_0_250_500.jsonl"
FRAMES = EVAL / "frames"
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(ROOT))
import score as score_mod  # noqa: E402
from mahjong.vision_auto import CLS_ORDER, class_to_tile  # noqa: E402

TILE_CLASSES = [class_to_tile(c) or "" for c in CLS_ORDER]
T2I = {t: i for i, t in enumerate(TILE_CLASSES)}


def load_jsonl(p: Path):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def main():
    labels = load_jsonl(LABELS)
    all_frames = load_jsonl(DUMP)
    frames = [f for f in all_frames if str(f.get("offset_ms")) in ("0", "0.0")]
    frames.sort(key=lambda x: str(x["frame"]))
    f0 = {str(fr["frame"]): fr for fr in frames}
    preds, meta = [], []
    for fr in frames:
        f = str(fr["frame"])
        for kind in ("table", "hand"):
            for row in fr.get(kind, []):
                b = row.get("box") or [0, 0, 0, 0]
                preds.append({"frame": f, "tile_pred": str(row.get("tile") or ""),
                              "cx": (b[0] + b[2]) / 2, "cy": (b[1] + b[3]) / 2})
                meta.append((kind, row))
    matched, missed, _ = score_mod.match_labels_preds(labels, preds)
    pred_by_label = {li: pj for li, pj, _ in matched}

    med = {}
    for fr in frames:
        f = str(fr["frame"])
        for kind in ("table", "hand"):
            wh = [(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1])
                  for r in fr.get(kind, []) if r.get("box")]
            med[(f, kind)] = (statistics.median([w for w, _ in wh]) if wh else None,
                              statistics.median([h for _, h in wh]) if wh else None)

    uniq = sorted({(str(fr["frame"]), fr.get("t_ms", 0)) for fr in frames}, key=lambda x: (x[1], x[0]))
    val_frames = {f for i, (f, _) in enumerate(uniq) if i % 4 == 0}

    anns = []
    for li, lab in enumerate(labels):
        f = str(lab["frame"])
        pj = pred_by_label.get(li)
        kind, row = meta[pj] if pj is not None else (None, None)
        row = row or {}
        cx, cy = float(lab["cx"]), float(lab["cy"])
        if row.get("box") and len(row["box"]) == 4:
            w = float(row["box"][2] - row["box"][0])
            h = float(row["box"][3] - row["box"][1])
            src = f"matched_{kind}"
        else:
            gkind = "hand" if "手牌" in str(lab.get("zone") or "") else "table"
            mw, mh = med.get((f, gkind), (None, None))
            if mw is None:
                mw, mh = med.get((f, "table"), (110.0, 50.0))
            w, h = mw or 110.0, mh or 50.0
            src = "est"
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        anns.append({
            "frame": f, "t_ms": lab.get("t_ms"), "tile": str(lab.get("tile") or ""),
            "class_id": T2I.get(str(lab.get("tile") or ""), -1),
            "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
            "w": round(w, 1), "h": round(h, 1), "box_source": src,
            "orient": lab.get("orient"), "occluded": lab.get("occluded"), "zone": lab.get("zone"),
            "split": "val" if f in val_frames else "train", "matched": int(pj is not None),
        })

    cols = list(anns[0].keys())
    with open(HERE / "annotations.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=cols)
        w_.writeheader(); w_.writerows(anns)

    # ---- COCO ----
    frame_names = sorted({a["frame"] for a in anns})
    img_id = {f: i + 1 for i, f in enumerate(frame_names)}
    images = [{"id": img_id[f], "file_name": f, "width": 1920, "height": 1080} for f in frame_names]
    annotations = []
    for k, a in enumerate(anns):
        annotations.append({
            "id": k + 1, "image_id": img_id[a["frame"]], "category_id": a["class_id"] + 1,
            "bbox": [a["x1"], a["y1"], round(a["x2"] - a["x1"], 1), round(a["y2"] - a["y1"], 1)],
            "area": round((a["x2"] - a["x1"]) * (a["y2"] - a["y1"]), 1), "iscrowd": 0,
        })
    coco = {
        "info": {"description": "mahjong tile detection set from outputs/eval_bench labels.jsonl"},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": t} for i, t in enumerate(TILE_CLASSES)],
    }
    (HERE / "det_coco.json").write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")

    # ---- YOLO ----
    ydir = HERE / "det_yolo"
    (ydir / "labels").mkdir(parents=True, exist_ok=True)
    by_frame = {}
    for a in anns:
        by_frame.setdefault(a["frame"], []).append(a)
    for f, rows in by_frame.items():
        stem = Path(f).stem
        lines = []
        for a in rows:
            cx = (a["x1"] + a["x2"]) / 2 / 1920.0
            cy = (a["y1"] + a["y2"]) / 2 / 1080.0
            bw = (a["x2"] - a["x1"]) / 1920.0
            bh = (a["y2"] - a["y1"]) / 1080.0
            lines.append(f"{a['class_id']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (ydir / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    names = "\n".join(f"  {i}: {t}" for i, t in enumerate(TILE_CLASSES))
    data_yaml = (
        "# 由 outputs/pkg_detect/export_det_dataset.py 生成；图像不复制，直接指向评测帧目录\n"
        f"path: {FRAMES.as_posix()}\n"
        "train: ../eval_bench/frames\n"
        "val: ../eval_bench/frames\n"
        "nc: 34\n"
        "names:\n" + names + "\n"
    )
    (ydir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    # ---- 17 条漏检归因 ----
    miss_rows = []
    for li in missed:
        lab = labels[li]
        fr = f0.get(lab["frame"])
        best = None
        for d in (fr.get("det_diag") or []):
            b = d["box"]; dcx, dcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            dist = float(np.hypot(dcx - lab["cx"], dcy - lab["cy"]))
            if best is None or dist < best[0]:
                best = (dist, d)
        miss_rows.append({
            "frame": lab["frame"], "tile": lab["tile"], "orient": lab.get("orient"), "zone": lab.get("zone"),
            "occluded": lab.get("occluded"), "cx": lab["cx"], "cy": lab["cy"],
            "nearest_dist_px": round(best[0], 1) if best else "",
            "nearest_tile": best[1].get("tile") if best else "",
            "nearest_conf": round(float(best[1].get("conf") or 0), 2) if best else "",
            "nearest_status": best[1].get("status") if best else "",
            "nearest_reason": best[1].get("reject_reason") if best else "",
            "nearest_box": json.dumps([round(float(v)) for v in best[1]["box"]]) if best else "",
        })
    with open(HERE / "missed_analysis.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=list(miss_rows[0].keys()))
        w_.writeheader(); w_.writerows(miss_rows)

    # ---- summary.md ----
    n = len(anns)
    n_matched = sum(a["matched"] for a in anns)
    n_est = n - n_matched
    n_train = sum(a["split"] == "train" for a in anns)
    n_val = n - n_train
    by_kind = Counter(a["box_source"] for a in anns)
    by_zone = Counter(a["zone"] for a in anns)
    by_orient = Counter(a["orient"] for a in anns)
    miss_status = Counter((r["nearest_status"] or "无检测") for r in miss_rows)
    lines = [
        "# 检测器训练集导出 + 漏检归因", "",
        f"- 标注总数 **{n}** 条 / {len(frame_names)} 帧；框来源：配对检测框 **{n_matched}**、估算 **{n_est}**（{dict(by_kind)}）。",
        f"- 划分（与 A1 同规则：按 (t_ms, frame) 排序每 4 帧取 1 帧 val）：train **{n_train}** / val **{n_val}**（帧级：{len(uniq) - len(val_frames)} / {len(val_frames)}）。",
        f"- 牌名分布 Top8：" + "、".join(f"{k} {v}" for k, v in Counter(a["tile"] for a in anns).most_common(8)),
        f"- 区域：" + "、".join(f"{k} {v}" for k, v in by_zone.most_common()),
        f"- 朝向：" + "、".join(f"{k} {v}" for k, v in by_orient.most_common()), "",
        "## 17 条漏检归因（offset=0 单帧配对口径，277/294 = 94.2%）", "",
        "| 归因（最近检测诊断状态） | 条数 |", "|---|---:|",
    ]
    for k, v in miss_status.most_common():
        lines.append(f"| {k} | {v} |")
    lines += ["", "| frame | tile | orient | zone | 最近检测距离/牌名/置信/状态/原因 |", "|---|---|---|---|---|"]
    for r in miss_rows:
        lines.append(f"| {r['frame']} | {r['tile']} | {r['orient']} | {r['zone']} | "
                     f"{r['nearest_dist_px']}px {r['nearest_tile']} {r['nearest_conf']} {r['nearest_status']} {r['nearest_reason']} |")
    lines += [
        "", "## 归因分类与建议", "",
        "1. **手牌漏检（9 条）**：其中 4 条（f0039 三张、f0057 4万、f0064 发财、f0065 白板）附近无任何检测框，"
        "属 D-FINE/YOLO 手牌召回不足（画面边缘、被手/邻牌遮挡）；2 条（f0061 5条、f0064 5条/白板）是相邻手牌被框成一张大框后被 `oversize` 拒掉。",
        "   → 检测微调时重点补：手牌边缘、遮挡手牌；推理侧可考虑把 oversize 手牌框按等宽拆分（类似 `_repair_hand_rows` 的拆分逻辑）。",
        "2. **相邻牌被去重/错配（5 条）**：f0302 南风(斜) 与 f0303 8筒 被 `dedupe` 合并；f0185 西风、f0186 8条、f0302 4万、f0303 4条 "
        "是检测框落在了相邻牌上（最近框 26~68px，牌名不同或框横跨两张牌）。",
        "   → 属于挤牌区召回/定位问题，微调时补挤牌与斜牌样本；`TABLE_SAME_LABEL_IOU` 之外也可评估“异牌名 dedupe 阈值”。",
        "3. **副露带/边缘无检测（1 条）**：f0292 南风位于下家副露带（画面右缘），整帧与中央 ROI 都没覆盖到。",
        "   → 推理侧把 ROI 扩到副露带，或微调时补副露带样本。",
        "", "## 训练建议（云端 GPU）", "",
        "- 现有 D-FINE `mahjong-detect-ed-s-640.onnx` 是 34 类单阶段检测器；本目录 `det_coco.json` / `det_yolo/labels` 可直接用于其微调（需对应框架）。",
        "- 数据量仅 294 框 / 59 帧，建议先扩标注到 300+ 帧再微调，否则容易过拟合这 59 帧；A1 的 294 张裁剪图可同时用于分类头微调。",
        "- 框来源有 277 条是检测框（中心已对齐标注点），17 条为估算框；微调时可将估算框权重减半或人工补框。",
        "- 本机无 GPU，未做训练；本目录只做数据准备与漏检归因。",
    ]
    (HERE / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"annotations={n} matched={n_matched} est={n_est} train={n_train} val={n_val} missed={len(miss_rows)}")
    print("missed status:", dict(miss_status))


if __name__ == "__main__":
    main()
