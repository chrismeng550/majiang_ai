# -*- coding: utf-8 -*-
"""Step 4 第一阶段：检测漏检只读诊断（不改核心代码、不跑 1x 动态基准）。

对 labels_v3 的 94 帧：
  - engine._detect(frame) 取类别无关原始检测框（tile/conf/box）
  - engine.analyze_frame(frame, rules, fast=False) 取最终 table/hand 行
  - 自实现贪心一对一匹配（无 scipy）：按中心距离升序，双方未占用且 d<=阈值才配对
  - 主口径 45px，另报 30/60px；GT 无 pts，不计算旋转 IoU（不编造数字）

输出（均在 outputs/pkg_step4/）：
  detection_recall_by_stratum.csv / detection_failure_types.csv /
  detection_match_detail.jsonl / report_detection_miss.md
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from mahjong.vision_auto import TABLE_ROI, get_vision_engine  # noqa: E402
from mahjong.glasses import load_ruleset_config  # noqa: E402

LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
FRAMES = ROOT / "outputs" / "eval_bench" / "frames"
THRESHOLDS = (30.0, 45.0, 60.0)
PRIMARY = 45.0
MELD_ZONES = ("上家副露带", "我副露带", "下家副露带")


def center(box) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def area(box) -> float:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return max(1.0, x2 - x1) * max(1.0, y2 - y1)


def greedy_match(gts: list[dict], dets: list[dict], px: float) -> dict[int, tuple[int, float]]:
    """类别无关一对一贪心：所有 (GT, det) 按中心距离升序，双方未占用且 d<=px 才配对。

    并列处理：距离完全相等时按 (gt 索引, det 索引) 升序稳定排序，保证可复算。
    """
    dc = [center(d["box"]) for d in dets]
    cand = []
    for gi, g in enumerate(gts):
        gc = (float(g["cx"]), float(g["cy"]))
        for di, c in enumerate(dc):
            d = math.hypot(gc[0] - c[0], gc[1] - c[1])
            if d <= px:
                cand.append((d, gi, di))
    cand.sort(key=lambda x: (x[0], x[1], x[2]))
    used_g, used_d, out = set(), set(), {}
    for d, gi, di in cand:
        if gi in used_g or di in used_d:
            continue
        used_g.add(gi)
        used_d.add(di)
        out[gi] = (di, d)
    return out


def load_gt() -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = defaultdict(list)
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by[str(r["frame"])].append(r)
    return dict(by)


def read_img(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def desk_gray(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = TABLE_ROI
    crop = img[int(h * y1):int(h * y2), int(w * x1):int(w * x2)]
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (320, 180))


def main() -> None:
    t0 = time.monotonic()
    gt_by_frame = load_gt()
    # 按文件名内毫秒排序（稳定、与 t_ms 一致）
    frames = sorted(gt_by_frame, key=lambda f: int(gt_by_frame[f][0]["t_ms"]))
    print("frames", len(frames), "gt", sum(len(v) for v in gt_by_frame.values()), flush=True)

    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪: {eng.load_error}")
    rules = load_ruleset_config("hainan_mahjong")

    records: list[dict] = []
    prev_gray = None
    frame_median_area: dict[str, float] = {}
    for fi, fname in enumerate(frames):
        img = read_img(FRAMES / fname)
        if img is None:
            raise RuntimeError(f"无法读取帧 {fname}")
        dets = eng._detect(img)
        res = eng.analyze_frame(img, rules, fast=False)
        finals = list(res.get("table") or []) + list(res.get("hand") or [])
        gts = gt_by_frame[fname]
        fc = [center(d["box"]) for d in dets]
        areas = [area(d["box"]) for d in dets]
        med_area = statistics.median(areas) if areas else 0.0
        frame_median_area[fname] = med_area
        gray = desk_gray(img)
        desk_diff = (float(np.mean(cv2.absdiff(prev_gray, gray))) if prev_gray is not None else None)
        prev_gray = gray

        matches = {px: greedy_match(gts, dets, px) for px in THRESHOLDS}
        for gi, g in enumerate(gts):
            gc = (float(g["cx"]), float(g["cy"]))
            near = []
            for di, (c, d) in enumerate(zip(fc, dets)):
                dist = math.hypot(gc[0] - c[0], gc[1] - c[1])
                if dist <= PRIMARY * 1.5:
                    near.append({"idx": di, "dist": round(dist, 1), "tile": d["tile"],
                                 "conf": round(d["conf"], 3), "box": [round(v, 1) for v in d["box"]]})
            near.sort(key=lambda x: x["dist"])
            # 空间覆盖：GT 中心落在检测框内
            covering = [di for di, d in enumerate(dets)
                        if d["box"][0] <= gc[0] <= d["box"][2] and d["box"][1] <= gc[1] <= d["box"][3]]
            # 同框覆盖多个 GT（合并框）
            merged = False
            for di in covering:
                n = sum(1 for other in gts
                        if dets[di]["box"][0] <= float(other["cx"]) <= dets[di]["box"][2]
                        and dets[di]["box"][1] <= float(other["cy"]) <= dets[di]["box"][3])
                if n >= 2:
                    merged = True
                    break
            # 最终牌名：final 行中心 45px 最近邻
            final_hit = None
            best_d = PRIMARY
            for r in finals:
                c = center(r["box"])
                d = math.hypot(gc[0] - c[0], gc[1] - c[1])
                if d <= best_d:
                    best_d, final_hit = d, r
            m45 = matches[PRIMARY].get(gi)
            matched_det = dets[m45[0]] if m45 else None
            offset = m45[1] if m45 else None
            crop_wrong = bool(matched_det and (
                offset > 25.0 or area(matched_det["box"]) < 0.5 * med_area
                or area(matched_det["box"]) > 2.0 * med_area))
            if m45 is None:
                failure = "no_detection"
            elif merged:
                failure = "merged_box"
            elif len(covering) >= 2:
                failure = "duplicate_det"
            elif final_hit is None or str(final_hit.get("tile") or "") != str(g["tile"]):
                failure = "detected_cls_wrong"
            else:
                failure = "detected_ok"
            records.append({
                "frame": fname, "t_ms": int(g["t_ms"]), "tile": str(g["tile"]),
                "cx": float(g["cx"]), "cy": float(g["cy"]),
                "zone": str(g.get("zone") or ""), "orient": str(g.get("orient") or ""),
                "occluded": str(g.get("occluded") or ""),
                "desk_diff": None if desk_diff is None else round(desk_diff, 2),
                "frame_median_area": round(med_area, 1),
                "matched_30": gi in matches[30.0], "matched_45": gi in matches[45.0],
                "matched_60": gi in matches[60.0],
                "offset45": None if offset is None else round(offset, 1),
                "det_tile": matched_det["tile"] if matched_det else None,
                "det_conf": round(matched_det["conf"], 3) if matched_det else None,
                "det_area": round(area(matched_det["box"]), 1) if matched_det else None,
                "final_tile": str(final_hit.get("tile") or "") if final_hit else None,
                "final_source": "table" if (final_hit and final_hit in (res.get("table") or [])) else "hand",
                "failure": failure, "crop_wrong": crop_wrong,
                "covering_n": len(covering), "near_dets": near[:6],
            })
        if (fi + 1) % 20 == 0:
            print("  done", fi + 1, "/", len(frames), "%.1fs" % (time.monotonic() - t0), flush=True)

    # ---- 尺寸/运动代理分桶 ----
    areas_all = sorted(r["det_area"] for r in records if r["det_area"] is not None)
    if areas_all:
        q1, q2 = areas_all[len(areas_all) // 3], areas_all[2 * len(areas_all) // 3]
    else:
        q1 = q2 = 0.0
    diffs = sorted(r["desk_diff"] for r in records if r["desk_diff"] is not None)
    diff_med = diffs[len(diffs) // 2] if diffs else 0.0
    for r in records:
        a = r["det_area"] if r["det_area"] is not None else r["frame_median_area"]
        r["size_proxy"] = "小" if a <= q1 else ("大" if a >= q2 else "中")
        r["motion_proxy"] = ("未知" if r["desk_diff"] is None else
                             ("运动" if r["desk_diff"] >= diff_med else "静态"))

    # ---- CSV 1：分层召回 ----
    def strata(r: dict) -> list[tuple[str, str]]:
        out = [("总体", "全部"), ("区域", r["zone"]), ("旋转", r["orient"]),
               ("遮挡", r["occluded"]), ("牌面类别", r["tile"]),
               ("尺寸代理", r["size_proxy"]), ("运动代理", r["motion_proxy"])]
        if r["zone"] in MELD_ZONES:
            out.append(("区域", "副露带合计"))
        return out

    by_stratum: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        for k in strata(r):
            by_stratum[k].append(r)
    with (HERE / "detection_recall_by_stratum.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["stratum_type", "stratum", "total", "matched_30", "recall_30",
                    "matched_45", "recall_45", "matched_60", "recall_60"])
        for (st, val), rs in sorted(by_stratum.items()):
            n = len(rs)
            cells = [n]
            for px in THRESHOLDS:
                k = f"matched_{int(px)}"
                m = sum(1 for r in rs if r[k])
                cells += [m, round(m / n, 4) if n else ""]
            w.writerow([st, val] + cells)

    # ---- CSV 2：逐 GT 失败类型（互斥） ----
    cols = ["frame", "t_ms", "tile", "zone", "orient", "occluded", "cx", "cy",
            "desk_diff", "size_proxy", "motion_proxy", "failure", "crop_wrong",
            "matched_30", "matched_45", "matched_60", "offset45", "det_tile",
            "det_conf", "det_area", "final_tile", "final_source", "covering_n"]
    with (HERE / "detection_failure_types.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)

    # ---- JSONL：逐 GT 明细（可复算） ----
    with (HERE / "detection_match_detail.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 报告 ----
    L: list[str] = []
    A = L.append
    A("# Step 4 第一阶段：检测漏检诊断（只读）\n")
    A(f"> 94 帧 / {len(records)} 条 GT；`engine._detect` 原始框 + `engine.analyze_frame(fast=False)` 最终行；")
    A("零核心代码改动、未跑 1x 动态基准。\n")
    A("## 口径\n")
    A("- **匹配**：无 scipy，自实现贪心一对一——所有 (GT, det) 按中心距离升序，双方未占用且 `d<=阈值` 才配对；")
    A("  距离相等时按 (GT 序号, det 序号) 升序稳定排序。主口径 45px，另报 30/60px。")
    A("- **限制**：`labels_v3.pts` 全为 null，GT 无框宽高/四角点，**不计算旋转 IoU**（不编造数字）。")
    A("- **尺寸代理**：GT 无框尺寸，用该 GT 匹配到的检测框面积；未匹配用同帧检测框面积中位数；")
    A(f"  按全样本面积三分位分小/中/大（阈值 {q1:.0f} / {q2:.0f} px²）。")
    A(f"- **运动代理**：当前帧与前一标注帧桌面 ROI（TABLE_ROI={TABLE_ROI}）缩略灰度平均绝对差；")
    A(f"  差 >= 全样本中位数 {diff_med:.2f} 记“运动”，否则“静态”；首帧记“未知”。")
    A("- **crop_wrong**（独立统计，不参与互斥）：匹配框中心偏移 >25px，或框面积 <0.5×/>2× 同帧检测框面积中位数。")
    A("- **失败类型互斥优先级**：`no_detection`（45px 内无原始框）> `merged_box`（该 GT 中心与另一 GT 落在同一检测框内）")
    A("  > `duplicate_det`（GT 中心被 >=2 个检测框覆盖）> `detected_cls_wrong`（配对到框但最终牌名错）> `detected_ok`。\n")

    A("## 总体召回\n")
    A("| 阈值 | 匹配数 | 召回 |")
    A("|---:|---:|---:|")
    for px in THRESHOLDS:
        m = sum(1 for r in records if r[f"matched_{int(px)}"])
        A(f"| {px:g}px | {m}/{len(records)} | {m/len(records):.4f} |")
    A("")

    A("## 分层召回（45px 主口径，按召回升序）\n")
    for st in ("总体", "区域", "旋转", "遮挡", "牌面类别", "尺寸代理", "运动代理"):
        rows = [(k[1], v) for k, v in by_stratum.items() if k[0] == st]
        rows.sort(key=lambda x: sum(1 for r in x[1] if r["matched_45"]) / len(x[1]))
        A(f"### {st}\n")
        A("| 分层 | 总数 | 匹配 | 召回 |")
        A("|---|---:|---:|---:|")
        for val, rs in rows[:12] if st == "牌面类别" else rows:
            m = sum(1 for r in rs if r["matched_45"])
            A(f"| {val} | {len(rs)} | {m} | {m/len(rs):.4f} |")
        if st == "牌面类别" and len(rows) > 12:
            A(f"| （其余 {len(rows)-12} 类见 CSV） | | | |")
        A("")

    A("## 互斥失败类型\n")
    fc = Counter(r["failure"] for r in records)
    A("| 类型 | 条数 | 占比 |")
    A("|---|---:|---:|")
    for k, v in fc.most_common():
        A(f"| {k} | {v} | {v/len(records):.4f} |")
    A(f"\n独立统计 `crop_wrong`：{sum(1 for r in records if r['crop_wrong'])}/{len(records)}。\n")

    A("## Top 漏检类别 / 区域 / 旋转\n")
    for st in ("牌面类别", "区域", "旋转"):
        rows = [(k[1], v) for k, v in by_stratum.items() if k[0] == st]
        worst = sorted(rows, key=lambda x: sum(1 for r in x[1] if r["matched_45"]) / len(x[1]))[:5]
        A(f"- {st}：" + "; ".join(
            f"{v} {sum(1 for r in rs if r['matched_45'])}/{len(rs)}" for v, rs in worst))
    A("")

    A("## 对第二阶段实验的建议\n")
    miss = [r for r in records if r["failure"] == "no_detection"]
    A(f"1. `no_detection` {len(miss)} 条为主要漏检：按区域看 " +
      "; ".join(f"{k}={v}" for k, v in Counter(r["zone"] for r in miss).most_common()) + "。")
    A("2. 旋转/遮挡分层若召回明显偏低，优先做裁剪放大或旋转增强；但 GT 无 pts，不能据此算真旋转 IoU。")
    A(f"3. `merged_box` {fc.get('merged_box',0)} 条说明密集牌堆一张检测框覆盖多 GT，" +
       "应评估更高输入分辨率或小框切分（模型 ONNX 输入固定 640，需重导出）。")
    A(f"4. `detected_cls_wrong` {fc.get('detected_cls_wrong',0)} 条是检测对、最终牌名错，属分类/裁剪环节，不应误算检测漏检。")
    A("")
    A("## 可复算文件\n")
    A("- `detection_recall_by_stratum.csv`：各阈值分层召回；`detection_failure_types.csv`：逐 GT 互斥失败类型；")
    A("- `detection_match_detail.jsonl`：逐 GT 明细（含 60px 内候选框、偏移、最终牌名）。\n")

    out = HERE / "report_detection_miss.md"
    out.write_text("\n".join(L), encoding="utf-8")
    # 自检
    assert len(records) == sum(len(v) for v in gt_by_frame.values())
    assert sum(fc.values()) == len(records)
    assert sum(1 for r in records if r["matched_45"]) == sum(1 for r in records if r["failure"] != "no_detection")
    print("wrote", out, "records", len(records), "elapsed %.1fs" % (time.monotonic() - t0))


if __name__ == "__main__":
    main()
