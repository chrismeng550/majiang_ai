# -*- coding: utf-8 -*-
"""A1：西风/南风错例样本集（只读共享数据，只写本目录）。

用法（仓库根目录）：.venv/Scripts/python.exe -X utf8 outputs/pkg_west_south/build_west_south.py

收录两类 case（去重）：
  (a) 真值 tile ∈ {西风, 南风} 的全部标注（含漏检）；
  (b) 配对预测 tile_pred ∈ {西风, 南风} 但真值不是它的错例。
配对口径：score.py::match_labels_preds（同帧 45px 最近邻）。
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / "outputs" / "eval_bench"
LABELS = EVAL / "labels.jsonl"
DUMP = EVAL / "dump" / "labeled.jsonl"
META = EVAL / "dump" / "labeled.meta.json"
FRAMES = EVAL / "frames"
CROPS = HERE / "crops"
sys.path.insert(0, str(EVAL))
import score as score_mod  # noqa: E402

try:
    import cv2
except Exception:
    cv2 = None

TARGETS = {"西风", "南风"}


def load_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def imread_unicode(path):
    """中文路径安全读取。"""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(path))
    return bool(ok)


def safe_name(s):
    return re.sub(r'[\\/:*?"<>|]', "_", str(s))


def cls_tiles():
    return json.loads(META.read_text(encoding="utf-8"))["cls_tiles"]


def build_preds(frames):
    """preds: table+hand 行，tile_pred=行 tile，cx/cy=box 中心，method=table/hand。"""
    preds, source = [], []
    for fr in frames:
        f = str(fr["frame"])
        for kind in ("table", "hand"):
            for r in fr.get(kind, []):
                box = r.get("box") or [0, 0, 0, 0]
                preds.append({
                    "frame": f,
                    "tile_pred": str(r.get("tile") or ""),
                    "cx": (box[0] + box[2]) / 2,
                    "cy": (box[1] + box[3]) / 2,
                })
                source.append((kind, r))
    return preds, source


def main():
    labels = load_jsonl(LABELS)
    frames = load_jsonl(DUMP)
    tiles = cls_tiles()
    preds, pred_source = build_preds(frames)
    matched, missed, false_pos = score_mod.match_labels_preds(labels, preds)
    pred_by_label = {li: pj for li, pj, _ in matched}
    # 按 (frame, cx, cy) 找到 pred 对应的原始行（用于 det/cls/rot_probs/box）
    pred_meta = {}
    for pj, (kind, row) in enumerate(pred_source):
        pred_meta[pj] = (kind, row)

    # 同帧同类框中位宽高（漏检估算用）
    median_wh = {}
    for fr in frames:
        f = str(fr["frame"])
        for kind in ("table", "hand"):
            wh = [((r["box"][2] - r["box"][0]), (r["box"][3] - r["box"][1]))
                  for r in fr.get(kind, []) if r.get("box")]
            median_wh[(f, kind)] = (
                statistics.median([w for w, _ in wh]) if wh else None,
                statistics.median([h for _, h in wh]) if wh else None,
            )

    CROPS.mkdir(parents=True, exist_ok=True)
    cases = []
    seen = set()
    crop_fail = []

    for li, lab in enumerate(labels):
        truth = str(lab.get("tile") or "")
        pj = pred_by_label.get(li)
        pred_tile = str(preds[pj]["tile_pred"]) if pj is not None else ""
        is_a = truth in TARGETS
        is_b = (pj is not None and pred_tile in TARGETS and pred_tile != truth)
        if not (is_a or is_b):
            continue
        key = (str(lab["frame"]), lab["cx"], lab["cy"], truth)
        if key in seen:
            continue
        seen.add(key)

        kind, row = pred_meta.get(pj, (None, None)) if pj is not None else (None, None)
        row = row or {}
        # 真值是否在 class_top3 / 四方向 argmax / votes（仅 table 行有）
        truth_in_top3 = ""
        dir_tiles, dir_confs = [""] * 4, [""] * 4
        truth_votes = ""
        if kind == "table":
            top3 = [str(x.get("tile")) for x in (row.get("class_top3") or [])]
            truth_in_top3 = str(truth in top3)
            rp = np.asarray(row.get("rot_probs") or [], dtype=float)
            if rp.shape == (4, 34):
                for d in range(4):
                    idx = int(np.argmax(rp[d]))
                    dir_tiles[d] = tiles[idx] if idx < len(tiles) else ""
                    dir_confs[d] = round(float(rp[d][idx]), 4)
                truth_votes = str(sum(1 for t in dir_tiles if t == truth))

        box = row.get("box") or []
        crop_src = ""
        if box and len(box) == 4:
            bx = [float(v) for v in box]
            crop_src = "pred_box"
        else:
            # 漏检：标注中心 + 同帧同类框中位宽高
            # 同类判断：真值是手牌区? 用 zone 粗判（含“手牌”→hand，否则 table）
            gkind = "hand" if "手牌" in str(lab.get("zone") or "") else "table"
            mw, mh = median_wh.get((str(lab["frame"]), gkind), (None, None))
            if mw is None:  # 兜底用 table 中位
                mw, mh = median_wh.get((str(lab["frame"]), "table"), (110.0, 50.0))
            mw = mw if mw else 110.0
            mh = mh if mh else 50.0
            bx = [float(lab["cx"]) - mw / 2, float(lab["cy"]) - mh / 2,
                  float(lab["cx"]) + mw / 2, float(lab["cy"]) + mh / 2]
            crop_src = f"label_center+same_frame_{gkind}_median_size"

        box_w = round(bx[2] - bx[0], 1)
        box_h = round(bx[3] - bx[1], 1)
        aspect = round(box_w / box_h, 3) if box_h else ""

        # 裁图放大 3 倍
        idx = sum(1 for c in cases if c["frame"] == str(lab["frame"])) + 1
        fname = (f"{safe_name(lab['frame'])}__true-{safe_name(truth)}"
                 f"__pred-{safe_name(pred_tile or 'miss')}__{safe_name(lab.get('orient') or '')}__{idx}.png")
        crop_file = ""
        img = imread_unicode(FRAMES / str(lab["frame"]))
        if img is not None:
            x1, y1, x2, y2 = (int(max(0, v)) for v in bx)
            h, w = img.shape[:2]
            x2, y2 = min(x2, w), min(y2, h)
            if x2 > x1 and y2 > y1:
                crop = img[y1:y2, x1:x2]
                crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                if imwrite_unicode(CROPS / fname, crop):
                    crop_file = fname
        if not crop_file:
            crop_fail.append((fname, lab["frame"]))

        cases.append({
            "frame": str(lab["frame"]), "t_ms": lab.get("t_ms"), "label_tile": truth,
            "orient": lab.get("orient"), "occluded": lab.get("occluded"), "zone": lab.get("zone"),
            "cx": lab["cx"], "cy": lab["cy"],
            "matched": str(pj is not None), "missed": str(li in missed),
            "pred_tile": pred_tile, "pred_conf": row.get("conf", ""),
            "det_tile": row.get("det_tile", ""), "det_conf": row.get("det_conf", ""),
            "cls_tile": row.get("cls_tile", ""), "cls_conf": row.get("cls_conf", ""),
            "truth_in_top3": truth_in_top3,
            "dir0_tile": dir_tiles[0], "dir0_conf": dir_confs[0],
            "dir1_tile": dir_tiles[1], "dir1_conf": dir_confs[1],
            "dir2_tile": dir_tiles[2], "dir2_conf": dir_confs[2],
            "dir3_tile": dir_tiles[3], "dir3_conf": dir_confs[3],
            "truth_votes": truth_votes,
            "box_w": box_w, "box_h": box_h, "box_aspect": aspect,
            "crop_file": crop_file, "crop_src": crop_src,
        })

    cols = ["frame", "t_ms", "label_tile", "orient", "occluded", "zone", "cx", "cy",
            "matched", "missed", "pred_tile", "pred_conf", "det_tile", "det_conf",
            "cls_tile", "cls_conf", "truth_in_top3",
            "dir0_tile", "dir0_conf", "dir1_tile", "dir1_conf",
            "dir2_tile", "dir2_conf", "dir3_tile", "dir3_conf", "truth_votes",
            "box_w", "box_h", "box_aspect", "crop_file", "crop_src"]
    with open(HERE / "west_south_cases.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(cases)

    # 汇总
    truth_xf = [c for c in cases if c["label_tile"] == "西风"]
    pred_nan_as_xf = [c for c in truth_xf if c["pred_tile"] == "南风"]
    pred_nan_as_bk = [c for c in truth_xf if c["pred_tile"] == "北风"]
    pred_nan_miss = [c for c in truth_xf if c["missed"] == "True"]
    pred_nan_other = [c for c in truth_xf if c["pred_tile"] not in ("南风", "北风", "")]
    pred_nan_cases = [c for c in cases if c["pred_tile"] == "南风" and c["label_tile"] != "南风"]
    from collections import Counter
    pred_nan_truth_dist = Counter(c["label_tile"] for c in pred_nan_cases)

    # 四方向命中真值（西风）比例：仅 table 行 truth_votes 非空
    xf_dir = [c for c in truth_xf if c["truth_votes"] != ""]
    xf_dir_hit = [c for c in xf_dir if int(c["truth_votes"]) > 0]
    dir_hit_by_orient = {}
    for o in ("正", "横", "斜", "倒"):
        sub = [c for c in xf_dir if c["orient"] == o]
        hit = [c for c in sub if int(c["truth_votes"]) > 0]
        dir_hit_by_orient[o] = (len(hit), len(sub))

    lines = [
        "# A1 西风/南风错例样本集", "",
        "数据来源：`outputs/eval_bench/labels.jsonl`、`outputs/eval_bench/dump/labeled.jsonl`、"
        "`outputs/eval_bench/dump/labeled.meta.json`、`outputs/eval_bench/frames/`；"
        "配对用 `outputs/eval_bench/score.py::match_labels_preds`（45px 最近邻）。", "",
        f"- `west_south_cases.csv` 共 **{len(cases)}** 行（两类 case 去重后）；"
        f"`crops/` 保存成功 **{len(cases) - len(crop_fail)}** 张，失败 **{len(crop_fail)}** 张。", "",
        "## 真值西风（以 labels 为准）", "",
        f"- 真值西风标注总数：**{len(truth_xf)}**（来源 west_south_cases.csv 中 label_tile=西风）。",
        f"- 被认成南风：**{len(pred_nan_as_xf)}**；被认成北风：**{len(pred_nan_as_bk)}**；"
        f"漏检：**{len(pred_nan_miss)}**；其他牌名：**{len(pred_nan_other)}**。", "",
        "## 预测为南风的 case 里真值分布", "",
        f"- 共 {len(pred_nan_cases)} 条（预测=南风且真值≠南风）："
        + "、".join(f"{k} {v}" for k, v in pred_nan_truth_dist.most_common()) + "。", "",
        "## 四方向至少一个方向 argmax 命中真值（西风）", "",
        f"- 整体：**{len(xf_dir_hit)}/{len(xf_dir)}** = "
        f"{100*len(xf_dir_hit)/len(xf_dir):.1f}%（仅 table 行有 rot_probs，来源 truth_votes 列）。",
        f"- 分层：" + "、".join(f"{o} {h}/{n}" for o, (h, n) in dir_hit_by_orient.items()) + "。", "",
        "## 漏检与裁图", "",
        f"- 真值西风漏检：**{len(pred_nan_miss)}**；裁图失败：" + (str(crop_fail) if crop_fail else "无") + "。",
        "",
    ]
    (HERE / "west_south_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"cases={len(cases)} crops_ok={len(cases)-len(crop_fail)} crops_fail={len(crop_fail)}")
    print(f"真值西风={len(truth_xf)} 认成南风={len(pred_nan_as_xf)} 北风={len(pred_nan_as_bk)} 漏检={len(pred_nan_miss)} 其他={len(pred_nan_other)}")
    print(f"四方向命中西风={len(xf_dir_hit)}/{len(xf_dir)} 分层={dir_hit_by_orient}")
    if crop_fail:
        print("裁图失败:", crop_fail)


if __name__ == "__main__":
    main()
