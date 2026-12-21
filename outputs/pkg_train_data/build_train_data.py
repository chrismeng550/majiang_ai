# -*- coding: utf-8 -*-
"""A1 分类器微调裁剪集（只读共享数据，只写本目录）。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_train_data/build_train_data.py

每条标注：在 recovery dump 的 offset=0 帧里按 45px 最近邻找 table/hand 框；
找不到用标注中心 + 同帧同类框中位宽高估算。裁 box 外扩 8%，等比放大到 224×224（补边）。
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
DUMP = EVAL / "dump" / "labeled_recovery_off-500_-250_0_250_500.jsonl"
FRAMES = EVAL / "frames"
CROPS = HERE / "crops"
sys.path.insert(0, str(EVAL))
import score as score_mod  # noqa: E402

try:
    import cv2
except Exception:
    cv2 = None


def load_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def imread_u(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(p))
    return bool(ok)


def safe(s):
    return re.sub(r'[\\/:*?"<>|]', "_", str(s))


def crop_224(img, box, pad=0.08, size=224):
    """box 外扩 8% → 等比缩放到 ≤224 → 居中补边到 224×224。"""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    mx, my = bw * pad, bh * pad
    x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    x2, y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = img[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    scale = min(size / cw, size / ch)
    nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((size, size, 3), 128, dtype=np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = crop
    return canvas


def main():
    labels = load_jsonl(LABELS)
    all_frames = load_jsonl(DUMP)
    frames = [f for f in all_frames if (f.get("offset_ms") == 0 or f.get("offset_ms") == "0")]
    print(f"labels={len(labels)} offset0_frames={len(frames)}")

    # preds: table+hand 行，记录来源行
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
    missed_set = set(missed)

    # 同帧同类框中位宽高
    med = {}
    for fr in frames:
        f = str(fr["frame"])
        for kind in ("table", "hand"):
            wh = [(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1])
                  for r in fr.get(kind, []) if r.get("box")]
            med[(f, kind)] = (statistics.median([w for w, _ in wh]) if wh else None,
                              statistics.median([h for _, h in wh]) if wh else None)

    # split: 按 frame 的 t_ms 排序，每 4 帧取 1 帧 val
    # 按 (t_ms, frame) 排序：相同 t_ms 的帧也要有稳定顺序，否则 val 分配跨进程漂移
    uniq = sorted({(str(fr["frame"]), fr.get("t_ms", 0)) for fr in frames}, key=lambda x: (x[1], x[0]))
    val_frames = {f for i, (f, _) in enumerate(uniq) if i % 4 == 0}

    CROPS.mkdir(parents=True, exist_ok=True)
    rows = []
    fails = []
    for li, lab in enumerate(labels):
        f = str(lab["frame"])
        pj = pred_by_label.get(li)
        kind, row = meta[pj] if pj is not None else (None, None)
        row = row or {}
        if row.get("box") and len(row["box"]) == 4:
            box = [float(v) for v in row["box"]]
            source = kind
        else:
            gkind = "hand" if "手牌" in str(lab.get("zone") or "") else "table"
            mw, mh = med.get((f, gkind), (None, None))
            if mw is None:
                mw, mh = med.get((f, "table"), (110.0, 50.0))
            mw, mh = mw or 110.0, mh or 50.0
            box = [float(lab["cx"]) - mw / 2, float(lab["cy"]) - mh / 2,
                   float(lab["cx"]) + mw / 2, float(lab["cy"]) + mh / 2]
            source = "est"

        tile = str(lab.get("tile") or "")
        orient = str(lab.get("orient") or "")
        zone = str(lab.get("zone") or "")
        fname_idx = sum(1 for r in rows if r["frame"] == f) + 1
        fname = f"{safe(Path(f).stem)}{safe(tile)}{safe(orient)}{safe(zone)}{fname_idx}.png"
        img = imread_u(FRAMES / f)
        out = crop_224(img, box) if img is not None else None
        crop_path = ""
        if out is not None and imwrite_u(CROPS / fname, out):
            crop_path = f"crops/{fname}"
        else:
            fails.append((f, tile, fname))
        pred_tile = str(row.get("tile") or "") if pj is not None else ""
        rows.append({
            "crop_path": crop_path, "frame": f, "t_ms": lab.get("t_ms"),
            "tile": tile, "orient": orient, "occluded": lab.get("occluded"), "zone": zone,
            "cx": lab["cx"], "cy": lab["cy"], "matched": "1" if pj is not None else "0",
            "source": source, "pred_tile": pred_tile,
            "det_tile": row.get("det_tile", ""), "det_conf": row.get("det_conf", ""),
            "cls_tile": row.get("cls_tile", ""), "cls_conf": row.get("cls_conf", ""),
            "is_error": "1" if (pj is not None and pred_tile != tile) else "0",
            "split": "val" if f in val_frames else "train",
        })

    cols = ["crop_path", "frame", "t_ms", "tile", "orient", "occluded", "zone", "cx", "cy",
            "matched", "source", "pred_tile", "det_tile", "det_conf", "cls_tile", "cls_conf",
            "is_error", "split"]
    with open(HERE / "manifest.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    n_err = sum(1 for r in rows if r["is_error"] == "1")
    n_val = sum(1 for r in rows if r["split"] == "val")
    n_train = sum(1 for r in rows if r["split"] == "train")
    lines = [
        "# A1 分类器微调裁剪集", "",
        f"- 总条数（manifest.csv）：**{len(rows)}**；crops 成功 **{len(rows)-len(fails)}**，失败 **{len(fails)}**。",
        f"- is_error=1：**{n_err}** 条；split：train **{n_train}** / val **{n_val}**。",
        f"- 配对成功 {sum(1 for r in rows if r['matched']=='1')} / 估算 {sum(1 for r in rows if r['source']=='est')}。", "",
        "## 按 tile Top10", "",
    ]
    for t, n in Counter(r["tile"] for r in rows).most_common(10):
        lines.append(f"- {t}: {n}")
    lines += ["", "## 按 orient / occluded / zone", ""]
    for key in ("orient", "occluded", "zone"):
        lines.append(f"- {key}: " + "、".join(f"{k} {v}" for k, v in Counter(r[key] for r in rows).most_common()))
    lines += ["", "## 失败条目", ""]
    lines += [f"- {f} | {t} | {fn}" for f, t, fn in fails] if fails else ["- 无"]
    (HERE / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"manifest={len(rows)} crops_ok={len(rows)-len(fails)} fails={len(fails)} is_error={n_err} train={n_train} val={n_val}")


if __name__ == "__main__":
    main()
