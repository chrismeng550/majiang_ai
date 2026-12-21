# -*- coding: utf-8 -*-
"""A2 剩余错误裁剪集（只读 errors.csv / labels / dump / frames，只写本目录）。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_errors_20261221/build_errors.py
72 条错误（错判 55 + 漏检 17）各裁一张放大 3 倍 PNG。
- 错判：按 dump offset=0 预测框（45px 配对），找不到用标注中心±同帧中位框；
- 漏检：按标注中心 + 同帧同类框中位宽高。
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / "outputs" / "eval_bench"
ERRCSV = ROOT / "outputs" / "accuracy_20261221" / "errors.csv"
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


def load_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def imread_u(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(p))
    return bool(ok)


def safe(s):
    return re.sub(r'[\\/:*?"<>|]', "_", str(s))


def main():
    errs = list(csv.DictReader(open(ERRCSV, encoding="utf-8-sig")))
    labels = load_jsonl(LABELS)
    frames = [f for f in load_jsonl(DUMP) if (f.get("offset_ms") == 0 or f.get("offset_ms") == "0")]
    print(f"errors={len(errs)} labels={len(labels)} frames={len(frames)}")

    # label 索引：先精确 (frame,tile,zone,orient)，再 (frame,tile,zone)，再 (frame,tile)
    by4, by3, by2 = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, l in enumerate(labels):
        by4[(l["frame"], l["tile"], l.get("zone"), l.get("orient"))].append(i)
        by3[(l["frame"], l["tile"], l.get("zone"))].append(i)
        by2[(l["frame"], l["tile"])].append(i)

    # dump offset=0 的 preds 与配对（取预测框）
    preds, meta = [], []
    for fr in frames:
        f = str(fr["frame"])
        for kind in ("table", "hand"):
            for row in fr.get(kind, []):
                b = row.get("box") or [0, 0, 0, 0]
                preds.append({"frame": f, "tile_pred": str(row.get("tile") or ""),
                              "cx": (b[0] + b[2]) / 2, "cy": (b[1] + b[3]) / 2})
                meta.append((kind, row))
    matched, _, _ = score_mod.match_labels_preds(labels, preds)
    pred_by_label = {li: pj for li, pj, _ in matched}

    # 同帧同类框中位宽高
    med = {}
    for fr in frames:
        f = str(fr["frame"])
        for kind in ("table", "hand"):
            wh = [(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1])
                  for r in fr.get(kind, []) if r.get("box")]
            med[(f, kind)] = (statistics.median([w for w, _ in wh]) if wh else None,
                              statistics.median([h for _, h in wh]) if wh else None)

    CROPS.mkdir(parents=True, exist_ok=True)
    fails = []
    out_rows = []
    for e in errs:
        f = str(e["frame"])
        key4 = (f, e["tile"], e.get("zone"), e.get("orient"))
        key3 = (f, e["tile"], e.get("zone"))
        key2 = (f, e["tile"])
        cand = by4.get(key4) or by3.get(key3) or by2.get(key2)
        if not cand:
            fails.append((f, e["tile"], "no_label"))
            out_rows.append(dict(e, crop_file=""))
            continue
        li = cand[0]
        lab = labels[li]
        gkind = "hand" if "手牌" in str(e.get("zone") or "") else "table"
        # 预测框：错判且配对到时用预测框；漏检用估算
        box = None
        if e.get("kind") == "wrong" and li in pred_by_label:
            _kind, row = meta[pred_by_label[li]]
            if row.get("box") and len(row["box"]) == 4:
                box = [float(v) for v in row["box"]]
        if box is None:
            mw, mh = med.get((f, gkind), (None, None))
            if mw is None:
                mw, mh = med.get((f, "table"), (110.0, 50.0))
            mw, mh = mw or 110.0, mh or 50.0
            box = [float(lab["cx"]) - mw / 2, float(lab["cy"]) - mh / 2,
                   float(lab["cx"]) + mw / 2, float(lab["cy"]) + mh / 2]

        idx = sum(1 for r in out_rows if r["frame"] == f) + 1  # 同帧多条去重命名冲突
        fname = (f"{safe(e.get('kind'))}__{safe(Path(f).stem)}__{safe(e['tile'])}"
                 f"__pred-{safe(e.get('pred') or 'miss')}__{safe(e.get('orient') or '')}__{idx}.png")
        img = imread_u(FRAMES / f)
        crop_file = ""
        if img is not None:
            h, w = img.shape[:2]
            x1, y1, x2, y2 = (int(max(0, v)) for v in box)
            x2, y2 = min(x2, w), min(y2, h)
            if x2 > x1 and y2 > y1:
                crop = cv2.resize(img[y1:y2, x1:x2], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                if imwrite_u(CROPS / fname, crop):
                    crop_file = fname
        if not crop_file:
            fails.append((f, e["tile"], fname))
        out_rows.append(dict(e, crop_file=crop_file))

    cols = list(errs[0].keys()) + ["crop_file"]
    with open(HERE / "errors_with_crops.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in cols})

    # 汇总
    from collections import Counter
    WIND = {"东风", "南风", "西风", "北风"}
    wind_rows = [r for r in out_rows if r["tile"] in WIND]
    lines = [
        "# A2 剩余错误裁剪集", "",
        f"- errors_with_crops.csv：**{len(out_rows)}** 行（错判 {sum(1 for r in out_rows if r['kind']=='wrong')} + 漏检 {sum(1 for r in out_rows if r['kind']=='missed')}）。",
        f"- crops/ 成功 **{len(out_rows)-len(fails)}**，失败 **{len(fails)}**。", "",
        "## 按真值牌名", "",
    ]
    for t, n in Counter(r["tile"] for r in out_rows).most_common():
        lines.append(f"- {t}: {n}")
    lines += ["", "## 按混淆对（真值→预测）", ""]
    for (t, p), n in Counter((r["tile"], r["pred"] or "miss") for r in out_rows).most_common(12):
        lines.append(f"- {t} → {p}: {n}")
    lines += ["", "## 按 orient / zone", ""]
    for key in ("orient", "zone"):
        lines.append(f"- {key}: " + "、".join(f"{k} {v}" for k, v in Counter(r[key] for r in out_rows).most_common()))
    lines += ["", f"## 风牌错误 {len(wind_rows)} 条 crop 清单", ""]
    for r in wind_rows:
        lines.append(f"- {r['crop_file']}")
    if fails:
        lines += ["", "## 失败条目", ""] + [f"- {f} | {t} | {fn}" for f, t, fn in fails]
    (HERE / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"rows={len(out_rows)} crops_ok={len(out_rows)-len(fails)} fails={len(fails)} wind={len(wind_rows)}")


if __name__ == "__main__":
    main()
