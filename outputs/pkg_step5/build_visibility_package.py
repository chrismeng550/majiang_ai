# -*- coding: utf-8 -*-
"""R5 可见性标注包：200 张裁片（六类 face/back/side/occluded/multi/non_tile）。

- 120 张 face 候选：来自 outputs/pkg_annot/labels_v3.jsonl 的 中间出牌区 行，
  按“同牌名 + 网格坐标”去重，取首次出现帧裁切。
- 80 张 back/side 候选：视频 t=22~42（待开局，立牌/牌墙）按固定网格裁切。
- 输出 outputs/pkg_step5/visibility/crops/*.jpg + labels.csv
  列：file,t_ms,cx,cy,pred_class,tile,visibility（末列留空待用户填六类之一）。
  不猜 visibility 标签。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
OUT = ROOT / "outputs" / "pkg_step5" / "visibility"
PAD = 12.0
HALF = 55.0
N_FACE = 120
N_BACK = 80


def crop_and_write(reader, w, h, t, cx, cy, name, crops_dir):
    frame = reader.read_at(t)
    if frame is None:
        return ""
    sx, sy = w / 1920.0, h / 1080.0
    px, py = cx * sx, cy * sy
    half = HALF * sx
    x1 = max(0, int(px - half - PAD)); x2 = min(w, int(px + half + PAD))
    y1 = max(0, int(py - half * 0.85 - PAD)); y2 = min(h, int(py + half * 0.85 + PAD))
    if x2 <= x1 or y2 <= y1:
        return ""
    cv2.imwrite(str(crops_dir / name), frame[y1:y2, x1:x2],
                [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return f"crops/{name}"


def main() -> None:
    rows = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    river = [r for r in rows if r.get("zone") == "中间出牌区"]
    river.sort(key=lambda r: int(r["t_ms"]))
    face = []
    seen = set()
    for r in river:
        key = (str(r["tile"]), round(float(r["cx"]) / 20), round(float(r["cy"]) / 20))
        if key in seen:
            continue
        seen.add(key)
        face.append(r)
        if len(face) >= N_FACE:
            break

    crops_dir = OUT / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    from mahjong.video import VideoFrameReader
    reader = VideoFrameReader(str(VIDEO))
    recs = []
    try:
        first = reader.read_at(0.5)
        h, w = first.shape[:2] if first is not None else (1080, 1920)
        for i, r in enumerate(face):
            t_ms = int(r["t_ms"])
            cx, cy = float(r["cx"]), float(r["cy"])
            name = f"face_{i:03d}_{t_ms}ms.jpg"
            f = crop_and_write(reader, w, h, t_ms / 1000.0 + 0.2, cx, cy, name, crops_dir)
            if not f:
                f = crop_and_write(reader, w, h, t_ms / 1000.0, cx, cy, name, crops_dir)
            recs.append({"file": f, "t_ms": t_ms, "cx": cx, "cy": cy,
                         "pred_class": "face", "tile": str(r["tile"]), "visibility": ""})
        # t=22~42 按网格裁 80 张（8 个时刻 × 10 个网格点）
        times = [22.0 + i * (20.0 / 7.0) for i in range(8)]
        xs = [300.0, 650.0, 1000.0, 1350.0, 1700.0]
        ys = [700.0, 830.0]
        gi = 0
        for t in times:
            for cy in ys:
                for cx in xs:
                    if gi >= N_BACK:
                        break
                    t_ms = int(round(t * 1000))
                    name = f"grid_{gi:03d}_{t_ms}ms.jpg"
                    f = crop_and_write(reader, w, h, t, cx, cy, name, crops_dir)
                    recs.append({"file": f, "t_ms": t_ms, "cx": cx, "cy": cy,
                                 "pred_class": "back", "tile": "", "visibility": ""})
                    gi += 1
    finally:
        reader.close()
    with (OUT / "labels.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wcsv = csv.writer(fh)
        wcsv.writerow(["file", "t_ms", "cx", "cy", "pred_class", "tile", "visibility"])
        for c in recs:
            wcsv.writerow([c["file"], c["t_ms"], round(c["cx"], 1), round(c["cy"], 1),
                           c["pred_class"], c["tile"], c["visibility"]])
    n_ok = sum(1 for c in recs if c["file"])
    print(f"wrote {OUT} rows: {len(recs)} (face={N_FACE}, grid={N_BACK}), crops: {n_ok}/{len(recs)}")


if __name__ == "__main__":
    main()
