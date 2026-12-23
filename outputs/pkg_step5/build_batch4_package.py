# -*- coding: utf-8 -*-
"""R4 batch4 标注包生成：把牌河每张物理牌裁成图 + labels.csv（player 列留空给用户标）。

用法: .venv/Scripts/python.exe -X utf8 outputs/pkg_step5/build_batch4_package.py
输出: outputs/pkg_step5/batch4/crops/*.jpg + batch4/labels.csv + batch4/README.md
口径: 与 owner GT 相同——labels_v3+batch3 的 中间出牌区 行按“同牌名+45px”聚成物理牌，
      取首次出现帧裁切（外扩 12px）。tile 列预填标注值，用户只需填 player(我/下家/对家/上家/unknown)。
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
BATCH3 = ROOT / "outputs" / "pkg_annot" / "review" / "batch3_labels.jsonl"
OUT = ROOT / "outputs" / "pkg_step5" / "batch4"
PAD = 12.0
MERGE_PX = 45.0


def load(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def main() -> None:
    rows = load(LABELS) + load(BATCH3)
    river = [r for r in rows if r.get("zone") == "中间出牌区"]
    river.sort(key=lambda r: int(r["t_ms"]))
    clusters: list[dict] = []
    for r in river:
        placed = False
        for c in clusters:
            if c["tile"] == str(r["tile"]) and math.hypot(c["cx"] - float(r["cx"]),
                                                          c["cy"] - float(r["cy"])) <= MERGE_PX:
                placed = True
                break
        if not placed:
            m = re.search(r"_(\d+)ms", str(r.get("frame") or ""))
            t = int(m.group(1)) if m else int(r["t_ms"])
            clusters.append({"tile": str(r["tile"]), "cx": float(r["cx"]),
                             "cy": float(r["cy"]), "t_ms": t, "n": 1})
        else:
            for c in clusters:
                if c["tile"] == str(r["tile"]) and math.hypot(c["cx"] - float(r["cx"]),
                                                              c["cy"] - float(r["cy"])) <= MERGE_PX:
                    c["n"] += 1
                    break
    crops = OUT / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    from mahjong.video import VideoFrameReader
    reader = VideoFrameReader(str(VIDEO))
    try:
        w, h = (1920, 1080)
        first = reader.read_at(0.5)
        if first is not None:
            h, w = first.shape[:2]
        recs = []
        for i, c in enumerate(sorted(clusters, key=lambda x: x["t_ms"])):
            t = c["t_ms"] / 1000.0
            frame = reader.read_at(t + 0.2)
            if frame is None:
                frame = reader.read_at(t)
            if frame is None:
                recs.append({**c, "file": ""})
                continue
            sx, sy = w / 1920.0, h / 1080.0
            cx, cy = c["cx"] * sx, c["cy"] * sy
            half = 55 * sx
            x1 = max(0, int(cx - half - PAD)); x2 = min(w, int(cx + half + PAD))
            y1 = max(0, int(cy - half * 0.85 - PAD)); y2 = min(h, int(cy + half * 0.85 + PAD))
            name = f"river_{i:03d}_{c['t_ms']}ms.jpg"
            cv2.imwrite(str(crops / name), frame[y1:y2, x1:x2],
                        [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            recs.append({**c, "file": f"crops/{name}"})
    finally:
        reader.close()
    with (OUT / "labels.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wcsv = csv.writer(fh)
        wcsv.writerow(["file", "t_ms", "cx", "cy", "tile", "player"])
        for c in recs:
            wcsv.writerow([c.get("file", ""), c["t_ms"], round(c["cx"], 1),
                           round(c["cy"], 1), c["tile"], ""])
    (OUT / "README.md").write_text(
        "# batch4 归属标注\n\n"
        f"共 {len(recs)} 张牌河物理牌裁片（crops/），labels.csv 的 player 列请填："
        "我 / 下家 / 对家 / 上家 / unknown。\n\n"
        "提示：对照视频时间点（t_ms/1000=秒）看是谁的手把这张牌放进牌河的；"
        "第一视角下方=我、右=下家、上=对家、左=上家。拿不准就 unknown，不要猜。\n",
        encoding="utf-8")
    print("wrote", OUT, "crops:", sum(1 for c in recs if c.get("file")), "/", len(recs))


if __name__ == "__main__":
    main()
