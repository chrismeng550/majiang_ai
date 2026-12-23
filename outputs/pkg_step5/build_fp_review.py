# -*- coding: utf-8 -*-
"""R6 任务4：FP 目检包（验证"误检里有多少其实是没标注的真牌"）。

对 113 个标注帧（labels_v3 + batch1/2/3 的唯一 frame）跑 analyze_frame，
把未匹配到 GT 的检测框（框中心 45px 内无该帧任何标注点）裁图输出。

CSV 列：file,t_ms,cx,cy,tile,real_tile（real_tile 留空待用户填"是真牌→牌名 / 不是→0"）。
目标 150~250 张；超过上限时在全部候选 FP 上按等间隔机械抽样，覆盖尽量多的帧。

用法: .venv/Scripts/python.exe -X utf8 outputs/pkg_step5/build_fp_review.py
输出: outputs/pkg_step5/fp_review/crops/*.jpg + fp_review.csv
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
AN = ROOT / "outputs" / "pkg_annot"
SOURCES = [
    AN / "labels_v3.jsonl",
    AN / "review" / "batch1_labels.jsonl",
    AN / "review" / "batch2_labels.jsonl",
    AN / "review" / "batch3_labels.jsonl",
]
OUT = ROOT / "outputs" / "pkg_step5" / "fp_review"
MATCH_PX = 45.0
PAD = 10.0
MAX_CROPS = 220


def load_gt() -> tuple[dict[str, list[tuple[float, float]]], dict[str, int]]:
    """frame -> [(cx, cy), ...] 标注点集合（跨 4 个标注源合并），以及 frame -> t_ms。"""
    by_frame: dict[str, list[tuple[float, float]]] = defaultdict(list)
    t_by_frame: dict[str, int] = {}
    for p in SOURCES:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            fr = r.get("frame")
            if not fr:
                continue
            if r.get("t_ms") is not None:
                t_by_frame.setdefault(str(fr), int(r["t_ms"]))
            if r.get("cx") is None or r.get("cy") is None:
                continue
            by_frame[str(fr)].append((float(r["cx"]), float(r["cy"])))
    return dict(by_frame), t_by_frame


def main() -> None:
    import re
    from mahjong.glasses import load_ruleset_config
    from mahjong.vision_auto import get_vision_engine
    from mahjong.video import VideoFrameReader

    gt, t_by_frame = load_gt()
    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    crops_dir = OUT / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    reader = VideoFrameReader(str(VIDEO))
    candidates = []
    frames = sorted(gt.keys())
    n_det = 0
    n_matched = 0
    try:
        first = reader.read_at(0.0)
        h, w = first.shape[:2] if first is not None else (1080, 1920)
        for fi, fr in enumerate(frames):
            # 从 frame 名解析 t_ms（如 f0035_0043271ms_occ.jpg -> 43271），回退取该帧标注的 t_ms
            m = re.search(r"_(\d+)ms", fr)
            t_ms = int(m.group(1)) if m else int(t_by_frame.get(fr) or 0)
            frame = reader.read_at(t_ms / 1000.0)
            if frame is None:
                print(f"read_at failed: {fr} t_ms={t_ms}", flush=True)
                continue
            res = eng.analyze_frame(frame, rules, fast=False)
            pts = gt[fr]
            for r in (res.get("table") or []):
                b = r.get("box")
                if not b or len(b) < 4:
                    continue
                n_det += 1
                x1, y1, x2, y2 = (float(v) for v in b[:4])
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                if any(math.hypot(cx - gx, cy - gy) <= MATCH_PX for gx, gy in pts):
                    n_matched += 1
                    continue
                candidates.append({
                    "t_ms": t_ms, "cx": round(cx, 1), "cy": round(cy, 1),
                    "tile": str(r.get("tile") or ""), "box": [x1, y1, x2, y2],
                })
            if (fi + 1) % 25 == 0:
                print(f"frames={fi + 1}/{len(frames)} det={n_det} matched={n_matched} fp={len(candidates)}",
                      flush=True)
    finally:
        reader.close()

    # 超过上限时按等间隔机械抽样，尽量覆盖全部标注帧
    if len(candidates) > MAX_CROPS:
        n = MAX_CROPS
        selected = [candidates[round(i * (len(candidates) - 1) / (n - 1))] for i in range(n)]
    else:
        selected = candidates

    # 重新读帧裁图（避免常开解码器在长视频上反复 seek  Drag；按 t_ms 分组顺序读）
    reader = VideoFrameReader(str(VIDEO))
    try:
        for c in selected:
            c["file"] = ""
        # 按 t_ms 排序，减少 seek 次数
        order = sorted(range(len(selected)), key=lambda i: selected[i]["t_ms"])
        cur_t = None
        frame = None
        for i in order:
            c = selected[i]
            if c["t_ms"] != cur_t:
                frame = reader.read_at(c["t_ms"] / 1000.0)
                cur_t = c["t_ms"]
            if frame is None:
                continue
            x1, y1, x2, y2 = c["box"]
            ix1 = max(0, int(x1 - PAD)); iy1 = max(0, int(y1 - PAD))
            ix2 = min(w, int(x2 + PAD)); iy2 = min(h, int(y2 + PAD))
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            name = f"fp_{i:04d}_{c['t_ms']}ms.jpg"
            cv2.imwrite(str(crops_dir / name), frame[iy1:iy2, ix1:ix2],
                        [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            c["file"] = f"crops/{name}"
    finally:
        reader.close()

    cols = ["file", "t_ms", "cx", "cy", "tile", "real_tile"]
    with (OUT / "fp_review.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wcsv = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wcsv.writeheader()
        for c in selected:
            wcsv.writerow({**c, "real_tile": ""})

    cnt = Counter(c["tile"] for c in selected)
    print(f"frames={len(frames)} det={n_det} matched={n_matched} fp_candidates={len(candidates)} "
          f"selected={len(selected)} crops={sum(1 for c in selected if c['file'])}")
    print("per_class:", cnt.most_common())


if __name__ == "__main__":
    main()
