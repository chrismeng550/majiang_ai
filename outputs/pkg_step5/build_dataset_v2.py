# -*- coding: utf-8 -*-
"""R6 Phase A 数据集标注包 v2（可见性 + 四角点 schema）。

从 data/uploads 唯一视频按每 2s 抽一帧，用现有检测器 get_vision_engine().analyze_frame
的 table 行裁图；按每类上限抽样，优先覆盖零/稀薄类
(6万/4条/1万/4筒/6条/5万/6筒/8筒/南风)，目标 300~400 张、覆盖尽量多的 34 类。

CSV 列：video,frame_idx,t_ms,cx,cy,w,h,pts,tile,visibility,occluded,single,motion
  pts/visibility/occluded/single/motion 全部留空待用户标；tile 预填检测器输出值。
  严禁用模型自预测当标签（不填 visibility 等标注列）。

用法: .venv/Scripts/python.exe -X utf8 outputs/pkg_step5/build_dataset_v2.py
输出: outputs/pkg_step5/dataset_v2/crops/*.jpg + dataset_v2.csv
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES as ALL34  # noqa: E402

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
OUT = ROOT / "outputs" / "pkg_step5" / "dataset_v2"
STEP_S = 2.0
PAD = 10.0
RARE = {"6万", "4条", "1万", "4筒", "6条", "5万", "6筒", "8筒", "南风"}
CAP_RARE = 14
CAP_COMMON = 10
TARGET = 360
MAX_FRAMES = 1000          # 最多扫描帧数（每 2s 一帧 → 2000s 视频），控制运行时间
SAVE_EVERY = 1


def main() -> None:
    from mahjong.glasses import load_ruleset_config
    from mahjong.vision_auto import get_vision_engine
    from mahjong.video import VideoFrameReader

    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    reader = VideoFrameReader(str(VIDEO))
    crops_dir = OUT / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    cap = {t: (CAP_RARE if t in RARE else CAP_COMMON) for t in ALL34}
    cnt: Counter = Counter()
    recs = []
    scanned = 0
    try:
        fps = reader.fps if hasattr(reader, "fps") else 29.97
        first = reader.read_at(0.0)
        h, w = first.shape[:2] if first is not None else (1080, 1920)
        for i in range(MAX_FRAMES):
            t = i * STEP_S
            frame = reader.read_at(t)
            if frame is None:
                continue
            scanned += 1
            res = eng.analyze_frame(frame, rules, fast=False)
            rows = list(res.get("table") or [])
            # 稀薄类优先排序：让稀薄类的行先被取用
            rows.sort(key=lambda r: (0 if str(r.get("tile")) in RARE else 1,
                                     -float(r.get("conf") or 0.0)))
            for r in rows:
                tile = str(r.get("tile") or "")
                if tile not in cap or cnt[tile] >= cap[tile]:
                    continue
                b = r.get("box")
                if not b or len(b) < 4:
                    continue
                x1, y1, x2, y2 = (float(v) for v in b[:4])
                bw, bh = x2 - x1, y2 - y1
                if bw <= 0 or bh <= 0:
                    continue
                ix1 = max(0, int(x1 - PAD)); iy1 = max(0, int(y1 - PAD))
                ix2 = min(w, int(x2 + PAD)); iy2 = min(h, int(y2 + PAD))
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                idx = len(recs)
                name = f"v2_{idx:04d}_{int(round(t * 1000))}ms.jpg"
                cv2.imwrite(str(crops_dir / name), frame[iy1:iy2, ix1:ix2],
                            [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                recs.append({
                    "video": VIDEO.name,
                    "frame_idx": int(round(t * fps)),
                    "t_ms": int(round(t * 1000)),
                    "cx": round((x1 + x2) / 2.0, 1),
                    "cy": round((y1 + y2) / 2.0, 1),
                    "w": round(bw, 1),
                    "h": round(bh, 1),
                    "pts": "", "tile": tile,
                    "visibility": "", "occluded": "", "single": "", "motion": "",
                })
                cnt[tile] += 1
            if scanned % 50 == 0:
                print(f"scanned={scanned} crops={len(recs)} classes={len(cnt)}", flush=True)
            if len(recs) >= TARGET and len(cnt) >= len(ALL34):
                break
    finally:
        reader.close()

    cols = ["video", "frame_idx", "t_ms", "cx", "cy", "w", "h",
            "pts", "tile", "visibility", "occluded", "single", "motion"]
    with (OUT / "dataset_v2.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wcsv = csv.DictWriter(fh, fieldnames=cols)
        wcsv.writeheader()
        wcsv.writerows(recs)

    print(f"wrote {OUT} scanned_frames={scanned} crops={len(recs)} classes={len(cnt)}/34")
    print("missing:", [t for t in ALL34 if cnt[t] == 0])
    print("thin(<10):", [(t, cnt[t]) for t in ALL34 if 0 < cnt[t] < 10])
    print("per_class:", sorted(((t, cnt[t]) for t in ALL34), key=lambda x: -x[1]))


if __name__ == "__main__":
    main()
