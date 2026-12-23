# -*- coding: utf-8 -*-
"""B-R3 GT 扩建第一步：为选定事件抽取出牌瞬间帧组（t-1.2..t），供多模态核对“谁的手放的”。

用法: python extract_event_frames.py <events.json> <out_dir>
events.json: [{"t":..., "tile":..., "cx":..., "cy":...}, ...]
每个事件 4 帧: t-1.2, t-0.8, t-0.4, t（960 宽 JPEG，文件名含事件序号）。
"""
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
OFFS = (-1.2, -0.8, -0.4, 0.0)


def main():
    events = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    reader = VideoFrameReader(str(VIDEO))
    manifest = []
    for idx, ev in enumerate(events):
        t = float(ev["t"])
        for k, off in enumerate(OFFS):
            tt = max(0.0, t + off)
            f = reader.read_at(tt)
            if f is None:
                continue
            h, w = f.shape[:2]
            f = cv2.resize(f, (960, max(1, int(round(h * 960.0 / w)))), interpolation=cv2.INTER_AREA)
            name = f"ev{idx:03d}_k{k}_t{tt:.2f}.jpg"
            cv2.imwrite(str(out / name), f, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            manifest.append({"ev": idx, "file": str(out / name), "t": round(tt, 2)})
    reader.close()
    Path(out / "manifest.json").write_text(
        json.dumps({"events": events, "files": manifest}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", len(manifest), "frames for", len(events), "events ->", out)


if __name__ == "__main__":
    main()
