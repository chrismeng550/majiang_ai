# -*- coding: utf-8 -*-
"""Step 5A-R3：构建密集手牌观测缓存（只跑手牌分支：fast=True, roi=False）。

对 40–100s、280–320s 每 0.3s 取一帧，调用 GlassesVision.analyze_frame(fast=True, roi=False)
（fast 跳过桌面牌分类、roi=False 跳过局部放大；手牌分支不受影响），把每帧的 hand 行
（tile/conf/box）、hand_tiles、hand_conf 落盘到 outputs/pkg_step5/hand_frames_cache.jsonl。
已存在则跳过（--force 重算）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "pkg_step5" / "hand_frames_cache.jsonl"
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
SEGMENTS = [(40.0, 100.0), (280.0, 320.0)]
DT = 0.3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dt", type=float, default=DT)
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print("exists", OUT)
        return
    from mahjong.glasses import load_ruleset_config
    from mahjong.video import VideoFrameReader
    from mahjong.vision_auto import get_vision_engine

    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    reader = VideoFrameReader(str(VIDEO))
    t_start = time.time()
    n = 0
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for lo, hi in SEGMENTS:
            seg = f"{lo:g}-{hi:g}s"
            t = lo
            while t < hi - 1e-6:
                frame = reader.read_at(t)
                if frame is None:
                    break
                t0 = time.time()
                res = eng.analyze_frame(frame, rules, fast=True, roi=False)
                ms = (time.time() - t0) * 1000.0
                hand = []
                for r in res.get("hand") or []:
                    hand.append({
                        "tile": str(r.get("tile") or ""),
                        "conf": round(float(r.get("conf") or 0.0), 3),
                        "box": [round(float(v), 1) for v in (r.get("box") or [])[:4]],
                    })
                rec = {
                    "seg": seg, "t": round(t, 3),
                    "hand": hand,
                    "hand_tiles": [str(x) for x in (res.get("hand_tiles") or [])],
                    "hand_conf": float(res.get("hand_conf") or 0.0),
                    "ms": round(ms, 1),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                if n % 25 == 0:
                    fh.flush()
                    print(f"{n} frames, {time.time()-t_start:.0f}s", flush=True)
                t = round(t + args.dt, 3)
    reader.close()
    tmp.replace(OUT)
    print("wrote", OUT, n, "frames in", round(time.time() - t_start, 1), "s")


if __name__ == "__main__":
    main()
