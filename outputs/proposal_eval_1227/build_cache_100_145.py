# -*- coding: utf-8 -*-
"""为死牌方案对比补建 100.0~145.0s 稠密缓存（step=0.3s，口径与 cache_dyn_40_100_s3.pkl 一致）。

只读视频、只写 outputs/proposal_eval_1227/，不碰 data/learning/corrections.db。
"""
from __future__ import annotations

import copy
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2

from mahjong.glasses import load_ruleset_config
from mahjong.table_memory import estimate_motion
from mahjong.vision_auto import get_vision_engine
from mahjong.video import VideoFrameReader


def main() -> None:
    out_path = Path(__file__).resolve().parent / "cache_dyn_100_145_s03.pkl"
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    print("providers:", getattr(eng, "providers", None) or "default", flush=True)
    rules = load_ruleset_config("hainan_mahjong")
    video = ROOT / "data" / "uploads" / "麻将素材1.mp4"
    reader = VideoFrameReader(str(video))
    items = []
    prev_gray = None
    t = 100.0
    t0 = time.time()
    while t <= 145.0 + 1e-6:
        frame = reader.read_at(round(t, 4))
        if frame is None:
            break
        res = eng.analyze_frame(frame, rules, fast=False)
        gray = cv2.cvtColor(
            cv2.resize(frame, (640, max(1, int(round(frame.shape[0] * 640.0 / frame.shape[1]))))),
            cv2.COLOR_BGR2GRAY,
        )
        motion = None
        if prev_gray is not None:
            try:
                motion = estimate_motion(prev_gray, gray, orig_size=(frame.shape[1], frame.shape[0]))
            except Exception:
                motion = None
        prev_gray = gray
        items.append({
            "t": float(round(t, 4)),
            "rows": copy.deepcopy(res.get("table") or []),
            "hand": list(res.get("hand_tiles") or []),
            "motion": motion,
        })
        if len(items) % 10 == 0 or abs(t - 100.0) < 1e-6:
            print(f"cache t={t:.1f} rows={len(items[-1]['rows'])} elapsed={time.time() - t0:.1f}s", flush=True)
        t += 0.3
    reader.close()
    out_path.write_bytes(pickle.dumps(items))
    print("wrote", out_path, len(items), "frames, total", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
