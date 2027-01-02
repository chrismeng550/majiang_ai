# -*- coding: utf-8 -*-
"""DS R15#5：补建 60.0~100.0s 稠密缓存（step=0.3s，口径与 cache_dyn_100_145_s03.pkl 一致）。

克隆 outputs/handoff_1400/DS/build_cache_145_160.py（逐字同构，仅改时段与输出路径）。
只读视频、只写 outputs/handoff_1400/DS/，不碰 data/learning/corrections.db，不读留出段。
留出段 280-320 assert 封存；argparse 防呆：无 --run 只打印配置。
"""
from __future__ import annotations

import argparse
import copy
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cv2

from mahjong.glasses import load_ruleset_config
from mahjong.table_memory import estimate_motion
from mahjong.vision_auto import get_vision_engine
from mahjong.video import VideoFrameReader

T_LO, T_HI = 60.0, 100.0
OUT_NAME = "cache_dyn_60_100_s03.pkl"


def main() -> None:
    ap = argparse.ArgumentParser(description="R15#5 补建 60-100s 稠密缓存（无 --run 不实跑）")
    ap.add_argument("--run", action="store_true", help="实跑（构建缓存，约 133 帧全量识别）")
    args = ap.parse_args()
    assert not (280.0 <= T_LO <= 320.0 or 280.0 <= T_HI <= 320.0), "留出段封存"
    out_path = Path(__file__).resolve().parent / OUT_NAME
    print(f"配置: 段=[{T_LO},{T_HI}] step=0.3 输出={out_path.name}")
    if not args.run:
        print("[防呆] 未加 --run，不实跑。命令: … --run")
        return
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    print("providers:", getattr(eng, "providers", None) or "default", flush=True)
    rules = load_ruleset_config("hainan_mahjong")
    video = ROOT / "data" / "uploads" / "麻将素材1.mp4"
    reader = VideoFrameReader(str(video))
    items = []
    prev_gray = None
    t = T_LO
    t0 = time.time()
    while t <= T_HI + 1e-6:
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
        if len(items) % 10 == 0 or abs(t - T_LO) < 1e-6:
            print(f"cache t={t:.1f} rows={len(items[-1]['rows'])} elapsed={time.time() - t0:.1f}s", flush=True)
        t += 0.3
    reader.close()
    out_path.write_bytes(pickle.dumps(items))
    print("wrote", out_path, len(items), "frames, total", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
