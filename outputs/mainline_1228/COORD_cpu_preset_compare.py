# -*- coding: utf-8 -*-
"""协调者真实 CPU 1x 预设对比入口（复用 COORD_cpu_1x_ab 父进程 MAIN.lock 与独立子进程机制）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import COORD_cpu_1x_ab as AB  # noqa: E402

PRESETS = {
    "orig_prod": {},  # 生产原默认（稳定器开）
    "stab_off_clean": {
        "MAHJONG_RIVER_STABILIZER": "0",
        "MAHJONG_CLEAN_COPIES_FIXES": "1",
        "MAHJONG_CPU_SPEEDUP": "0",
    },
    "cpu_fast_noroi_chg": {
        "MAHJONG_RIVER_STABILIZER": "0",
        "MAHJONG_CLEAN_COPIES_FIXES": "1",
        "MAHJONG_CPU_SPEEDUP": "1",
        "MAHJONG_HAND_RECHECK_GAP": "4.0",
        "MAHJONG_HAND_V2_GAP_S": "4.0",
        "MAHJONG_ROI_GAP": "1.0",
    },
    "cpu_fast_roi15": {
        "MAHJONG_RIVER_STABILIZER": "0",
        "MAHJONG_CLEAN_COPIES_FIXES": "1",
        "MAHJONG_CPU_SPEEDUP": "1",
        "MAHJONG_HAND_RECHECK_GAP": "4.0",
        "MAHJONG_HAND_V2_GAP_S": "4.0",
        "MAHJONG_ROI_GAP": "1.5",
    },
    "stab_off_only": {
        "MAHJONG_RIVER_STABILIZER": "0",
    },
    "cpu_wide_v1": {
        "MAHJONG_RIVER_STABILIZER": "0",
        "MAHJONG_CLEAN_COPIES_FIXES": "1",
        "MAHJONG_CPU_SPEEDUP": "1",
        "MAHJONG_HAND_RECHECK_GAP": "4.0",
        "MAHJONG_HAND_V2_GAP_S": "4.0",
        "MAHJONG_ROI_GAP": "1.0",
        "MAHJONG_NORMAL_TABLE_MODE": "wide_once",
        "MAHJONG_FAST_BUCKET_FIX": "1",
        "MAHJONG_RIVER_DISPLAY_HOLD": "0",
        "MAHJONG_SURGICAL_REFRESH": "0",
        "MAHJONG_LOCK_RECHECK": "0",
    },
}


def main():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=100.0)
    ap.add_argument("--video", default="麻将素材1.mp4", help="data/uploads 下的视频文件名")
    args = ap.parse_args()
    os.environ["MAHJONG_AB_VIDEO"] = args.video
    AB.BUILTIN_PRESETS.update(PRESETS)
    seq = [x.strip() for x in args.seq.split(",") if x.strip()]
    AB.run_parent(seq, args.tag, args.start, args.end, {})


if __name__ == "__main__":
    main()
