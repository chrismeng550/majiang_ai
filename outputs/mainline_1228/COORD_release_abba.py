# -*- coding: utf-8 -*-
"""真机 1x ABBA：cpu_river_fast 强基线 vs 同基线 + 锁定轨迹位移解绑（45px/连续2帧）。

父进程通过 COORD_cpu_1x_ab 持 MAIN.lock 并为每趟起独立子进程（独立临时学习库）；
环境变量传给子进程，子进程 record.flag_overrides 为空时 ov_flag/ov_get 回退读 os.environ。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from mahjong.river_live_preset import cpu_river_preset_env  # noqa: E402
import COORD_cpu_1x_ab as AB  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="cpu_fast_base,cpu_fast_rel,cpu_fast_rel,cpu_fast_base")
    ap.add_argument("--tag", default="cpu_rel_vs_fast_1228")
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=100.0)
    ap.add_argument("--px", type=float, default=45.0)
    ap.add_argument("--streak", type=int, default=2)
    args = ap.parse_args()

    base = dict(cpu_river_preset_env())
    base["MAHJONG_STRICT_LOCK_V2"] = "0"
    cand = dict(base)
    cand["MAHJONG_RELEASE_DRIFTED_LOCK"] = "1"
    cand["MAHJONG_RELEASE_DRIFT_PX"] = str(args.px)
    cand["MAHJONG_RELEASE_DRIFT_STREAK"] = str(args.streak)

    AB.BUILTIN_PRESETS.update({"cpu_fast_base": base, "cpu_fast_rel": cand})
    seq = [x.strip() for x in args.seq.split(",") if x.strip()]
    AB.run_parent(seq, args.tag, args.start, args.end, {})


if __name__ == "__main__":
    main()
