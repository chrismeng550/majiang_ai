# -*- coding: utf-8 -*-
"""GEMMA 补段采集：360-460s 单臂 base × 2 趟（大脑第五轮批准排期）。

复用 r27 已入库 run_child（outputs/handoff_1500/MAIN/label_hint_1x_abba.py，单趟真机子进程）。
纪律：独占 outputs/pkg_live/_cpu_slot；每趟独立子进程 + tempfile 学习库；禁写 corrections.db；
禁读留出段 cache_dyn_280_320.pkl；零生产代码改动；落盘 outputs/handoff_1610/GEMMA/。

产出：lh_ext_pass_00.json / lh_ext_pass_01.json（帧快照口径，与 1610/MAIN 同构）。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2].parent      # .../mahjong_ai_v1（outputs 的父目录）
RUN_CHILD = ROOT / "outputs" / "handoff_1500" / "MAIN" / "label_hint_1x_abba.py"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
OWNER = "gemma_ext_460"

SEG = ("360", "460")
PASSES = [("pass_00", 0), ("pass_01", 1)]   # 两趟均 base 臂（label_hint=0）


def main() -> None:
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(SLOT_DIR.iterdir())
    if existing:
        raise RuntimeError(f"CPU slot not empty, refusing: {[p.name for p in existing]}")
    lock = SLOT_DIR / "MAIN.lock"
    lock.write_text(f"{OWNER}\nseg=360-460 starts={SEG}\npid={os.getpid()}\n", encoding="utf-8")
    try:
        for name, hint in PASSES:
            out = HERE / f"lh_ext_{name}.json"
            lock.write_text(f"{OWNER}\nrun={name} seg=360-460\n"
                            f"updated={__import__('time').strftime('%Y-%m-%dT%H:%M:%S')}\n"
                            f"pid={os.getpid()}\n", encoding="utf-8")
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            cmd = [sys.executable, "-X", "utf8", str(RUN_CHILD), "--child",
                   "--out", str(out), "--label-hint", str(hint),
                   "--start", SEG[0], "--end", SEG[1],
                   "--video", "麻将素材1.mp4", "--poll-gap", "0.30"]
            print(f"[ext] run {name}: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=str(ROOT), env=env, timeout=400, check=True)
    finally:
        if lock.exists() and lock.read_text(encoding="utf-8", errors="ignore").startswith(OWNER):
            lock.unlink()
    print("[ext] done", flush=True)


if __name__ == "__main__":
    main()
