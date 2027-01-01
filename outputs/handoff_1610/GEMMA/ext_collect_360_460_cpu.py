# -*- coding: utf-8 -*-
"""GEMMA CPU 对照趟：360-460s 单趟强制 CPU（MAHJONG_ORT_EP=cpu），与 GPU 趟 pass_00 对照。

复用 r27 run_child；env 注入 MAHJONG_ORT_EP=cpu（flags.py:140 已登记参数型开关，默认 auto）。
纪律：独占 _cpu_slot；tempfile 学习库；禁写 corrections.db；禁读留出段；零生产代码改动。
产出：lh_ext_pass_00_cpu.json（与 GPU 趟 lh_ext_pass_00.json 同段同臂，仅 provider 不同）。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                   # .../mahjong_ai_v1（HERE=GEMMA 目录）
RUN_CHILD = ROOT / "outputs" / "handoff_1500" / "MAIN" / "label_hint_1x_abba.py"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
OWNER = "gemma_ext_460_cpu"


def main() -> None:
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(SLOT_DIR.iterdir())
    if existing:
        raise RuntimeError(f"CPU slot not empty, refusing: {[p.name for p in existing]}")
    lock = SLOT_DIR / "MAIN.lock"
    lock.write_text(f"{OWNER}\nseg=360-460 arm=base ep=cpu\n"
                    f"updated={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n",
                    encoding="utf-8")
    out = HERE / "lh_ext_pass_00_cpu.json"
    try:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_ORT_EP"] = "cpu"     # 强制 CPU（flags.py:140 已登记，默认 auto）
        cmd = [sys.executable, "-X", "utf8", str(RUN_CHILD), "--child",
               "--out", str(out), "--label-hint", "0",
               "--start", "360", "--end", "460",
               "--video", "麻将素材1.mp4", "--poll-gap", "0.30"]
        print(f"[cpu-ctrl] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(ROOT), env=env, timeout=400, check=True)
    finally:
        if lock.exists() and lock.read_text(encoding="utf-8", errors="ignore").startswith(OWNER):
            lock.unlink()
    print("[cpu-ctrl] done", flush=True)


if __name__ == "__main__":
    main()
