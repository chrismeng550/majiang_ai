# -*- coding: utf-8 -*-
"""真机影子采集协调器（Qwen 1810 轮）：持锁串行跑 on/off 两趟（60–160s）。

锁协议（对齐 COORD_cpu_1x_ab.py）：
- 独占 outputs/pkg_live/_cpu_slot/MAIN.lock（O_EXCL 原子创建；已存在=他人占槽，直接退出）；
- 同时持 heavy_eval OS 锁防其它重活线；
- 结束只删自己的 MAIN.lock。

用法: .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/run_1x_pair.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "MAIN.lock"
HERE = Path(__file__).resolve().parent
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


def main() -> int:
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.exists():
        print(f"SLOT BUSY: {LOCK_PATH} exists (another 1x line holds the window)", file=sys.stderr)
        return 2
    try:
        fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"qwen_shadow_pair {time.strftime('%F %T')} pid={os.getpid()}\n".encode())
        os.close(fd)
    except FileExistsError:
        print("SLOT BUSY (race)", file=sys.stderr)
        return 2

    import msvcrt
    os_lock_path = ROOT / "outputs" / "pkg_live" / "_rt_locks" / "heavy_eval_os.lock"
    os_lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(os_lock_path, "a+b")
    fh.seek(0)
    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)  # 1=重试5次×10s；拿不到抛 OSError

    try:
        for mode in ("on", "off"):
            out_dir = HERE / f"trace1x_{mode}"
            cmd = [PY, "-X", "utf8", str(HERE / "trace_1x_shadow.py"),
                   "--mode", mode, "--start", "60", "--end", "160", "--out", str(out_dir)]
            print(f"[pair] {mode} start", time.strftime("%T"), flush=True)
            r = subprocess.run(cmd, cwd=str(ROOT))
            print(f"[pair] {mode} rc={r.returncode}", time.strftime("%T"), flush=True)
            if r.returncode != 0:
                return r.returncode
            time.sleep(3.0)
        return 0
    finally:
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        fh.close()
        try:
            LOCK_PATH.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
