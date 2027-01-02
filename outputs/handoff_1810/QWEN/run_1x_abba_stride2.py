# -*- coding: utf-8 -*-
"""stride=2 ABBA 重复趟协调器（Qwen 1810 第十轮 ②：脚本准备，本轮未真机跑）。

目的：量化 stride=2 吞吐增量的机时噪声——第九轮单对 off/on_s2 仅各 1 趟
（Δ−5.58% 无重复样本）。ABBA 腿序：off → on_s2 → on_s2 → off（A/B/B/A），
同型腿间 fps 差 = 噪声带；(B均值−A均值) = 处理效应。

纪律（R10 派工）：
- argparse 防呆：任何无效参数/--help 只打印用法，绝不触发实跑（第九轮事故整改）；
- CPU 槽锁协议同 run_1x_pair（O_EXCL MAIN.lock + heavy_eval msvcrt 锁，结束只删自己的）；
- 判据段封线 60–160（trace_1x_shadow 内断言）；holdout 280–320 禁入；
- 临时 learning_dir/games_dir（trace_1x_shadow 内置）；
- 未真机跑：本脚本本轮只做 py_compile + --help 防呆验证 + 空跑校验模式（--dry-run）。

用法:
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/run_1x_abba_stride2.py --dry-run   # 只验证腿序与锁路径
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/run_1x_abba_stride2.py             # 真机四腿（统一窗口排期后）
产物: outputs/handoff_1810/QWEN/trace1x_abba/{leg1_off,leg2_on_s2,leg3_on_s2,leg4_off}/ + abba_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "MAIN.lock"
HERE = Path(__file__).resolve().parent
ABBA_DIR = HERE / "trace1x_abba"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
TRACE = HERE / "trace_1x_shadow.py"

# 腿定义：(目录名, mode, stride)
LEGS = [("leg1_off", "off", 1), ("leg2_on_s2", "on", 2),
        ("leg3_on_s2", "on", 2), ("leg4_off", "off", 1)]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="stride=2 ABBA 四腿（off→on2→on2→off；持 CPU 槽锁；60-160 封线在 trace_1x_shadow 内断言）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只校验腿序/锁状态/脚本存在性，不实跑真机")
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=160.0)
    ap.add_argument("--pause-s", type=float, default=3.0, help="腿间静置")
    args = ap.parse_args()
    assert 60.0 <= args.start < args.end <= 160.0, "判据段封线：只许 60–160"
    assert not (280.0 <= args.start <= 320.0 or 280.0 <= args.end <= 320.0), "holdout 禁入"
    return args


def collect_leg(name: str, mode: str) -> dict | None:
    meta_p = ABBA_DIR / name / f"trace_meta_{mode}.json"
    if not meta_p.exists():
        return None
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    return {"mode": mode, "stride": meta.get("flag_event_shadow_stride"),
            "frames": meta.get("n_worker_frames"), "wall_s": meta.get("wall_total_s"),
            "fps": meta.get("worker_fps"), "hook_ms": meta.get("hook_timing_ms"),
            "shadow_sha256": meta.get("shadow_tables_sha256")}


def main() -> int:
    args = parse_args()

    if args.dry_run:
        print("[dry-run] legs:", LEGS)
        print("[dry-run] lock path:", LOCK_PATH, "held now:", LOCK_PATH.exists())
        print("[dry-run] trace script:", TRACE, "exists:", TRACE.exists())
        print("[dry-run] segment:", [args.start, args.end])
        print("DRY RUN OK（未跑真机）")
        return 0

    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.exists():
        print(f"SLOT BUSY: {LOCK_PATH} exists (统一窗口他线占用)", file=sys.stderr)
        return 2
    try:
        fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"qwen_abba_stride2 {time.strftime('%F %T')} pid={os.getpid()}\n".encode())
        os.close(fd)
    except FileExistsError:
        print("SLOT BUSY (race)", file=sys.stderr)
        return 2

    import msvcrt
    os_lock_path = ROOT / "outputs" / "pkg_live" / "_rt_locks" / "heavy_eval_os.lock"
    os_lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(os_lock_path, "a+b")
    fh.seek(0)
    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)

    legs_state: dict[str, dict | None] = {}
    try:
        for name, mode, stride in LEGS:
            out_dir = ABBA_DIR / name
            cmd = [PY, "-X", "utf8", str(TRACE), "--mode", mode,
                   "--start", str(args.start), "--end", str(args.end),
                   "--out", str(out_dir), "--stride", str(stride)]
            print(f"[abba] {name} (mode={mode} stride={stride}) start", time.strftime("%T"), flush=True)
            r = subprocess.run(cmd, cwd=str(ROOT))
            print(f"[abba] {name} rc={r.returncode}", time.strftime("%T"), flush=True)
            legs_state[name] = collect_leg(name, mode)
            if r.returncode != 0:
                return r.returncode
            time.sleep(args.pause_s)

        a = [legs_state["leg1_off"], legs_state["leg4_off"]]
        b = [legs_state["leg2_on_s2"], legs_state["leg3_on_s2"]]
        a_fps = [x["fps"] for x in a if x]
        b_fps = [x["fps"] for x in b if x]
        summary: dict = {"generated": time.strftime("%F %T"), "legs": legs_state,
                         "abba": {}}
        if len(a_fps) == 2 and len(b_fps) == 2:
            a_mean = sum(a_fps) / 2.0
            b_mean = sum(b_fps) / 2.0
            summary["abba"] = {
                "off_fps": a_fps, "on2_fps": b_fps,
                "off_mean_fps": round(a_mean, 4), "on2_mean_fps": round(b_mean, 4),
                "effect_delta_pct": round((b_mean - a_mean) / a_mean * 100, 2),
                "noise_band_off_pct": round(abs(a_fps[0] - a_fps[1]) / a_mean * 100, 2),
                "noise_band_on2_pct": round(abs(b_fps[0] - b_fps[1]) / b_mean * 100, 2),
                "note": "噪声带=同型腿间差；|effect|>噪声带才可视作 stride=2 净效应；判读归交付报告",
            }
        (ABBA_DIR / "abba_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(summary.get("abba", {}), ensure_ascii=False, indent=1))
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
