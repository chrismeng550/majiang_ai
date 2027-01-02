# -*- coding: utf-8 -*-
"""影子扩段采集薄壳（Qwen 1810 第十四轮任务②）——360-460 段，只待命不跑。

用途：为 GT 扩段（360-460）owner/agree 判据提供**影子侧行集**（现成 lh_ext 快照不含
事件层，无法离线重放影子，须真机/离线 harness 补一趟，见《GT扩段队列细化_v2》§3 路线 W）。

结构：薄壳只做「持 CPU 槽锁 + 段合法性 + 调 trace_1x_shadow --allow-ext」，
采集/影子落表/心跳全复用 trace_1x_shadow（判据段脚本，独占面）。默认不跑真机：
无 --run 不实跑，`--dry-run`/`--help` 安全（argparse 防呆，R9 教训落档）。

红线：
- 段白名单 {60-160, 360-460}，严禁跨越 holdout 280-320（薄壳 + trace_1x_shadow 双层断言）；
- 持 outputs/pkg_live/_cpu_slot/MAIN.lock（O_EXCL）+ msvcrt 内核锁 heavy_eval_os.lock，
  结束只删自己的；
- 影子门 MAHJONG_SHADOW_ALIAS_IOU 维持默认关、stride 默认 1（本壳不改任何 flag 默认值）；
- 临时 learning_dir/games_dir 由 trace_1x_shadow 内部处理（严禁写用户学习库）。

用法:
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/run_1x_shadow_ext.py --dry-run
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/run_1x_shadow_ext.py --run --start 360 --end 460   # 须真机窗口批准
产物（--run 时）: outputs/handoff_1810/QWEN/trace1x_ext/<mode>/
"""
from __future__ import annotations

import argparse
import json
import msvcrt
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRACE = HERE / "trace_1x_shadow.py"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "MAIN.lock"
OS_LOCK = ROOT / "outputs" / "pkg_live" / "heavy_eval_os.lock"
OUT_ROOT = HERE / "trace1x_ext"
OWNER = "qwen_shadow_ext"

WHITE = ((60.0, 160.0), (360.0, 460.0))
HOLDOUT = (280.0, 320.0)


def _seg_ok(start: float, end: float) -> bool:
    if not any(lo <= start and end <= hi for lo, hi in WHITE):
        return False
    if start < HOLDOUT[1] and end > HOLDOUT[0]:   # 与 [280,320] 相交
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(
        description="影子扩段 360-460 采集薄壳（持 CPU 槽锁；默认不实跑；须真机窗口批准）")
    ap.add_argument("--dry-run", action="store_true", help="只校验腿/段/锁状态，不实跑真机")
    ap.add_argument("--run", action="store_true", help="实跑（须真机窗口批准，持锁）")
    ap.add_argument("--start", type=float, default=360.0)
    ap.add_argument("--end", type=float, default=460.0)
    ap.add_argument("--mode", choices=("on", "off"), default="on",
                    help="影子开关（on=落证据+喂影子；off=纯吞吐基线）")
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    start, end = float(args.start), float(args.end)
    assert start < end, "start 必须 < end"
    assert _seg_ok(start, end), f"段非法或跨越 holdout 280-320：{start}-{end}（白名单 {WHITE}）"
    assert TRACE.exists(), f"trace 脚本缺失: {TRACE}"

    held_now = LOCK_PATH.exists()
    if args.dry_run:
        print(json.dumps({
            "dry_run": True, "ran_real": False,
            "seg": [start, end], "mode": args.mode, "stride": args.stride,
            "whitelist": WHITE, "holdout_forbidden": HOLDOUT,
            "trace_script": str(TRACE), "out_root": str(OUT_ROOT),
            "MAIN.lock held now": held_now,
        }, ensure_ascii=False, indent=1))
        print("DRY RUN OK（未跑真机）")
        return
    if not args.run:
        print("未指定 --run 也未 --dry-run：拒绝执行（argparse 防呆）。"
              "实跑须 --run 且真机窗口批准。")
        return

    if held_now:
        print(f"SLOT BUSY: {LOCK_PATH} 已存在（统一窗口他线占用）", file=sys.stderr)
        sys.exit(1)
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "x", encoding="utf-8") as f:   # O_EXCL 原子创建
        f.write(f"{OWNER}\nseg={start}-{end} mode={args.mode} stride={args.stride}\n"
                f"updated={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n")
    os_fh = None
    try:
        os_fh = open(OS_LOCK, "a+b")
        msvcrt.locking(os_fh.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print(f"OS 内核锁占用: {OS_LOCK}", file=sys.stderr)
        LOCK_PATH.unlink(missing_ok=True)
        sys.exit(1)

    out_dir = OUT_ROOT / args.mode
    cmd = [sys.executable, "-X", "utf8", str(TRACE),
           "--mode", args.mode, "--start", str(start), "--end", str(end),
           "--out", str(out_dir), "--stride", str(args.stride), "--allow-ext"]
    t0 = time.monotonic()
    try:
        rc = subprocess.run(cmd).returncode
    finally:
        try:
            msvcrt.locking(os_fh.fileno(), msvcrt.LK_UNLCK, 1)
        except Exception:
            pass
        os_fh.close()
        LOCK_PATH.unlink(missing_ok=True)   # 只删自己的
    dur = round(time.monotonic() - t0, 2)
    print(json.dumps({"ran_real": True, "rc": rc, "seg": [start, end], "mode": args.mode,
                      "out_dir": str(out_dir), "wall_s": dur}, ensure_ascii=False))


if __name__ == "__main__":
    main()
