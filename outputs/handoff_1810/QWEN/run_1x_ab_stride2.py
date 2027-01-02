# -*- coding: utf-8 -*-
"""真机影子降频 AB 协调器（Qwen 1810 第九轮：stride=2 评估趟，脚本准备——本轮未真机跑）。

目的：实测 stride=2 时钩子的吞吐增量（第八轮离线模拟只证影子侧语义损失，
放大分量——自计 39.2ms 与吞吐差 273.4ms 之间的 GIL/核时竞争——必须真机量化）。

趟序（ABBA 可裁剪）：
  off        —— SHADOW=0 吞吐基线（恒 stride 1）
  on-s2      —— SHADOW=1 + MAHJONG_EVENT_SHADOW_STRIDE=2
  on-s1      —— （可选 --with-stride1）SHADOW=1 逐帧，与第八轮 trace1x_on 同口径对照
默认 off→on-s2 两趟=最小窗口占用（stride=1 on 趟可用既有 trace1x_on 数据对照）。

锁协议（对齐 run_1x_pair.py）：独占 outputs/pkg_live/_cpu_slot/MAIN.lock（O_EXCL）
+ heavy_eval OS 锁；结束只删自己的 MAIN.lock。判据段封线 60–160（trace_1x_shadow 内再断言）。

用法:
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/run_1x_ab_stride2.py [--with-stride1]
产物: outputs/handoff_1810/QWEN/trace1x_ab/{off,on_s2[,on_s1]}/ + 控制台耗时对比。
"""
from __future__ import annotations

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
AB_DIR = HERE / "trace1x_ab"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="stride=2 真机 AB（持 CPU 槽锁；60-160 封线在 trace_1x_shadow 内断言）")
    ap.add_argument("--with-stride1", action="store_true", help="加跑 SHADOW=1 stride=1 对照腿")
    args = ap.parse_args()
    with_stride1 = args.with_stride1
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.exists():
        print(f"SLOT BUSY: {LOCK_PATH} exists (another 1x line holds the window)", file=sys.stderr)
        return 2
    try:
        fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"qwen_ab_stride2 {time.strftime('%F %T')} pid={os.getpid()}\n".encode())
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

    legs = [("off", "off", 1), ("on_s2", "on", 2)]
    if with_stride1:
        legs.append(("on_s1", "on", 1))
    summary: dict[str, dict] = {}
    try:
        for name, mode, stride in legs:
            out_dir = AB_DIR / name
            cmd = [PY, "-X", "utf8", str(HERE / "trace_1x_shadow.py"),
                   "--mode", mode, "--start", "60", "--end", "160",
                   "--out", str(out_dir), "--stride", str(stride)]
            print(f"[ab] {name} (mode={mode} stride={stride}) start", time.strftime("%T"), flush=True)
            r = subprocess.run(cmd, cwd=str(ROOT))
            print(f"[ab] {name} rc={r.returncode}", time.strftime("%T"), flush=True)
            if r.returncode != 0:
                return r.returncode
            meta_p = out_dir / f"trace_meta_{mode}.json"
            if meta_p.exists():
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                summary[name] = {
                    "mode": mode, "stride": meta.get("flag_event_shadow_stride"),
                    "frames": meta.get("n_worker_frames"), "wall_s": meta.get("wall_total_s"),
                    "fps": meta.get("worker_fps"),
                    "hook_ms": meta.get("hook_timing_ms"),
                    "shadow_sha256": meta.get("shadow_tables_sha256"),
                }
            time.sleep(3.0)
        # 即时对比（fps 相对 off 基线的增量；AB 结论判读归交付报告）
        base = summary.get("off") or {}
        base_fps = base.get("fps") or 0.0
        for name, s in summary.items():
            if name == "off" or not base_fps:
                continue
            s["fps_delta_pct_vs_off"] = round((s.get("fps", 0.0) - base_fps) / base_fps * 100, 2)
        (AB_DIR / "ab_summary.json").write_text(
            json.dumps({"generated": time.strftime("%F %T"), "legs": summary,
                        "note": "stride=2 AB 吞吐实测；判读与第八轮 -39.6%(stride1) 对比归交付报告"},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=1))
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
