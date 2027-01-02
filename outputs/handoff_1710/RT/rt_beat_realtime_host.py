# -*- coding: utf-8 -*-
"""RT 1710-R2：真机 lag 三构成采集（前端 performance.now 打点）。

起一个 LiveServer（60–160s 段，auto 开），打印 HUD URL（含 ?beatprobe=1&autoplay=1）。
前端埋点在 glasses_js.py（?beatprobe=1 才启用，生产 URL 不带参数行为等价）。
浏览器侧由 agent-browser 驱动：打开 URL → 等 N 秒 → 导出 window.__RT_BEAT → 落盘。

RT 1710-R11：argparse 防呆补齐（派工单任务②）——此前无 argparse，`--help` 会被当
普通参数忽略、直接起服务器（R10 实测 2m10s 后 kill，如实声明）。补齐后 `--help`
只打印用法；实跑需显式 `--run`（与 DS r10_p1_combo_realtake 同型防呆，无 --run 只
打印配置）。段/视频可参数化，默认值与 R2 原行为逐字段一致；产物路径不变。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "outputs" / "handoff_1710" / "RT"

START, END = 60.0, 160.0
VIDEO = "麻将素材1.mp4"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="真机 361ms 三构成 HUD host（无 --run 只打印配置不实跑）")
    ap.add_argument("--run", action="store_true",
                    help="实际启动服务器（防 --help/冒烟误实跑）")
    ap.add_argument("--start", type=float, default=START)
    ap.add_argument("--end", type=float, default=END)
    ap.add_argument("--video", default=VIDEO)
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="等导出文件出现的最长秒数")
    args = ap.parse_args()

    print("[rt] config:", json.dumps({
        "run": args.run, "seg": [args.start, args.end],
        "video": args.video, "port": args.port, "timeout_s": args.timeout,
    }, ensure_ascii=False), flush=True)
    if not args.run:
        print("[rt] dry-run（无 --run，不启动服务器）。实跑加 --run", flush=True)
        return
    if not (280.0 <= args.start <= 320.0 or 280.0 <= args.end <= 320.0):
        pass   # 真机对局段不强制离线判据段口径；仅离线重放腿封线
    _run_server(args)


def _run_server(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT))
    from mahjong.live_server import LiveServer

    server = LiveServer(
        "127.0.0.1", args.port,
        uploads_dir=str(ROOT / "data" / "uploads"),
        games_dir=str(HERE / "_rt_beat_games"),
        learning_dir=str(HERE / "_rt_beat_learning"),
    )
    sid = server.create_glasses_session(
        "hainan_mahjong", video_name=args.video,
        start=args.start, end=args.end, auto_enabled=True,
    )
    url = f"http://127.0.0.1:{args.port}/glasses/{sid}?beatprobe=1&autoplay=1"
    # URL 立即落盘（后台任务 stdout 有缓冲延迟，浏览器侧从这里读）
    url_path = HERE / "_rt_beat_url.txt"
    url_path.write_text(url + "\n" + sid, encoding="utf-8")
    print("[rt] HUD url:", url, flush=True)
    print("[rt] sid:", sid, flush=True)
    rec = server.get_session(sid)
    tw = time.monotonic()
    while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 90:
        time.sleep(0.5)
    print("[rt] auto_status:", rec.auto_status, flush=True)
    # 等 agent-browser 驱动：浏览器开页面 → 播放 → 导出 → 写 _rt_beat_export.json
    # 本进程阻塞等导出文件出现（默认 300s，--timeout 可调），随后关停
    export_path = HERE / "_rt_beat_export.json"
    if export_path.exists():
        export_path.unlink()
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        if export_path.exists():
            try:
                data = json.loads(export_path.read_text(encoding="utf-8"))
                print("[rt] export rows:", len(data) if isinstance(data, list) else "?", flush=True)
                break
            except Exception:
                pass
        time.sleep(2)
    else:
        print("[rt] export timeout (no file)", flush=True)
    try:
        server.stop()
    except Exception:
        pass
    print("[rt] server stopped", flush=True)


if __name__ == "__main__":
    main()
