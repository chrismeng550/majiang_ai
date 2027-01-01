# -*- coding: utf-8 -*-
"""RT 1710-R2：真机 lag 三构成采集（前端 performance.now 打点）。

起一个 LiveServer（60–160s 段，auto 开），打印 HUD URL（含 ?beatprobe=1&autoplay=1）。
前端埋点在 glasses_js.py（?beatprobe=1 才启用，生产 URL 不带参数行为等价）。
浏览器侧由 agent-browser 驱动：打开 URL → 等 N 秒 → 导出 window.__RT_BEAT → 落盘。
"""
from __future__ import annotations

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
    sys.path.insert(0, str(ROOT))
    from mahjong.live_server import LiveServer

    server = LiveServer(
        "127.0.0.1", 8791,
        uploads_dir=str(ROOT / "data" / "uploads"),
        games_dir=str(HERE / "_rt_beat_games"),
        learning_dir=str(HERE / "_rt_beat_learning"),
    )
    sid = server.create_glasses_session(
        "hainan_mahjong", video_name=VIDEO,
        start=START, end=END, auto_enabled=True,
    )
    url = f"http://127.0.0.1:8791/glasses/{sid}?beatprobe=1&autoplay=1"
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
    # 等 agent-browser 驱动：浏览器开页面 → 播放 60s → 导出 → 写 _rt_beat_export.json
    # 本进程阻塞等导出文件出现（最多 300s），随后关停
    export_path = HERE / "_rt_beat_export.json"
    if export_path.exists():
        export_path.unlink()
    deadline = time.monotonic() + 300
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
