# -*- coding: utf-8 -*-
"""RT 1710：用 sys.monitoring 抓 worker 主循环里 TypeError('Value after * ...') 的确切抛出位置。

原理：MONITORING_EVENT_DISPATCH? 不——用局部事件 PY_RAISE（per-instrumented-thread），在 worker
线程上监听所有异常抛出，打印 code name + line。只 print 不改变语义；跑 8 秒短段即得。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import mahjong.live_worker as LW
import mahjong.live_server as LS
from mahjong.live_server import LiveServer


def main() -> None:
    import tempfile
    tmp_root = tempfile.mkdtemp(prefix="mj_rt_1710_tb_")
    seen: list = []

    def on_py_raise(code):
        seen.append((code.co_qualname, time.time()))

    tool = 5
    sys.monitoring.use_tool_id(tool, "rt1710_raise_probe")
    try:
        def cb(code, exc_or_obj=None, *rest):
            seen.append((getattr(code, "co_qualname", getattr(code, "co_name", "?")),
                         type(exc_or_obj).__name__ if exc_or_obj is not None else "",
                         str(exc_or_obj)[:120] if exc_or_obj is not None else ""))


        sys.monitoring.register_callback(tool, sys.monitoring.events.RAISE, cb)
        sys.monitoring.set_events(tool, sys.monitoring.events.RAISE)

        server = LiveServer(
            "127.0.0.1", 0,
            uploads_dir=str(ROOT / "data" / "uploads"),
            games_dir=str(Path(tmp_root) / "games"),
            learning_dir=str(Path(tmp_root) / "learning"),
        )
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="麻将素材1.mp4",
            start=60.0, end=64.0, auto_enabled=True,
        )
        rec = server.get_session(sid)
        tw = time.monotonic()
        while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 60:
            time.sleep(0.4)
        wall0 = time.monotonic()
        while time.monotonic() - wall0 < 4.0:
            rec.target_t = 60.0 + (time.monotonic() - wall0)
            time.sleep(0.3)
        print("[probe] status:", rec.auto_status, "err:", (rec.auto_error or "")[:200])
        try:
            server.stop()
        except Exception:
            pass
        print("[probe] raises captured:", len(seen))
        for name, et, msg in seen[-25:]:
            print("  RAISE", name, et, msg)
    finally:
        sys.monitoring.free_tool_id(tool)
        import shutil
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
