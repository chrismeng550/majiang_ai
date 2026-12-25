# -*- coding: utf-8 -*-
"""盒子/随身推理端启动脚本（路线 A）。

示例（假引擎联调，不加载任何视觉模型）：
  .venv/Scripts/python.exe -X utf8 scripts/run_edge_box.py --engine mock --port 0 --duration 3

--engine real 仅供主会话在独占机器时段接入真实模型时使用（本脚本作者未执行 real 分支）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class MockEngine:
    """确定性假引擎：返回 4 个中央牌河位置的固定牌名行，接收任意 kwargs 与可选参数。"""

    TILES = ("发财", "红中", "9万", "西风")

    def analyze_frame(self, frame, rules, **kwargs):
        table = []
        for i, tile in enumerate(self.TILES):
            cx = 860 + i * 100
            cy = 460
            table.append({
                "tile": tile, "box": [cx - 50, cy - 30, cx + 50, cy + 30],
                "conf": 0.95, "det_conf": 0.96, "sharpness": 500.0, "quality": 1.0,
                "cls_tile": tile, "det_tile": tile,
            })
        return {"table": table, "hand": [], "hand_tiles": []}


class MockFrameSource:
    """持续生成的模拟摄像头源：按 fps 节流，每隔约 0.4s 在 ROI 内改变一次亮度供 FrameGate 触发。"""

    def __init__(self, fps: float = 12.0, shape: tuple[int, int, int] = (360, 640, 3)) -> None:
        import numpy as np
        self.np = np
        self.fps = float(fps)
        self.shape = shape
        self._t0 = time.monotonic()
        self._closed = False

    def open(self) -> None:
        self._t0 = time.monotonic()
        self._closed = False

    def read(self):
        if self._closed:
            return None
        now = time.monotonic()
        media_t = now - self._t0
        # 按帧率节流
        next_t = self._t0 + (int(media_t * self.fps) + 1) / self.fps
        sleep_s = next_t - time.monotonic()
        if sleep_s > 0:
            time.sleep(min(sleep_s, 0.05))
        now = time.monotonic()
        frame = self.np.full(self.shape, 20, dtype=self.np.uint8)
        level = int((now - self._t0) / 0.4) % 4
        frame[100:220, 180:480] = 20 + level * 35  # ROI 内阶梯亮度变化
        return frame, now, now - self._t0

    def close(self) -> None:
        self._closed = True


def _make_source(source_spec: str, speed: float):
    if source_spec == "mock":
        return MockFrameSource()
    if source_spec.startswith("camera:"):
        from mahjong.edge_link import CameraSource
        dev = int(source_spec.split(":", 1)[1])
        return CameraSource(dev)
    if source_spec.startswith("rtsp:") or source_spec.startswith("http"):
        from mahjong.edge_link import CameraSource
        return CameraSource(source_spec)
    if source_spec.startswith("video:"):
        from mahjong.edge_link import VideoFileSource
        return VideoFileSource(source_spec[6:], speed=speed)
    raise ValueError(f"不支持的 --source: {source_spec}")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="路线 A 端边协同盒子端")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--source", default="mock")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--engine", choices=("mock", "real"), default="mock")
    ap.add_argument("--duration", type=float, default=10.0, help="<=0 表示一直运行到 Ctrl+C")
    ap.add_argument("--use-gate", type=int, default=1, choices=(0, 1))
    args = ap.parse_args(argv)

    from mahjong.edge_link import (
        BoxWorker, EdgeBoxClient, EdgeBoxHTTPServer, FrameGate, HudMirror,
        LedgerHistoryAdapter, SourcePump,
    )

    pump = SourcePump(_make_source(args.source, args.speed))

    if args.engine == "mock":
        engine = MockEngine()
        rules = {"rule_id": "mock"}
        try:
            from mahjong.dead_ledger import DeadLedger
            ledger = DeadLedger()
        except Exception:
            ledger = None
    else:
        # real 分支：由主会话在独占机器时段验收，不在 mock 测试中运行
        from mahjong.vision_auto import get_vision_engine
        from mahjong.glasses import load_ruleset_config
        engine = get_vision_engine()
        engine.warmup()
        rules = load_ruleset_config("hainan_mahjong")
        ledger = None

    if ledger is None:
        try:
            from mahjong.dead_ledger import DeadLedger
            ledger = DeadLedger()
        except Exception:
            from mahjong.table_memory import TableMemory
            from mahjong.tiles import BASIC_TILE_NAMES
            mem = TableMemory({str(t): 4 for t in BASIC_TILE_NAMES}, ownership=False)
            ledger = LedgerHistoryAdapter(mem)

    gate = FrameGate() if args.use_gate else None
    worker = BoxWorker(pump, engine=engine, rules=rules, ledger=ledger, gate=gate)
    server = EdgeBoxHTTPServer(args.host, args.port, worker=worker, sync_process=False)
    server.start()
    pump.start()
    worker.start()

    host, port = server.address
    print(f"EDGE_BOX_LISTENING host={host} port={port} engine={args.engine}", flush=True)

    client = EdgeBoxClient(f"http://{host}:{port}", timeout=3.0)
    mirror = HudMirror()
    t0 = time.monotonic()
    last_ver = -1
    try:
        while True:
            elapsed = time.monotonic() - t0
            if args.duration > 0 and elapsed >= args.duration:
                break
            try:
                client.pull_hud(mirror)
            except Exception:
                pass
            if mirror.local_version != last_ver:
                last_ver = mirror.local_version
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            client.pull_hud(mirror)
        except Exception:
            pass
        worker.stop()
        pump.stop(timeout=1.0)
        server.stop()

    summary = {
        "port": int(port),
        "engine": args.engine,
        "n_inferred": int(worker.n_inferred),
        "n_gate_skipped": int(worker.n_gate_skipped),
        "ledger_version": int(worker.hud_log.current_version),
        "client_version": int(mirror.local_version),
        "client_summary": mirror.render_text_summary(),
        "errors": int(worker.errors),
    }
    print("EDGE_BOX_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    main()
