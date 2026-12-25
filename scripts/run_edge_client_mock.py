# -*- coding: utf-8 -*-
"""模拟眼镜端客户端：周期拉取 HUD 增量/快照，只渲染极简文字牌名面板，并报告死牌保护统计。"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="模拟眼镜端文字 HUD 客户端")
    ap.add_argument("--url", required=True, help="盒子服务地址，如 http://127.0.0.1:8765")
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--poll-interval", type=float, default=0.15)
    args = ap.parse_args(argv)

    from mahjong.edge_link import EdgeBoxClient, HudMirror

    client = EdgeBoxClient(args.url, timeout=3.0)
    mirror = HudMirror()
    t0 = time.monotonic()
    last_ver = -1
    last_text = ""
    while True:
        now = time.monotonic()
        if args.duration > 0 and (now - t0) >= args.duration:
            break
        try:
            client.pull_hud(mirror)
        except Exception as exc:
            print(f"[warn] pull_hud failed: {exc}", flush=True)
        text = mirror.render_text_summary()
        if mirror.local_version != last_ver or text != last_text:
            print(f"[t={now - t0:05.2f}s v={mirror.local_version}] {text}", flush=True)
            last_ver = mirror.local_version
            last_text = text
        time.sleep(max(0.01, args.poll_interval))

    summary = {
        "final_version": int(mirror.local_version),
        "illegal_renames_total": int(mirror.illegal_renames_total),
        "illegal_removals_total": int(mirror.illegal_removals_total),
        "tile_counts": mirror.tile_counts(),
        "summary": mirror.render_text_summary(),
    }
    import json
    print("EDGE_CLIENT_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    main()
