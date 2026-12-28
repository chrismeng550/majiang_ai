# -*- coding: utf-8 -*-
"""一键启动本机 CPU 加速牌河预设的智能眼镜大屏（独立进程、不经过 Streamlit）。

默认使用 mahjong.river_live_preset.cpu_river_preset_env() 推荐预设（经会话级 flag_overrides 传入），
从 60s 起播（也可命令行指定 --start / --end / --preset prod_default 对照；--video 指定 data/uploads 下视频名）。
学习库与牌局目录默认使用独立临时目录，不读写用户 data/learning/corrections.db。
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.live_server import LiveServer  # noqa: E402
from mahjong.river_live_preset import cpu_river_preset_env  # noqa: E402


def cpu_river_fast_rel_ov() -> dict[str, str]:
    from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env
    return cpu_river_fast_rel_preset_env()


def prod_default_ov() -> dict[str, str]:
    return {
        "MAHJONG_RIVER_STABILIZER": "1",
        "MAHJONG_RIVER_DISPLAY_HOLD": "0",
        "MAHJONG_CPU_SPEEDUP": "0",
        "MAHJONG_CLEAN_COPIES_FIXES": "0",
        "MAHJONG_SURGICAL_REFRESH": "0",
        "MAHJONG_HAND_RECHECK_GAP": "1.2",
        "MAHJONG_HAND_V2_GAP_S": "0.6",
        "MAHJONG_ROI_GAP": "1.0",
        "MAHJONG_NORMAL_TABLE_MODE": "default",
        "MAHJONG_FAST_BUCKET_FIX": "0",
        "MAHJONG_LOCK_RECHECK": "0",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="麻将素材1.mp4")
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=140.0)
    ap.add_argument("--preset", choices=["cpu_river_fast", "cpu_river_fast_rel", "prod_default"], default="cpu_river_fast_rel")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--port", type=int, default=0, help="0=自动分配空闲端口（默认，避免与旧服务冲突）")
    args = ap.parse_args()

    if args.preset == "cpu_river_fast_rel":
        preset_ov = cpu_river_fast_rel_ov()
    elif args.preset == "cpu_river_fast":
        preset_ov = cpu_river_preset_env()
        preset_ov["MAHJONG_RELEASE_DRIFTED_LOCK"] = "0"
    else:
        preset_ov = prod_default_ov()
        preset_ov["MAHJONG_RELEASE_DRIFTED_LOCK"] = "0"
    # 硬保持默认关候选不偷开
    preset_ov["MAHJONG_RIVER_DISPLAY_HOLD"] = "0"
    preset_ov["MAHJONG_SURGICAL_REFRESH"] = "0"
    preset_ov["MAHJONG_STRICT_LOCK_V2"] = "0"

    tmp_root = tempfile.mkdtemp(prefix="mj_cpu_fast_glasses_")
    server = LiveServer(
        "127.0.0.1", int(args.port),
        uploads_dir=str(ROOT / "data" / "uploads"),
        games_dir=str(Path(tmp_root) / "games"),
        learning_dir=str(Path(tmp_root) / "learning"),
    )
    sid = server.create_glasses_session(
        "hainan_mahjong",
        video_name=args.video,
        start=float(args.start),
        end=float(args.end),
        auto_enabled=True,
        flag_overrides=preset_ov,
    )
    url = f"{server.base_url}/glasses/{sid}"
    print("=" * 72, flush=True)
    print(f"智能眼镜大屏已启动（预设={args.preset}，窗口 {args.start:.1f}–{args.end:.1f}s）", flush=True)
    print(f"地址：{url}", flush=True)
    print("按 Ctrl+C 停止服务（临时学习库不触碰用户 corrections.db）。", flush=True)
    print("=" * 72, flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            server.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
