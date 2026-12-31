# -*- coding: utf-8 -*-
"""RT 1500 轮阶段②：K3 known 匹配探针真机一趟采集。

持 RT.lock 跑生产臂（CPU 1x 预设 + MAHJONG_KNOWN_MATCH_PROBE=1）60-100s，
落盘探针 stats + 每帧明细。判据：tolerance_miss vs truly_new 占比决定 K1 改哪头。
纪律：跑完放锁；子进程 subprocess.run+timeout；零生产语义改动（探针默认 0 关）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "outputs" / "handoff_1500" / "RT"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "RT.lock"
CHILD = ROOT / ".venv" / "Scripts" / "python.exe"
SELF = Path(__file__).resolve()

START, END = 60.0, 100.0
VIDEO = "麻将素材1.mp4"
LOCK_TTL_S = 2 * 3600


def _lock_fresh(path: Path) -> bool:
    try:
        return time.time() - path.stat().st_mtime < LOCK_TTL_S
    except OSError:
        return False


def run_child(out_path: Path, start: float, end: float) -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
    sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))

    from mahjong import live_server as LS
    from mahjong.live_server import LiveServer

    # 子进程内开探针（会话级 flag_overrides 同样生效，这里直接写 TLS 快照兜底）
    os.environ["MAHJONG_KNOWN_MATCH_PROBE"] = "1"

    tmp_root = None
    server = None
    try:
        import tempfile
        tmp_root = tempfile.mkdtemp(prefix="mj_rt_1500_probe_")
        server = LiveServer(
            "127.0.0.1", 0,
            uploads_dir=str(ROOT / "data" / "uploads"),
            games_dir=str(Path(tmp_root) / "games"),
            learning_dir=str(Path(tmp_root) / "learning"),
        )
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name=os.environ.get("MAHJONG_AB_VIDEO", VIDEO),
            start=start, end=end, auto_enabled=True,
        )
        rec = server.get_session(sid)
        tw = time.monotonic()
        while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 90:
            time.sleep(0.5)
        wall0 = time.monotonic()
        while True:
            now = time.monotonic()
            t_video = start + (now - wall0)
            if t_video > end:
                break
            rec.target_t = t_video   # 驱动播放（与前端同款 0.38s 节奏）
            time.sleep(0.38)
        # 读探针 stats（engine 是单例：get_vision_engine()）
        from mahjong.vision_auto import get_vision_engine
        engine = get_vision_engine()
        stats = getattr(engine, "_known_match_probe_stats", None)
        payload = {"installed": bool(stats), "stats": None, "per_frame": []}
        if stats is not None:
            per_frame = [dict(x) for x in stats.get("_per_frame", [])]
            clean = {k: v for k, v in stats.items() if k != "_per_frame"}
            payload = {"installed": True, "stats": clean, "per_frame": per_frame}
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[child probe] -> {out_path} installed={payload['installed']}", flush=True)
    finally:
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
        if tmp_root:
            import shutil
            shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    import argparse
    sys.path.insert(0, str(ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--start", type=float, default=START)
    ap.add_argument("--end", type=float, default=END)
    args = ap.parse_args()

    HERE.mkdir(parents=True, exist_ok=True)
    if args.child:
        run_child(Path(args.out), args.start, args.end)
        return

    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in SLOT_DIR.iterdir() if p.is_file() and _lock_fresh(p)]
    if existing:
        raise SystemExit(f"CPU slot has unexpired lock(s): {existing}")
    out_path = HERE / "probe_known_match.json"
    LOCK_PATH.write_text(json.dumps({
        "owner": "RT_1500_probe", "pid": os.getpid(), "ts": time.time(),
        "seg": [START, END], "video": VIDEO,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_AB_VIDEO"] = VIDEO
        from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env
        env.update({k: str(v) for k, v in cpu_river_fast_rel_preset_env().items()})
        env["MAHJONG_KNOWN_MATCH_PROBE"] = "1"
        for k in ("MAHJONG_STRICT_LOCK_V2", "MAHJONG_SURGICAL_REFRESH", "MAHJONG_CLEAN_COPIES_FIXES",
                  "MAHJONG_RT_DETECT_SCHED", "MAHJONG_DEAD_TILE_REBIND", "MAHJONG_RELEASE_TO_GONE",
                  "MAHJONG_REID_POOL_HYGIENE", "MAHJONG_MISS_DECAY", "MAHJONG_RIVER_DISPLAY_HOLD",
                  "MAHJONG_DEAD_SLOT_LEDGER", "MAHJONG_OCCLUDED_KEEP", "MAHJONG_BLIND_FRAME_GUARD",
                  "MAHJONG_ML_R12_RELEASE"):
            env.setdefault(k, "0")
        r = subprocess.run(
            [str(CHILD), "-X", "utf8", str(SELF), "--child",
             "--out", str(out_path), "--start", str(START), "--end", str(END)],
            cwd=str(ROOT), env=env, timeout=600)
        if r.returncode != 0:
            raise SystemExit(f"child rc={r.returncode}")
        print(f"probe done: {out_path}", flush=True)
    finally:
        if LOCK_PATH.exists():
            try:
                meta = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
                if meta.get("owner") == "RT_1500_probe":
                    LOCK_PATH.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
