# -*- coding: utf-8 -*-
"""真实 1x 短窗取证：检查副露（碰/吃/杠）是否被当成打出的牌进入未归属/记牌。

用法: python trace_1x_meld.py START END OUT_JSON [preset]
每趟独立临时 learning_dir（不写用户 data/learning），轮询 /api/glasses 与 rec.auto_result。
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.live_server import LiveServer  # noqa: E402


def main() -> None:
    start = float(sys.argv[1])
    end = float(sys.argv[2])
    out_path = Path(sys.argv[3])
    preset = sys.argv[4] if len(sys.argv) > 4 else "cpu_river_fast_rel"

    from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env
    from mahjong.river_live_preset import cpu_river_preset_env

    if preset == "cpu_river_fast_rel":
        ov = cpu_river_fast_rel_preset_env()
    elif preset == "cpu_river_fast":
        ov = cpu_river_preset_env()
        ov["MAHJONG_RELEASE_DRIFTED_LOCK"] = "0"
    else:
        ov = {"MAHJONG_RIVER_STABILIZER": "1", "MAHJONG_RELEASE_DRIFTED_LOCK": "0",
              "MAHJONG_NORMAL_TABLE_MODE": "default"}
    ov["MAHJONG_RIVER_DISPLAY_HOLD"] = "0"
    ov["MAHJONG_SURGICAL_REFRESH"] = "0"
    ov["MAHJONG_STRICT_LOCK_V2"] = "0"

    tmp_root = tempfile.mkdtemp(prefix="mj_meld_trace_")
    server = LiveServer(
        "127.0.0.1", 0,
        uploads_dir=str(ROOT / "data" / "uploads"),
        games_dir=str(Path(tmp_root) / "games"),
        learning_dir=str(Path(tmp_root) / "learning"),
    )
    sid = server.create_glasses_session(
        "hainan_mahjong", video_name="麻将素材1.mp4",
        start=start, end=end, auto_enabled=True, flag_overrides=ov,
    )
    rec = server.get_session(sid)
    tw = time.monotonic()
    while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 120:
        time.sleep(0.5)
    samples = []
    seen_t = set()
    wall0 = time.monotonic()
    next_poll = wall0
    try:
        while True:
            now = time.monotonic()
            t_video = start + (now - wall0)
            if t_video > end:
                break
            if now >= next_poll:
                next_poll = now + 0.35
                url = f"{server.base_url}/api/glasses/{sid}?t={t_video:.3f}"
                view = None
                try:
                    with urllib.request.urlopen(url, timeout=15) as r:
                        view = json.loads(r.read().decode("utf-8"))
                except Exception as exc:
                    samples.append({"t": round(t_video, 3), "err": str(exc)})
                with rec.auto_lock:
                    ar = dict(rec.auto_result or {})
                rt = ar.get("t")
                entry = {"t": round(t_video, 3), "res_t": rt}
                if view is not None:
                    un = ((view.get("rivers") or {}).get("未归属") or {}).get("ordered") or []
                    entry["unowned"] = [(r.get("tile"), r.get("track_id")) for r in un]
                    entry["melds"] = [(m.get("action"), m.get("tile"), m.get("player"), m.get("source")) for m in (view.get("melds") or [])]
                if rt is not None and round(float(rt), 3) not in seen_t:
                    seen_t.add(round(float(rt), 3))
                    entry["res_melds"] = [(m.get("action"), m.get("tile"), m.get("player"), m.get("source")) for m in (ar.get("melds") or [])]
                    entry["hist"] = [
                        (r.get("tile"), [round(v) for v in (r.get("box") or [])], r.get("meld"), r.get("zone_source"))
                        for r in (ar.get("table_history") or [])
                    ]
                    entry["table_n"] = len(ar.get("table") or [])
                    entry["tracks"] = [
                        (r.get("tile"), [round(v) for v in (r.get("box") or [])], r.get("track_id"),
                         r.get("meld"), r.get("claimed"), r.get("zone"), round(float(r.get("first_t") or 0), 2),
                         bool(r.get("confirmed")), bool(r.get("tentative")), r.get("zone_source"))
                        for r in (ar.get("table_tracks") or [])
                    ]
                samples.append(entry)
            time.sleep(0.02)
    finally:
        try:
            server.shutdown()
        except Exception:
            pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(samples, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out_path, "samples", len(samples))


if __name__ == "__main__":
    main()
