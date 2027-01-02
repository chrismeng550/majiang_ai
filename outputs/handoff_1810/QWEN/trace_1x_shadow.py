# -*- coding: utf-8 -*-
"""真机 1x 影子采集单趟（Qwen 1810 轮第三轮交付，判据段 60–160s）。

口径：
- preset=cpu_river_fast_rel（工作台默认），wall-paced 1x 追帧 /api/glasses；
- MAHJONG_EVENT_LAYER_SHADOW 由本进程环境变量控制（on/off 两趟同段）；
- 影子证据/表落 MAHJONG_EVENT_SHADOW_LOG_DIR（=本趟 out 目录），不写 data/；
- 临时 learning_dir / games_dir（严禁写用户学习库）；
- 红线 assert：判据段 60≤start<end≤160，holdout 280–320 禁入。

用法:
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/trace_1x_shadow.py \
      --mode on|off --start 60 --end 160 --out outputs/handoff_1810/QWEN/trace1x/on
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("on", "off"), required=True)
ap.add_argument("--start", type=float, default=60.0)
ap.add_argument("--end", type=float, default=160.0)
ap.add_argument("--out", required=True)
ap.add_argument("--stride", type=int, default=1,
                help="Qwen R9：影子降频步长（mode=on 时透传 MAHJONG_EVENT_SHADOW_STRIDE；off 趟恒 1 作吞吐基线）")
ap.add_argument("--allow-ext", action="store_true",
                help="Qwen R14：扩段白名单（放行 360-460 扩段）；默认不开=判据段 60-160 封线逐字节不变")
args = ap.parse_args()

start, end = float(args.start), float(args.end)
if args.allow_ext:
    # 扩段白名单：{60-160 判据段} 或 {360-460 扩段}；严禁跨越 holdout 280-320（区间不得与 [280,320] 相交）
    ok_seg = (60.0 <= start < end <= 160.0) or (360.0 <= start < end <= 460.0)
    assert ok_seg, "扩段白名单：只许 60–160 或 360–460"
    assert not (start < 320.0 and end > 280.0), "holdout 280-320 禁跨越"
else:
    assert 60.0 <= start < end <= 160.0, "判据段封线：只许 60–160"
    assert not (280.0 <= start <= 320.0 or 280.0 <= end <= 320.0), "holdout 禁入"

os.environ["MAHJONG_EVENT_LAYER_SHADOW"] = "1" if args.mode == "on" else "0"
stride = int(args.stride) if args.mode == "on" else 1
os.environ["MAHJONG_EVENT_SHADOW_STRIDE"] = str(max(1, stride))
out_dir = Path(args.out).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
if args.mode == "on":
    os.environ["MAHJONG_EVENT_SHADOW_LOG_DIR"] = str(out_dir)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env  # noqa: E402

ov = cpu_river_fast_rel_preset_env()
ov["MAHJONG_RIVER_DISPLAY_HOLD"] = "0"
ov["MAHJONG_SURGICAL_REFRESH"] = "0"
ov["MAHJONG_STRICT_LOCK_V2"] = "0"

tmp_root = tempfile.mkdtemp(prefix="mj_shadow_trace_")
from mahjong.live_server import LiveServer  # noqa: E402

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
while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 150:
    time.sleep(0.5)
status0 = rec.auto_status

samples: list[dict] = []
seen_t: set[float] = set()
wall0 = time.monotonic()
next_poll = wall0
n_poll = 0
n_err = 0
greedy_final = None
greedy_final_t = None
try:
    while True:
        now = time.monotonic()
        t_video = start + (now - wall0)
        if t_video > end:
            break
        if now >= next_poll:
            next_poll = now + 0.35
            n_poll += 1
            url = f"{server.base_url}/api/glasses/{sid}?t={t_video:.3f}"
            view = None
            try:
                with urllib.request.urlopen(url, timeout=15) as r:
                    view = json.loads(r.read().decode("utf-8"))
            except Exception as exc:
                n_err += 1
                samples.append({"t": round(t_video, 3), "err": str(exc)})
            with rec.auto_lock:
                ar = dict(rec.auto_result or {})
            rt = ar.get("t")
            entry = {"t": round(t_video, 3), "res_t": rt}
            if view is not None:
                entry["melds"] = [(m.get("action"), m.get("tile"), m.get("player"), m.get("source"))
                                  for m in (view.get("melds") or [])]
            if rt is not None and round(float(rt), 3) not in seen_t:
                seen_t.add(round(float(rt), 3))
                hist = ar.get("table_history") or []
                greedy_final = [
                    (str(r.get("tile")), r.get("track_id"), r.get("seq"),
                     round(float(r.get("first_t") or 0), 3), bool(r.get("claimed")),
                     str(r.get("owner") or r.get("zone") or ""), str(r.get("owner_source") or r.get("zone_source") or ""))
                    for r in hist
                ]
                greedy_final_t = round(float(rt), 3)
            samples.append(entry)
        time.sleep(0.02)
finally:
    wall_total = time.monotonic() - wall0

hook = getattr(rec, "_event_shadow_hook", None)
hook_final = None
shadow_tables = None
tables_sha = ""
shadow_summary = None
timing = {"n": 0}
# 先停 server（含 worker 线程）再 finalize：消除"finalize 时 worker 仍在喂帧"的 dump 竞态
try:
    server.shutdown()
except Exception:
    pass
# 再等 evidence 行数稳定（worker daemon 最后一帧可能已在 apply 中，写日志收尾）
if hook is not None:
    prev_n = -1
    for _ in range(60):  # 最多 ~6s：连续两次 evidence 计数一致才收
        n_now = hook._evidence_n
        if n_now == prev_n and n_now > 0:
            break
        prev_n = n_now
        time.sleep(0.1)
if hook is not None:
    try:
        hook_final = hook.finalize()
        timing = hook.timing_stats()
        shadow_tables = hook.shadow.dump_tables()
        tables_sha = hook_final.get("shadow_tables_sha256", "")
        shadow_summary = hook_final.get("summary")
    except Exception as exc:
        hook_final = {"error": f"finalize failed: {type(exc).__name__}: {exc}"}

out = {
    "mode": args.mode,
    "seg": [start, end],
    "preset": "cpu_river_fast_rel",
    "flag_event_layer_shadow": os.environ.get("MAHJONG_EVENT_LAYER_SHADOW"),
    "flag_event_shadow_stride": os.environ.get("MAHJONG_EVENT_SHADOW_STRIDE"),
    "auto_status0": status0,
    "wall_total_s": round(wall_total, 2),
    "n_poll": n_poll,
    "n_err": n_err,
    "n_worker_frames": len(seen_t),  # worker 完成的 auto 帧数（吞吐口径）
    "worker_fps": round(len(seen_t) / max(1e-6, wall_total), 3),
    "greedy_final_t": greedy_final_t,
    "greedy_final": greedy_final,
    "hook": hook_final,
    "hook_timing_ms": timing,
    "shadow_tables_sha256": tables_sha,
    "shadow_summary": shadow_summary,
}
(out_dir / f"trace_meta_{args.mode}.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
if shadow_tables is not None:
    (out_dir / f"shadow_tables_{args.mode}.json").write_text(
        json.dumps(shadow_tables, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k not in ("greedy_final",)}, ensure_ascii=False)[:2000])
