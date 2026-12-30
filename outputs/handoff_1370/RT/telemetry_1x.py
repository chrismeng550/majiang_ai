# -*- coding: utf-8 -*-
"""RT 第十四轮：真机逐帧遥测采集（blink 情报战，纯只读旁路，零 mahjong/ 生产代码改动）。

持 RT.lock，跑生产臂（cpu_river_fast_rel）60–160s 一趟；逐帧记录：
  - t / fast / lag；
  - 桌面检测行数（white 门前往 rows_in、white 门后）；
  - motion 平移 px（estimate_motion 产物换算）；
  - 本帧触发的 OCCLUDED 迁移数（state: active→occluded）、新 track_id 数；
  - misses 分布（轨迹 misses 的直方图键值）；
  - 视图输出行数（table_history 全行）。
产出 outputs/handoff_1370/RT/telemetry.jsonl（帧级，一行一帧）。

纪律：禁 git 写、禁读留出段；跑完释放锁；不读 cache_dyn_280_320.pkl。
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "outputs" / "handoff_1370" / "RT"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "RT.lock"
CHILD = ROOT / ".venv" / "Scripts" / "python.exe"
SELF = Path(__file__).resolve()

START, END = 60.0, 160.0
VIDEO = "麻将素材1.mp4"
LOCK_TTL_S = 2 * 3600


def _lock_fresh(path: Path) -> bool:
    try:
        return time.time() - path.stat().st_mtime < LOCK_TTL_S
    except OSError:
        return False


def run_child(out_jsonl: Path, out_pass: Path, start: float, end: float) -> None:
    """子进程：生产臂预设跑一趟，同时只读旁路逐帧记录遥测。"""
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
    sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))

    import numpy as np
    from mahjong import live_server as LS
    from mahjong.live_server import LiveServer
    from mahjong.tm_geometry import warp_box

    # ---- 旁路 1：TableMemory.update 逐帧遥测（检测行数/misses 分布/迁移/新 tid）----
    tm_cls = LS.TableMemory
    orig_mem_update = tm_cls.update
    prev_centers: dict[int, tuple[float, float]] = {}

    def wrapped_mem_update(self, t, rows, **kw):
        tracks0 = dict(getattr(self, "_tracks", {}) or {})
        pre_states = {tid: str(getattr(tr, "state", "")) for tid, tr in tracks0.items()}
        pre_misses = {tid: int(getattr(tr, "misses", 0) or 0) for tid, tr in tracks0.items()}
        out = orig_mem_update(self, t, rows, **kw)
        try:
            tracks1 = dict(getattr(self, "_tracks", {}) or {})
            # 运动位移：全部存活轨迹的运动补偿平均平移（motion 已被 update 消费，这里用
            # 轨迹 box 的 warp 前后差重建；motion=None 记 0）
            motion = kw.get("motion")
            shift_px = None
            if motion is not None and tracks1:
                shifts = []
                for tr in tracks1.values():
                    b = getattr(tr, "box", None)
                    if not b or len(b) < 4:
                        continue
                    wb = warp_box(list(b), motion)
                    if wb is None:
                        continue
                    shifts.append(math.hypot((wb[0] + wb[2]) / 2 - (b[0] + b[2]) / 2,
                                             (wb[1] + wb[3]) / 2 - (b[1] + b[3]) / 2))
                if shifts:
                    shift_px = round(sum(shifts) / len(shifts), 2)
            occluded_mig = sum(1 for tid, tr in tracks1.items()
                               if pre_states.get(tid) == "active" and str(getattr(tr, "state", "")) == "occluded")
            new_tids = sum(1 for tid in tracks1 if tid not in tracks0)
            misses: dict[int, int] = {}
            for tid, tr in tracks1.items():
                m = int(getattr(tr, "misses", 0) or 0)
                misses[m] = misses.get(m, 0) + 1
            delta_miss = sum(max(0, int(getattr(tr, "misses", 0) or 0) - pre_misses.get(tid, 0))
                             for tid, tr in tracks1.items())
            rec = {
                "kind": "mem_update", "t": round(float(t), 3),
                "fast": bool(kw.get("fast")), "n_rows": len(rows or ()),
                "shift_px": shift_px,
                "occluded_mig": occluded_mig, "new_tids": new_tids,
                "misses_hist": {str(k): v for k, v in sorted(misses.items())},
                "delta_miss": delta_miss, "n_tracks": len(tracks1),
            }
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass
        return out

    tm_cls.update = wrapped_mem_update

    # ---- 旁路 2：white 门前后行数（_white_fixture_reject 在 vision_analyze 内调用，包其模块绑定）----
    from mahjong import vision_analyze as _VA
    orig_white = _VA._white_fixture_reject

    def wrapped_white(rows, *a, **kw):
        n_before = len(rows or ())
        out_rows, meta = orig_white(rows, *a, **kw)
        try:
            with out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"kind": "white_gate", "t_seen": round(time.time() % 1e6, 3),
                                    "n_before": n_before, "n_after": len(out_rows or ())},
                                   ensure_ascii=False) + "\n")
        except Exception:
            pass
        return out_rows, meta

    _VA._white_fixture_reject = wrapped_white

    # ---- 旁路 3：视图输出行数（复用 COORD 同款 tail view 包装）----
    orig_tail = LS._apply_river_tail_view

    def wrapped_tail(record, hist_out, **kw):
        out = orig_tail(record, hist_out, **kw)
        try:
            with out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"kind": "tail_view", "t": round(float(kw.get("t") or 0.0), 3),
                                    "n_in": len(hist_out or ()), "n_out": len(out or ())},
                                   ensure_ascii=False) + "\n")
        except Exception:
            pass
        return out

    LS._apply_river_tail_view = wrapped_tail

    tmp_root = None
    server = None
    try:
        import tempfile
        tmp_root = tempfile.mkdtemp(prefix="mj_rt_1370_telemetry_")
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
        next_poll = wall0
        raw_by_res_t: dict[float, tuple[float, list]] = {}
        lags: list[float] = []
        while True:
            now = time.monotonic()
            t_video = start + (now - wall0)
            if t_video > end:
                break
            if now >= next_poll:
                next_poll = now + 0.38
                url = f"{server.base_url}/api/glasses/{sid}?t={t_video:.3f}"
                try:
                    import urllib.request
                    with urllib.request.urlopen(url, timeout=15) as r:
                        v = json.loads(r.read().decode("utf-8"))
                except Exception:
                    time.sleep(0.02)
                    continue
                with rec.auto_lock:
                    ar = dict(rec.auto_result or {})
                rt = ar.get("t")
                if rt is not None and ar.get("table_history") is not None:
                    rt = float(rt)
                    rows = []
                    for r0 in (ar.get("table_history") or []):
                        if not isinstance(r0, dict):
                            continue
                        b = r0.get("box") or []
                        if len(b) < 4:
                            continue
                        rows.append({"tile": str(r0.get("tile") or ""),
                                     "box": [round(float(x), 2) for x in b[:4]],
                                     "track_id": r0.get("track_id")})
                    raw_by_res_t[round(rt, 4)] = (rt, rows)
                    lags.append(t_video - rt)
            time.sleep(0.02)
        frames = [[t, rows] for t, rows in sorted(raw_by_res_t.values(), key=lambda x: x[0])]
        import dead_ledger_eval_lib as L
        s = L.eval_frames(frames, (start, end))
        summary = {
            "mode": "telemetry_prod", "seg": [start, end], "video": VIDEO,
            "n_raw_frames": len(frames), "lag_mean": round(sum(lags) / max(1, len(lags)), 3),
            "P": round(s["precision"], 4), "R": round(s["recall"], 4), "Top1": round(s["top1"], 4),
            "churn": s["churn"],
        }
        out_pass.write_text(json.dumps({"summary": summary, "frames": frames},
                                       ensure_ascii=False), encoding="utf-8")
        print(f"[child telemetry] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    finally:
        tm_cls.update = orig_mem_update
        _VA._white_fixture_reject = orig_white
        LS._apply_river_tail_view = orig_tail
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
    ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--out-pass", default="")
    ap.add_argument("--start", type=float, default=START)
    ap.add_argument("--end", type=float, default=END)
    args = ap.parse_args()

    HERE.mkdir(parents=True, exist_ok=True)
    if args.child:
        run_child(Path(args.out_jsonl), Path(args.out_pass), args.start, args.end)
        return

    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in SLOT_DIR.iterdir() if p.is_file() and _lock_fresh(p)]
    if existing:
        raise SystemExit(f"CPU slot has unexpired lock(s), refusing to start: {existing}")
    jsonl = HERE / "telemetry.jsonl"
    pass_path = HERE / "telemetry_pass.json"
    if jsonl.exists():
        jsonl.unlink()
    LOCK_PATH.write_text(json.dumps({
        "owner": "RT_1370_telemetry", "pid": os.getpid(), "ts": time.time(),
        "seg": [START, END], "video": VIDEO,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_AB_VIDEO"] = VIDEO
        from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env
        env.update({k: str(v) for k, v in cpu_river_fast_rel_preset_env().items()})
        for k in ("MAHJONG_STRICT_LOCK_V2", "MAHJONG_SURGICAL_REFRESH", "MAHJONG_CLEAN_COPIES_FIXES",
                  "MAHJONG_RT_DETECT_SCHED", "MAHJONG_DEAD_TILE_REBIND", "MAHJONG_RELEASE_TO_GONE",
                  "MAHJONG_REID_POOL_HYGIENE", "MAHJONG_MISS_DECAY", "MAHJONG_RIVER_DISPLAY_HOLD",
                  "MAHJONG_DEAD_SLOT_LEDGER", "MAHJONG_OCCLUDED_KEEP", "MAHJONG_BLIND_FRAME_GUARD"):
            env.setdefault(k, "0")
        env.setdefault("MAHJONG_ML_R12_RELEASE", "0")
        env.setdefault("MAHJONG_ML_R12_REID_EVIDENCE", "1")
        r = subprocess.run(
            [str(CHILD), "-X", "utf8", str(SELF), "--child",
             "--out-jsonl", str(jsonl), "--out-pass", str(pass_path),
             "--start", str(START), "--end", str(END)],
            cwd=str(ROOT), env=env, timeout=600)
        if r.returncode != 0:
            raise SystemExit(f"child rc={r.returncode}")
        print(f"telemetry done: {jsonl}", flush=True)
    finally:
        if LOCK_PATH.exists():
            try:
                meta = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
                if meta.get("owner") == "RT_1370_telemetry":
                    LOCK_PATH.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
