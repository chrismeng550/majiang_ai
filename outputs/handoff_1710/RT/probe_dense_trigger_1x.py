# -*- coding: utf-8 -*-
"""RT 1710-R4/R7：dense 触发条件链插桩（只测量不改语义）。

R4：定位 0 触发原因（结论=生产 GAPS 未来偏移被铁律守卫全杀，grabbed 恒 0；DS R5 已修）。
R7 扩展（派工单任务 1/2）：逐事件 break 点归因 + per-event win 长度。
  - break 点三类：lag_break（target_t - t > PLAY_DENSE_MAX_LAG+0.8 → break 跳出 gap 循环）
                / seek_fail（_aux_read 返回 None → break）
                / interval_skip（本帧未到判据即被 run_t-last_play_dense_t<2.0 短路——在 nd_call=False 帧上体现）
  - win 长度：包装 _dense_frames_tail（live_sync 搬入 live_server globals），每次调用记录
    len(win) 与构成（追拍帧数 vs 主帧数），落在触发帧行上——origin len(win)>=3 触发率。
复用 probe_e2e_beat_1x.py 的子进程结构，但不复用其计时包装（互不干扰）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "outputs" / "handoff_1710" / "RT"
CHILD = ROOT / ".venv" / "Scripts" / "python.exe"
SELF = Path(__file__).resolve()


def run_child(out_jsonl: Path, start: float, end: float) -> None:
    sys.path.insert(0, str(ROOT))
    import mahjong.live_worker as LW
    import mahjong.live_server as LS
    from mahjong.live_server import LiveServer
    from mahjong.video import VideoFrameReader

    cur: dict = {}
    stats: list = []
    aux_log: list = []   # (wall, ts) 每次 reader_aux 读取（seq>0 实例）
    aux_results: list = []  # (wall, ts, ok) ok=False = _aux_read 返回 None（seek 失败）
    win_log: list = []   # (wall, len_win) 每次 _dense_frames_tail 调用

    # 0) read_at 实例分流：主 reader seq=0（主帧），reader_aux seq>0（dense 追拍）
    orig_vfr_init = VideoFrameReader.__init__
    vfr_seq = {"n": 0}

    def wrapped_vfr_init(self, *a, **kw):
        orig_vfr_init(self, *a, **kw)
        try:
            self._rt_probe_seq = vfr_seq["n"]
            vfr_seq["n"] += 1
        except Exception:
            self._rt_probe_seq = -1

    VideoFrameReader.__init__ = wrapped_vfr_init

    orig_read_at = VideoFrameReader.read_at

    def wrapped_read_at(self, ts):
        out = orig_read_at(self, ts)
        if getattr(self, "_rt_probe_seq", 0) > 0:
            w = round(time.time(), 3)
            ok = out is not None
            aux_log.append((w, round(float(ts), 3)))
            aux_results.append((w, round(float(ts), 3), ok))
            if not ok:
                cur["seek_fail_n"] = cur.get("seek_fail_n", 0) + 1   # R7：seek 失败计数
        return out

    VideoFrameReader.read_at = wrapped_read_at

    # R7：win 长度记录（_dense_frames_tail 在 live_server globals，包装可拦截）
    orig_dft = getattr(LS, "_dense_frames_tail", None)

    def wrapped_dft(frames):
        out = orig_dft(frames)
        try:
            win_log.append((round(time.time(), 3), len(out or [])))
        except Exception:
            pass
        return out

    if orig_dft is not None:
        LS._dense_frames_tail = wrapped_dft

    # R5 增强：记录每帧 run_t 近似值（store 的 t）供 aux 对齐——trig 行 t 即主帧 t
    # 未来帧违规判定：aux(ts) 所属事件的触发帧 t_trig 需满足 ts <= t_trig + 1e-6

    # 1) 包装 dense 判据函数本体：记录每次调用入参/返回
    orig_new_discard = LS._has_new_discard_track

    def wrapped_new_discard(res, t):
        out = orig_new_discard(res, t)
        tracks = (res or {}).get("table_tracks") or []
        n_new = 0
        first_t_min_diff = None
        for r in tracks:
            try:
                ft = float(r.get("first_t") or -1e9)
                d = abs(ft - float(t))
                if first_t_min_diff is None or d < first_t_min_diff:
                    first_t_min_diff = d
                if d <= 0.06 and not r.get("meld") and not r.get("claimed") \
                        and str(r.get("zone_source") or "") != "meld_zone":
                    n_new += 1
            except (TypeError, ValueError):
                pass
        cur["nd_call"] = cur.get("nd_call", 0) + 1
        cur["nd_ret"] = bool(out)
        cur["n_new_tracks"] = n_new
        cur["min_first_t_diff"] = round(first_t_min_diff, 3) if first_t_min_diff is not None else None
        cur["n_tracks"] = len(tracks)
        if out:
            cur["dense_triggered"] = 1
        return out

    LS._has_new_discard_track = wrapped_new_discard

    # 2) 包装 _store（dense 判据在 _store 之后）逐帧落行
    orig_store = LW._store_stage

    def wrapped_store(record_, res, bucket, fast, t=None, input_t=None):
        cur["t"] = float(t or 0.0)
        cur["fast"] = bool(fast)
        cur["target"] = float(getattr(record_, "target_t", 0.0) or 0.0)
        # R7：lag break 判据原始量（target_t - t > PLAY_DENSE_MAX_LAG+0.8 = 2.3 → break）
        cur["lag_ms"] = round((cur["target"] - cur["t"]) * 1000.0, 1)
        out = orig_store(record_, res, bucket, fast, t, input_t)
        row = dict(cur)
        row["wall"] = round(time.time(), 3)
        # R7：本帧后的 win 调用（dense 段在 store 后）归属到本行——落行时点晚于 win，
        # 改为下帧落行时带上本帧 wall 后 1s 内的 win 长度。此处先存 wall。
        stats.append(row)
        cur.clear()
        return out

    LW._store_stage = wrapped_store

    # 3) _auto_worker 异常捕获
    orig_worker = LS._auto_worker

    def wrapped_worker(*a, **kw):
        try:
            return orig_worker(*a, **kw)
        except BaseException:
            import traceback
            print("[mini-dense-tb] worker crashed:\n" + traceback.format_exc(), flush=True)
            raise

    LS._auto_worker = wrapped_worker

    refs = [
        (LS, "_has_new_discard_track", orig_new_discard),
        (LW, "_store_stage", orig_store),
        (LS, "_auto_worker", orig_worker),
        (VideoFrameReader, "__init__", orig_vfr_init),
        (VideoFrameReader, "read_at", orig_read_at),
    ]
    if orig_dft is not None:
        refs.append((LS, "_dense_frames_tail", orig_dft))

    tmp_root = None
    server = None
    try:
        import tempfile
        tmp_root = tempfile.mkdtemp(prefix="mj_rt_r4_denseprobe_")
        server = LiveServer(
            "127.0.0.1", 0,
            uploads_dir=str(ROOT / "data" / "uploads"),
            games_dir=str(Path(tmp_root) / "games"),
            learning_dir=str(Path(tmp_root) / "learning"),
        )
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name=os.environ.get("MAHJONG_AB_VIDEO", "麻将素材1.mp4"),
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
            rec.target_t = t_video
            time.sleep(0.30)
        with out_jsonl.open("w", encoding="utf-8") as f:
            for row in stats:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        # 汇总
        n = len(stats)
        n_call = sum(1 for r in stats if r.get("nd_call"))
        n_new = sum(1 for r in stats if r.get("n_new_tracks", 0) > 0)
        n_ret_true = sum(1 for r in stats if r.get("nd_ret"))
        n_fast = sum(1 for r in stats if r.get("fast"))
        n_trig = sum(1 for r in stats if r.get("dense_triggered"))
        # s5 aux 真实读取：全局 aux_log + 每触发事件的 grabs（触发帧 store 后 1s 内的 aux 读取）
        trig_walls = [r["wall"] for r in stats if r.get("dense_triggered")]
        grabs_per_event = []
        for w in trig_walls:
            grabs_per_event.append(sum(1 for (aw, _ts) in aux_log if w <= aw <= w + 1.5))
        # R7：逐事件归因——每触发帧 wall 后 1.5s 窗口内的：
        #   seek_fail（_aux_read None 次数）、win_len（_dense_frames_tail 返回长度）、
        #   lag_break（触发帧 lag > 2.3s）
        per_event = []
        for r in [x for x in stats if x.get("dense_triggered")]:
            w = r["wall"]
            sf = sum(1 for (aw, _ts, ok) in aux_results if w <= aw <= w + 1.5 and not ok)
            wins = [ln for (ww, ln) in win_log if w <= ww <= w + 1.5]
            lag_break = (r.get("lag_ms", 0.0) / 1000.0) > 2.3
            per_event.append({
                "t": round(r["t"], 2),
                "grabbed": sum(1 for (aw, _ts) in aux_log if w <= aw <= w + 1.5),
                "seek_fail": sf,
                "win_lens": wins,
                "lag_ms": r.get("lag_ms"),
                "lag_break": lag_break,
            })
        n_win_ge3 = sum(1 for p in per_event for ln in p["win_lens"] if ln >= 3)
        n_win_calls = sum(len(p["win_lens"]) for p in per_event)
        print(json.dumps({
            "frames": n, "nd_called_frames": n_call, "frames_with_new_track": n_new,
            "nd_true_frames": n_ret_true, "fast_frames": n_fast, "dense_triggered": n_trig,
            "aux_reads_total": len(aux_log),
            "aux_attempts_total": len(aux_results),
            "seek_fail_total": sum(1 for (_w, _ts, ok) in aux_results if not ok),
            "grabs_per_event": grabs_per_event,
            "per_event": per_event,
            "win_calls_total": len(win_log),
            "win_ge3_rate": {"ge3": n_win_ge3, "total": n_win_calls,
                             "rate": round(n_win_ge3 / n_win_calls, 3) if n_win_calls else None},
        }, ensure_ascii=False), flush=True)
        # min_first_t_diff 分布（nd_called 帧中）
        diffs = sorted(r["min_first_t_diff"] for r in stats if r.get("min_first_t_diff") is not None)
        if diffs:
            import statistics
            print(json.dumps({"min_first_t_diff": {"p50": statistics.median(diffs), "min": diffs[0],
                                                   "p10": diffs[len(diffs)//10], "n": len(diffs)}},
                             ensure_ascii=False), flush=True)
    finally:
        for owner, attr, fn in refs:
            try:
                setattr(owner, attr, fn)
            except Exception:
                pass
        if server is not None:
            try:
                server.stop()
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
    ap.add_argument("--start", type=float, default=165.0)
    ap.add_argument("--end", type=float, default=185.0)
    args = ap.parse_args()

    if args.child:
        run_child(Path(args.out_jsonl), args.start, args.end)
        return

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["MAHJONG_AB_VIDEO"] = "麻将素材1.mp4"
    from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env
    for k, v in cpu_river_fast_rel_preset_env().items():
        env[k] = str(v)
    for k in ("MAHJONG_STRICT_LOCK_V2", "MAHJONG_SURGICAL_REFRESH", "MAHJONG_CLEAN_COPIES_FIXES",
              "MAHJONG_RT_DETECT_SCHED", "MAHJONG_DEAD_TILE_REBIND", "MAHJONG_RELEASE_TO_GONE",
              "MAHJONG_REID_POOL_HYGIENE", "MAHJONG_MISS_DECAY", "MAHJONG_RIVER_DISPLAY_HOLD",
              "MAHJONG_DEAD_SLOT_LEDGER", "MAHJONG_OCCLUDED_KEEP", "MAHJONG_BLIND_FRAME_GUARD"):
        env.setdefault(k, "0")
    env.setdefault("MAHJONG_ML_R12_RELEASE", "0")
    env.setdefault("MAHJONG_ML_R12_REID_EVIDENCE", "1")
    r = subprocess.run(
        [str(CHILD), "-X", "utf8", str(SELF), "--child",
         "--out-jsonl", args.out_jsonl, "--start", str(args.start), "--end", str(args.end)],
        cwd=str(ROOT), env=env, timeout=600)
    if r.returncode != 0:
        raise SystemExit(f"child rc={r.returncode}")


if __name__ == "__main__":
    main()
