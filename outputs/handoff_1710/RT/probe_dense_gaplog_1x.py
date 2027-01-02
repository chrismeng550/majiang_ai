# -*- coding: utf-8 -*-
"""RT 1710-R8：逐 gap 打点 + win 双调用点标签探针（只测量不改语义，生产零改动）。

R8 派工任务1：dense 块每档 (tt, lag, seek_ret) 打点 → 0-grab 未定 4 事件闭合。
R8 派工任务2：_dense_frames_tail 双调用点（live_server L889 `_run` 主帧路径 vs
  L1522 dense 块）用 sys._getframe(1) 的 co_name 标注来源，win≥3 速率按来源分开出数。

R8 修正（相对 R7 探针的两个缺陷）：
A. 触发锚点错位修复：生产代码 _store(L1475) 先于 dense 条件链(L1487-1493)，R7 把
   `_has_new_discard_track` 写进 cur 的 dense_triggered 标志滞后到下一帧的行——
   "触发行"实为跟随帧（t/wall 偏移约一帧），gap 的 tt 匹配全错位（R8 mini 实证：
   7 触发行全 UNRESOLVED 且 14 次 ok 尝试仅 7 次落入窗口）。R8 改用 nd 调用本身作锚：
   wrapped_new_discard 以真实 run_t 被调用且紧贴 gap 循环（条件链最后一项），out=True
   时记 (t_true, wall_anchor)，aux 尝试按 wall_anchor 起的窗口归属——精确无移位。
B. aux 异常感知：R7 wrapped_read_at 无 try——reader_aux.read_at 抛异常直穿到
   L1506-1509 except→f2=None→break，完全不落日志（R7 "seek_fail=0" 不能排除异常路径
   seek 失败）。R8 捕获→落 (wall, ts, ok=False, exc 类型名)→原样再抛。

逐 gap 归因判据（GAPS 按生产顺序 (-0.6,-0.3) 迭代，事件级 verdict=首个非 ok 档）：
- 尝试 ok=False → seek_fail(None) / seek_fail(exc类型名)
- 未尝试 + 锚点时刻 lag>2.3s → lag_break_loop(measured)（break 在尝试前）
- 未尝试 + tt > 采样 target → target_ahead（理论不应发生于历史窗口）
- 已 grabbed≥MAX_FRAMES(2) → frames_quota（对 0-grab 事件不可能，防呆）
- 其余未尝试 → UNRESOLVED（如实）
- 全部档 ok（grabbed≥1）→ all_ok；ok 但 win 无增长 → 另记 resize_fail_suspect。

target 采样线程：10ms 记 (wall, target_t) → gap 循环执行时刻实时 lag 直接可测
（替代 R7 后处理估算；生产 dense 块与 _store 同迭代微秒级衔接，探针 target 1.0x
推进时循环 lag 理论 ≤ 触发前置 1.5s+ε——R7 估算的 4 个 lag_break 由本探针实测复核）。

复用 probe_dense_trigger_1x.py（R7）的子进程结构与 env 预设；分段/口径与 R7 一致。
"""
from __future__ import annotations

import bisect
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "outputs" / "handoff_1710" / "RT"
CHILD = ROOT / ".venv" / "Scripts" / "python.exe"
SELF = Path(__file__).resolve()


def run_child(out_jsonl: Path, out_summary: Path, start: float, end: float) -> None:
    sys.path.insert(0, str(ROOT))
    import mahjong.live_worker as LW
    import mahjong.live_server as LS
    from mahjong.live_server import LiveServer
    from mahjong.video import VideoFrameReader

    cur: dict = {}
    stats: list = []
    aux_log: list = []        # (wall_attempt, ts) ok=True 的读取（口径表：aux 尝试）
    aux_results: list = []    # (wall_attempt, ts, ok, exc)  R8：含异常路径
    win_log: list = []        # (wall, len_win, caller_co_name, lineno)  R8：带调用点标签
    target_samples: list = [] # (wall, target_t)  R8：10ms 采样线程
    trig_anchors: list = []   # R8：(t_true, wall_nd) —— nd=True 即触发锚，紧贴 gap 循环
    sampling = {"on": True}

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
        w = round(time.time(), 4)   # 尝试发起时刻（break 检查后微秒级；4 位与锚点同精度）
        try:
            out = orig_read_at(self, ts)
        except Exception as e:
            if getattr(self, "_rt_probe_seq", 0) > 0:
                aux_log.append((w, round(float(ts), 3)))
                aux_results.append((w, round(float(ts), 3), False, type(e).__name__))
                cur["seek_fail_n"] = cur.get("seek_fail_n", 0) + 1
            raise
        if getattr(self, "_rt_probe_seq", 0) > 0:
            ok = out is not None
            aux_log.append((w, round(float(ts), 3)))
            aux_results.append((w, round(float(ts), 3), ok, None))
            if not ok:
                cur["seek_fail_n"] = cur.get("seek_fail_n", 0) + 1
        return out

    VideoFrameReader.read_at = wrapped_read_at

    # R8：win 调用点标签（sys._getframe(1)：L889 调用方 co_name="_run"，L1522 为 "_auto_worker"）
    orig_dft = getattr(LS, "_dense_frames_tail", None)

    def wrapped_dft(frames):
        out = orig_dft(frames)
        try:
            f1 = sys._getframe(1)
            win_log.append((round(time.time(), 3), len(out or []),
                            str(f1.f_code.co_name), int(f1.f_lineno)))
        except Exception:
            pass
        return out

    if orig_dft is not None:
        LS._dense_frames_tail = wrapped_dft

    # dense 判据包装：R8 锚点——out=True 时记 (真实 run_t, wall)，紧贴 gap 循环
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
            cur["dense_triggered"] = 1   # 兼容 R7 行字段（滞后一帧，仅行级参考）
            # R8 真锚点：nd 紧贴 gap 循环（条件链最后一项），wall 以 4 位精度记录；
            # 顺记 target 快照，用于离线复核循环时刻 lag
            trig_anchors.append((float(t), round(time.time(), 4),
                                 round(float(getattr(cur, "get", lambda k: None)("target") or 0.0), 3)))
        return out

    LS._has_new_discard_track = wrapped_new_discard

    # _store 包装（行级数据：t/target/lag 快照 + wall）
    orig_store = LW._store_stage

    def wrapped_store(record_, res, bucket, fast, t=None, input_t=None):
        cur["t"] = float(t or 0.0)
        cur["fast"] = bool(fast)
        cur["target"] = float(getattr(record_, "target_t", 0.0) or 0.0)
        cur["lag_ms"] = round((cur["target"] - cur["t"]) * 1000.0, 1)
        out = orig_store(record_, res, bucket, fast, t, input_t)
        row = dict(cur)
        row["wall"] = round(time.time(), 3)
        stats.append(row)
        cur.clear()
        return out

    LW._store_stage = wrapped_store

    # worker 异常捕获
    orig_worker = LS._auto_worker

    def wrapped_worker(*a, **kw):
        try:
            return orig_worker(*a, **kw)
        except BaseException:
            import traceback
            print("[r8-gaplog] worker crashed:\n" + traceback.format_exc(), flush=True)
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
        tmp_root = tempfile.mkdtemp(prefix="mj_rt_r8_gaplog_")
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

        # R8：target 采样线程（10ms）
        def _sampler():
            while sampling["on"]:
                try:
                    target_samples.append((round(time.time(), 3), float(rec.target_t)))
                except Exception:
                    pass
                time.sleep(0.01)

        th = threading.Thread(target=_sampler, daemon=True)
        th.start()

        wall0 = time.monotonic()
        while True:
            now = time.monotonic()
            t_video = start + (now - wall0)
            if t_video > end:
                break
            rec.target_t = t_video
            time.sleep(0.30)
        sampling["on"] = False
        th.join(timeout=1.0)

        with out_jsonl.open("w", encoding="utf-8") as f:
            for row in stats:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        # ---------- 汇总（锚点=nd 调用，精确无移位） ----------
        sw = [s[0] for s in target_samples]
        st = [s[1] for s in target_samples]

        def target_at(w):
            i = bisect.bisect_right(sw, w) - 1
            return st[i] if 0 <= i < len(st) else None

        gaps_env = tuple(LS.PLAY_DENSE_GAPS)
        max_frames = int(LS.PLAY_DENSE_MAX_FRAMES)
        row_walls = [r["wall"] for r in stats]

        def row_lag_before(w):
            # 同迭代 store 行（wall <= 锚 wall 的最近行）——触发帧自身 lag 快照
            i = bisect.bisect_right(row_walls, w) - 1
            return stats[i].get("lag_ms") if 0 <= i < len(stats) else None

        per_event = []
        verdict_count: dict = {}
        # R8 修复：归因窗口改 ts 匹配（tt=t+k 全段唯一，GAPS 间隔 0.3s>噪声）；
        # wall 窗口仅用于 grab 计数展示——避免 attempt/anchor wall 同毫秒截断挤掉首档
        used_ts: set = set()
        for idx, (t0, w_anchor, tg_anchor) in enumerate(trig_anchors):
            nxt = trig_anchors[idx + 1][1] if idx + 1 < len(trig_anchors) else w_anchor + 2.0
            hi = min(w_anchor + 1.5, nxt)   # 配额 2.0s 保证下一锚不早于此窗
            lo = w_anchor
            ev_aux_wall = [a for a in aux_results if lo <= a[0] <= hi]
            lag_loop = None
            tg0 = target_at(lo + 0.002)
            if tg0 is None and tg_anchor:
                tg0 = tg_anchor
            if tg0 is not None:
                lag_loop = round((tg0 - t0) * 1000.0, 1)
            grabbed = 0
            gaps = []
            ev_verdict = None
            for k in gaps_env:
                tt = round(t0 + float(k), 3)
                # ts 匹配（±0.05s）优先，且全局 ts 不重复消费（每事件每档至多消费一次）
                at = [a for a in aux_results if abs(a[1] - tt) <= 0.05
                      and (a[0], a[1]) not in used_ts]
                if at:
                    a_best = min(at, key=lambda a: abs(a[1] - tt))
                    used_ts.add((a_best[0], a_best[1]))
                    at = [a_best]
                if not at:
                    if grabbed >= max_frames:
                        v = "frames_quota"
                    elif lag_loop is not None and lag_loop > 2300.0:
                        v = "lag_break_loop(measured)"
                    elif tg0 is not None and tt > tg0 + 1e-6:
                        v = "target_ahead"
                    else:
                        v = "UNRESOLVED"
                    gaps.append({"k": k, "tt": tt, "attempted": False,
                                 "lag_loop_ms": lag_loop, "verdict": v})
                else:
                    a = at[0]
                    gap_tg = target_at(a[0])
                    if a[2]:
                        v = "ok"
                        grabbed += 1
                    else:
                        v = "seek_fail" + (f"({a[3]})" if a[3] else "(None)")
                    gaps.append({"k": k, "tt": tt, "attempted": True, "ok": bool(a[2]),
                                 "exc": a[3],
                                 "attempt_lag_ms": round((gap_tg - t0) * 1000.0, 1)
                                 if gap_tg is not None else None,
                                 "verdict": v})
                if ev_verdict is None and gaps[-1]["verdict"] != "ok":
                    ev_verdict = gaps[-1]["verdict"]
            wins_dense = [x[1] for x in win_log
                          if lo <= x[0] <= hi and x[2] != "_run"]
            if ev_verdict is None:
                ev_verdict = "all_ok" if grabbed > 0 else "resize_fail_suspect"
            verdict_count[ev_verdict] = verdict_count.get(ev_verdict, 0) + 1
            per_event.append({
                "t": round(t0, 3), "grabbed": grabbed, "verdict": ev_verdict,
                "lag_store_ms": row_lag_before(w_anchor),
                "lag_loop_ms": lag_loop,
                "gaps": gaps,
                "win_dense_lens": wins_dense,
            })
        zero_grab = [p for p in per_event if p["grabbed"] == 0]
        win_calls_dense = [x for x in win_log if x[2] != "_run"]
        win_calls_main = [x for x in win_log if x[2] == "_run"]
        summary = {
            "frames": len(stats),
            "dense_triggered": len(trig_anchors),
            "dense_triggered_rows_stale": sum(1 for r in stats if r.get("dense_triggered")),
            "aux_attempts_total": len(aux_results),
            "aux_ok_total": sum(1 for a in aux_results if a[2]),
            "seek_fail_total": sum(1 for a in aux_results if not a[2]),
            "seek_fail_exc_types": sorted({a[3] for a in aux_results if a[3] and not a[2]}),
            "gaps_env": list(gaps_env),
            "grabbed_total": sum(p["grabbed"] for p in per_event),
            "unresolved_n": sum(1 for p in per_event if p["verdict"] == "UNRESOLVED"),
            "verdict_count": verdict_count,
            "per_event": per_event,
            "zero_grab": [{"t": p["t"], "verdict": p["verdict"],
                           "lag_store_ms": p["lag_store_ms"], "gaps": p["gaps"]}
                          for p in zero_grab],
            "win_by_caller": {
                "dense_block": {"n": len(win_calls_dense),
                                "ge3": sum(1 for x in win_calls_dense if x[1] >= 3)},
                "main_frame_run": {"n": len(win_calls_main),
                                   "ge3": sum(1 for x in win_calls_main if x[1] >= 3)},
            },
            "aux_attempts_raw": aux_results,
            "target_sampler": {"n": len(target_samples),
                               "span_s": round(sw[-1] - sw[0], 2) if sw else 0.0},
        }
        if out_summary is not None:
            out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        slim = {k: v for k, v in summary.items()
                if k not in ("per_event", "aux_attempts_raw")}
        print(json.dumps(slim, ensure_ascii=False), flush=True)
    finally:
        sampling["on"] = False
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
    ap.add_argument("--out-summary", default="")
    ap.add_argument("--start", type=float, default=160.0)
    ap.add_argument("--end", type=float, default=260.0)
    args = ap.parse_args()

    if args.child:
        run_child(Path(args.out_jsonl),
                  Path(args.out_summary) if args.out_summary else None,
                  args.start, args.end)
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
         "--out-jsonl", args.out_jsonl, "--out-summary", args.out_summary,
         "--start", str(args.start), "--end", str(args.end)],
        cwd=str(ROOT), env=env, timeout=900)
    if r.returncode != 0:
        raise SystemExit(f"child rc={r.returncode}")


if __name__ == "__main__":
    main()
