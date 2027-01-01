# -*- coding: utf-8 -*-
"""RT 1710 轮：端到端节拍六段 profiling（真机 1x 链路一趟，60–100s）。

六段定义见 mahjong/rt_e2e_beat_probe.py。埋点开关 MAHJONG_E2E_BEAT_PROBE=1 仅子进程生效；
主循环"驱动播放"与前端同款节拍（0.30s 推一次 target_t——与生产前端 poll 节拍一致，
前端源码 glasses_js.py loop() 实测 poll 间隔 300ms+rAF 帧，target 写入即 API ?t=）。

产出：
  beat_rows.jsonl   每处理帧一行（六段耗时 + 时间戳 + fast + residual）
  beat_summary.json 拆段表（中位/p90/均值）+ S0 前端节拍统计 + cls/detect 复算
纪律：MAIN.lock 独占；临时 learning_dir；跑完放锁；零生产语义改动（探针默认 0 关）。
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
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "MAIN.lock"
CHILD = ROOT / ".venv" / "Scripts" / "python.exe"
SELF = Path(__file__).resolve()

START, END = 60.0, 100.0
VIDEO = "麻将素材1.mp4"


def run_child(out_jsonl: Path, out_summary: Path, start: float, end: float) -> None:
    sys.path.insert(0, str(ROOT))

    import mahjong.live_worker as LW
    import mahjong.live_server as LS
    from mahjong.live_server import LiveServer
    from mahjong.video import VideoFrameReader
    from mahjong.vision_classify import GlassesVisionClassifyMixin as CV

    stats = {"beat_rows": [], "frames": 0}
    cur: dict = {}

    # ---- worker 级异常全栈捕获（_auto_worker 线程入口包一层，任何异常打印完整栈）----
    orig_worker = LS._auto_worker

    def wrapped_worker(*a, **kw):
        try:
            return orig_worker(*a, **kw)
        except BaseException:
            import traceback
            print("[beat-tb] worker crashed:\n" + traceback.format_exc(), flush=True)
            raise

    LS._auto_worker = wrapped_worker

    def _rec(seg: str, ms: float) -> None:
        cur[seg] = cur.get(seg, 0.0) + float(ms)

    # ---- S0 主循环锚点：帧 gap + 目标快照 ----
    orig_pick = LW._pick_target_and_run_t

    def wrapped_pick(record_, last_target_t, last_target_advance_wall):
        now = time.monotonic()
        # 帧落行：上一轮 pick 以来累积的段（read/analyze/memory/store）在此收口——
        # 主循环并非每轮都走到 store（fast 跳过/重置轮），以每轮必到的 pick 为帧锚
        pend = cur.pop("_pending", None)
        if pend is not None:
            pend["loop_gap_ms"] = round((now - pend.pop("_pick_wall")) * 1000.0, 2)
            pend["residual_ms"] = round(max(0.0, pend["loop_gap_ms"] - pend["s2_read_ms"] - pend["s3_analyze_ms"] - pend["s3_memory_ms"] - pend["s4_store_ms"]), 2)
            stats["beat_rows"].append(pend)
            stats["frames"] += 1
        cur.clear()
        cur["_pick_wall"] = now
        out = orig_pick(record_, last_target_t, last_target_advance_wall)
        cur["t"] = float(out[0])
        cur["target_now"] = float(getattr(record_, "target_t", 0.0) or 0.0)
        return out

    # ---- S2 读帧 ----
    orig_read_at = VideoFrameReader.read_at

    def wrapped_read_at(self, ts):
        t0 = time.monotonic()
        out = orig_read_at(self, ts)
        _rec("s2_read_ms", (time.monotonic() - t0) * 1000.0)
        return out

    # ---- S3 cls / memory / detect / analyze ----
    orig_cls_t = CV._classify_tensors

    def wrapped_cls_t(self, tensors, *a, **kw):
        t0 = time.monotonic()
        out = orig_cls_t(self, tensors, *a, **kw)
        _rec("s3_cls_ms", (time.monotonic() - t0) * 1000.0)
        cur["s3_cls_n_tensors"] = cur.get("s3_cls_n_tensors", 0) + len(tensors or ())
        return out

    orig_mem = LS.TableMemory.update

    def wrapped_mem(self, t, rows, **kw):
        t0 = time.monotonic()
        out = orig_mem(self, t, rows, **kw)
        _rec("s3_memory_ms", (time.monotonic() - t0) * 1000.0)
        return out

    from mahjong.vision_auto import get_vision_engine
    engine = get_vision_engine()
    orig_detect = engine._detect

    def wrapped_detect(frame):
        t0 = time.monotonic()
        out = orig_detect(frame)
        _rec("s3_detect_ms", (time.monotonic() - t0) * 1000.0)
        cur["s3_detect_n"] = cur.get("s3_detect_n", 0) + 1
        return out

    orig_analyze = LW._analyze_stage

    def wrapped_analyze(engine_, record_, frame, rules, fast, *a, **kw):
        t0 = time.monotonic()
        out = orig_analyze(engine_, record_, frame, rules, fast, *a, **kw)
        _rec("s3_analyze_ms", (time.monotonic() - t0) * 1000.0)
        ex = cur.setdefault("_extra", {})
        ex["s3_detect_ms"] = round(cur.get("s3_detect_ms", 0.0), 2)
        ex["s3_detect_n"] = cur.get("s3_detect_n", 0)
        return out

    # ---- S4 store + 帧末落行 ----
    orig_store = LW._store_stage

    def wrapped_store(record_, res, bucket, fast, t=None, input_t=None):
        t0 = time.monotonic()
        out = orig_store(record_, res, bucket, fast, t, input_t)
        _rec("s4_store_ms", (time.monotonic() - t0) * 1000.0)
        try:
            row = {
                "wall": round(time.time(), 3),
                "t": cur.get("t"),
                "target": float(getattr(record_, "target_t", 0.0) or 0.0),
                "target_lag_ms": round((float(getattr(record_, "target_t", 0.0) or 0.0)
                                        - (cur.get("t", 0.0) or 0.0)) * 1000.0, 1),
                "s2_read_ms": round(cur.get("s2_read_ms", 0.0), 2),
                "s3_analyze_ms": round(cur.get("s3_analyze_ms", 0.0), 2),
                "s3_detect_ms": round(cur.get("s3_detect_ms", 0.0), 2),
                "s3_detect_n": cur.get("s3_detect_n", 0),
                "s3_cls_ms": round(cur.get("s3_cls_ms", 0.0), 2),
                "s3_cls_tensors": cur.get("s3_cls_n_tensors", 0),
                "s3_memory_ms": round(cur.get("s3_memory_ms", 0.0), 2),
                "s4_store_ms": round(cur.get("s4_store_ms", 0.0), 2),
                "fast": bool(fast),
            }
            row.update(cur.get("_extra", {}))
            row["_pick_wall"] = cur.get("_pick_wall", 0.0)
            cur["_pending"] = row
        except Exception:
            pass
        return out

    LW._pick_target_and_run_t = wrapped_pick
    VideoFrameReader.read_at = wrapped_read_at
    CV._classify_tensors = wrapped_cls_t
    LS.TableMemory.update = wrapped_mem
    LW._store_stage = wrapped_store
    engine._detect = wrapped_detect
    LW._analyze_stage = wrapped_analyze

    refs = [
        (LW, "_pick_target_and_run_t", orig_pick),
        (VideoFrameReader, "read_at", orig_read_at),
        (CV, "_classify_tensors", orig_cls_t),
        (LS.TableMemory, "update", orig_mem),
        (LW, "_store_stage", orig_store),
        (engine, "_detect", orig_detect),
        (LW, "_analyze_stage", orig_analyze),
        (LS, "_auto_worker", orig_worker),
    ]

    tmp_root = None
    server = None
    try:
        import tempfile
        tmp_root = tempfile.mkdtemp(prefix="mj_rt_1710_beat_")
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
        # 驱动播放：与前端同款节拍（loop() 每 ~300ms poll 一次 ?t=T）
        wall0 = time.monotonic()
        target_pushes: list = []
        while True:
            now = time.monotonic()
            t_video = start + (now - wall0)
            if t_video > end:
                break
            rec.target_t = t_video
            target_pushes.append(now)
            time.sleep(0.30)
        # ---- 汇总 ----
        gaps = [(b - a_) * 1000.0 for a_, b in zip(target_pushes, target_pushes[1:])]
        with out_jsonl.open("w", encoding="utf-8") as f:
            for row in stats["beat_rows"]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        def q(vals, p):
            if not vals:
                return None
            v = sorted(vals)
            idx = min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))
            return round(v[idx], 2)

        def seg_stats(key: str) -> dict:
            vals = [r.get(key) or 0.0 for r in stats["beat_rows"] if r.get(key) is not None]
            if not vals:
                return {}
            return {"n": len(vals), "mean": round(sum(vals) / len(vals), 2),
                    "p50": q(vals, 0.5), "p90": q(vals, 0.9), "max": round(max(vals), 2)}

        rows = list(stats["beat_rows"])
        seg_keys = ["loop_gap_ms", "target_lag_ms", "s2_read_ms", "s3_analyze_ms",
                    "s3_detect_ms", "s3_cls_ms", "s3_memory_ms", "s4_store_ms", "residual_ms"]
        summary = {
            "seg": [start, end], "n_target_pushes": len(target_pushes),
            "s0_target_push_gap": {"n": len(gaps), "mean": round(sum(gaps) / max(1, len(gaps)), 1),
                                   "p50": q(gaps, 0.5), "p90": q(gaps, 0.9)},
            "n_beat_rows": len(rows),
            "segments": {k: seg_stats(k) for k in seg_keys},
            "fast_frac": round(sum(1 for r in rows if r.get("fast")) / max(1, len(rows)), 3),
        }
        # cls 超 detect 复算（Muse 判据：cls 超 detect 的 50–64ms 标"需复算"）
        d_means = summary["segments"].get("s3_detect_ms", {})
        c_means = summary["segments"].get("s3_cls_ms", {})
        summary["cls_vs_detect_recheck"] = {
            "detect_mean_ms": d_means.get("mean"), "cls_mean_ms": c_means.get("mean"),
            "cls_exceeds_detect_ms": round((c_means.get("mean") or 0.0) - (d_means.get("mean") or 0.0), 2),
        }
        out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[child beat] rows={len(rows)} -> {out_jsonl}", flush=True)
        print(f"[child diag] frames={stats['frames']} status={rec.auto_status} "
              f"err={(rec.auto_error or '')[:300]!r}", flush=True)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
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
    ap.add_argument("--out-summary", default="")
    ap.add_argument("--start", type=float, default=START)
    ap.add_argument("--end", type=float, default=END)
    args = ap.parse_args()

    HERE.mkdir(parents=True, exist_ok=True)
    if args.child:
        run_child(Path(args.out_jsonl), Path(args.out_summary), args.start, args.end)
        return

    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    if any(SLOT_DIR.iterdir()):
        raise SystemExit(f"CPU slot busy: {[p.name for p in SLOT_DIR.iterdir()]}")
    jsonl_path = HERE / "beat_rows.jsonl"
    summary_path = HERE / "beat_summary.json"
    LOCK_PATH.write_text(json.dumps({
        "owner": "RT_1710_beat", "pid": os.getpid(), "ts": time.time(),
        "seg": [START, END], "video": VIDEO,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_AB_VIDEO"] = VIDEO
        env["MAHJONG_E2E_BEAT_PROBE"] = "1"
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
             "--out-jsonl", str(jsonl_path), "--out-summary", str(summary_path),
             "--start", str(args.start), "--end", str(args.end)],
            cwd=str(ROOT), env=env, timeout=900)
        if r.returncode != 0:
            raise SystemExit(f"child rc={r.returncode}")
        print(f"beat profiling done: {jsonl_path}", flush=True)
    finally:
        if LOCK_PATH.exists():
            try:
                meta = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
                if meta.get("owner") == "RT_1710_beat":
                    LOCK_PATH.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
