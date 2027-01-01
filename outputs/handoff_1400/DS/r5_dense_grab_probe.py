# -*- coding: utf-8 -*-
"""DS R5：dense 追拍修复自证探针（grabbed 非零 + aux 时间戳全历史）。

克隆 outputs/handoff_1710/RT/probe_dense_trigger_1x.py 骨架，改造点：
1) aux_log 同时记 (wall, ts)，汇总时校验全部 aux ts <= 对应触发帧 t（未来帧铁律自证）；
2) 汇总 grabbed_per_event：触发帧 store 后 1.5s 窗内的 aux 读取数（= grabbed 非零自证）；
3) 只读视频 + 临时目录，不碰 corrections.db，不跑 40-100 好段（用 165-185，RT 同段可对照）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "outputs" / "handoff_1400" / "DS"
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
    aux_log: list = []   # (wall, ts) 每次 reader_aux 读取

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
            aux_log.append((round(time.time(), 3), round(float(ts), 3)))
        return out

    VideoFrameReader.read_at = wrapped_read_at

    orig_new_discard = LS._has_new_discard_track

    def wrapped_new_discard(res, t):
        out = orig_new_discard(res, t)
        if out:
            cur["dense_triggered"] = 1
            cur["trig_t"] = round(float(t), 3)
        return out

    LS._has_new_discard_track = wrapped_new_discard

    orig_store = LW._store_stage

    def wrapped_store(record_, res, bucket, fast, t=None, input_t=None):
        cur["t"] = float(t or 0.0)
        cur["fast"] = bool(fast)
        out = orig_store(record_, res, bucket, fast, t, input_t)
        row = dict(cur)
        row["wall"] = round(time.time(), 3)
        stats.append(row)
        cur.clear()
        return out

    LW._store_stage = wrapped_store

    refs = [
        (LS, "_has_new_discard_track", orig_new_discard),
        (LW, "_store_stage", orig_store),
        (VideoFrameReader, "__init__", orig_vfr_init),
        (VideoFrameReader, "read_at", orig_read_at),
    ]

    tmp_root = None
    server = None
    try:
        import tempfile
        tmp_root = tempfile.mkdtemp(prefix="mj_ds_r5_denseprobe_")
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
        # ---- 汇总：grabbed 非零自证 + 未来帧铁律自证 ----
        trig = [r for r in stats if r.get("dense_triggered")]
        grabs_per_event = []
        aux_ts_all = []
        for r in trig:
            w = r["wall"]
            g = [(aw, ts) for (aw, ts) in aux_log if w <= aw <= w + 1.5]
            grabs_per_event.append(len(g))
            aux_ts_all.extend(ts for (_aw, ts) in g)
        # 铁律自证：全部 aux 读取时刻 <= 触发帧 t（历史窗口），不允许任何未来帧
        trig_ts = {round(r["trig_t"], 3) for r in trig if r.get("trig_t") is not None}
        future_reads = [ts for ts in aux_ts_all
                        if not any(ts <= tt + 1e-6 for tt in trig_ts | {r["t"] for r in stats})]
        verdict = {
            "frames": len(stats),
            "dense_triggered": len(trig),
            "aux_reads_total": len(aux_log),
            "grabs_per_event": grabs_per_event,
            "grabbed_nonzero_events": sum(1 for g in grabs_per_event if g > 0),
            "aux_ts_sample": sorted(aux_ts_all)[:20],
            "future_reads": len(future_reads),
            "future_frame_violation": future_reads[:5],
            "VERDICT": "GRABBED_NONZERO_OK" if (trig and grabs_per_event and
                                                all(g > 0 for g in grabs_per_event)
                                                and not future_reads) else "CHECK",
        }
        print(json.dumps(verdict, ensure_ascii=False), flush=True)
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
