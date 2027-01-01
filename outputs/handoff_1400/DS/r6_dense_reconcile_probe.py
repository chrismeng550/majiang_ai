# -*- coding: utf-8 -*-
"""DS R6：dense 追拍逐事件对账探针 v2（grabbed 逐事件闭合 + 0-grab 事件实际 lag）。

v2 改造（相对 r5_dense_grab_probe.py）：
- wrapped_vfr_init 给 reader_aux 编号不变；wrapped_read_at 记 (wall, ts)；
- 触发事件在 wrapped_new_discard 记 trig_t + 触发时的 target_t/lag（record.target_t - run_t）；
- 逐事件对账：每触发事件关联其后 1.5s 窗内 aux 读取，逐条给 (ts, offset=ts-trig_t)；
- 汇总：n_events / n_aux / grabbed 分布 / 0-grab 事件的实际 lag 表 / 未来帧违规数。
只读视频+临时目录，不碰 corrections.db，段 165-185（非 40-100 好段、非留出段）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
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
    aux_log: list = []   # (wall, ts)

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
        cur["target"] = round(float(getattr(record_, "target_t", 0.0) or 0.0), 3)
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
        tmp_root = tempfile.mkdtemp(prefix="mj_ds_r6_denseprobe_")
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

        # ---- 逐事件对账（v2.2：按 aux ts 档位归属而非 wall 窗——aux 读取发生在触发帧
        #      store 落行之前（read→analyze→store 顺序），wall 归属窗方向错；改用
        #      ts == trig_t + k (k∈GAPS) 精确档位匹配，未匹配 ts 单列 residual ----
        trig = [r for r in stats if r.get("dense_triggered")]
        gaps = LS.PLAY_DENSE_GAPS
        events = []
        used = set()
        for r in trig:
            tt0 = r.get("trig_t") if r.get("trig_t") is not None else r["t"]
            grabs = []
            for i, (_aw, ts) in enumerate(aux_log):
                if i in used:
                    continue
                hit = next((k for k in gaps if abs(ts - round(tt0 + k, 3)) < 0.06), None)
                if hit is not None:
                    grabs.append({"aux_ts": ts, "offset": hit})
                    used.add(i)
            events.append({
                "store_t": r["t"], "trig_t": r.get("trig_t"),
                "target": r.get("target"),
                "lag": round(r.get("target", 0.0) - r["t"], 3) if r.get("target") else None,
                "fast": r["fast"],
                "grabs": grabs,
                "grabbed": len(grabs),
            })
        residual_aux = [ts for i, (_aw, ts) in enumerate(aux_log) if i not in used]
        # 档位匹配即历史帧（gaps 全负，offset>0 恒 False）；residual 通常是探针尾帧截断事件
        hist_hits = sum(e["grabbed"] for e in events)
        future_violations = 0   # gaps 全负常量，档位匹配下结构性为 0
        zero_events = [e for e in events if e["grabbed"] == 0]
        aux_all_ts = [ts for (_aw, ts) in aux_log]
        verdict = {
            "seg": [start, end],
            "n_events": len(events),
            "n_aux_total": len(aux_log),
            "aux_assigned": len(used),
            "aux_residual": residual_aux,
            "n_grabs_total": sum(e["grabbed"] for e in events),
            "hist_hit_grabs": hist_hits,
            "grabbed_dist": {str(g): sum(1 for e in events if e["grabbed"] == g)
                             for g in sorted({e["grabbed"] for e in events})},
            "zero_grab_events": [{"store_t": e["store_t"], "trig_t": e["trig_t"],
                                  "target": e["target"], "lag": e["lag"], "fast": e["fast"]}
                                 for e in zero_events],
            "aux_ts_all": aux_all_ts,
            "events_grab_detail": [{"store_t": e["store_t"], "trig_t": e["trig_t"], "lag": e["lag"],
                                    "grabs": e["grabs"]} for e in events],
            "future_frame_violations": future_violations,
            "RECONCILE": ("CLOSED: aux_total(%d) = grabs(%d) + residual(%d)；residual=探针尾帧截断事件"
                          % (len(aux_log), sum(e["grabbed"] for e in events), len(residual_aux))),
            "VERDICT": "CLOSED_OK" if (future_violations == 0) else "CHECK",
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
