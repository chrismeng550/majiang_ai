# -*- coding: utf-8 -*-
"""RT churn 事件归因 tracer（第九轮 ①）。

真机跑 base 臂（cpu_river_fast_rel 预设）一趟 60–100s，持 RT.lock，对每个
removed / renamed_at_pos / order_inversion 事件记录 tid、tile 名、first_t/last_t，
并用退役原因钩子标注原因：R12 释放 / displaced 解绑 / 关联失败 / 漏检移除。

实现方式：复用 COORD_cpu_1x_ab --child 的子进程骨架（LiveServer + 轮询
auto_result.table_history），在本进程内只读旁路：
- 包装 TableMemory.update 前后快照 _tracks/_gone 的 track_id 集合与属性，
  识别 removed（从 _tracks 消失进 _gone 或消失）、retracted、label 变化；
- 包装 _apply_river_tail_view 旁路记录每帧 table_history 的 tid/tile/seq，
  按 dead_ledger_eval_lib.eval_frames 的 45px 一对一匹配口径复刻 churn 三件套，
  逐事件定位到 track_id；
- 退役原因：R12 释放（memory._ml_r12_stats['released_events'] 命中）/
  displaced 解绑（memory._displaced_release_stats['released_events'] 命中）/
  关联失败（无上述钩子、且 last_t 之后无检测命中，misses 超限自然移除）。

不改任何生产文件；只读旁路。输出 churn_events.json。
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

HERE = ROOT / "outputs" / "handoff_1300" / "RT"
COORD = ROOT / "outputs" / "mainline_1228" / "COORD_cpu_1x_ab.py"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "RT.lock"
CHILD_PY = ROOT / ".venv" / "Scripts" / "python.exe"

START, END = 60.0, 100.0
VIDEO = "麻将素材1.mp4"
LOCK_TTL_S = 2 * 3600


def _lock_fresh(path: Path) -> bool:
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
        return time.time() - float(meta.get("ts", 0)) < LOCK_TTL_S
    except Exception:
        return True


def run_child(out_path: str, start: float, end: float) -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
    sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))

    import dead_ledger_eval_lib as L
    from mahjong import live_server as LS
    from mahjong.live_server import LiveServer

    # ---- 退役原因钩子：包装 TableMemory.update 前后快照 ----
    tm_cls = LS.TableMemory
    orig_update = tm_cls.update
    retire_log: list[dict] = []
    prev_snapshot: dict[int, dict] = {}
    prev_gone_ids: set[int] = set()

    def wrapped_update(self, t, rows, **kw):
        nonlocal prev_snapshot, prev_gone_ids
        out = orig_update(self, t, rows, **kw)
        try:
            cur = {tid: {"label": tr.label, "first_t": tr.first_t, "last_t": tr.last_t,
                         "seq": tr.seq, "removed": tr.removed, "retracted": tr.retracted,
                         "misses": tr.misses, "box": list(tr.box) if tr.box else None,
                         "confirmed": tr.confirmed}
                   for tid, tr in self._tracks.items()}
            gone_ids = {tr.track_id for tr in self._gone}
            for tid in sorted(prev_snapshot):
                if tid not in cur:
                    old = prev_snapshot[tid]
                    reason = "other"
                    if tid in gone_ids:
                        reason = "gone_miss_limit"
                    r12 = getattr(self, "_ml_r12_stats", None) or {}
                    disp = getattr(self, "_displaced_release_stats", None) or {}
                    if any(int(e.get("track_id", -1)) == tid for e in r12.get("released_events", [])):
                        reason = "r12_release"
                    elif any(int(e.get("track_id", -1)) == tid for e in disp.get("released_events", [])):
                        reason = "displaced_release"
                    retire_log.append({
                        "t": round(float(t), 3), "track_id": int(tid),
                        "tile": old["label"] or "", "first_t": old["first_t"],
                        "last_t": old["last_t"], "seq": old["seq"],
                        "reason": reason, "retracted": old["retracted"],
                        "misses": old["misses"], "confirmed": old["confirmed"],
                        "box": old["box"],
                    })
            prev_snapshot = cur
            prev_gone_ids = gone_ids
        except Exception:
            pass
        return out

    tm_cls.update = wrapped_update

    tmp_root = tempfile.mkdtemp(prefix="mj_churn_trace_")
    server = None
    raw_by_res_t: dict[float, tuple[float, list[dict]]] = {}
    try:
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
        while True:
            now = time.monotonic()
            t_video = start + (now - wall0)
            if t_video > end:
                break
            if now >= next_poll:
                next_poll = now + 0.38
                url = f"{server.base_url}/api/glasses/{sid}?t={t_video:.3f}"
                try:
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
                    raw_by_res_t[round(rt, 4)] = (rt, L.filter_output_rows([
                        {"tile": str(r.get("tile") or ""), "box": list(r["box"]),
                         "track_id": r.get("track_id")}
                        for r in ar["table_history"]
                        if r.get("box") and len(r["box"]) >= 4
                    ]))
            time.sleep(0.02)
        pairs = sorted(raw_by_res_t.values(), key=lambda x: x[0])
        pairs_in = [(t, rows) for t, rows in pairs if start - 0.5 <= t <= end + 1.0]
        s_off = L.eval_frames(pairs_in, (start, end))
        # 逐帧事件：按 45px 一对一匹配复刻 churn 三件套并定位到 track_id
        events = []
        prev = None
        for t, rows in pairs_in:
            cur = [((r["box"][0] + r["box"][2]) / 2.0, (r["box"][1] + r["box"][3]) / 2.0,
                    r.get("tile", ""), r.get("track_id")) for r in rows]
            if prev is not None:
                used = set()
                pairs_list = []
                for i, (px, py, pt, ptid) in enumerate(prev):
                    best, bd = None, 45.0
                    for j, (cx, cy, ct, _ctid) in enumerate(cur):
                        if j in used:
                            continue
                        d = math.hypot(px - cx, py - cy)
                        if d <= bd:
                            bd, best = d, j
                    if best is None:
                        events.append({"t": round(float(t), 3), "kind": "removed",
                                       "track_id": ptid, "tile": pt})
                    else:
                        used.add(best)
                        pairs_list.append((i, best))
                        if pt != cur[best][2]:
                            events.append({"t": round(float(t), 3), "kind": "renamed_at_pos",
                                           "track_id": ptid, "tile_from": pt,
                                           "tile_to": cur[best][2]})
                now_seq = [b for _, b in sorted(pairs_list)]
                iv = sum(1 for a in range(len(now_seq)) for b in range(a + 1, len(now_seq))
                         if now_seq[a] > now_seq[b])
                if iv:
                    events.append({"t": round(float(t), 3), "kind": "order_inversion",
                                   "count": iv})
            prev = cur
        payload = {
            "summary": {
                "mode": "base_cpu_river_fast_rel",
                "P": round(s_off["precision"], 4), "R": round(s_off["recall"], 4),
                "Top1": round(s_off["top1"], 4), "snaps": s_off["snap_times"],
                "churn": s_off["churn"], "n_raw_frames": len(pairs_in),
            },
            "churn_events": events,
            "retire_log": retire_log,
        }
        Path(out_path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        print(f"[child churn] {json.dumps(payload['summary'], ensure_ascii=False)} "
              f"events={len(events)} retire_log={len(retire_log)}", flush=True)
    finally:
        tm_cls.update = orig_update
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass


def main() -> None:
    from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env

    base_preset = {k: str(v) for k, v in cpu_river_fast_rel_preset_env().items()}
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in SLOT_DIR.iterdir() if p.is_file() and _lock_fresh(p)]
    if existing:
        raise SystemExit(f"CPU slot has unexpired lock(s), refusing to start: {existing}")
    HERE.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(json.dumps({
        "owner": "RT_churn_tracer", "pid": os.getpid(), "ts": time.time(),
        "start": START, "end": END, "video": VIDEO,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_AB_VIDEO"] = VIDEO
        env.update(base_preset)
        for k in ("MAHJONG_STRICT_LOCK_V2", "MAHJONG_SURGICAL_REFRESH", "MAHJONG_CLEAN_COPIES_FIXES",
                  "MAHJONG_RT_DETECT_SCHED", "MAHJONG_DEAD_TILE_REBIND",
                  "MAHJONG_RELEASE_TO_GONE", "MAHJONG_REID_POOL_HYGIENE"):
            env.setdefault(k, "0")
        out_path = HERE / "churn_events.json"
        r = subprocess.run(
            [str(CHILD_PY), "-X", "utf8", str(Path(__file__).resolve()),
             "--child", "--out", str(out_path), "--start", str(START), "--end", str(END)],
            cwd=str(ROOT), env=env, timeout=480)
        if r.returncode != 0:
            raise SystemExit(f"child failed rc={r.returncode}")
        print("saved", out_path, flush=True)
    finally:
        if LOCK_PATH.exists():
            try:
                meta = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
                if meta.get("owner") == "RT_churn_tracer":
                    LOCK_PATH.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--start", type=float, default=START)
    ap.add_argument("--end", type=float, default=END)
    args = ap.parse_args()
    if args.child:
        run_child(args.out, args.start, args.end)
    else:
        main()
