# -*- coding: utf-8 -*-
"""独立 1x _auto_worker 复现与改前/改后验收（只新增文件，不改任何生产文件）。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/indep_1x_audit.py --all
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/indep_1x_audit.py --variant pre --t0 68 --dur 15

参数：
  pre    : R8-P16 改前（关手牌顺序稳定 + fast 旧检测 + fast 不做 ROI；ledger_keep_on_gap=True）
  post   : R8-P16 改后当前默认（hand_order_stable=1, wide_once, fast_roi_gap=0.8, ledger_keep_on_gap=False）
  gaptrue: 在 post 基础上仅把 TableMemory.__init__ 的 ledger_keep_on_gap 默认临时改回 True（运行期 monkeypatch，不改文件）

真实驱动 mahjong.live_server._auto_worker，1x 墙钟推进 record.target_t；
采集 auto_result（含 HUD 未归属栏）、TableMemory 内部轨迹快照与重绑/改判调用链。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
OUT = LIVE / "indep_1x_audit"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

VIDEO = ROOT / "data" / "uploads" / "BV1hr4y1E7kS.mp4"


def find_video() -> Path:
    if VIDEO.exists():
        return VIDEO
    for p in (ROOT / "data" / "uploads").glob("*.mp4"):
        if "BV1hr" in p.name or "沉浸式" in p.name:
            return p
    raise SystemExit("未找到主素材视频")


def apply_mode_env(mode: str) -> None:
    if mode == "pre":
        os.environ["MAHJONG_HAND_ORDER_STABLE"] = "0"
        os.environ["MAHJONG_FAST_TABLE_MODE"] = "default"
        os.environ["MAHJONG_FAST_ROI_GAP"] = "999"
        os.environ["MAHJONG_KEYFRAME_GATE"] = "1"
    elif mode in ("post", "gaptrue"):
        os.environ["MAHJONG_HAND_ORDER_STABLE"] = "1"
        os.environ["MAHJONG_FAST_TABLE_MODE"] = "wide_once"
        os.environ["MAHJONG_FAST_ROI_GAP"] = "0.8"
        os.environ["MAHJONG_KEYFRAME_GATE"] = "1"
    else:
        raise ValueError(mode)


def center(box) -> tuple[float, float]:
    if not box or len(box) < 4:
        return (0.0, 0.0)
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def tile_w(box) -> float:
    if not box or len(box) < 4:
        return 80.0
    return max(20.0, float(box[2]) - float(box[0]))


def snap_track(tr) -> dict:
    b = list(tr.box)
    cx, cy = center(b)
    return {
        "tid": int(tr.track_id), "tile": str(tr.label or ""), "state": str(tr.state),
        "confirmed": bool(tr.confirmed), "hits": int(tr.hits), "misses": int(tr.misses),
        "seq": int(tr.seq), "first_t": round(float(tr.first_t), 3),
        "label_source": str(getattr(tr, "label_source", "") or ""),
        "pending": bool(getattr(tr, "pending_association", False)),
        "user_fixed": bool(getattr(tr, "user_fixed", False)),
        "mark_key": str(getattr(tr, "mark_key", "") or ""),
        "event_frozen": bool(getattr(tr, "event_frozen", False)),
        "retracted": bool(getattr(tr, "retracted", False)),
        "meld_id": getattr(tr, "meld_id", None),
        "claimed": bool(getattr(tr, "claimed", False)),
        "box": [round(float(v), 1) for v in b], "cx": round(cx, 1), "cy": round(cy, 1),
        "tw": round(tile_w(b), 1),
        "votes": {str(k): round(float(v), 3) for k, v in list(getattr(tr, "votes", {}).items())[:6]},
    }


def run_variant(tag: str, mode: str, t0: float, dur: float) -> dict:
    apply_mode_env(mode)
    from mahjong import live_server as LS
    from mahjong.glasses import build_glasses_view, load_ruleset_config
    from mahjong.live import build_simulated_document, build_replay_document

    video = find_video()
    rules = load_ruleset_config("hainan_mahjong")
    doc = build_replay_document(build_simulated_document(rules, 0.0, 200.0, seed=3), 0.0, 200.0, mode="sync")[0]

    # 仅运行期 monkeypatch：把 ledger_keep_on_gap 默认改回 True（不改生产文件）
    orig_init = LS.TableMemory.__init__
    if mode == "gaptrue":
        def patched_init(self, *args, **kwargs):
            kwargs.setdefault("ledger_keep_on_gap", True)
            return orig_init(self, *args, **kwargs)
        LS.TableMemory.__init__ = patched_init

    from mahjong.live_server import LiveAnalysisSession, LiveSessionRecord
    t_start = max(0.0, t0 - 6.0)
    t_end = min(199.0, t0 + dur + 2.0)
    analysis = LiveAnalysisSession(doc, start_time=t_start, end_time=t_end,
                                   mode="sync", video_name=video.name)
    record = LiveSessionRecord(
        session_id=f"indep_{tag}", video_path=str(video), start_time=t_start,
        end_time=t_end, doc=doc, mode="sync", video_name=video.name,
        analysis=analysis, rule_set_id="hainan_mahjong", rule_name="海南麻将",
        own_hand=[], learning_dir=None, auto_enabled=True, auto_status="warming",
        target_t=t_start, owner_enabled=False,
    )

    holder: dict = {"mem": None}
    events: list[dict] = []
    orig_ensure = LS._ensure_table_memory

    def hooked_ensure(rec):
        mem = orig_ensure(rec)
        if holder["mem"] is None:
            holder["mem"] = mem
            _hook_memory(mem, events, t_wall0)
        return mem

    LS._ensure_table_memory = hooked_ensure

    snaps: list[dict] = []
    t_wall0 = time.perf_counter()
    stop_evt = threading.Event()

    def clock():
        # 等待 worker 预热完成（与真实前端一致：页面拿到 running 后才开始推时间）
        while not stop_evt.is_set() and record.auto_status != "running":
            time.sleep(0.02)
        start_wall = time.perf_counter()
        cur = max(0.0, t0 - 6.0)
        while not stop_evt.is_set() and cur <= t0 + dur:
            record.target_t = round(cur, 4)
            # 前端约每 0.38s 推一次时间；这里以 ~0.30s 间隔更密推进，保证 1x 真实节奏
            time.sleep(0.30)
            cur = (t0 - 6.0) + (time.perf_counter() - start_wall)

    def poller():
        last_id = None
        while not stop_evt.is_set():
            with record.auto_lock:
                r = record.auto_result
            if r is not None and r is not last_id:
                last_id = r
                snaps.append({
                    "wall": round(time.perf_counter() - t_wall0, 3),
                    "t": r.get("t"), "input_t": r.get("input_t"),
                    "fast": bool(r.get("fast")), "bucket": r.get("bucket"),
                    "hand": list(r.get("hand") or []),
                    "hand_tiles": list(r.get("hand_tiles") or []),
                    "table_history": [dict(x) for x in (r.get("table_history") or [])],
                    "table_tracks": [dict(x) for x in (r.get("table_tracks") or [])],
                    "melds": [dict(x) for x in (r.get("melds") or [])],
                    "turn": r.get("turn"),
                })
            else:
                time.sleep(0.01)

    th_clock = threading.Thread(target=clock, daemon=True)
    th_poll = threading.Thread(target=poller, daemon=True)
    th_worker = threading.Thread(target=LS._auto_worker, args=(record,), daemon=True)
    th_worker.start()
    th_clock.start()
    th_poll.start()
    try:
        th_clock.join(timeout=dur + 35.0)
        time.sleep(0.3)
    finally:
        stop_evt.set()
        record.auto_stop.set()
        th_worker.join(timeout=10.0)
        th_poll.join(timeout=3.0)
        LS._ensure_table_memory = orig_ensure
        LS.TableMemory.__init__ = orig_init

    # 离线计算 HUD 未归属栏（与真实 glasses_page 一致口径）
    for s in snaps:
        auto = {"ok": True, "hand_tiles": s["hand_tiles"], "hand": s["hand"],
                "table": s["table_tracks"], "table_history": s["table_history"],
                "melds": s["melds"], "turn": s["turn"] or {}}
        try:
            v = build_glasses_view(doc, rules, {}, s["hand"], float(s["t"] or 0.0), {},
                                   auto_result=auto, owner_enabled=False)
            un = v["rivers"].get("未归属", {})
            s["unowned"] = [str(x.get("tile")) for x in (un.get("ordered") or [])]
            s["unowned_detail"] = [{"tile": str(x.get("tile")), "track_id": x.get("track_id"),
                                    "seq": x.get("seq"), "first_t": x.get("first_t")}
                                   for x in (un.get("ordered") or [])]
        except Exception as exc:
            s["unowned"] = []
            s["unowned_detail"] = []
            s["hud_error"] = str(exc)
        s.pop("table_history", None)
        s.pop("table_tracks", None)

    res = {
        "tag": tag, "mode": mode, "t0": t0, "dur": dur,
        "env": {k: os.environ.get(k) for k in (
            "MAHJONG_HAND_ORDER_STABLE", "MAHJONG_FAST_TABLE_MODE", "MAHJONG_FAST_ROI_GAP",
            "MAHJONG_KEYFRAME_GATE", "MAHJONG_CHASE_LAG")},
        "ledger_keep_on_gap_default": True if mode == "gaptrue" else False,
        "auto_status": record.auto_status, "auto_error": record.auto_error,
        "n_snaps": len(snaps), "n_events": len(events), "snaps": snaps, "events": events,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"raw_{tag}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"[{tag}] status={record.auto_status} snaps={len(snaps)} events={len(events)}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    # ONNX Runtime 在解释器退出阶段偶发 Windows 0xC0000409；结果已落盘，直接退出避免假失败
    os._exit(0)


def _hook_memory(mem, events: list[dict], t_wall0: float) -> None:
    """只在运行期包装实例方法，记录轨迹身份/牌名变化与重绑调用链。"""
    pre: dict[int, dict] = {}

    def rec(t, kind, **kw):
        d = {"t": round(float(t), 3), "kind": kind}
        d.update(kw)
        events.append(d)

    orig_update = mem.update
    wrappers = {}
    for name in ("_pair_transfers", "_rebind_occluded", "_revive_gone", "_new_track",
                 "_maybe_refresh_label", "_transfer", "_reset", "_reset_keep_ledger"):
        fn = getattr(mem, name, None)
        if callable(fn):
            def make_wrap(n, f):
                def w(*a, **kw):
                    try:
                        pre_t = float(mem._last_t)
                    except Exception:
                        pre_t = -1.0
                    before = {int(tr.track_id): snap_track(tr) for tr in mem._tracks.values()} if n != "_new_track" else {}
                    out = f(*a, **kw)
                    after = {int(tr.track_id): snap_track(tr) for tr in mem._tracks.values()} if n != "_new_track" else {}
                    diffs = []
                    for tid, now in after.items():
                        old = before.get(tid)
                        if old is None:
                            diffs.append({"tid": tid, "op": "create", "tile": now["tile"]})
                            continue
                        if old["tile"] != now["tile"] or old["label_source"] != now["label_source"]:
                            jump = math.hypot(now["cx"] - old["cx"], now["cy"] - old["cy"]) / max(1.0, old["tw"])
                            diffs.append({"tid": tid, "op": "label", "old": old["tile"], "new": now["tile"],
                                          "src": now["label_source"], "old_src": old["label_source"],
                                          "jump_tiles": round(jump, 3),
                                          "old_pos": [old["cx"], old["cy"]], "new_pos": [now["cx"], now["cy"]]})
                        elif math.hypot(now["cx"] - old["cx"], now["cy"] - old["cy"]) > 0.5 * old["tw"]:
                            diffs.append({"tid": tid, "op": "move", "tile": now["tile"],
                                          "jump_tiles": round(math.hypot(now["cx"] - old["cx"], now["cy"] - old["cy"]) / max(1.0, old["tw"]), 3),
                                          "old_pos": [old["cx"], old["cy"]], "new_pos": [now["cx"], now["cy"]]})
                    rec(pre_t, "call_" + n, diffs=diffs)
                    return out
                return w
            wrappers[name] = fn
            setattr(mem, name, make_wrap(name, fn))

    def wrapped_update(t, rows, *a, **kw):
        t_in = time.perf_counter()
        out = orig_update(t, rows, *a, **kw)
        try:
            events.append({"t": round(float(t), 3), "kind": "timing",
                           "wall": round(t_in - t_wall0, 3),
                           "dur_ms": round((time.perf_counter() - t_in) * 1000, 1),
                           "n_rows": len(rows), "n_tracks": len(mem._tracks)})
            cur = {int(tr.track_id): snap_track(tr) for tr in mem._tracks.values()}
            gone = {int(tr.track_id): snap_track(tr) for tr in getattr(mem, "_gone", [])}
            for tid, now in cur.items():
                old = pre.get(tid)
                if old is None:
                    rec(t, "create", tid=tid, **{k: now[k] for k in (
                        "tile", "state", "confirmed", "hits", "seq", "first_t",
                        "label_source", "pending", "cx", "cy", "tw", "votes")})
                else:
                    if now["tile"] != old["tile"]:
                        jump = math.hypot(now["cx"] - old["cx"], now["cy"] - old["cy"]) / max(1.0, old["tw"])
                        rec(t, "label_change", tid=tid, old_tile=old["tile"], new_tile=now["tile"],
                            source=now["label_source"], old_source=old["label_source"],
                            jump_tiles=round(jump, 3), old_pos=[old["cx"], old["cy"]],
                            new_pos=[now["cx"], now["cy"]], confirmed=now["confirmed"],
                            hits=now["hits"], user_fixed=now["user_fixed"],
                            pending=now["pending"], votes=now["votes"])
                    if now["pending"] != old["pending"]:
                        rec(t, "pending_change", tid=tid, tile=now["tile"],
                            old=old["pending"], new=now["pending"], hits=now["hits"])
                    if now["confirmed"] != old["confirmed"]:
                        rec(t, "confirm_change", tid=tid, tile=now["tile"],
                            old=old["confirmed"], new=now["confirmed"], hits=now["hits"])
                pre[tid] = now
            for tid in list(pre.keys()):
                if tid not in cur and tid not in gone:
                    rec(t, "track_gone", tid=tid, tile=pre[tid]["tile"], state=pre[tid]["state"])
                    pre.pop(tid, None)
                elif tid in gone and tid not in cur:
                    rec(t, "to_gone", tid=tid, tile=gone[tid]["tile"])
                    pre.pop(tid, None)
            # 采样当前 history_rows 内部口径
            if not hasattr(mem, "_indep_seq"):
                mem._indep_seq = 0
            mem._indep_seq += 1
            if mem._indep_seq % 2 == 0:
                rec(t, "hist_state", rows=[{"tid": r["track_id"], "tile": r["tile"], "seq": r["seq"],
                                            "first_t": round(float(r["first_t"]), 3),
                                            "cx": round(center(r["box"])[0], 1),
                                            "cy": round(center(r["box"])[1], 1),
                                            "label_source": str(r.get("label_source") or "")}
                                           for r in mem.history_rows()],
                    view_state=getattr(mem, "view_state", None),
                    seen=len(cur), gone=len(gone))
        except Exception as exc:
            rec(t, "hook_error", error=str(exc))
        return out

    mem.update = wrapped_update


def load_gt_v4(seg: tuple[float, float]) -> dict[int, list[dict]]:
    by_t: dict[int, list[dict]] = defaultdict(list)
    p = ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl"
    for line in p.open(encoding="utf-8-sig"):
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") in ("我手牌", "区域外"):
            continue
        if str(r.get("tile") or "") in ("", "未知"):
            continue
        t = float(r["t_ms"]) / 1000.0
        if seg[0] <= t <= seg[1]:
            by_t[int(r["t_ms"])].append(r)
    return dict(by_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--variant", choices=("pre", "post", "gaptrue"))
    ap.add_argument("--t0", type=float, default=68.0)
    ap.add_argument("--dur", type=float, default=15.0)
    args = ap.parse_args()
    if args.all:
        for tag, mode in (("pre", "pre"), ("post", "post"), ("gaptrue", "gaptrue")):
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            cmd = [sys.executable, "-X", "utf8", str(Path(__file__)),
                   "--variant", tag, "--t0", str(args.t0), "--dur", str(args.dur)]
            subprocess.run(cmd, env=env, check=True)
    elif args.variant:
        run_variant(args.variant, args.variant, args.t0, args.dur)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
