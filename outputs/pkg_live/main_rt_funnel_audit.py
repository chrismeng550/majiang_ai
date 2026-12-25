# -*- coding: utf-8 -*-
"""主模型：真实 1x 下的死牌漏斗、变来变去与速度分解诊断（运行期包装，不改生产文件）。"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
import dead_ledger_eval_lib as L  # noqa: E402


def run_funnel(t0: float = 55.0, dur: float = 28.0, out_tag: str = "funnel1") -> dict:
    from mahjong import live_server as LS
    from mahjong.glasses import load_ruleset_config
    from mahjong.live import build_replay_document, build_simulated_document
    from mahjong.live_server import LiveAnalysisSession, LiveSessionRecord
    from mahjong.vision_auto import get_vision_engine

    # 用主素材视频
    import eval_dynamic_ab as E
    video = Path(E.VIDEO)
    rules = load_ruleset_config("hainan_mahjong")
    doc = build_replay_document(build_simulated_document(rules, 0.0, 200.0, seed=3), 0.0, 200.0, mode="sync")[0]
    t_start = max(0.0, t0 - 6.0)
    t_end = min(199.0, t0 + dur + 2.0)
    analysis = LiveAnalysisSession(doc, start_time=t_start, end_time=t_end, mode="sync", video_name=video.name)
    record = LiveSessionRecord(
        session_id=f"funnel_{out_tag}", video_path=str(video), start_time=t_start, end_time=t_end,
        doc=doc, mode="sync", video_name=video.name, analysis=analysis, rule_set_id="hainan_mahjong",
        rule_name="海南麻将", own_hand=[], learning_dir=None, auto_enabled=True, auto_status="warming",
        target_t=t_start, owner_enabled=False,
    )

    eng = get_vision_engine()
    orig_ana = eng.analyze_frame
    orig_det = eng._detect
    ana_prof = []

    def wrapped_det(img):
        ts = time.perf_counter()
        out = orig_det(img)
        cur = ana_prof[-1] if ana_prof else None
        if cur is not None and cur.get("done") is False:
            cur.setdefault("det_ms", []).append((round(time.perf_counter() - ts, 1), int(img.shape[1]), int(img.shape[0])))
        return out

    eng._detect = wrapped_det

    def wrapped_ana(frame, rules_, *a, **kw):
        rec = {"wall0": time.perf_counter(), "fast": bool(kw.get("fast")), "roi": kw.get("roi"),
               "skip_hand": kw.get("skip_hand"), "mode": kw.get("table_detect_mode"), "done": False, "det_ms": []}
        ana_prof.append(rec)
        out = orig_ana(frame, rules_, *a, **kw)
        rec["total_ms"] = round((time.perf_counter() - rec["wall0"]) * 1000, 1)
        rec["det_ms_sum"] = round(sum(x[0] for x in rec["det_ms"]), 1)
        rec["det_calls"] = [(x[1], x[2]) for x in rec["det_ms"]]
        rec["done"] = True
        return out

    eng.analyze_frame = wrapped_ana

    # 包装 _run 之后的完整结果快照（在 _store 前后抓 history_rows 原始值）
    # 直接包 mem.history_rows 不可行（内部多次调用）；改为包 memory.update 结束后抓原始 history_rows
    holder = {"mem": None}
    mem_frames = []
    orig_ensure = LS._ensure_table_memory

    def hooked_ensure(rec):
        mem = orig_ensure(rec)
        if holder["mem"] is None:
            holder["mem"] = mem
            orig_upd = mem.update

            def wrapped_upd(t, rows, *a, **kw):
                out = orig_upd(t, rows, *a, **kw)
                try:
                    raw_hist = [dict(r) for r in mem.history_rows()]
                    # 内部未进 history 的轨迹快照
                    hidden_tr = []
                    hids = {r["track_id"] for r in raw_hist}
                    for tr in list(mem._tracks.values()):
                        if tr.track_id in hids:
                            continue
                        b = tr.box
                        hidden_tr.append({
                            "tid": tr.track_id, "tile": str(tr.label or ""), "state": tr.state,
                            "confirmed": bool(tr.confirmed), "hits": int(tr.hits),
                            "ft": round(float(tr.first_t), 2), "lt": round(float(tr.last_t), 2),
                            "pend": bool(tr.pending_association), "meld": tr.meld_id is not None,
                            "clm": bool(tr.claimed), "ret": bool(tr.retracted), "hid": bool(tr.hidden),
                            "pre": bool(mem._is_predeal(tr)), "mov": bool(tr.moving),
                            "cx": round((b[0] + b[2]) / 2, 1), "cy": round((b[1] + b[3]) / 2, 1),
                        })
                    mem_frames.append({
                        "t": round(float(t), 3),
                        "raw_hist": [{"tid": r["track_id"], "tile": r["tile"],
                                      "st": r.get("track_state"), "ft": r.get("first_t"),
                                      "seq": r.get("seq"), "settled": bool(r.get("settled")),
                                      "det_c": r.get("det_conf"), "cls_c": r.get("class_conf"),
                                      "share": r.get("share"), "hits": r.get("hits"),
                                      "src": r.get("source"), "conflict": bool(r.get("conflict")),
                                      "cx": round((r["box"][0] + r["box"][2]) / 2, 1),
                                      "cy": round((r["box"][1] + r["box"][3]) / 2, 1)}
                                     for r in raw_hist],
                        "hidden_tr": hidden_tr,
                        "melds": [{"action": m.get("action"), "tile": m.get("tile"),
                                   "n": len(m.get("track_ids") or []), "tids": m.get("track_ids"),
                                   "t": m.get("t"), "zone": m.get("zone")} for m in (mem.melds or [])],
                    })
                except Exception as exc:
                    mem_frames.append({"t": t, "err": str(exc)})
                return out

            mem.update = wrapped_upd
        return mem

    LS._ensure_table_memory = hooked_ensure

    stops = threading.Event()

    def clock():
        while not stops.is_set() and record.auto_status != "running":
            time.sleep(0.02)
        base = time.perf_counter()
        while not stops.is_set():
            cur = t_start + (time.perf_counter() - base)
            record.target_t = round(cur, 4)
            if cur >= t0 + dur:
                break
            time.sleep(0.30)

    tw0 = time.perf_counter()
    th_w = threading.Thread(target=LS._auto_worker, args=(record,), daemon=True)
    th_c = threading.Thread(target=clock, daemon=True)
    th_w.start(); th_c.start()
    try:
        th_c.join(timeout=dur + 45.0)
        time.sleep(0.4)
    finally:
        stops.set(); record.auto_stop.set()
        th_w.join(timeout=10.0)
        LS._ensure_table_memory = orig_ensure
        eng.analyze_frame = orig_ana
        eng._detect = orig_det

    # 收集 auto_result 的最终 history 和 table 用于对比（从 record 当前快照 + mem_frames）
    raw_out = {
        "t0": t0, "dur": dur, "video": str(video), "status": record.auto_status,
        "mem_frames": mem_frames, "ana_prof": ana_prof,
        "last_auto_t": (record.auto_result or {}).get("t"),
        "last_auto_history_n": len((record.auto_result or {}).get("table_history") or []),
        "last_auto_history": (record.auto_result or {}).get("table_history") or [],
        "last_auto_melds": (record.auto_result or {}).get("melds") or [],
    }
    (LIVE / f"main_rt_funnel_{out_tag}.json").write_text(json.dumps(raw_out, ensure_ascii=False), encoding="utf-8")
    print(f"[funnel] status={record.auto_status} mem_frames={len(mem_frames)} ana={len(ana_prof)}", flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    time.sleep(600)


if __name__ == "__main__":
    import subprocess as SP
    import sys as _s
    tag = "f1"
    t0, dur = 55.0, 28.0
    out_p = LIVE / f"main_rt_funnel_{tag}.json"
    out_p.unlink(missing_ok=True)
    code = f"import sys; sys.path.insert(0, r'{LIVE}'); import main_rt_funnel_audit as F; F.run_funnel({t0},{dur},'{tag}')"
    proc = SP.Popen([_s.executable, "-X", "utf8", "-c", code], stdout=SP.PIPE, stderr=SP.STDOUT)
    t_s = time.time()
    try:
        deadline = time.time() + 180.0
        while time.time() < deadline:
            if out_p.exists() and out_p.stat().st_size > 1000:
                time.sleep(0.3)
                break
            if proc.poll() is not None:
                break
            time.sleep(0.5)
    finally:
        proc.kill()
        proc.wait(timeout=10)
    print("elapsed", round(time.time() - t_s, 1), "exists", out_p.exists(), flush=True)
