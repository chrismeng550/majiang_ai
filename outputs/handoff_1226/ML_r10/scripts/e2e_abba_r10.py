# -*- coding: utf-8 -*-
"""ML R10 1x ABBA：A=调度关+R8关，B=调度开+R8开（A1→B1→B2→A2），41s 起播各 42s 墙钟，safe_lock。"""
import sys, os, time, json, threading, statistics
from pathlib import Path

ROOT = "D:/AI-Projects/mahjong_ai_v1"
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/outputs/pkg_live")
sys.path.insert(0, ROOT + "/outputs/handoff_1226")

import dead_ledger_eval_lib as L
from safe_lock import safe_lock
from mahjong.live import build_simulated_document
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE
from mahjong.rules import load_rules

OUT_DIR = Path(ROOT + "/outputs/handoff_1226/ML_r10")
SUMMARY = OUT_DIR / "ml_r10_1x_abba.json"

for _k in ("MAHJONG_HANDOVER_DIST", "MAHJONG_EXCLUDE_MELDZONE_LEDGER", "MAHJONG_TIME_GRID"):
    os.environ.pop(_k, None)


def run_case(tag, sched_val, r8_val, start_t=41.0, dur=42.0):
    os.environ["MAHJONG_RECHECK_CONFLICT"] = sched_val
    os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = r8_val
    rules = load_rules("config/hainan_rules.json")
    doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
    rec = LiveSessionRecord(
        session_id=tag, video_path=str(Path("data/uploads/麻将素材1.mp4").resolve()),
        start_time=start_t, end_time=start_t + dur + 30, doc=doc, mode=SIM_MODE,
        video_name="bench.mp4", analysis=None, auto_enabled=True, auto_status="warming",
        target_t=start_t, learning_dir=None,
    )
    w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True)
    t0 = time.monotonic()
    w.start()
    while rec.auto_status in ("warming", "off") and time.monotonic() - t0 < 40:
        time.sleep(0.05)
    assert rec.auto_status == "running", f"引擎未就绪: {rec.auto_status} {rec.auto_error}"
    t_play0 = time.monotonic()
    stop_ev = threading.Event()

    def pump():
        while not stop_ev.is_set():
            rec.target_t = start_t + (time.monotonic() - t_play0)
            time.sleep(0.05)

    threading.Thread(target=pump, daemon=True).start()
    snaps, last_sig = [], None
    fixes_seen = {}
    while time.monotonic() - t_play0 < dur:
        res = rec.auto_result
        if res and res.get("ok"):
            it = float(res.get("input_t") if res.get("input_t") is not None else (res.get("t") or 0.0))
            rt = float(res.get("t") or 0.0)
            hist = list(res.get("table_history") or [])
            sig = (round(it, 2), round(rt, 2), len(hist), tuple(r.get("tile") for r in hist[:20]))
            if sig != last_sig:
                snaps.append((it, rt, float(rec.target_t),
                              [(str(r.get("tile") or ""), list(r.get("box") or []), r.get("track_id"), r.get("meld")) for r in hist]))
                last_sig = sig
        tm = rec.table_memory
        if tm is not None:
            for f in list(tm.fixes):
                if f.get("reason") == "R8连续高置信分类冲突替换":
                    fixes_seen[(f["t"], f["track_id"], f["from"], f["to"])] = f
        time.sleep(0.03)
    stop_ev.set()
    rec.auto_stop.set()
    w.join(timeout=8)

    frames = sorted([(s[0], [{"tile": x[0], "box": x[1]} for x in s[3] if x[0] and x[0] != "?" and not x[3]]) for s in snaps], key=lambda x: x[0])
    m = L.eval_frames(frames, (40, 100))
    ch = m["churn"]
    prev, lost, reentry = set(), set(), 0
    for s in snaps:
        cur = {x[2] for x in s[3] if x[2] is not None and not x[3]}
        for tid in (cur - prev):
            if tid in lost:
                reentry += 1
                lost.discard(tid)
        for tid in (prev - cur):
            lost.add(tid)
        prev = cur
    lags = [s[2] - s[1] for s in snaps]
    near78 = [x[0] for x in (min(snaps, key=lambda s: abs(s[0] - 78.0))[3] if snaps else [])]
    summary = {
        "tag": tag, "sched_env": sched_val, "r8_env": r8_val,
        "n_updates": len(snaps), "update_rate_per_s": round(len(snaps) / dur, 3),
        "P": m["precision"], "R": m["recall"], "Top1": m["top1"], "correct": m["correct"],
        "gt_rows": m["gt_rows"], "pred_rows": m["pred_rows"],
        "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
        "reentry": reentry, "lag_p50": round(statistics.median(lags), 3) if lags else None,
        "t78_tiles": near78,
        "r8_replace_fixes": [fixes_seen[k] for k in sorted(fixes_seen.keys())],
    }
    print(f"[{tag}] sched={sched_val} r8={r8_val} 更新={summary['n_updates']}({summary['update_rate_per_s']}/s) "
          f"P={summary['P']:.4f} R={summary['R']:.4f} Top1={summary['Top1']:.4f} 对={summary['correct']}/{summary['gt_rows']} "
          f"churn={summary['churn']} reentry={reentry} 滞后p50={summary['lag_p50']} r8替换={len(summary['r8_replace_fixes'])}", flush=True)
    for f in summary["r8_replace_fixes"]:
        print(f"    r8_replace: t={f['t']} tid={f['track_id']} {f['from']}→{f['to']}", flush=True)
    (OUT_DIR / f"{tag}_snaps.json").write_text(json.dumps([
        {"input_t": s[0], "t": s[1], "target": s[2], "rows": [{"tile": x[0], "tid": x[2], "meld": x[3]} for x in s[3]]}
        for s in snaps
    ], ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    results = []
    plan = [("A1_00_1", "0", "0"), ("B1_11_2", "1", "1"), ("B2_11_3", "1", "1"), ("A2_00_4", "0", "0")]
    with safe_lock("ML_r10_1x_abba", 1800):
        print(f"[safe_lock] acquired {time.strftime('%H:%M:%S')}", flush=True)
        for tag, sv, rv in plan:
            results.append(run_case(tag, sv, rv))
            SUMMARY.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            time.sleep(4)
    (OUT_DIR / "ABBA_DONE").write_text("done", encoding="utf-8")
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
