# -*- coding: utf-8 -*-
"""RT_r6 1x ABBA：MAHJONG_FAST_BUCKET_FIX 关/开各两轮（A off→B on→B on→A off），
41s 起播 42s 墙钟，safe_lock。记录每帧 fast 与 input_t → fast 占比 + 整秒桶误触发归因，
并 eval_frames 双口径 (64,83) 与 (40,100)。"""
from __future__ import annotations
import sys, os, time, json, threading, statistics
from pathlib import Path
ROOT = "D:/AI-Projects/mahjong_ai_v1"
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/outputs/pkg_live"); sys.path.insert(0, ROOT + "/outputs/handoff_1226")
import dead_ledger_eval_lib as L
from safe_lock import safe_lock
from mahjong.live import build_simulated_document
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE, AUTO_FAST_LAG
from mahjong.rules import load_rules

OUT = Path(ROOT + "/outputs/handoff_1226/RT_r6")
AFL = float(os.environ.get("MAHJONG_AUTO_FAST_LAG") or AUTO_FAST_LAG)
START, DUR = 41.0, 42.0


def run_case(tag, bucket_fix):
    os.environ["MAHJONG_FAST_BUCKET_FIX"] = "1" if bucket_fix else "0"
    os.environ.pop("MAHJONG_AUTO_FAST_LAG", None)
    rules = load_rules("config/hainan_rules.json")
    doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
    rec = LiveSessionRecord(session_id=tag, video_path=str(Path("data/uploads/麻将素材1.mp4").resolve()),
                            start_time=START, end_time=START + DUR + 30, doc=doc, mode=SIM_MODE,
                            video_name="bench.mp4", analysis=None, auto_enabled=True, auto_status="warming",
                            target_t=START, learning_dir=None)
    w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True)
    t0 = time.monotonic(); w.start()
    while rec.auto_status in ("warming", "off") and time.monotonic() - t0 < 40:
        time.sleep(0.05)
    assert rec.auto_status == "running", f"引擎未就绪: {rec.auto_status} {rec.auto_error}"
    tplay0 = time.monotonic(); stop = threading.Event()

    def pump():
        while not stop.is_set():
            rec.target_t = START + (time.monotonic() - tplay0)
            time.sleep(0.05)
    threading.Thread(target=pump, daemon=True).start()

    snaps, last_sig = [], None
    while time.monotonic() - tplay0 < DUR:
        res = rec.auto_result
        if res and res.get("ok"):
            it = float(res.get("input_t") if res.get("input_t") is not None else (res.get("t") or 0.0))
            rt = float(res.get("t") or 0.0)
            hist = list(res.get("table_history") or [])
            sig = (round(it, 2), round(rt, 2), len(hist), tuple(r.get("tile") for r in hist[:20]))
            if sig != last_sig:
                snaps.append({"input_t": it, "t": rt, "target": float(rec.target_t), "fast": bool(res.get("fast")),
                              "rows": [(str(x.get("tile") or ""), list(x.get("box") or []), x.get("track_id"), x.get("meld")) for x in hist]})
                last_sig = sig
        time.sleep(0.03)
    stop.set(); rec.auto_stop.set(); w.join(timeout=8)

    # fast 占比 + 整秒桶误触发归因（fast=True 但真实间隔<AFL，且跨整秒桶>=AFL → 纯桶误判）
    n_fast = sum(1 for s in snaps if s["fast"])
    misfire_bucket = 0
    for i in range(1, len(snaps)):
        prev_it = snaps[i - 1]["input_t"]; cur = snaps[i]["input_t"]
        if snaps[i]["fast"] and (cur - prev_it) < AFL and (cur - float(int(prev_it))) >= AFL:
            misfire_bucket += 1
    frames = sorted([(s["input_t"], [{"tile": x[0], "box": x[1]} for x in s["rows"] if x[0] and x[0] != "?" and not x[3]]) for s in snaps], key=lambda x: x[0])
    m83 = L.eval_frames(frames, (64, 83))
    m100 = L.eval_frames(frames, (40, 100))
    prev, lost, reentry = set(), set(), 0
    for s in snaps:
        cur = {x[2] for x in s["rows"] if x[2] is not None and not x[3]}
        for tid in (cur - prev):
            if tid in lost:
                reentry += 1; lost.discard(tid)
        for tid in (prev - cur):
            lost.add(tid)
        prev = cur
    lags = [s["target"] - s["t"] for s in snaps]
    summ = {"tag": tag, "bucket_fix": bucket_fix, "n_updates": len(snaps),
            "update_rate_per_s": round(len(snaps) / DUR, 3), "fps": round(len(snaps) / DUR, 3),
            "fast_frames": n_fast, "fast_ratio": round(n_fast / max(1, len(snaps)), 4),
            "misfire_bucket": misfire_bucket, "misfire_ratio": round(misfire_bucket / max(1, len(snaps)), 4),
            "lag_p50": round(statistics.median(lags), 3) if lags else None,
            "seg64_83": {k: m83[k] for k in ("precision", "recall", "top1", "correct", "gt_rows", "pred_rows")},
            "seg40_100": {k: m100[k] for k in ("precision", "recall", "top1", "correct", "gt_rows", "pred_rows")},
            "churn40_100": [m100["churn"]["removed_events"], m100["churn"]["renamed_at_pos_events"], m100["churn"]["order_inversions"]],
            "reentry": reentry}
    print(f"[{tag}] fix={bucket_fix} 更新{summ['n_updates']}({summ['update_rate_per_s']}/s) fast={n_fast}({summ['fast_ratio']:.2f}) "
          f"桶误触发={misfire_bucket}({summ['misfire_ratio']:.2f}) lagp50={summ['lag_p50']} "
          f"64-83 P{m83['precision']:.3f}/R{m83['recall']:.3f}/对{m83['correct']} | 40-100 P{m100['precision']:.3f}/R{m100['recall']:.3f} reentry={reentry}", flush=True)
    (OUT / f"{tag}_snaps.json").write_text(json.dumps(snaps, ensure_ascii=False), encoding="utf-8")
    return summ


def main():
    results = []
    plan = [("A1_off", False), ("B1_on", True), ("B2_on", True), ("A2_off", False)]
    with safe_lock("RT_r6_1x_abba", 1800):
        print(f"[safe_lock] acquired {time.strftime('%H:%M:%S')} AFL={AFL}", flush=True)
        for tag, bf in plan:
            results.append(run_case(tag, bf))
            (OUT / "rt6_1x_abba.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            time.sleep(4)
    (OUT / "ABBA_DONE").write_text("done", encoding="utf-8")
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
