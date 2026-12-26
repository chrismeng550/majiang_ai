# -*- coding: utf-8 -*-
"""主线 r7：hist_dedup 实时保护 1x ABBA（A=guard关 B=guard开），62-84s，记录可见行闪烁事件。"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/pkg_live"))
sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))

import dead_ledger_eval_lib as L  # noqa: E402
from safe_lock import safe_lock  # noqa: E402
from mahjong.live import build_simulated_document  # noqa: E402
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE  # noqa: E402
from mahjong.rules import load_rules  # noqa: E402

OUT = ROOT / "outputs/handoff_1226/main_r7"
START, DUR = 62.0, 22.0

for _k in ("MAHJONG_HANDOVER_DIST", "MAHJONG_EXCLUDE_MELDZONE_LEDGER", "MAHJONG_TIME_GRID",
           "MAHJONG_AUTO_FAST_LAG", "MAHJONG_FAST_BUCKET_FIX", "MAHJONG_STALE_ROW_RELEASE",
           "MAHJONG_ROI_REDETECT", "MAHJONG_RECHECK_CONFLICT", "MAHJONG_ML_R8_STALE_REPLACE"):
    os.environ.pop(_k, None)


def center(b):
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def visible_events(snaps):
    """按 45px 1-1 匹配统计每帧可见行 removed/added/renamed 事件。"""
    rem = add = ren = 0
    prev = None
    for s in snaps:
        rows = [r for r in s["hist"] if r.get("tile") and r.get("tile") != "?" and not r.get("meld")]
        if prev is not None:
            used = set()
            for ra in prev:
                ax, ay = center(ra["box"])
                best, bd = None, 45.0
                for j, rb in enumerate(rows):
                    if j in used:
                        continue
                    bx, by = center(rb["box"])
                    d = math.hypot(ax - bx, ay - by)
                    if d <= bd:
                        best, bd = j, d
                if best is None:
                    rem += 1
                else:
                    used.add(best)
                    if str(ra.get("tile")) != str(rows[best].get("tile")):
                        ren += 1
            add += len(rows) - len(used)
        prev = rows
    n = max(1, len(snaps) - 1)
    return {"removed": rem, "added": add, "renamed": ren, "per_frame": round((rem + add + ren) / n, 3)}


def run_case(tag, guard_val):
    os.environ["MAHJONG_HIST_DEDUP_LIVE_GUARD"] = guard_val
    rules = load_rules("config/hainan_rules.json")
    doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
    rec = LiveSessionRecord(
        session_id=tag, video_path=str((ROOT / "data/uploads/麻将素材1.mp4").resolve()),
        start_time=START, end_time=START + DUR + 30, doc=doc, mode=SIM_MODE,
        video_name="bench.mp4", analysis=None, auto_enabled=True, auto_status="warming",
        target_t=START, learning_dir=None,
    )
    w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True)
    t0 = time.monotonic()
    w.start()
    while rec.auto_status in ("warming", "off") and time.monotonic() - t0 < 60:
        time.sleep(0.05)
    assert rec.auto_status == "running", f"引擎未就绪: {rec.auto_status} {rec.auto_error}"
    t_play0 = time.monotonic()
    stop_ev = threading.Event()

    def pump():
        while not stop_ev.is_set():
            rec.target_t = START + (time.monotonic() - t_play0)
            time.sleep(0.05)

    threading.Thread(target=pump, daemon=True).start()
    snaps, last_sig = [], None
    while time.monotonic() - t_play0 < DUR:
        res = rec.auto_result
        if res and res.get("ok"):
            it = float(res.get("input_t") if res.get("input_t") is not None else (res.get("t") or 0.0))
            hist = list(res.get("table_history") or [])
            sig = (round(it, 2), round(float(res.get("t") or 0), 2), len(hist),
                   tuple((r.get("track_id"), r.get("tile")) for r in hist))
            if sig != last_sig:
                snaps.append({
                    "input_t": round(it, 2), "t": round(float(res.get("t") or 0), 2),
                    "fast": bool(res.get("fast")),
                    "hist": [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []),
                              "tid": r.get("track_id"), "meld": bool(r.get("meld"))} for r in hist],
                })
                last_sig = sig
        time.sleep(0.02)
    stop_ev.set()
    rec.auto_stop.set()
    w.join(timeout=8)

    frames = [(s["input_t"], [{"tile": x["tile"], "box": x["box"], "track_id": x["tid"]}
                              for x in s["hist"] if x["tile"] and x["tile"] != "?" and not x["meld"]])
              for s in snaps]
    m = L.eval_frames(frames, (64, 83))
    ev = visible_events(snaps)
    summary = {
        "tag": tag, "guard": guard_val, "n_updates": len(snaps),
        "update_rate_per_s": round(len(snaps) / DUR, 3),
        "fast_ratio": round(sum(1 for s in snaps if s["fast"]) / max(1, len(snaps)), 3),
        "P": m["precision"], "R": m["recall"], "Top1": m["top1"], "correct": m["correct"],
        "gt_rows": m["gt_rows"], "pred_rows": m["pred_rows"],
        "churn": [m["churn"]["removed_events"], m["churn"]["renamed_at_pos_events"], m["churn"]["order_inversions"]],
        "visible_events": ev,
    }
    print(f"[{tag}] guard={guard_val} 更新={len(snaps)} fast={summary['fast_ratio']} P={summary['P']:.4f} R={summary['R']:.4f} "
          f"Top1={summary['Top1']:.4f} 对={summary['correct']}/{summary['gt_rows']} churn={summary['churn']} "
          f"ev/f={ev['per_frame']} (r{ev['removed']}/a{ev['added']}/n{ev['renamed']})", flush=True)
    (OUT / f"guard_{tag}_snaps.json").write_text(json.dumps(snaps, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    results = []
    plan = [("A1_off", "0"), ("B1_on", "1"), ("B2_on", "1"), ("A2_off", "0")]
    with safe_lock("main_r7_1x", 1800):
        for tag, gv in plan:
            results.append(run_case(tag, gv))
            (OUT / "e2e_guard_abba.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            time.sleep(3)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
