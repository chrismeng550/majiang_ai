# -*- coding: utf-8 -*-
"""ML R9 1x ABBA：MAHJONG_ML_R8_STALE_REPLACE 关(A) / 开(B) 各两轮（A1→B1→B2→A2）。

同一段 41s 起播 42s 墙钟，labels_v4 45px L.eval_frames，safe_lock 互斥。
单个进程内串行跑完 4 轮：保持 vision_auto 模块内存实例不变（隔离 C_perc_r4 并行改盘），
每轮新建 LiveSessionRecord → 新建 TableMemory 读取当轮 MAHJONG_ML_R8_STALE_REPLACE。
"""
import sys
import os
import time
import json
import threading
import statistics
import subprocess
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

OUT_DIR = Path(ROOT + "/outputs/handoff_1226/ML_r9")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY = OUT_DIR / "ml_r9_1x_abba.json"

# 清理外部残留 env，使用生产默认（含 MAHJONG_WHITE_FIX 默认开、MAHJONG_TIME_GRID 默认关）
for _k in ("MAHJONG_HANDOVER_DIST", "MAHJONG_EXCLUDE_MELDZONE_LEDGER", "MAHJONG_TIME_GRID"):
    os.environ.pop(_k, None)


def run_case(tag, flag, start_t=41.0, dur=42.0):
    os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = flag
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
    snaps = []
    last_sig = None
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
                              [(str(r.get("tile") or ""), list(r.get("box") or []), r.get("track_id"), r.get("meld"),
                                str(r.get("label_source") or "")) for r in hist]))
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
    # 西/北风混淆对（ledger 非 meld 行 45px 匹配 GT）
    wind = {"西风→北风": 0, "北风→西风": 0}
    for tg, gl in L.gt_snapshots().items():
        if not (40 <= tg <= 100):
            continue
        if not frames:
            continue
        ft, rrows = min(frames, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        used = set()
        for p in rrows:
            b = p["box"]
            px, py = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            bj, bd = None, 45.0
            for j, g in enumerate(gl):
                if j in used:
                    continue
                d = ((px - float(g["cx"])) ** 2 + (py - float(g["cy"])) ** 2) ** 0.5
                if d <= bd:
                    bj, bd = j, d
            if bj is not None:
                used.add(bj)
                g = str(gl[bj]["tile"])
                p = str(p["tile"])
                if (g, p) in (("西风", "北风"), ("北风", "西风")):
                    wind[f"{g}→{p}"] += 1

    near78 = min(snaps, key=lambda s: abs(s[0] - 78.0))[3] if snaps else []
    tiles78 = [x[0] for x in near78]
    summary = {
        "tag": tag, "env_flag": flag,
        "n_updates": len(snaps), "update_rate_per_s": round(len(snaps) / dur, 3),
        "P": m["precision"], "R": m["recall"], "Top1": m["top1"], "correct": m["correct"],
        "gt_rows": m["gt_rows"], "pred_rows": m["pred_rows"],
        "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
        "reentry": reentry, "wind_pairs": wind,
        "lag_p50": round(statistics.median(lags), 3) if lags else None,
        "t78_tiles": tiles78,
        "r8_replace_fixes": [fixes_seen[k] for k in sorted(fixes_seen.keys())],
    }
    print(f"[{tag}] flag={flag} 更新={summary['n_updates']}({summary['update_rate_per_s']}/s) "
          f"P={summary['P']:.4f} R={summary['R']:.4f} Top1={summary['Top1']:.4f} 对={summary['correct']}/{summary['gt_rows']} "
          f"churn={summary['churn']} reentry={reentry} wind={wind} 滞后p50={summary['lag_p50']} "
          f"r8替换={len(summary['r8_replace_fixes'])}次", flush=True)
    for f in summary["r8_replace_fixes"]:
        print(f"    r8_replace: t={f['t']} tid={f['track_id']} {f['from']}→{f['to']}", flush=True)
    print(f"    t≈78 账本({len(tiles78)}): {' '.join(tiles78)}", flush=True)
    (OUT_DIR / f"{tag}_snaps.json").write_text(json.dumps([
        {"input_t": s[0], "t": s[1], "target": s[2], "rows": [{"tile": x[0], "tid": x[2], "meld": x[3]} for x in s[3]]}
        for s in snaps
    ], ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    try:
        _tp = subprocess.run(["tasklist", "/FI", "IMAGENAME eq python.exe"], capture_output=True, text=True)
        tl = (_tp.stdout or "") + (_tp.stderr or "")
    except Exception as exc:
        tl = f"tasklist call failed: {exc}"
    print("启动时 tasklist python.exe:\n" + tl, flush=True)
    results = []
    plan = [("A1_off_1", "0"), ("B1_on_2", "1"), ("B2_on_3", "1"), ("A2_off_4", "0")]
    with safe_lock("ML_r9_1x_abba", 1800):
        print(f"[safe_lock] acquired {time.strftime('%H:%M:%S')}", flush=True)
        for tag, flag in plan:
            s = run_case(tag, flag)
            results.append(s)
            SUMMARY.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            time.sleep(4)
    (OUT_DIR / "ABBA_DONE").write_text("done", encoding="utf-8")
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
