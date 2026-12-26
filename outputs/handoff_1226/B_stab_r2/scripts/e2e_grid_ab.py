# -*- coding: utf-8 -*-
"""B_stab_r2 验收：固定时间栅格 G=0.3 vs 基线（MAHJONG_TIME_GRID=0）4+4 次真实 GPU 1x 回放。

口径与主线 e2e_ledger_ab.py 完全一致（labels_v4 45px 经 L.eval_frames，seg=(40,100)，41s 起播 42s 墙钟），
互斥改用 safe_lock（不用旧 mkdir 锁），每轮结果落盘防丢。
"""
import sys, os, time, json, threading, statistics, gc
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
from mahjong.table_regions import meld_zone_of_box

OUT_DIR = Path(ROOT + "/outputs/handoff_1226/B_stab_r2/out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = OUT_DIR / "e2e_grid_ab_summary.json"

# 固定生产默认（排除外部 shell 残留 env 干扰，两组唯一变量是 MAHJONG_TIME_GRID）
for _k in ("MAHJONG_HANDOVER_DIST", "MAHJONG_EXCLUDE_MELDZONE_LEDGER"):
    os.environ.pop(_k, None)


def run_case(tag, grid_val, start_t=41.0, dur=42.0):
    os.environ["MAHJONG_TIME_GRID"] = grid_val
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
    while rec.auto_status in ("warming", "off") and time.monotonic() - t0 < 30:
        time.sleep(0.05)
    assert rec.auto_status == "running", f"引擎未就绪: {rec.auto_status} {rec.auto_error}"
    t_play0 = time.monotonic()
    stop_ev = threading.Event()

    def pump():
        while not stop_ev.is_set():
            rec.target_t = start_t + (time.monotonic() - t_play0)
            time.sleep(0.05)

    pt = threading.Thread(target=pump, daemon=True)
    pt.start()
    snaps = []
    last_sig = None
    while time.monotonic() - t_play0 < dur:
        res = rec.auto_result
        if res and res.get("ok"):
            it = float(res.get("input_t") if res.get("input_t") is not None else (res.get("t") or 0.0))
            rt = float(res.get("t") or 0.0)
            hist = list(res.get("table_history") or [])
            sig = (round(it, 3), round(rt, 3), len(hist), tuple(r.get("tile") for r in hist[:20]))
            if sig != last_sig:
                snaps.append((it, rt, float(rec.target_t),
                              [(str(r.get("tile") or ""), list(r.get("box") or []), r.get("track_id"), r.get("meld")) for r in hist]))
                last_sig = sig
        time.sleep(0.03)
    stop_ev.set()
    rec.auto_stop.set()
    w.join(timeout=8)

    frames = sorted([(s[0], [{"tile": x[0], "box": x[1]} for x in s[3] if x[0] and x[0] != "?" and not x[3]]) for s in snaps], key=lambda x: x[0])
    m = L.eval_frames(frames, (40, 100))
    ch = m["churn"]
    mz_hits = sum(1 for s in snaps for x in s[3] if not x[3] and meld_zone_of_box(x[1], 1920, 1080))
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
    its = [s[0] for s in sorted(snaps, key=lambda s: s[0])]
    dts = [round(b - a, 3) for a, b in zip(its, its[1:])]
    on_grid_dts = [d for d in dts if abs(d / 0.3 - round(d / 0.3)) < 1e-3]
    non_mult_input_ts = [t for t in its if abs(t / 0.3 - round(t / 0.3)) > 1e-3]

    def near(target):
        if not snaps:
            return None
        s = min(snaps, key=lambda s: abs(s[0] - target))
        all_tiles = [x[0] for x in s[3] if x[0]]
        non_meld = [x[0] for x in s[3] if x[0] and not x[3]]
        return {"snap_input_t": s[0], "n_all_rows": len(s[3]), "n_non_meld_rows": len(non_meld),
                "tiles_all": all_tiles, "tiles_non_meld": non_meld}

    summary = {
        "tag": tag, "grid_env": grid_val,
        "n_updates": len(snaps), "update_rate_per_s": round(len(snaps) / dur, 3),
        "input_t_interval_min_p50_max": [min(dts) if dts else 0, statistics.median(dts) if dts else 0, max(dts) if dts else 0],
        "dt_grid_multiple_ratio": round(len(on_grid_dts) / len(dts), 4) if dts else None,
        "n_input_t_not_0p3_mult": len(non_mult_input_ts),
        "input_t_first_last": [its[0] if its else None, its[-1] if its else None],
        "P": m["precision"], "R": m["recall"], "Top1": m["top1"], "correct": m["correct"],
        "gt_rows": m["gt_rows"], "pred_rows": m["pred_rows"],
        "flicker_removed": ch["removed_events"], "renamed": ch["renamed_at_pos_events"],
        "order_inversions": ch["order_inversions"], "reentry": reentry, "mz_ledger_hits": mz_hits,
        "lag_p50": round(statistics.median(lags), 3) if lags else None,
        "lag_p95": round(sorted(lags)[int(len(lags) * 0.95)], 3) if lags else None,
        "t78": near(78.0), "t81_7": near(81.7),
    }
    print(f"[{tag}] grid={grid_val} 更新={summary['n_updates']}({summary['update_rate_per_s']}/s) "
          f"dt_min/p50/max={summary['input_t_interval_min_p50_max']} 网格间隔占比={summary['dt_grid_multiple_ratio']} "
          f"P={summary['P']:.4f} R={summary['R']:.4f} Top1={summary['Top1']:.4f} 对={summary['correct']}/{summary['gt_rows']} "
          f"闪没={summary['flicker_removed']} 改名={summary['renamed']} reentry={summary['reentry']} "
          f"滞后p50={summary['lag_p50']}s", flush=True)
    for key in ("t78", "t81_7"):
        info = summary[key]
        if info:
            print(f"   {key} input_t={info['snap_input_t']} 账本({info['n_all_rows']}条/非meld {info['n_non_meld_rows']}): "
                  + " ".join(info["tiles_all"]), flush=True)
    # 保存原始快照供复核
    (OUT_DIR / f"{tag}_snaps.json").write_text(json.dumps([
        {"input_t": s[0], "t": s[1], "target": s[2],
         "rows": [{"tile": x[0], "track_id": x[2], "meld": bool(x[3])} for x in s[3]]}
        for s in snaps
    ], ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    results = []
    if SUMMARY_PATH.exists():
        results = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    plan = (
        [("base_g0_%d" % i, "0") for i in range(1, 5)]
        + [("grid_g03_%d" % i, "0.3") for i in range(1, 5)]
    )
    done_tags = {r["tag"] for r in results}
    todo = [x for x in plan if x[0] not in done_tags]
    print(f"待跑 {len(todo)} 次: {[x[0] for x in todo]}", flush=True)
    with safe_lock("B_stab_r2", 1800):
        print(f"[safe_lock] acquired at {time.strftime('%H:%M:%S')}", flush=True)
        for idx, (tag, gv) in enumerate(todo):
            # 每轮跑前重新核对 vision_auto 等生产文件不被人改（记录 md5）
            import hashlib
            md5s = {f: hashlib.md5(Path(f).read_bytes()).hexdigest()[:12] for f in
                    ("mahjong/live_server.py", "mahjong/vision_auto.py", "mahjong/table_memory.py")}
            s = run_case(tag, gv)
            s["md5"] = md5s
            s["wall_clock"] = time.strftime("%H:%M:%S")
            results.append(s)
            SUMMARY_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            gc.collect()
            time.sleep(5)
    (OUT_DIR / "E2E_DONE").write_text("done", encoding="utf-8")
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
