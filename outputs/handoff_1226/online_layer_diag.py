# -*- coding: utf-8 -*-
import sys, os, time, json, threading, contextlib, statistics
from pathlib import Path
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1")
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live")
import dead_ledger_eval_lib as L
from mahjong.live import build_simulated_document
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE
from mahjong.rules import load_rules

LOCK = Path("D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live/_rt_locks/heavy_eval.lockdir")

@contextlib.contextmanager
def heavy_lock(role, timeout_s=1800):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            os.mkdir(LOCK)
            (LOCK / "owner.json").write_text(json.dumps({"role": role, "pid": os.getpid(), "t0": t0}), encoding="utf-8")
            break
        except FileExistsError:
            if time.time() - t0 > timeout_s:
                raise TimeoutError("锁超时")
            time.sleep(5)
    try:
        yield
    finally:
        for f in LOCK.glob("*"):
            f.unlink()
        LOCK.rmdir()


def run_one(tag, extra_env):
    for k, v in extra_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    start_t, dur = 41.0, 42.0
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
    t_play0 = time.monotonic()
    stop_ev = threading.Event()
    def pump():
        while not stop_ev.is_set():
            rec.target_t = start_t + (time.monotonic() - t_play0)
            time.sleep(0.05)
    threading.Thread(target=pump, daemon=True).start()
    recs = []
    last_it = None
    while time.monotonic() - t_play0 < dur:
        res = rec.auto_result
        if res and res.get("ok"):
            it = float(res.get("input_t") or res.get("t") or 0.0)
            if it != last_it:
                recs.append((it, float(res.get("t") or 0.0),
                             list(res.get("table") or []), list(res.get("table_history") or []),
                             list(res.get("hand_tiles") or []), bool(res.get("fast")),
                             bool(res.get("hand_locked"))))
                last_it = it
        time.sleep(0.02)
    stop_ev.set()
    rec.auto_stop.set()
    w.join(timeout=8)
    recs.sort(key=lambda x: x[0])
    f_table = [(x[0], [{"tile": r.get("tile"), "box": r.get("box")} for r in x[2] if r.get("tile") and r.get("tile") != "?" and not r.get("meld")]) for x in recs]
    f_hist = [(x[0], [{"tile": r.get("tile"), "box": r.get("box")} for r in x[3] if r.get("tile") and r.get("tile") != "?" and not r.get("meld")]) for x in recs]
    # 也用 res['t'] 对齐测一次
    f_hist_t = [(x[1], [{"tile": r.get("tile"), "box": r.get("box")} for r in x[3] if r.get("tile") and r.get("tile") != "?" and not r.get("meld")]) for x in recs]
    mt = L.eval_frames(f_table, (40, 100))
    mh = L.eval_frames(f_hist, (40, 100))
    mht = L.eval_frames(f_hist_t, (40, 100))
    diffs = [abs(x[0] - x[1]) for x in recs]
    fast_n = sum(1 for x in recs if x[5])
    locked_n = sum(1 for x in recs if x[6])
    print(f"[{tag}] 采样帧数={len(recs)} fast帧={fast_n}({fast_n/max(1,len(recs))*100:.0f}%) hand_locked帧={locked_n} |input_t-t|中位={statistics.median(diffs):.2f}s")
    print(f"   可见桌面行table 对GT(input_t): P={mt['precision']:.3f} R={mt['recall']:.3f} Top1={mt['top1']:.3f} 对={mt['correct']}/{mt['gt_rows']} pred={mt['pred_rows']}")
    print(f"   账本history 对GT(input_t):     P={mh['precision']:.3f} R={mh['recall']:.3f} Top1={mh['top1']:.3f} 对={mh['correct']}/{mh['gt_rows']} pred={mh['pred_rows']} 闪没={mh['churn']['removed_events']} 改名={mh['churn']['renamed_at_pos_events']}")
    print(f"   账本history 对GT(res.t):      P={mht['precision']:.3f} R={mht['recall']:.3f} Top1={mht['top1']:.3f} 对={mht['correct']}/{mht['gt_rows']}")

with heavy_lock("main_online_layer_diag", 1800):
    run_one("诊断_现参数", {})
