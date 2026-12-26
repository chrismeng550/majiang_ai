# -*- coding: utf-8 -*-
import sys, os, time, json, threading, contextlib, statistics
from pathlib import Path
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1")
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live")
import dead_ledger_eval_lib as L
from mahjong.live import build_simulated_document
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE
from mahjong.rules import load_rules
from mahjong.table_regions import meld_zone_of_box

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
                raise TimeoutError("锁等待超时")
            time.sleep(5)
    try:
        yield
    finally:
        for f in LOCK.glob("*"):
            f.unlink()
        LOCK.rmdir()


def run_case(tag, env_map, start_t=41.0, dur=42.0):
    for k, v in env_map.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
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
    snaps = []   # (input_t, res_t, target_now, history list)
    last_sig = None
    while time.monotonic() - t_play0 < dur:
        res = rec.auto_result
        if res and res.get("ok"):
            it = float(res.get("input_t") or res.get("t") or 0.0)
            hist = list(res.get("table_history") or [])
            sig = (round(it, 2), len(hist), tuple(r.get("tile") for r in hist[:20]))
            if sig != last_sig:
                snaps.append((it, float(res.get("t") or 0.0), float(rec.target_t),
                              [(str(r.get("tile") or ""), list(r.get("box") or []), r.get("track_id"), r.get("meld")) for r in hist]))
                last_sig = sig
        time.sleep(0.03)
    stop_ev.set()
    rec.auto_stop.set()
    w.join(timeout=8)

    frames = sorted([(s[0], [{"tile": x[0], "box": x[1]} for x in s[3] if x[0] and x[0] != "?" and not x[3]]) for s in snaps], key=lambda x: x[0])
    m = L.eval_frames(frames, (40, 100))
    ch = m["churn"]
    # 副露带非 meld 混进账本出现的帧次
    mz_hits = sum(1 for s in snaps for x in s[3] if not x[3] and meld_zone_of_box(x[1], 1920, 1080))
    # 同 track_id reentry
    prev, lost, reentry = set(), set(), 0
    for s in snaps:
        cur = {x[2] for x in s[3] if x[2] is not None and not x[3]}
        for tid in (cur - prev):
            if tid in lost:
                reentry += 1; lost.discard(tid)
        for tid in (prev - cur):
            lost.add(tid)
        prev = cur
    lags = [s[2] - s[1] for s in snaps]
    print(f"[{tag}] 结果更新={len(snaps)} ({len(snaps)/dur:.2f}/s) 滞后中位={statistics.median(lags) if lags else 0:.2f}s "
          f"P={m['precision']:.4f} R={m['recall']:.4f} Top1={m['top1']:.4f} 对={m['correct']}/{m['gt_rows']} pred={m['pred_rows']} | "
          f"闪没={ch['removed_events']} 改名={ch['renamed_at_pos_events']} 逆序={ch['order_inversions']} reentry={reentry} 副露带混入账本帧次={mz_hits}")
    # t≈78 与 t≈81.75 的账本牌名快照（对应用户截图）
    for target in (78.0, 81.75):
        if snaps:
            near = min(snaps, key=lambda s: abs(s[0] - target))
            print(f"   t≈{near[0]:.2f}s 账本({len(near[3])}条): {' '.join(x[0] for x in near[3])}")
    return snaps


results = {}
with heavy_lock("main_ledger_e2e_ab_4runs", 1800):
    for tag, em in [
        ("A1_改前", {"MAHJONG_HANDOVER_DIST": "0.9", "MAHJONG_EXCLUDE_MELDZONE_LEDGER": "0"}),
        ("B1_改后", {"MAHJONG_HANDOVER_DIST": "0.5", "MAHJONG_EXCLUDE_MELDZONE_LEDGER": "1"}),
        ("B2_改后", {"MAHJONG_HANDOVER_DIST": "0.5", "MAHJONG_EXCLUDE_MELDZONE_LEDGER": "1"}),
        ("A2_改前", {"MAHJONG_HANDOVER_DIST": "0.9", "MAHJONG_EXCLUDE_MELDZONE_LEDGER": "0"}),
    ]:
        run_case(tag, em)
Path("outputs/handoff_1226/e2e_ab_4runs_done.json").write_text(json.dumps({"done": True}), encoding="utf-8")
