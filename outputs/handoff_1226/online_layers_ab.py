# -*- coding: utf-8 -*-
import sys, os, time, threading, contextlib, statistics
from pathlib import Path
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1")
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live")
import dead_ledger_eval_lib as L
from mahjong.live import build_simulated_document
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE
from mahjong.rules import load_rules

import sys as _s
_s.path.insert(0, 'outputs/handoff_1226')
from safe_lock import safe_lock as heavy_lock


def run_one(tag, auto_ignore, monkey_flags):
    os.environ.pop("MAHJONG_HANDOVER_DIST", None)
    os.environ.pop("MAHJONG_EXCLUDE_MELDZONE_LEDGER", None)
    start_t, dur = 41.0, 42.0
    rules = load_rules("config/hainan_rules.json")
    doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
    rec = LiveSessionRecord(
        session_id=tag, video_path=str(Path("data/uploads/麻将素材1.mp4").resolve()),
        start_time=start_t, end_time=start_t + dur + 30, doc=doc, mode=SIM_MODE,
        video_name="bench.mp4", analysis=None, auto_enabled=True, auto_status="warming",
        target_t=start_t, learning_dir=None, auto_ignore=auto_ignore,
    )
    # 通过环境变量或 monkeypatch 关指定层
    import mahjong.live_server as LS
    orig_ann = LS.apply_annotation_overrides
    orig_marks = LS._sync_marks
    orig_mem_upd = None
    saved_env = {}
    for k, v in monkey_flags.items():
        if k == "ann":
            if v:
                LS.apply_annotation_overrides = lambda *a, **kw: 0
            else:
                LS.apply_annotation_overrides = orig_ann
        elif k == "marks":
            LS._sync_marks = (lambda *a, **kw: None) if v else orig_marks
        elif k == "hand_discard_zero":
            # 包一层 TableMemory.update 忽略 hand_discard 参数，看手牌出牌提示是否污染
            from mahjong.table_memory import TableMemory
            if orig_mem_upd is None:
                orig_mem_upd = TableMemory.update
            if v:
                def upd(self, t, dets, motion=None, fast=False, hand_tiles=None, hand_discard=None, _orig=orig_mem_upd):
                    return _orig(self, t, dets, motion=motion, fast=fast, hand_tiles=None, hand_discard=None)
                TableMemory.update = upd
            else:
                TableMemory.update = orig_mem_upd
    try:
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
                    recs.append((it, float(res.get("t") or 0.0), list(res.get("table_history") or [])))
                    last_it = it
            time.sleep(0.02)
        stop_ev.set()
        rec.auto_stop.set()
        w.join(timeout=8)
    finally:
        LS.apply_annotation_overrides = orig_ann
        LS._sync_marks = orig_marks
        if orig_mem_upd is not None:
            from mahjong.table_memory import TableMemory
            TableMemory.update = orig_mem_upd
    recs.sort(key=lambda x: x[0])
    f_hist = [(x[0], [{"tile": r.get("tile"), "box": r.get("box")} for r in x[2] if r.get("tile") and r.get("tile") != "?" and not r.get("meld")]) for x in recs]
    mh = L.eval_frames(f_hist, (40, 100))
    print(f"[{tag}] 采样帧={len(recs)} P={mh['precision']:.3f} R={mh['recall']:.3f} Top1={mh['top1']:.3f} 对={mh['correct']}/{mh['gt_rows']} pred={mh['pred_rows']} 闪没={mh['churn']['removed_events']} 改名={mh['churn']['renamed_at_pos_events']}")

with heavy_lock("main_online_layers_ab", 1800):
    run_one("0_线上全默认(auto_ignore开)", True, {})
    run_one("1_关auto_ignore负样本", False, {})
    run_one("2_再关学习样本ann覆盖", False, {"ann": True})
    run_one("3_再关hand_discard与历史手牌提示", False, {"ann": True, "hand_discard_zero": True})
