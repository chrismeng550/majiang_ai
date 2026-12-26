# -*- coding: utf-8 -*-
import sys, os, time, threading, json
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1")
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live")
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1/outputs/handoff_1226")
import dead_ledger_eval_lib as L
from safe_lock import safe_lock
from mahjong.live import build_simulated_document
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE
from mahjong.rules import load_rules
from mahjong.table_memory import TableMemory

captured = []   # (t, input_dets, visible_rows)
orig_update = TableMemory.update
def spy_update(self, t, dets, motion=None, fast=False, hand_tiles=None, hand_discard=None):
    out = orig_update(self, t, dets, motion=motion, fast=fast, hand_tiles=hand_tiles, hand_discard=hand_discard)
    try:
        h = list(self.history_rows())
    except Exception:
        h = []
    captured.append((float(t), [dict(d) for d in (dets or [])], list(out or []), h, bool(fast), hand_tiles, hand_discard))
    return out
TableMemory.update = spy_update

with safe_lock("main_exact_mem_io", 1800):
    start_t, dur = 41.0, 42.0
    rules = load_rules("config/hainan_rules.json")
    doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
    rec = LiveSessionRecord(
        session_id="io1", video_path=str(os.path.abspath("data/uploads/麻将素材1.mp4")),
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
    while time.monotonic() - t_play0 < dur:
        time.sleep(0.05)
    stop_ev.set()
    rec.auto_stop.set()
    w.join(timeout=8)

print(f"共截获 memory.update 调用 {len(captured)} 次")
dts = [captured[i+1][0] - captured[i][0] for i in range(len(captured)-1)]
print("相邻输入 t 间隔 min/p50/max:", round(min(dts), 3), round(sorted(dts)[len(dts)//2], 3), round(max(dts), 3))
non_mono = sum(1 for d in dts if d <= 0)
print("非递增(t<=prev_t)次数:", non_mono)
fast_n = sum(1 for c in captured if c[4])
print("fast=True 调用次数:", fast_n)

def to_rows(lst):
    return [{"tile": r.get("tile"), "box": r.get("box")} for r in lst
            if isinstance(r, dict) and r.get("tile") and r.get("tile") != "?" and not r.get("meld") and not r.get("claimed") and not r.get("predeal")]

f_in = [(c[0], to_rows(c[1])) for c in captured]
f_vis = [(c[0], to_rows(c[2])) for c in captured]
f_hist_raw = [(c[0], to_rows(c[3])) for c in captured]
for name, fr in [("进记忆前的输入dets", f_in), ("memory.update返回的可见行", f_vis), ("原始history_rows(未经视图过滤)", f_hist_raw)]:
    m = L.eval_frames(fr, (40, 100))
    print(f"{name:28s}: P={m['precision']:.4f} R={m['recall']:.4f} Top1={m['top1']:.4f} correct={m['correct']}/{m['gt_rows']} pred={m['pred_rows']} 闪没={m['churn']['removed_events']} 改名={m['churn']['renamed_at_pos_events']}")

# 保存原始记录供后续离线重放对比
import pickle
pickle.dump(captured, open("outputs/handoff_1226/captured_mem_io.pkl", "wb"))
