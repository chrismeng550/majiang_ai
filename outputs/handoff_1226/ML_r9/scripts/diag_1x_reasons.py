# -*- coding: utf-8 -*-
"""1x 下诊断 ML R9 钩子调用次数与 StaleReplaceState 原因码分布（只统计不改行为）。"""
import sys, os, time, json, threading
from collections import Counter
from pathlib import Path

ROOT = "D:/AI-Projects/mahjong_ai_v1"
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/outputs/handoff_1226")

from safe_lock import safe_lock
from mahjong import ml_r8_stale_label_replace_cand as C

reasons = Counter()
obs_calls = Counter()
orig_obs = C.StaleReplaceState.observe


def wrapped(self, track, det, t):
    d = C._get(det, "cls_skipped", False)
    dec = orig_obs(self, track, det, t)
    reasons[dec.reason] += 1
    obs_calls["total"] += 1
    if C._get(det, "cls_tile", None):
        obs_calls["has_cls_tile"] += 1
    if d:
        obs_calls["cls_skipped_flag"] += 1
    return dec


C.StaleReplaceState.observe = wrapped

from mahjong.live import build_simulated_document  # noqa: E402
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE  # noqa: E402
from mahjong.rules import load_rules  # noqa: E402

os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = "1"
rules = load_rules("config/hainan_rules.json")
doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
start_t, dur = 55.0, 30.0
rec = LiveSessionRecord(
    session_id="mlr9_diag", video_path=str(Path("data/uploads/麻将素材1.mp4").resolve()),
    start_time=start_t, end_time=start_t + dur + 30, doc=doc, mode=SIM_MODE,
    video_name="bench.mp4", analysis=None, auto_enabled=True, auto_status="warming",
    target_t=start_t, learning_dir=None,
)
w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True)
w.start()
t0 = time.monotonic()
while rec.auto_status in ("warming", "off") and time.monotonic() - t0 < 40:
    time.sleep(0.05)
assert rec.auto_status == "running"
t_play0 = time.monotonic()
stop_ev = threading.Event()
threading.Thread(target=lambda: [setattr(rec, "target_t", start_t + (time.monotonic() - t_play0)) or time.sleep(0.05)
                                 for _ in iter(int, 1) if not stop_ev.is_set()], daemon=True).start()
time.sleep(dur)
stop_ev.set()
rec.auto_stop.set()
w.join(timeout=8)

tm = rec.table_memory
out = {
    "reasons": dict(reasons), "obs_calls": dict(obs_calls),
    "state_created": tm._stale_replace_state is not None,
    "state_tracks_count": len(tm._stale_replace_state.tracks) if tm._stale_replace_state is not None else 0,
    "fixes_r8": [f for f in tm.fixes if f.get("reason") == "R8连续高置信分类冲突替换"],
    "label_sources": dict(Counter(str(tr.label_source) for tr in tm._tracks.values())),
}
print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
Path(ROOT + "/outputs/handoff_1226/ML_r9/diag_1x_reasons.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
