# -*- coding: utf-8 -*-
"""主线 r8 取证：跑真实 _auto_worker（38s→72s 连续，1x），逐帧记录手牌与记牌内部状态。

输出：
  trace_frames.json: 每帧 {input_t, fast, hand_tiles, hand_locked, hand_lock, n_hand_rows,
                          own_hand_view, deal_t, view_state, tracks:[...], hist_ids, chain_ids, unowned}
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/pkg_live"))
sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))

import mahjong.live_server as LS  # noqa: E402
import mahjong.glasses as G  # noqa: E402
from safe_lock import safe_lock  # noqa: E402
from mahjong.table_memory import TableMemory  # noqa: E402

OUT = ROOT / "outputs/handoff_1226/main_r8"
OUT.mkdir(parents=True, exist_ok=True)
START, DUR = float(os.environ.get("T_START", "38.0")), float(os.environ.get("T_DUR", "34.0"))

records = []
_orig_update = TableMemory.update


def _tr_brief(mem, tr):
    return {
        "tid": tr.track_id, "tile": str(tr.label or ""), "state": str(tr.state),
        "conf": bool(tr.confirmed), "live": bool(tr.live), "rem": bool(tr.removed),
        "misses": int(tr.misses or 0), "first_t": round(float(tr.first_t or 0), 2),
        "predeal": bool(mem._is_predeal(tr)), "tr_predeal": bool(tr.predeal),
        "zsrc": str(tr.zone_source or ""), "meld": tr.meld_id is not None,
        "pa": bool(tr.pending_association), "hid": bool(tr.hidden), "clm": bool(tr.claimed),
        "gh": bool(getattr(tr, "ghost_stale", False)), "ret": bool(tr.retracted),
        "box": [round(float(v), 1) for v in tr.box[:4]],
    }


def wrapped_update(self, t, dets, *a, **kw):
    out = _orig_update(self, t, dets, *a, **kw)
    try:
        with self._lock:
            chain_ids = {tr.track_id for tr in self._chain()}
            hist_ids = {r.get("track_id") for r in self.history_rows()}
        tracks = [_tr_brief(self, tr) for tr in (list(self._tracks.values()) + list(self._gone))
                  if tr.label]
        records.append({
            "t": round(float(t), 3), "deal_t": self._deal_t, "view_state": str(self.view_state),
            "hand_tiles_in": kw.get("hand_tiles"), "tracks": tracks,
            "chain_ids": sorted(chain_ids), "hist_ids": sorted(hist_ids),
        })
    except Exception as e:  # pragma: no cover
        records.append({"t": float(t), "err": str(e)})
    return out


TableMemory.update = wrapped_update


def main():
    for k in ("MAHJONG_AUTO_FAST_LAG", "MAHJONG_TIME_GRID", "MAHJONG_FAST_BUCKET_FIX",
              "MAHJONG_STALE_ROW_RELEASE", "MAHJONG_ROI_REDETECT", "MAHJONG_RECHECK_CONFLICT",
              "MAHJONG_ML_R8_STALE_REPLACE"):
        os.environ.pop(k, None)

    from mahjong.live import build_simulated_document
    from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE
    from mahjong.rules import load_rules

    rules = load_rules("config/hainan_rules.json")
    doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
    rec = LiveSessionRecord(
        session_id="main_r8_trace", video_path=str((ROOT / "data/uploads/麻将素材1.mp4").resolve()),
        start_time=START, end_time=START + DUR + 30, doc=doc, mode=SIM_MODE,
        video_name="bench.mp4", analysis=None, auto_enabled=True, auto_status="warming",
        target_t=START, learning_dir=None,
    )
    w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True)
    t0 = time.monotonic()
    w.start()
    while rec.auto_status in ("warming", "off") and time.monotonic() - t0 < 90:
        time.sleep(0.05)
    assert rec.auto_status == "running", f"引擎未就绪: {rec.auto_status} {rec.auto_error}"
    t_play0 = time.monotonic()
    stop_ev = threading.Event()

    def pump():
        while not stop_ev.is_set():
            rec.target_t = START + (time.monotonic() - t_play0)
            time.sleep(0.05)

    threading.Thread(target=pump, daemon=True).start()

    frames_out, last_sig = [], None
    while time.monotonic() - t_play0 < DUR:
        res = rec.auto_result
        if res and res.get("ok"):
            it = float(res.get("input_t") if res.get("input_t") is not None else (res.get("t") or 0.0))
            sig = (round(it, 2), len(res.get("table_history") or []), str(res.get("hand_tiles")))
            if sig != last_sig:
                try:
                    vw = G.build_glasses_view(
                        rec.doc, rules, {}, [], t=float(res.get("t") or it), meta={},
                        auto_result=res, owner_enabled=False,
                    )
                    unowned = [x["tile"] for x in (vw["rivers"].get("未归属", {}).get("ordered") or [])]
                    own_view = list(vw.get("own_hand") or [])
                    own_locked = bool(vw.get("own_hand_locked"))
                except Exception as e:
                    unowned, own_view, own_locked = [f"ERR:{e}"], [], False
                frames_out.append({
                    "input_t": round(it, 2), "t": round(float(res.get("t") or 0), 2), "fast": bool(res.get("fast")),
                    "hand_tiles": list(res.get("hand_tiles") or []),
                    "hand_rows_n": len(res.get("hand") or []),
                    "hand_rows": [str(r.get("tile")) for r in (res.get("hand") or [])],
                    "hand_locked": bool(res.get("hand_locked")), "own_locked_view": own_locked,
                    "own_view": own_view, "unowned": unowned,
                    "table_visible": [str(r.get("tile")) for r in (res.get("table") or []) if not r.get("meld")],
                    "history": [str(r.get("tile")) for r in (res.get("table_history") or []) if not r.get("meld")],
                })
                last_sig = sig
        time.sleep(0.02)
    stop_ev.set()
    rec.auto_stop.set()
    w.join(timeout=8)

    (OUT / "trace_ui_frames.json").write_text(json.dumps(frames_out, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "trace_mem_frames.json").write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"captured ui={len(frames_out)} mem={len(records)}")


if __name__ == "__main__":
    with safe_lock("main_r8_trace", 600):
        main()
