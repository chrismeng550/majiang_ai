# -*- coding: utf-8 -*-
"""主线 r7 诊断：1x 实时记牌"跳来跳去/死牌重识别"取证。

跑真实 _auto_worker 一段（默认 64-83s），逐帧记录：
  - 每步视图过滤前后行（tid/tile/track_state/misses/conflict...），谁被哪一步藏掉；
  - res["table_history"] 最终行与 res["fast"]/input_t；
  - 统计每 tid 的可见性翻转（flicker）与隐藏原因。
不改生产代码，只 monkeypatch 模块级过滤函数做记录。
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/pkg_live"))
sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))

import mahjong.live_server as LS  # noqa: E402
from safe_lock import safe_lock  # noqa: E402

OUT = ROOT / "outputs/handoff_1226/main_r7"
OUT.mkdir(parents=True, exist_ok=True)

START = float(os.environ.get("DIAG_START", "64.0"))
DUR = float(os.environ.get("DIAG_DUR", "19.0"))


def _row_brief(r):
    return {
        "tid": r.get("track_id"),
        "tile": str(r.get("tile") or ""),
        "state": str(r.get("track_state") or ""),
        "misses": r.get("misses"),
        "conflict": bool(r.get("conflict")),
        "det_tile": str(r.get("det_tile") or ""),
        "src": str(r.get("label_source") or r.get("source") or ""),
        "settled": bool(r.get("settled")),
        "hits": r.get("hits"),
        "age": (round(float(r.get("first_t") or 0), 2) if r.get("first_t") is not None else None),
        "last_t": r.get("last_t"),
    }


def main():
    # 清理可能残留的环境开关，用生产默认
    for k in ("MAHJONG_DEAD_LEDGER_VIEW", "MAHJONG_FP_FILTER_VIEW", "MAHJONG_EXCLUDE_MELDZONE_LEDGER",
              "MAHJONG_FAST_BUCKET_FIX", "MAHJONG_STALE_ROW_RELEASE", "MAHJONG_ROI_REDETECT",
              "MAHJONG_AUTO_FAST_LAG", "MAHJONG_TIME_GRID"):
        os.environ.pop(k, None)

    frames = []          # 每个 filter 调用链（一帧一条，按 _hist_out 落定）
    cur = {}
    lock = threading.Lock()

    orig_drop = LS._drop_stale_occluded_history
    orig_dead = LS.filter_dead_history_rows
    orig_hband = LS._filter_hand_band_history
    orig_fp = LS.apply_fp_filter
    orig_meld = LS._exclude_meldzone_ledger_rows

    def wrap_drop(hist_rows, tracks, max_misses=8):
        out = orig_drop(hist_rows, tracks, max_misses=max_misses)
        cur.clear()
        cur["raw"] = [_row_brief(r) for r in out]
        return out

    def wrap_dead(rows, *a, **kw):
        out = orig_dead(rows, *a, **kw)
        kept = {id(r) for r in out}
        # 注意 orig_dead 返回 dict 浅拷贝，无法用 id 对应；按 tid 对应
        kept_t = Counter((r.get("track_id"), str(r.get("tile") or "")) for r in out)
        removed = []
        seen = Counter()
        for r in rows:
            k = (r.get("track_id"), str(r.get("tile") or ""))
            seen[k] += 1
            if seen[k] > kept_t.get(k, 0):
                removed.append(_row_brief(r))
        cur["dead_removed"] = removed
        cur["after_dead"] = [_row_brief(r) for r in out]
        return out

    def wrap_hband(rows, hand_boxes, w, h):
        out = orig_hband(rows, hand_boxes, w, h)
        kept_t = Counter((r.get("track_id"), str(r.get("tile") or "")) for r in out)
        removed, seen = [], Counter()
        for r in rows:
            k = (r.get("track_id"), str(r.get("tile") or ""))
            seen[k] += 1
            if seen[k] > kept_t.get(k, 0):
                removed.append(_row_brief(r))
        cur["hband_removed"] = removed
        cur["hand_boxes_n"] = len(hand_boxes or [])
        return out

    def wrap_fp(rows, **kw):
        out = orig_fp(rows, **kw)
        kept_t = Counter((r.get("track_id"), str(r.get("tile") or "")) for r in out)
        removed, seen = [], Counter()
        for r in rows:
            k = (r.get("track_id"), str(r.get("tile") or ""))
            seen[k] += 1
            if seen[k] > kept_t.get(k, 0):
                removed.append(_row_brief(r))
        cur["fp_removed"] = removed
        cur["after_fp"] = [_row_brief(r) for r in out]
        return out

    def wrap_meld(rows, w, h):
        out = orig_meld(rows, w, h)
        kept_t = Counter((r.get("track_id"), str(r.get("tile") or "")) for r in out)
        removed, seen = [], Counter()
        for r in rows:
            k = (r.get("track_id"), str(r.get("tile") or ""))
            seen[k] += 1
            if seen[k] > kept_t.get(k, 0):
                removed.append(_row_brief(r))
        cur["meld_removed"] = removed
        cur["final"] = [_row_brief(r) for r in out]
        with lock:
            frames.append({k: (list(v) if isinstance(v, list) else v) for k, v in cur.items()})
        return out

    LS._drop_stale_occluded_history = wrap_drop
    LS.filter_dead_history_rows = wrap_dead
    LS._filter_hand_band_history = wrap_hband
    LS.apply_fp_filter = wrap_fp
    LS._exclude_meldzone_ledger_rows = wrap_meld

    from mahjong.live import build_simulated_document
    from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE
    from mahjong.rules import load_rules

    rules = load_rules("config/hainan_rules.json")
    doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
    rec = LiveSessionRecord(
        session_id="main_r7_diag", video_path=str((ROOT / "data/uploads/麻将素材1.mp4").resolve()),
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
                   tuple(r.get("track_id") for r in hist))
            if sig != last_sig:
                snaps.append({
                    "input_t": round(it, 2), "t": round(float(res.get("t") or 0), 2),
                    "target": round(float(rec.target_t), 2), "fast": bool(res.get("fast")),
                    "hist": [{"tid": r.get("track_id"), "tile": str(r.get("tile") or ""),
                              "state": str(r.get("track_state") or ""), "misses": r.get("misses")}
                             for r in hist],
                    "tracks": [{"tid": tr.get("track_id"), "tile": str(tr.get("tile") or ""),
                                "state": str(tr.get("track_state") or ""), "misses": tr.get("misses"),
                                "removed": bool(tr.get("removed"))}
                               for tr in (res.get("table_tracks") or [])],
                })
                last_sig = sig
        time.sleep(0.02)
    stop_ev.set()
    rec.auto_stop.set()
    w.join(timeout=8)

    # ---- 汇总 ----
    # 按帧时序（frames 与 snaps 均按时间顺序）；用 snaps 的最终视图 + frames 的过滤原因对齐统计
    summary = {
        "start": START, "dur": DUR,
        "n_snaps": len(snaps), "n_filter_frames": len(frames),
        "fast_frames": sum(1 for s in snaps if s["fast"]),
        "fast_ratio": round(sum(1 for s in snaps if s["fast"]) / max(1, len(snaps)), 4),
    }
    # 每帧最终可见 tid 集合的翻转
    vis = []
    for s in snaps:
        vis.append((s["input_t"], {r["tid"] for r in s["hist"] if r["tid"] is not None}))
    toggles = 0
    hide_times = defaultdict(int)
    for i in range(1, len(vis)):
        a, b = vis[i - 1][1], vis[i][1]
        toggles += len(a ^ b)
        for tid in a - b:
            hide_times[tid] += 1
    summary["visible_toggles_total"] = toggles
    summary["visible_toggles_per_frame"] = round(toggles / max(1, len(vis) - 1), 3)
    summary["hide_times_top"] = sorted(hide_times.items(), key=lambda x: -x[1])[:15]

    # 过滤原因计数（来自 frames）
    reason_cnt = Counter()
    for f in frames:
        for r in f.get("dead_removed", []):
            reason_cnt[("dead_occluded", r["state"])] += 1
        for r in f.get("fp_removed", []):
            reason_cnt[("fp", r["tile"])] += 1
        for r in f.get("meld_removed", []):
            reason_cnt[("meldzone", r["tile"])] += 1
        for r in f.get("hband_removed", []):
            reason_cnt[("handband", r["tile"])] += 1
    summary["removed_reasons_top"] = [[f"{k[0]}:{k[1]}", v] for k, v in reason_cnt.most_common(20)]
    summary["raw_rows_avg"] = round(sum(len(f.get("raw", [])) for f in frames) / max(1, len(frames)), 2)
    summary["final_rows_avg"] = round(sum(len(f.get("final", [])) for f in frames) / max(1, len(frames)), 2)

    (OUT / "flicker_frames.json").write_text(json.dumps(frames, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "flicker_snaps.json").write_text(json.dumps(snaps, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "flicker_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    with safe_lock("main_r7_diag", 900):
        main()
