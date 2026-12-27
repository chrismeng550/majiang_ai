# -*- coding: utf-8 -*-
"""真实 _auto_worker 1x 端到端 A/B：MAHJONG_DEAD_SLOT_LEDGER=1（当前默认） vs =0（拟改默认）。

安全约束：
- 每次运行使用全新 tempfile.mkdtemp() 作为 learning_dir，绝不读写用户真实 data/learning/corrections.db；
- 铁律相关历史预写开关保持默认 0；
- 持有 heavy_eval.lockdir 锁。
"""
from __future__ import annotations

import collections
import contextlib
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong.glasses import build_glasses_view
from mahjong.live import build_simulated_document
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE
from mahjong.rules import load_rules

LOCK = ROOT / "outputs" / "pkg_live" / "_rt_locks" / "heavy_eval.lockdir"


@contextlib.contextmanager
def heavy_lock(role: str, timeout_s: float = 900):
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
            time.sleep(2)
    try:
        yield
    finally:
        for f in LOCK.glob("*"):
            f.unlink()
        LOCK.rmdir()


def run_case(tag: str, dsl_env: str, start_t: float = 105.0, dur: float = 48.0) -> dict:
    os.environ["MAHJONG_DEAD_SLOT_LEDGER"] = dsl_env
    rules = load_rules("config/hainan_rules.json")
    doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
    tmp_dir = tempfile.mkdtemp(prefix=f"mj_eval_{tag}_")
    rec = LiveSessionRecord(
        session_id=tag, video_path=str((ROOT / "data/uploads/麻将素材1.mp4").resolve()),
        start_time=start_t, end_time=start_t + dur + 30, doc=doc, mode=SIM_MODE,
        video_name="eval.mp4", analysis=None, auto_enabled=True, auto_status="warming",
        target_t=start_t, learning_dir=tmp_dir,
    )
    w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True)
    t0 = time.monotonic()
    w.start()
    while rec.auto_status in ("warming", "off") and time.monotonic() - t0 < 40:
        time.sleep(0.05)
    if rec.auto_status != "running":
        raise RuntimeError(f"worker 未就绪: {rec.auto_status} {rec.auto_error}")
    t_play0 = time.monotonic()
    stop_ev = threading.Event()

    def pump():
        while not stop_ev.is_set():
            rec.target_t = start_t + (time.monotonic() - t_play0)
            time.sleep(0.05)

    pt = threading.Thread(target=pump, daemon=True)
    pt.start()

    over4_frames = 0
    max_same_tile = 0
    max_counts: dict[str, int] = {}
    peak_hist = 0
    samples = []
    last_it = None
    while time.monotonic() - t_play0 < dur:
        res = rec.auto_result
        if res and res.get("ok"):
            it = float(res.get("input_t") or res.get("t") or 0.0)
            if it != last_it and abs(float(rec.target_t) - it) <= 3.0:
                last_it = it
                hist = [
                    r for r in (res.get("table_history") or [])
                    if not r.get("meld") and not r.get("predeal") and not r.get("claimed")
                    and str(r.get("tile") or "") not in ("", "?")
                    and not (r.get("tentative") and not r.get("confirmed"))
                ]
                cnt = collections.Counter(str(r.get("tile")) for r in hist)
                for k, v in cnt.items():
                    max_counts[k] = max(max_counts.get(k, 0), v)
                mc = max(cnt.values()) if cnt else 0
                max_same_tile = max(max_same_tile, mc)
                if mc > 4:
                    over4_frames += 1
                peak_hist = max(peak_hist, len(hist))
                samples.append({"t": round(it, 2), "n": len(hist), "tiles": dict(cnt.most_common(6))})
        time.sleep(0.03)
    stop_ev.set()
    rec.auto_stop.set()
    w.join(timeout=10)

    near_130 = min(samples, key=lambda s: abs(s["t"] - 130.0)) if samples else None
    near_135 = min(samples, key=lambda s: abs(s["t"] - 135.0)) if samples else None
    result = {
        "tag": tag, "dsl_env": dsl_env, "samples": len(samples),
        "over4_frames": over4_frames, "max_same_tile": max_same_tile,
        "max_counts_top8": dict(sorted(max_counts.items(), key=lambda kv: -kv[1])[:8]),
        "peak_hist_total": peak_hist,
        "near_130s": near_130, "near_135s": near_135,
        "learning_dir_used": tmp_dir,
    }
    # 结束时刻 HUD 视图（owner_enabled=False 默认关闭归属）；先保存采样统计再算视图
    (ROOT / f"outputs/proposal_eval_1227/e2e_partial_{tag}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    try:
        with rec.auto_lock:
            auto_res = dict(rec.auto_result or {})
        doc_end = rec.doc
        view = build_glasses_view(
            doc_end, rules, {"state": {}, "records": []}, [], float(rec.target_t),
            {"t": float(rec.target_t)}, auto_result=auto_res, owner_enabled=False,
        )
        rivers = view.get("rivers") or {}
        unowned_key = next((k for k in rivers if k not in ("我", "下家", "对家", "上家")), "未归属")
        unowned_auto = list(((rivers.get(unowned_key) or {}).get("auto")) or [])
        unowned_cnt = collections.Counter(unowned_auto)
        result["final_unowned_key"] = unowned_key
        result["final_unowned_n"] = len(unowned_auto)
        result["final_unowned_counts_top8"] = dict(unowned_cnt.most_common(8))
    except Exception as exc:
        result["view_error"] = repr(exc)
    return result


def main() -> None:
    out = {}
    with heavy_lock("proposal_eval_dsl_ab", 900):
        for tag, env_v in (("ON_cur_default", "1"), ("OFF_proposed_default", "0"), ("ON_repeat", "1")):
            r = run_case(tag, env_v)
            out[tag] = r
            print(json.dumps(r, ensure_ascii=False, indent=2), flush=True)
            (ROOT / "outputs/proposal_eval_1227/e2e_worker_ab_result.json").write_text(
                json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8",
            )
    os.environ.pop("MAHJONG_DEAD_SLOT_LEDGER", None)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
