# -*- coding: utf-8 -*-
"""真实 1x _auto_worker 端到端 A/B：新默认（RIVER_STABILIZER=1 + BOWL_VIEW_GATE=1） vs 全关基线。

直接调用 build_glasses_view(owner_enabled=False) 取 HUD 实际消费的 rivers['未归属']['ordered']，
并复刻前端 trackUnownedNew 的 key 集合逻辑统计“新增识别”播报。
安全：每次用全新临时 learning_dir；持 heavy_eval.lockdir。
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong.glasses import build_glasses_view
from mahjong.live import build_simulated_document
from mahjong.live_server import LiveSessionRecord, _auto_worker, SIM_MODE
from mahjong.rules import load_rules

LOCK = ROOT / "outputs/pkg_live/_rt_locks/heavy_eval.lockdir"
BOWL_INNER = [802, 364, 892, 422]


@contextlib.contextmanager
def heavy_lock(role: str, timeout_s: float = 1200):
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


def run_window(tag: str, env_on: bool, start_t: float, dur: float) -> dict:
    for k, v in (("MAHJONG_RIVER_STABILIZER", "1" if env_on else "0"),
                 ("MAHJONG_BOWL_VIEW_GATE", "1" if env_on else "0")):
        os.environ[k] = v
    rules = load_rules("config/hainan_rules.json")
    doc = build_simulated_document(rules, 0.0, 400.0, seed=3)
    tmp_dir = tempfile.mkdtemp(prefix=f"mj_rab_{tag}_")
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

    ever_seen = set()
    ever_epoch = None
    prev_ids: list = []
    banner_new_events = 0
    banner_new_items = 0
    ord_viol_frames = 0
    mid_ins_frames = 0
    len_list: list[int] = []
    over4_frames = 0
    max_tile = 0
    last_it = None
    last_target_diff = 99.0
    samples_taken = 0

    # 位置重现（5 秒内旧位置消失又冒出新位置）
    hist_pts: list[dict] = []
    pos_reappear_5s = 0
    new_pos_events = 0

    while time.monotonic() - t_play0 < dur:
        res = rec.auto_result
        if res and res.get("ok"):
            it_t = float(res.get("input_t") or res.get("t") or 0.0)
            tgt = float(rec.target_t)
            if it_t != last_it and abs(tgt - it_t) <= 3.0:
                last_it = it_t
                samples_taken += 1
                last_target_diff = tgt - it_t
                try:
                    with rec.auto_lock:
                        ar = dict(res)
                    view = build_glasses_view(
                        rec.doc, rules, {"state": {}, "records": []}, [], float(tgt),
                        {"t": float(tgt)}, auto_result=ar, owner_enabled=False,
                    )
                    view["river_epoch"] = int(getattr(rec, "_river_epoch", 0) or 0)
                    un = (view.get("rivers") or {}).get("未归属") or {}
                    unOrd = list(un.get("ordered") or [])
                except Exception:
                    unOrd = []
                ids = [r.get("track_id") for r in unOrd]
                tiles = [str(r.get("tile") or "") for r in unOrd]
                cnt = Counter(tiles)
                mc = max(cnt.values()) if cnt else 0
                max_tile = max(max_tile, mc)
                if mc > 4:
                    over4_frames += 1
                len_list.append(len(ids))

                # 前端新版 trackUnownedNew(unOrd, riverEpoch) everSeen 逻辑（与 glasses_js.py 一致）
                ep = view.get("river_epoch", 0)
                cur_map = {("t" + str(k)) if k is not None else ("s" + str(i)): r for i, (k, r) in enumerate(zip(ids, unOrd))}
                if ever_epoch != ep:
                    ever_seen = set(cur_map.keys())
                    ever_epoch = ep
                else:
                    added = [cur_map[k] for k in cur_map if k not in ever_seen]
                    if added:
                        banner_new_events += 1
                        banner_new_items += len(added)
                    ever_seen |= set(cur_map.keys())

                # 相对顺序 & 中间插入
                if prev_ids:
                    cur_set = set(ids)
                    cprev = [x for x in prev_ids if x in cur_set]
                    ccur = [x for x in ids if x in set(prev_ids)]
                    if cprev != ccur:
                        ord_viol_frames += 1
                    ret_pos = [i for i, x in enumerate(ids) if x in set(prev_ids)]
                    add_pos = [i for i, x in enumerate(ids) if x not in set(prev_ids)]
                    if add_pos and ret_pos and min(add_pos) < max(ret_pos):
                        mid_ins_frames += 1
                prev_ids = ids

                # 位置重现（当前时刻 t 用样本时间）
                cur_pts = []
                for r in unOrd:
                    b = r.get("box")
                    # unOrd 不直接含 box（在 view 中 unowned ordered 只有 t/tile/seq/track_id），用 first_t 近似？
                # unOrd 不含 box -> 用 res['table_history'] 对应 track_id 找 box 不方便，直接按 (tile, 序号) 略过，用 table_history box
                hist_rows = [r for r in (res.get("table_history") or []) if not r.get("meld") and not r.get("claimed") and r.get("tile") not in ("", "?", None)]
                cur_pts = [((r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2) for r in hist_rows if r.get("box")]
                alive_list = [p for p in hist_pts if p["alive"]]
                matched_h = set()
                t_now = it_t
                for cx, cy in cur_pts:
                    bj, bd = None, 45.0
                    for idx, p in enumerate(alive_list):
                        if idx in matched_h:
                            continue
                        d = math.hypot(cx - p["cx"], cy - p["cy"])
                        if d <= bd:
                            bj, bd = idx, d
                    if bj is None:
                        new_pos_events += 1
                        if any((not p["alive"]) and (t_now - p["last_t"] <= 5.0) and math.hypot(cx - p["cx"], cy - p["cy"]) <= 45.0 for p in hist_pts):
                            pos_reappear_5s += 1
                        hist_pts.append({"cx": cx, "cy": cy, "last_t": t_now, "alive": True})
                    else:
                        matched_h.add(bj)
                        alive_list[bj]["cx"], alive_list[bj]["cy"], alive_list[bj]["last_t"] = cx, cy, t_now
                for idx, p in enumerate(alive_list):
                    if idx not in matched_h:
                        p["alive"] = False
        time.sleep(0.05)
    stop_ev.set()
    rec.auto_stop.set()
    w.join(timeout=10)

    return {
        "tag": tag, "env_on": env_on, "window": [start_t, start_t + dur],
        "samples": samples_taken, "mean_lag_s": round(last_target_diff, 2),
        "banner_new_events": banner_new_events, "banner_new_items": banner_new_items,
        "ord_viol_frames": ord_viol_frames, "mid_ins_frames": mid_ins_frames,
        "len_mean": round(sum(len_list) / max(1, len(len_list)), 2),
        "len_min": min(len_list) if len_list else 0, "len_max": max(len_list) if len_list else 0,
        "over4_frames": over4_frames, "max_tile": max_tile,
        "pos_new_events": new_pos_events, "pos_reappear_5s": pos_reappear_5s,
    }


def main():
    out = {}
    with heavy_lock("river_stab_e2e_ab"):
        for win_label, s_t, d_t in (("bare_bowl_30_66s", 30.0, 36.0), ("incident_105_150s", 105.0, 45.0)):
            for env_on in (False, True):
                tag = f"{win_label}_{'ON' if env_on else 'OFF'}"
                r = run_window(tag, env_on, s_t, d_t)
                out[tag] = r
                print(json.dumps(r, ensure_ascii=False), flush=True)
                (ROOT / "outputs/proposal_eval_1227/e2e_river_stab_ab.json").write_text(
                    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8",
                )
    for k in ("MAHJONG_RIVER_STABILIZER", "MAHJONG_BOWL_VIEW_GATE"):
        os.environ.pop(k, None)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
