# -*- coding: utf-8 -*-
"""动态麻将追踪性能与稳定性基线（只新增文件，不改生产）。

测量：
  - TableMemory.update() P50/P90/P99 与追踪 FPS（真实缓存帧 + 合成长视频压力）
  - _revive_gone / _rebind / _match_score / _adjacent 调用次数与耗时
  - 轨迹数量增长后的耗时、内存增长与长视频稳定性
  - 旧牌复活成功率 / 错误复活率 / 新牌召回 / 重复事件（与 eval_phase_b 同口径）

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_tracking_perf.py
"""
from __future__ import annotations

import json
import math
import pickle
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

PROD = {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True,
        "strong_refresh": True, "tentative_min": 0.30}


def instrument(mem):
    """用实例级包装统计关键方法耗时（不改动生产类）。"""
    stats = {k: {"n": 0, "s": 0.0} for k in ("_revive_gone", "_rebind", "_match_score", "_adjacent", "update")}

    def wrap(name):
        orig = getattr(mem, name)

        def fn(*a, **kw):
            t0 = time.perf_counter()
            try:
                return orig(*a, **kw)
            finally:
                stats[name]["n"] += 1
                stats[name]["s"] += time.perf_counter() - t0
        return fn

    for name in ("_revive_gone", "_rebind", "_match_score", "_adjacent", "update"):
        if hasattr(mem, name):
            setattr(mem, name, wrap(name))
    return stats


def pct(vals, q):
    if not vals:
        return None
    sv = sorted(vals)
    idx = min(len(sv) - 1, int(round((len(sv) - 1) * q)))
    return round(sv[idx] * 1000.0, 3)  # ms


def summarize(times_ms):
    return {
        "n": len(times_ms),
        "mean_ms": round(statistics.mean(times_ms), 3) if times_ms else None,
        "p50_ms": pct([x / 1000.0 for x in times_ms], 0.50),
        "p90_ms": pct([x / 1000.0 for x in times_ms], 0.90),
        "p99_ms": pct([x / 1000.0 for x in times_ms], 0.99),
        "max_ms": round(max(times_ms), 3) if times_ms else None,
    }


def measure_cache(items, tag, seg=(40.0, 100.0), gt=None, instrument_methods=True):
    mem = E.make_memory(row_box_mode=PROD["row_box_mode"], refresh_moved=True,
                        strong_refresh=True, ownership=False)
    st = instrument(mem) if instrument_methods else None
    update_ms = []
    frames = []
    t_wall0 = time.perf_counter()
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        t0 = time.perf_counter()
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        update_ms.append((time.perf_counter() - t0) * 1000.0)
        vis = [r for r in tracked if r.get("tile") != "?"
               and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= 0.30)]
        frames.append({"t": t, "rows": [{
            "tile": str(r.get("tile") or ""), "det": str(r.get("det_tile") or ""),
            "box": list(r.get("box") or []),
            "cx": round((r["box"][0] + r["box"][2]) / 2.0, 1),
            "cy": round((r["box"][1] + r["box"][3]) / 2.0, 1),
        } for r in vis]})
    wall = time.perf_counter() - t_wall0
    r = E.eval_snaps(frames, gt, seg) if gt is not None else {}
    revivals = list(getattr(mem, "revivals", []) or [])
    out = {
        "tag": tag, "n_frames": len(items), "wall_s": round(wall, 3),
        "tracking_fps": round(len(items) / max(1e-9, wall), 2),
        "update": summarize(update_ms),
        "n_tracks_end": len(mem._tracks), "n_gone_end": len(mem._gone),
        "n_fixes": len(mem.fixes), "n_melds": len(mem.melds),
        "n_revivals": len(revivals),
        "gt": {k: r[k] for k in ("all_correct_rate", "recall", "top1", "fp_rows")} if r else {},
    }
    if st:
        out["methods"] = {
            k: {"calls": v["n"], "calls_per_frame": round(v["n"] / max(1, len(items)), 2),
                "total_ms": round(v["s"] * 1000.0, 2),
                "share_of_update_pct": round(v["s"] * 1000.0 / max(1e-9, sum(update_ms)) * 100.0, 2)}
            for k, v in st.items()
        }
    return out


def measure_stress(items, n_frames=600, n_repeat=3):
    """长视频/多轨迹压力：把 67 帧稀疏缓存按时间递增重复播放，测轨迹数与耗时增长。"""
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True, ownership=False)
    st = instrument(mem)
    base = items[:67]
    update_ms = []
    size_by_stage = []
    t = 40.0
    for k in range(n_frames):
        it = base[k % len(base)]
        dt = 0.3
        t = round(t + dt, 3)
        rows = it["rows"]
        motion = it["motion"] if k % len(base) > 0 else None
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        t0 = time.perf_counter()
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=it["hand"] or None, hand_discard=None)
        update_ms.append((time.perf_counter() - t0) * 1000.0)
        if (k + 1) % 100 == 0:
            size_by_stage.append({
                "frame": k + 1, "t": t, "n_tracks": len(mem._tracks), "n_gone": len(mem._gone),
                "n_fixes": len(mem.fixes), "n_melds": len(mem.melds),
                "p50_ms": pct([x / 1000.0 for x in update_ms[-100:]], 0.5),
                "p90_ms": pct([x / 1000.0 for x in update_ms[-100:]], 0.9),
            })
    return {
        "n_frames": n_frames, "update": summarize(update_ms),
        "stages": size_by_stage,
        "methods": {k: {"calls": v["n"], "total_ms": round(v["s"] * 1000.0, 2),
                        "share_of_update_pct": round(v["s"] * 1000.0 / max(1e-9, sum(update_ms)) * 100.0, 2)}
                    for k, v in st.items()},
    }


def main():
    gt = E.load_gt()
    dense = pickle.loads((LIVE / "cache_dyn_40_100_s3.pkl").read_bytes())
    sparse = pickle.loads((LIVE / "cache_dyn_40_100.pkl").read_bytes())
    hold = pickle.loads((LIVE / "cache_dyn_280_320.pkl").read_bytes())
    out = {
        "real": [
            measure_cache(dense, "40-100 dense 0.3s", (40.0, 100.0), gt),
            measure_cache(sparse, "40-100 sparse 0.9s", (40.0, 100.0), gt),
            measure_cache(hold, "280-320 holdout 0.9s", (280.0, 320.0), gt),
        ],
        "stress": measure_stress(sparse, n_frames=600),
    }
    (LIVE / "model_tracking_perf.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in out["real"]:
        print(r["tag"], "fps=", r["tracking_fps"], "update=", r["update"],
              "methods=", r["methods"]["_revive_gone"], r["methods"]["_rebind"],
              r["methods"]["_match_score"], flush=True)
    print("stress", out["stress"]["update"], out["stress"]["stages"], flush=True)


if __name__ == "__main__":
    main()
