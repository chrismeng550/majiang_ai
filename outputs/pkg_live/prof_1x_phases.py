# -*- coding: utf-8 -*-
"""真实 1x 链路分阶段耗时剖析（只运行期包装，不改生产文件）。

目的：搞清 1x 下「每次更新 ~1.15 秒」到底花在哪（视频读帧 / 完整帧分析 / fast 帧分析 / ROI 分支 / 循环等待），
以及有多少结果是因追帧被降级成 fast（不做放大 ROI/分类复核）——这是实时正确率远低于稠密离线的主嫌疑。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_live/prof_1x_phases.py --t0 55 --dur 35
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

stats: dict[str, list[float]] = defaultdict(list)
meta: dict = {}


def pct(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    return round(s[max(0, min(len(s) - 1, int(len(s) * p)))], 3)


def summarize(name, xs):
    if not xs:
        return None
    return {"n": len(xs), "mean_ms": round(statistics.mean(xs) * 1000, 1),
            "p50_ms": pct(xs, 0.5) and round(pct(xs, 0.5) * 1000, 1),
            "p90_ms": round(pct(xs, 0.9) * 1000, 1), "max_ms": round(max(xs) * 1000, 1),
            "total_s": round(sum(xs), 2)}


def install_patches():
    from mahjong import vision_auto as VA
    from mahjong import video as VID

    orig_af = VA.GlassesVision.analyze_frame

    def af(self, *a, **kw):
        fast = bool(kw.get("fast", a[2] if len(a) > 2 else False))
        roi = kw.get("roi", None)
        t0 = time.perf_counter()
        r = orig_af(self, *a, **kw)
        key = f"analyze_frame(fast={fast}, roi={roi})"
        stats[key].append(time.perf_counter() - t0)
        meta.setdefault("rows_" + key, []).append(len(r.get("table") or []) if isinstance(r, dict) else 0)
        return r

    VA.GlassesVision.analyze_frame = af

    orig_read = VID.VideoFrameReader.read_at

    def rd(self, ts, *a, **kw):
        target = float(ts)
        last = getattr(self, "_last_timestamp", None)
        t0 = time.perf_counter()
        out = orig_read(self, ts, *a, **kw)
        dt = time.perf_counter() - t0
        jump = None if last is None else round(target - float(last), 3)
        mode = "back_or_far" if jump is None else ("seq" if 0 <= jump <= 1.2 else "seek")
        stats[f"read_at[{mode}]"].append(dt)
        return out

    VID.VideoFrameReader.read_at = rd

    orig_next = getattr(VID.VideoFrameReader, "read_next", None)
    if orig_next is not None:
        def nx(self, *a, **kw):
            t0 = time.perf_counter()
            out = orig_next(self, *a, **kw)
            stats["read_next"].append(time.perf_counter() - t0)
            return out
        VID.VideoFrameReader.read_next = nx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", type=float, default=55.0)
    ap.add_argument("--dur", type=float, default=35.0)
    ap.add_argument("--out", default=str(LIVE / "prof_1x_phases.json"))
    ap.add_argument("--env", default="", help="逗号分隔 KEY=VAL，在导入 live_server 前设置")
    args = ap.parse_args()
    for pair in [p for p in args.env.split(",") if p.strip()]:
        k, _, v = pair.partition("=")
        k, v = k.strip(), v.strip()
        if not k:
            continue
        if v == "" or v.lower() == "none":
            import os
            os.environ.pop(k, None)
        else:
            import os
            os.environ[k] = v

    install_patches()
    import rt_eval_0_90 as RT

    wall0 = time.perf_counter()
    snaps, status, err = RT.run_once(args.t0, args.dur)
    wall = time.perf_counter() - wall0

    river, hand_gt = RT.load_gt_all((0.0, 200.0))
    scored = RT.score(snaps, river, hand_gt, args.t0, args.dur)

    delivered = [s for s in snaps if s.get("t") is not None]
    intervals = [round(delivered[i]["wall"] - delivered[i - 1]["wall"], 3) for i in range(1, len(delivered))]
    fast_n = sum(1 for s in delivered if s.get("fast"))
    rows = {k: summarize(k, v) for k, v in sorted(stats.items())}
    res = {
        "t0": args.t0, "dur": args.dur, "status": status, "error": err,
        "wall_s": round(wall, 1),
        "n_delivered": len(delivered), "updates_per_s": round(len(delivered) / args.dur, 3),
        "fast_delivered_ratio": round(fast_n / max(1, len(delivered)), 3),
        "interval_mean_s": round(statistics.mean(intervals), 3) if intervals else None,
        "interval_p90_s": pct(intervals, 0.9),
        "interval_max_s": max(intervals) if intervals else None,
        "phases": rows,
        "rows_per_analyze": {k: round(statistics.mean(v), 2) for k, v in meta.items()},
        "accuracy": {kk: scored.get(kk) for kk in ("rows_river_pos", "rows_river_buckets", "ledger_pos", "ledger_name", "hand_name", "lag_mean", "lag_p90", "lag_max", "snaps_per_s", "fast_ratio")},
    }
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    sys.stdout.flush()
    Path(args.out).unlink(missing_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    os._exit(0) if False else None


if __name__ == "__main__":
    import os  # noqa: F401
    main()
