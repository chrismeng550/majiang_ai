# -*- coding: utf-8 -*-
"""验证给主线 live_server 的补丁建议：fast 帧定期开启中央 ROI 放大检测（FAST_ROI_GAP）。

对比（均在精确 GT 时刻、cluster_duplicates=True）：
  - fast_roi_never        : fast=True, roi=False（现生产 fast 帧行为：roi_now 被 (not fast) 强制关掉）
  - fast_roi_always       : fast=True, roi=True（每个 fast 帧都做中央放大 ROI）
  - fast_roi_gap1.2       : fast=True，媒体时间距上次 ROI >=1.2s 才开 roi（模拟补丁调度，skip_hand=False）
  - fast_roi_gap1.2_sh    : 同上但 skip_hand=True（模拟生产手牌锁定后的 fast 帧）
  - full_roi_b0           : fast=False, roi=True（非 fast 基准参照）
输出 outputs/pkg_live/main_fast_roi_ab.json。
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E
from eval_main_speed_ab import _match_stats, _pct
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine
from mahjong.video import VideoFrameReader

OUT = LIVE / "main_fast_roi_ab.json"


def main():
    eng = get_vision_engine()
    assert eng.warmup()
    rules = load_ruleset_config("hainan_mahjong")
    gt = E.load_gt()
    keys = sorted(k for k in gt if 40 <= k / 1000.0 <= 100) + sorted(k for k in gt if 280 <= k / 1000.0 <= 320)
    reader = VideoFrameReader(str(E.VIDEO))
    frames = {k: reader.read_at(k / 1000.0) for k in keys}
    reader.close()

    # 每段独立维护 last_roi_t（与 live_server 段内连续播放一致）
    variants = ["fast_roi_never", "fast_roi_always", "fast_roi_gap1.2", "fast_roi_gap1.2_sh", "full_roi_b0"]
    out: dict[str, Any] = {"note": "GT exact timestamps, single process serial, cluster_duplicates=True", "variants": {}}
    for name in variants:
        rm: dict[int, list[dict]] = {}
        t40, t280 = [], []
        last_roi_t: float | None = None
        n_roi_frames = 0
        for k in keys:
            seg_t = k / 1000.0
            if seg_t >= 280.0 and (last_roi_t is not None and last_roi_t < 200.0):
                last_roi_t = None  # 切到 280 段重置计时器
            fast = not name.startswith("full")
            if name == "fast_roi_never":
                roi = False
            elif name in ("fast_roi_always", "full_roi_b0"):
                roi = True
            else:
                roi = last_roi_t is None or (seg_t - last_roi_t) >= 1.2 or (seg_t - last_roi_t) < 0
            kw = dict(fast=fast, roi=roi, cluster_duplicates=True)
            if name.endswith("_sh"):
                kw["skip_hand"] = True
            t0 = time.perf_counter()
            r = eng.analyze_frame(frames[k], rules, **kw)
            dt = (time.perf_counter() - t0) * 1000.0
            if roi:
                last_roi_t = seg_t
                n_roi_frames += 1
            rm[k] = r.get("table") or []
            (t40 if k <= 100000 else t280).append(dt)
        out["variants"][name] = {
            "t40_mean": round(statistics.mean(t40), 1), "t40_p50": round(statistics.median(t40), 1), "t40_p90": _pct(t40, 0.9),
            "t280_mean": round(statistics.mean(t280), 1), "t280_p50": round(statistics.median(t280), 1), "t280_p90": _pct(t280, 0.9),
            "roi_frame_share": round(n_roi_frames / len(keys), 4),
            "40": _match_stats(rm, gt, (40, 100)), "280": _match_stats(rm, gt, (280, 320)),
        }
        v = out["variants"][name]
        print(f"{name:22s} t40={v['t40_mean']:.0f} t280={v['t280_mean']:.0f} roi_share={v['roi_frame_share']:.2f} "
              f"40raw={v['40']['raw']['all_rate']} 40top1={v['40']['raw']['pair_top1']} "
              f"280raw={v['280']['raw']['all_rate']} 280top1={v['280']['raw']['pair_top1']}", flush=True)
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
