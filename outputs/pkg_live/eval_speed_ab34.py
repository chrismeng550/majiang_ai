# -*- coding: utf-8 -*-
"""main_speed_ab3.json / main_speed_ab4.json 的可复现脚本（与原始实跑参数逐字一致）。

ab3（``_wide_table_roi_box`` 不截短下沿后的宽 ROI 组合）：
  B0_recheck / wide_noCut_full / wide_noCut_skiphand / wide_noCut_fast
ab4（``skip_hand=True`` 控制变量下 fast 帧桌面来源对比）：
  A_fast_full_default（fast 整帧无 ROI） / B_fast_wide_once / C_full_wide_once / D_fast_wide_strict

注：ab3/ab4 实跑期间工作区有其它并行会话任务，绝对耗时受 CPU 争抢影响（例如 ab3 的 B0_recheck
mean 1274ms 高于 ab1 独占时的 840ms），横向比较优先看同批次内各变体的相对比值与配对精度。
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

from eval_main_speed_ab import _match_stats
from eval_dynamic_ab import load_gt, VIDEO
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine
from mahjong.video import VideoFrameReader

BATCH3 = [
    ("B0_recheck", dict(fast=False, cluster_duplicates=True)),
    ("wide_noCut_full", dict(fast=False, cluster_duplicates=True, table_detect_mode="wide_once")),
    ("wide_noCut_skiphand", dict(fast=False, cluster_duplicates=True, table_detect_mode="wide_once", skip_hand=True)),
    ("wide_noCut_fast", dict(fast=True, cluster_duplicates=True, table_detect_mode="wide_once", skip_hand=True)),
]
BATCH4 = [
    ("A_fast_full_default", dict(fast=True, cluster_duplicates=True, skip_hand=True, roi=False, table_detect_mode="default")),
    ("B_fast_wide_once", dict(fast=True, cluster_duplicates=True, skip_hand=True, table_detect_mode="wide_once")),
    ("C_full_wide_once", dict(fast=False, cluster_duplicates=True, skip_hand=True, table_detect_mode="wide_once")),
    ("D_fast_wide_strict", dict(fast=True, cluster_duplicates=True, skip_hand=True, table_detect_mode="wide_once", strict_readability=True)),
]


def run_batch(cases, fr, gt, rules, eng, has_t280_p50=False):
    out = {}
    for name, kw in cases:
        rm = {}
        t40, t280 = [], []
        for k in sorted(fr):
            t0 = time.perf_counter()
            r = eng.analyze_frame(fr[k], rules, **kw)
            dt = (time.perf_counter() - t0) * 1000.0
            rm[k] = r["table"]
            (t40 if k <= 100000 else t280).append(dt)
        r40 = _match_stats(rm, gt, (40, 100))
        r280 = _match_stats(rm, gt, (280, 320))
        rec = {
            "kwargs": kw,
            "t40_mean": round(statistics.mean(t40), 1), "t40_p50": round(sorted(t40)[len(t40) // 2], 1),
            "t280_mean": round(statistics.mean(t280), 1),
            "40_raw": r40["raw"], "40_den": r40["denoised"], "280_raw": r280["raw"],
        }
        if has_t280_p50:
            rec["t280_p50"] = round(sorted(t280)[len(t280) // 2], 1)
        out[name] = rec
        print(name, json.dumps(rec, ensure_ascii=False), flush=True)
    return out


def main():
    eng = get_vision_engine()
    assert eng.warmup()
    rules = load_ruleset_config("hainan_mahjong")
    gt = load_gt()
    keys = sorted(k for k in gt if 40 <= k / 1000.0 <= 100) + sorted(k for k in gt if 280 <= k / 1000.0 <= 320)
    reader = VideoFrameReader(str(VIDEO))
    fr = {k: reader.read_at(k / 1000.0) for k in keys}
    reader.close()
    (LIVE / "main_speed_ab3.json").write_text(
        json.dumps(run_batch(BATCH3, fr, gt, rules, eng), ensure_ascii=False, indent=2), encoding="utf-8")
    (LIVE / "main_speed_ab4.json").write_text(
        json.dumps(run_batch(BATCH4, fr, gt, rules, eng, has_t280_p50=True), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
