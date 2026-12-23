# -*- coding: utf-8 -*-
"""Step 5A-R2：副露带 ROI 扩面前后离线召回/耗时对照（labels_v3 副露带 GT）。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_step5/eval_meld_roi.py
输出：outputs/pkg_step5/meld_roi_eval.json

口径：
  * GT：outputs/pkg_annot/labels_v3.jsonl 中 zone 为「下家副露带 / 对家副露带 / 上家副露带 / 我副露带」的标注；
  * 帧：outputs/eval_bench/frames/<frame>（1920×1080）；
  * 召回：某条 GT 中心落在任意 table 行框外扩 24px 内 → 检出；牌名一致 → 牌名正确；
  * 耗时：同一批帧分别关/开副露带 ROI 跑 analyze_frame(fast=False)，取中位数/均值对比（离线帧耗时增量预算 ≤15%）。
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from mahjong.table_regions import meld_zone_of_box  # noqa: E402

OUT = ROOT / "outputs" / "pkg_step5"
FRAMES = ROOT / "outputs" / "eval_bench" / "frames"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
ZONES = ("下家副露带", "对家副露带", "上家副露带", "我副露带")
PAD = 24.0


def load_meld_gt():
    by_frame = defaultdict(list)
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("zone") in ZONES:
            by_frame[r["frame"]].append(r)
    return by_frame


def match_gt(gt, rows):
    """GT 中心是否被某 table 行框覆盖（外扩 PAD）；返回 (hit, tile_ok, row)。"""
    cx, cy = float(gt["cx"]), float(gt["cy"])
    for row in rows:
        b = row.get("box") or []
        if len(b) < 4:
            continue
        if b[0] - PAD <= cx <= b[2] + PAD and b[1] - PAD <= cy <= b[3] + PAD:
            return True, str(row.get("tile") or "") == str(gt.get("tile") or ""), row
    return False, False, None


def run(eng, rules, frames, gt_by_frame, meld_roi: bool):
    os.environ["MAHJONG_MELD_ROI"] = "1" if meld_roi else "0"
    times = []
    details = []
    stats = {z: {"n": 0, "hit": 0, "tile_ok": 0} for z in ZONES}
    for name in frames:
        img = cv2.imread(str(FRAMES / name))
        if img is None:
            continue
        t0 = time.perf_counter()
        res = eng.analyze_frame(img, rules, fast=False)
        dt = time.perf_counter() - t0
        times.append(dt)
        rows = res.get("table") or []
        for gt in gt_by_frame.get(name, []):
            hit, tok, row = match_gt(gt, rows)
            z = gt["zone"]
            stats[z]["n"] += 1
            stats[z]["hit"] += int(hit)
            stats[z]["tile_ok"] += int(hit and tok)
            if hit and not tok:
                details.append({"frame": name, "zone": z, "gt_tile": gt.get("tile"),
                                "pred_tile": row.get("tile"), "roi": bool(row.get("roi")),
                                "cx": gt["cx"], "cy": gt["cy"]})
    return stats, times, details


def summarize(stats, times):
    total_n = sum(v["n"] for v in stats.values())
    total_hit = sum(v["hit"] for v in stats.values())
    total_tok = sum(v["tile_ok"] for v in stats.values())
    return {
        "by_zone": {z: {"n": v["n"], "hit": v["hit"], "tile_ok": v["tile_ok"],
                        "recall": round(v["hit"] / v["n"], 3) if v["n"] else None,
                        "tile_recall": round(v["tile_ok"] / v["n"], 3) if v["n"] else None}
                    for z, v in stats.items()},
        "total": {"n": total_n, "hit": total_hit, "tile_ok": total_tok,
                  "recall": round(total_hit / total_n, 3) if total_n else None,
                  "tile_recall": round(total_tok / total_n, 3) if total_n else None},
        "frames": len(times),
        "frame_ms_mean": round(1000.0 * statistics.mean(times), 1) if times else None,
        "frame_ms_median": round(1000.0 * statistics.median(times), 1) if times else None,
    }


def main():
    from mahjong.glasses import load_ruleset_config
    from mahjong.vision_auto import get_vision_engine

    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    gt = load_meld_gt()
    frames = sorted(gt.keys())
    # 预热（不计时）
    warm = cv2.imread(str(FRAMES / frames[0]))
    if warm is not None:
        os.environ["MAHJONG_MELD_ROI"] = "0"
        eng.analyze_frame(warm, rules, fast=False)

    # 预热（两种模式各跑几帧，消除首次 OpenVINO 编译/CPU 冷启动对计时的偏置）
    for name in frames[:4]:
        wimg = cv2.imread(str(FRAMES / name))
        if wimg is None:
            continue
        for mode in (False, True):
            os.environ["MAHJONG_MELD_ROI"] = "1" if mode else "0"
            eng.analyze_frame(wimg, rules, fast=False)

    # 两轮交替测量（off→on→on→off 顺序），按帧取中位数，消除顺序偏置
    off_times = {f: [] for f in frames}
    on_times = {f: [] for f in frames}
    off_stats, on_stats = None, None
    off_det, on_det = [], []
    for round_modes in ((False, True), (True, False)):
        for mode in round_modes:
            st, ts, det = run(eng, rules, frames, gt, meld_roi=mode)
            if mode:
                on_stats = st
                on_det = det
                for name, dt in zip([f for f in frames if (FRAMES / f).exists()], ts):
                    on_times[name].append(dt)
            else:
                off_stats = st
                off_det = det
                for name, dt in zip([f for f in frames if (FRAMES / f).exists()], ts):
                    off_times[name].append(dt)
    off_med = {f: statistics.median(v) for f, v in off_times.items() if v}
    on_med = {f: statistics.median(v) for f, v in on_times.items() if v}
    paired = [(on_med[f] - off_med[f]) / off_med[f] for f in off_med if f in on_med and off_med[f] > 0]
    off_flat = [x for v in off_times.values() for x in v]
    on_flat = [x for v in on_times.values() for x in v]
    s_off, s_on = summarize(off_stats, off_flat), summarize(on_stats, on_flat)
    delta = round(statistics.median(paired), 3) if paired else None
    out = {
        "frames": len(frames),
        "roi_off": s_off,
        "roi_on": s_on,
        "latency_delta_paired_median": delta,
        "latency_delta_mean_of_passes": (
            round((s_on["frame_ms_mean"] - s_off["frame_ms_mean"]) / s_off["frame_ms_mean"], 3)
            if s_off["frame_ms_mean"] else None
        ),
        "latency_delta_median_of_passes": (
            round((s_on["frame_ms_median"] - s_off["frame_ms_median"]) / s_off["frame_ms_median"], 3)
            if s_off["frame_ms_median"] else None
        ),
        "budget_delta": 0.15,
        "tile_mismatch_off": off_det[:20],
        "tile_mismatch_on": on_det[:20],
    }
    (OUT / "meld_roi_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
