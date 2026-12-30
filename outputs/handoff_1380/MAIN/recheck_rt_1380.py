# -*- coding: utf-8 -*-
"""主线独立复核（R22/第十五轮）：从落盘 RT/frame_budget.json 独立重算帧率预算关键数字。只读。"""
import json

ROOT = r"D:/ai/majiang_ai"
raw = open(ROOT + "/outputs/handoff_1380/RT/frame_budget.json", encoding="utf-8").read()
d = json.loads(raw)
frames = d["frames"]
print("bytes=", len(raw), "frames=", len(frames))

seg_keys = ("decode_ms", "detect_ms", "motion_ms", "cls_ms", "hand_yolo_ms", "fast_ms", "frame_total_ms")
tot = {}
cnt = {}
for f in frames:
    for k in seg_keys:
        if k in f:
            tot[k] = tot.get(k, 0.0) + f[k]
            cnt[k] = cnt.get(k, 0) + 1
print("segment totals (ms) / counts:")
for k in seg_keys:
    if k in tot:
        print(f"  {k}: total={tot[k]:.1f} n={cnt[k]} mean={tot[k]/cnt[k]:.1f}")

n = len(frames)
span = sorted(f["t"] for f in frames)
print("t range:", span[0], "->", span[-1])
totals = [f["frame_total_ms"] for f in frames if "frame_total_ms" in f]
if totals:
    totals_sorted = sorted(totals)
    med = totals_sorted[len(totals_sorted) // 2]
    print(f"frame_total_ms: n={len(totals)} mean={sum(totals)/len(totals):.1f} median={med:.1f} "
          f"p90={totals_sorted[int(0.9*len(totals))-1]:.1f} max={max(totals):.1f}")
fast_flags = [f.get("fast") for f in frames]
print("fast=True count:", sum(1 for x in fast_flags if x), "/", len(fast_flags))
hand_skipped = sum(1 for f in frames if f.get("hand_skipped"))
print("hand_skipped count:", hand_skipped)
lag = [f["lag"] for f in frames if f.get("lag") is not None]
if lag:
    print(f"lag(t-out - t-in): n={len(lag)} mean={sum(lag)/len(lag):.3f} max={max(lag):.3f}")
n_table = {}
for f in frames:
    k = f.get("n_table")
    n_table[k] = n_table.get(k, 0) + 1
print("n_table dist:", n_table)

# detect call counts per frame
det_n = {}
for f in frames:
    k = f.get("detect_ms_n")
    det_n[k] = det_n.get(k, 0) + 1
print("detect_ms_n dist:", det_n)
if "cls_ms" in tot:
    cls_n = {}
    for f in frames:
        k = f.get("cls_ms_n")
        cls_n[k] = cls_n.get(k, 0) + 1
    print("cls_ms_n dist:", cls_n)

# 60-100s window processed-FPS estimate
t0, t1 = span[0], span[-1]
if n > 1 and t1 > t0:
    wall = t1 - t0
    print(f"processed frames over video-time window {t0}-{t1}: {n} -> {n/wall:.2f} frames/video-sec")
seg_sum_mean = {}
for k in ("decode_ms", "detect_ms", "motion_ms", "cls_ms", "hand_yolo_ms"):
    if k in tot:
        seg_sum_mean[k] = tot[k] / n
print("mean segment ms per processed frame:", {k: round(v, 1) for k, v in seg_sum_mean.items()})
covered = sum(seg_sum_mean.values())
print(f"sum of timed segments per frame: {covered:.1f} ms")
