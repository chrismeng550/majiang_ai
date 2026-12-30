# -*- coding: utf-8 -*-
"""主线独立复核（R22/第十五轮·RT补审）：从落盘 RT/frame_budget.json 独立重算
report.md 全部关键数字并逐项比对。只读，不改动任何生产代码。"""
import json

ROOT = r"D:/ai/majiang_ai"
d = json.load(open(ROOT + "/outputs/handoff_1380/RT/frame_budget.json", encoding="utf-8"))
frames = d["frames"]
n = len(frames)
print(f"frames = {n}")


def stats(vals):
    vals = sorted(vals)
    m = len(vals)
    def pct(p):
        # nearest-rank p(p) as used by the model's summarizer: idx = int(0.9*n)-1 style
        i = max(0, min(m - 1, int(p * m + 0.5) - 1))
        return vals[i]
    return dict(n=m, mean=sum(vals) / m, p50=pct(0.5), p90=pct(0.9), max=vals[-1])


def report(name, vals, expected=None, tol=0.05):
    s = stats(vals)
    line = (f"{name}: n={s['n']} mean={s['mean']:.1f} p50={s['p50']:.1f} "
            f"p90={s['p90']:.1f} max={s['max']:.1f}")
    ok = ""
    if expected:
        checks = []
        for key, exp in expected.items():
            got = s[key]
            good = abs(got - exp) <= max(tol, abs(exp) * 0.01)
            checks.append(f"{key}:{got} vs {exp} {'OK' if good else 'MISMATCH'}")
        ok = " | " + "; ".join(checks)
    print(line + ok)
    return s


# 1. frame_total 与四段
report("frame_total_ms", [f["frame_total_ms"] for f in frames if "frame_total_ms" in f],
       dict(mean=302.8, p50=267.5, p90=442.4, max=944.6))
for seg, exp in [("detect_ms", dict(mean=163.9, p50=147.6, p90=277.5)),
                 ("cls_ms", dict(mean=51.9, p50=54.2, p90=105.5)),
                 ("decode_ms", dict(mean=28.2, p50=21.3, p90=37.4)),
                 ("motion_ms", dict(mean=23.3, p50=18.3, p90=24.0))]:
    report(seg, [f[seg] for f in frames if seg in f], exp)

# 2. 占比
sums = {k: sum(f[k] for f in frames if k in f) for k in ("detect_ms", "cls_ms", "decode_ms", "motion_ms")}
ftot = sums_total = sum(f["frame_total_ms"] for f in frames if "frame_total_ms" in f)
for k in sums:
    print(f"share {k}: {100*sums[k]/sums_total:.1f}%")
other = sums_total - sum(sums.values())
print(f"other_unaccounted: {100*other/sums_total:.1f}%")

# 3. fast 审计
fast_true = sum(1 for f in frames if f.get("fast"))
chase_gt0 = sum(1 for f in frames if (f.get("fast_inputs") or {}).get("chase", 0) not in (0, None))
dt = [f["fast_inputs"]["dt_target"] for f in frames
      if f.get("fast_inputs") and f["fast_inputs"].get("dt_target") is not None]
afl_vals = sorted({f["fast_inputs"]["afl"] for f in frames if f.get("fast_inputs")})
bfix = sorted({f["fast_inputs"]["bucket_fix"] for f in frames if f.get("fast_inputs")})
dt_s = stats(dt)
print(f"fast=True: {fast_true}/{n}; chase>0 frames: {chase_gt0}")
print(f"dt_target: n={dt_s['n']} p50={dt_s['p50']:.3f} p90={dt_s['p90']:.3f} max={dt_s['max']:.3f}; "
      f">=afl frames: {sum(1 for x in dt if x >= 1.8)}; afl={afl_vals}; bucket_fix={bfix}")

# 4. known_boxes / refine
all_rows = sum(f.get("refine_all_rows", 0) for f in frames)
hit = sum(f.get("refine_known_hit", 0) for f in frames)
rows_in = sum(f.get("refine_rows_in", 0) for f in frames)
print(f"refine_all_rows={all_rows} ({all_rows/n:.1f}/frame); known_hit={hit} ({hit/n:.1f}/frame); "
      f"rows_in={rows_in} ({rows_in/n:.1f}/frame)")
per_frame = [100*f.get("refine_known_hit", 0)/f["refine_all_rows"] for f in frames if f.get("refine_all_rows")]
ps = stats(per_frame)
print(f"skip-rate per frame: mean={ps['mean']:.1f}% p50={ps['p50']:.1f}% (overall {100*hit/all_rows:.1f}%)")
cls_refine = sum(f.get("cls_ms__table_refine", 0.0) for f in frames)
cls_stage1 = sum(f.get("cls_ms__stage1_analyze", 0.0) for f in frames)
print(f"cls_ms__table_refine mean/frame={cls_refine/n:.1f} ms; stage1 mean/frame={cls_stage1/n:.1f} ms; "
      f"refine share of cls={100*cls_refine/(cls_refine+cls_stage1):.1f}%")
print(f"per-row refine cost: {cls_refine/rows_in:.1f} ms/row")
s1_zero = sum(1 for f in frames if f.get("cls_ms__stage1_analyze", 0) == 0.0)
print(f"stage1 zero-cls frames: {s1_zero}")

# 5. detect 调用次数 / ROI 第二次
dn = {}
for f in frames:
    dn[f.get("detect_ms_n")] = dn.get(f.get("detect_ms_n"), 0) + 1
print(f"detect_ms_n dist: {dn}; mean={sum((f.get('detect_ms_n') or 0) for f in frames)/n:.2f}; "
      f"2-call frames={dn.get(2,0)}/{n} = {100*dn.get(2,0)/n:.1f}%")
cn = {}
for f in frames:
    cn[f.get("cls_ms_n")] = cn.get(f.get("cls_ms_n"), 0) + 1
print(f"cls_ms_n dist: {cn}")

# 6. hand yolo
hy = [f["hand_yolo_ms"] for f in frames if "hand_yolo_ms" in f]
if hy:
    print(f"hand_yolo: n={len(hy)} mean={sum(hy)/len(hy):.1f}; amortized={sum(hy)/n:.2f} ms/frame")
print(f"hand_skipped=True frames: {sum(1 for f in frames if f.get('hand_skipped'))}")

# 7. dt（相邻处理帧的视频时间差）与理论 fps
ts = sorted(f["t"] for f in frames)
gaps = [b - a for a, b in zip(ts, ts[1:]) if b - a > 1e-9]
gs = stats(gaps)
print(f"observed dt between processed frames: n={gs['n']} p50={gs['p50']:.3f} max={gs['max']:.3f}")
print(f"video window {ts[0]}->{ts[-1]} ({ts[-1]-ts[0]:.1f}s), processed {n} frames -> {n/(ts[-1]-ts[0]):.2f} fps")
print(f"theoretical back-to-back fps from mean frame_total: {1000/302.8:.2f}")

# 8. t 范围核对
print(f"t range: {ts[0]} -> {ts[-1]}")
