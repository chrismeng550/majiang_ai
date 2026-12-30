# -*- coding: utf-8 -*-
"""第十五轮 阶段②③④：fast 机制审计 + 帧率构成画像 + 提速候选数据。

只读 frame_budget.json 做统计，不改任何生产代码。
产出 analysis_summary.json 供 report.md 引用。
"""
import json
import statistics as st
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BUDGET = os.path.join(HERE, "frame_budget.json")
OUT = os.path.join(HERE, "analysis_summary.json")


def pctl(vals, q):
    vals = sorted(vals)
    if not vals:
        return None
    k = (len(vals) - 1) * q / 100.0
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def summarize_seg(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return {"n": 0, "mean": None}
    n = len(vals)
    return {
        "n": n,
        "mean": round(st.mean(vals), 1),
        "p50": round(pctl(vals, 50), 1),
        "p90": round(pctl(vals, 90), 1),
        "p99": round(pctl(vals, 99), 1),
        "max": round(max(vals), 1),
        "sum_s": round(sum(vals) / 1000.0, 1),
    }


def main():
    with open(BUDGET, encoding="utf-8") as f:
        rows = json.load(f)["frames"]

    n = len(rows)
    # ---- 阶段② fast 机制审计 ----
    fast_true = [r for r in rows if r.get("fast")]
    fi = [r["fast_inputs"] for r in rows if r.get("fast_inputs")]
    chase_vals = [x["chase"] for x in fi]
    dt_vals = [x["dt_target"] for x in fi if x.get("dt_target") is not None]
    dt_null = sum(1 for x in fi if x.get("dt_target") is None)
    afl_set = sorted({x["afl"] for x in fi})
    bucket_fix_set = sorted({x["bucket_fix"] for x in fi})
    ge_afl = sum(1 for v in dt_vals if v >= (afl_set[0] if afl_set else 1.8))
    chase_gt0 = sum(1 for v in chase_vals if v and v > 0)

    fast_audit = {
        "n_frames": n,
        "n_fast_true": len(fast_true),
        "fast_frac": round(len(fast_true) / n, 4) if n else None,
        "chase_distribution": {str(v): chase_vals.count(v) for v in sorted(set(chase_vals))},
        "chase_gt0_frames": chase_gt0,
        "dt_target_n": len(dt_vals),
        "dt_target_null_n": dt_null,
        "dt_target_mean": round(st.mean(dt_vals), 3) if dt_vals else None,
        "dt_target_p50": round(pctl(dt_vals, 50), 3) if dt_vals else None,
        "dt_target_p90": round(pctl(dt_vals, 90), 3) if dt_vals else None,
        "dt_target_max": round(max(dt_vals), 3) if dt_vals else None,
        "afl_values": afl_set,
        "bucket_fix_values": bucket_fix_set,
        "dt_target_ge_afl_frames": ge_afl,
        # _compute_fast = (chase>0) or (dt_target >= afl)；bucket_fix=True 删掉 last_bucket 路
        "verdict": (
            "0 fast 帧根因：_compute_fast 两路均不满足——"
            f"(a) chase 恒 0（{chase_gt0}/{n} 帧非零，MAHJONG_TIME_GRID 默认 '0' 关闭，grid 跳格判 chase 的路不存在）；"
            f"(b) dt_target >= afl=1.8 的帧仅 {ge_afl}/{len(dt_vals)}（p50={round(pctl(dt_vals,50),2) if dt_vals else None}s, "
            f"max={round(max(dt_vals),2) if dt_vals else None}s），落后阈值永不触发；"
            "bucket_fix=True（cpu_river_fast_rel 预设内）只是删掉 last_bucket 触发路，不加新路。"
        ),
    }

    # ---- 阶段③ 帧率构成画像 ----
    segs = {}
    for key in ("frame_total_ms", "detect_ms", "cls_ms", "motion_ms", "decode_ms",
                "vis_ms", "fast_ms", "hand_yolo_ms", "hand_cls_ms"):
        s = summarize_seg(rows, key)
        if s["n"]:
            segs[key] = s

    totals = [r["frame_total_ms"] for r in rows if r.get("frame_total_ms") is not None]
    mean_total = st.mean(totals)
    detect_mean = segs["detect_ms"]["mean"]
    cls_mean = segs["cls_ms"]["mean"]
    motion_mean = segs["motion_ms"]["mean"]
    decode_mean = segs["decode_ms"]["mean"]
    accounted = detect_mean + cls_mean + motion_mean + decode_mean
    other = mean_total - accounted

    profile = {
        "n_frames_with_total": len(totals),
        "frame_total": segs["frame_total_ms"],
        "segments": {k: v for k, v in segs.items() if k != "frame_total_ms"},
        "share_of_total_pct": {
            "detect": round(detect_mean / mean_total * 100, 1),
            "cls": round(cls_mean / mean_total * 100, 1),
            "motion": round(motion_mean / mean_total * 100, 1),
            "decode": round(decode_mean / mean_total * 100, 1),
            "other_unaccounted": round(other / mean_total * 100, 1),
        },
        "observed_dt_mean": round(st.mean(dt_vals), 3) if dt_vals else None,
        "observed_dt_p50": round(pctl(dt_vals, 50), 3) if dt_vals else None,
        "observed_dt_max": round(max(dt_vals), 3) if dt_vals else None,
        "theoretical_fastest_dt_ms": round(mean_total, 1),
        "theoretical_fps_if_back_to_back": round(1000.0 / mean_total, 2),
        "note_other": "other_unaccounted = frame_total - (detect+cls+motion+decode)：读帧前处理/内存update/history过滤/tail序列化/调度间隙",
    }

    # ---- 阶段④ cls 复核命中率数据 ----
    # cls_n_tensors: 实际送入分类复核的张量数; n_table: 桌面行数
    cls_tensors = [r["cls_n_tensors"] for r in rows if r.get("cls_n_tensors") is not None]
    n_tables = [r["n_table"] for r in rows if r.get("n_table") is not None]
    detect_n = segs["detect_ms"]["n"]  # _detect 被调用次数(含ROI重复计时)
    detect_ms_n_vals = [r["detect_ms_n"] for r in rows if r.get("detect_ms_n") is not None]
    cls_ms_n_vals = [r["cls_ms_n"] for r in rows if r.get("cls_ms_n") is not None]

    cls_eval = {
        "cls_n_tensors": summarize_seg(rows, "cls_n_tensors"),
        "n_table": summarize_seg(rows, "n_table"),
        "known_boxes_hit_note": (
            "cls_n_tensors 是每次 _detect 后送 _classify_tensors 的候选框数（已经过 known_boxes 跳过）；"
            "n_table 是 memory 桌面行数。若 cls_n_tensors << n_table 则复核已被跳行机制大量省掉；"
            "若接近则复核几乎每框全跑——是提速候选空间。"
        ),
        "cls_calls_per_frame": summarize_seg(rows, "cls_ms_n"),
        "detect_calls_per_frame": summarize_seg(rows, "detect_ms_n"),
    }

    summary = {
        "round": 1380,
        "stage": "audit",
        "fast_audit": fast_audit,
        "profile": profile,
        "cls_eval": cls_eval,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
