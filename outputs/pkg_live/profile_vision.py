# -*- coding: utf-8 -*-
"""B-main 第 1 步：视觉识别流水线分项耗时 profile 与 fast/full 同帧配对对比。

方法（避免插桩污染计时）：
  - 先在内存中缓存所选 GT 时刻的真实帧（避免磁盘解码抖动混入计算耗时）；
  - 纯计时轮（不插桩）：每帧每模式跑 2 次取均值，得到干净的 wall_ms；
  - 插桩轮（只跑 1 次）：monkeypatch 实例方法统计各分项耗时、调用次数与分类张量张数。
所有帧在单进程串行运行（不并发别的推理任务）。
"""
from __future__ import annotations

import csv
import json
import math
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
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine, _table_roi_box, TABLE_ROI
from mahjong.video import VideoFrameReader

OUT_CSV = LIVE / "main_speed_profile.csv"
OUT_JSON = LIVE / "main_speed_profile_summary.json"


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(len(s) * p))], 1)


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0}
    return {"mean": round(statistics.mean(vals), 1), "p50": _pct(vals, 0.5), "p90": _pct(vals, 0.9)}


def _eval_gt(frames_rows: dict[float, list[dict]], gt: dict, seg: tuple[float, float]) -> dict[str, Any]:
    total = ok = wrong = miss = matched = 0
    for gt_t, grows in sorted(gt.items()):
        gt_s = gt_t / 1000.0
        if not (seg[0] <= gt_s <= seg[1]):
            continue
        rows = frames_rows.get(gt_s)
        if rows is None:
            continue
        used: set[int] = set()
        seen: list[dict] = []
        for g in grows:
            gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
            zone = str(g.get("zone") or "")
            bj, bd = None, E.MATCH_PX
            for j, r in enumerate(rows):
                if j in used:
                    continue
                b = r["box"]
                cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                d = math.hypot(cx - gx, cy - gy)
                if d <= bd:
                    bj, bd = j, d
            is_out = zone == "区域外"
            is_dup = (not is_out) and any(
                str(x.get("tile")) == gtile and math.hypot(float(x["cx"]) - gx, float(x["cy"]) - gy) <= 45.0
                for x in seen
            )
            seen.append(g)
            if bj is not None:
                used.add(bj)
                matched += 1
                total += 1
                if str(rows[bj].get("tile") or "") == gtile:
                    ok += 1
                else:
                    wrong += 1
                continue
            if is_out or is_dup:
                continue
            miss += 1
            total += 1
    # 配对 Top1 = ok / (ok+wrong)
    m_tot = ok + wrong
    return {
        "ok": ok, "wrong": wrong, "miss": miss, "gt_counted": total,
        "all_rate": round(ok / total, 4) if total else None,
        "recall45": round((ok + wrong) / total, 4) if total else None,
        "pair_top1": round(ok / m_tot, 4) if m_tot else None,
    }


def main():
    eng = get_vision_engine()
    assert eng.warmup(), eng.load_error
    rules = load_ruleset_config("hainan_mahjong")
    gt = E.load_gt()
    keys = sorted(gt.keys())
    seg40 = [k for k in keys if 40 <= k / 1000.0 <= 100]
    seg280 = [k for k in keys if 280 <= k / 1000.0 <= 320]
    # 40-100 均匀取 45 个 GT 时刻，280-320 取至多 16 个
    idx = [round(i * (len(seg40) - 1) / 44) for i in range(45)]
    chosen40 = sorted({seg40[i] for i in idx})
    chosen280 = seg280[:16]
    sample_ms = chosen40 + chosen280

    reader = VideoFrameReader(str(E.VIDEO))
    frames: dict[float, Any] = {}
    read_ms: list[float] = []
    try:
        for ms in sample_ms:
            t0 = time.perf_counter()
            fr = reader.read_at(ms / 1000.0)
            read_ms.append((time.perf_counter() - t0) * 1000)
            frames[ms / 1000.0] = fr
    finally:
        reader.close()

    modes = [
        ("full_roi", dict(fast=False, roi=True)),
        ("full_noroi", dict(fast=False, roi=False)),
        ("fast", dict(fast=True, roi=False)),
    ]

    # 1) 纯计时轮（不插桩，每帧跑 2 次取均值；先 warm 一轮不计）
    pure: dict[tuple[str, float], tuple[float, dict]] = {}
    for mname, kw in modes:
        warm = eng.analyze_frame(frames[sample_ms[0] / 1000.0], rules, debug=False, **kw)
        del warm
        for ms in sample_ms:
            t = ms / 1000.0
            ts = []
            res = None
            for _ in range(2):
                t0 = time.perf_counter()
                res = eng.analyze_frame(frames[t], rules, debug=False, **kw)
                ts.append((time.perf_counter() - t0) * 1000.0)
            pure[(mname, t)] = (sum(ts) / len(ts), res)
            del res

    # 2) 插桩轮：统计分项耗时与调用次数（每模式每帧 1 次）
    orig_detect = eng._detect
    orig_hand_det = eng._detect_hand_yolo
    orig_cls_tensors = eng._classify_tensors
    orig_crop_tensors = eng._table_crop_tensors
    orig_refine = eng._refine_table_rows
    orig_face_frac = None
    import mahjong.vision_auto as va
    orig_face_frac = va.tile_face_fraction

    acc: dict[str, Any] = {}

    def reset_acc():
        acc.clear()
        acc.update({
            "detect_full_ms": 0.0, "detect_roi_ms": 0.0, "n_detect_full": 0, "n_detect_roi": 0,
            "hand_yolo_ms": 0.0, "n_hand_yolo": 0,
            "cls_infer_ms": 0.0, "n_cls_calls": 0, "n_cls_tensors": 0,
            "crop_tensor_ms": 0.0, "refine_total_ms": 0.0, "face_frac_ms": 0.0, "n_face_frac": 0,
        })

    def wrapped_detect(frame):
        t0 = time.perf_counter()
        out = orig_detect(frame)
        dt = (time.perf_counter() - t0) * 1000.0
        if frame.shape[1] >= 1600:
            acc["detect_full_ms"] += dt
            acc["n_detect_full"] += 1
        else:
            acc["detect_roi_ms"] += dt
            acc["n_detect_roi"] += 1
        return out

    def wrapped_hand_yolo(*a, **kw):
        t0 = time.perf_counter()
        out = orig_hand_det(*a, **kw)
        acc["hand_yolo_ms"] += (time.perf_counter() - t0) * 1000.0
        acc["n_hand_yolo"] += 1
        return out

    def wrapped_cls_tensors(tensors, batch_size=None):
        t0 = time.perf_counter()
        if batch_size is None:
            out = orig_cls_tensors(tensors)
        else:
            out = orig_cls_tensors(tensors, batch_size=batch_size)
        acc["cls_infer_ms"] += (time.perf_counter() - t0) * 1000.0
        acc["n_cls_calls"] += 1
        acc["n_cls_tensors"] += len(tensors)
        return out

    def wrapped_crop_tensors(frame, row, rotations=None):
        t0 = time.perf_counter()
        out = orig_crop_tensors(frame, row, rotations) if rotations is not None else orig_crop_tensors(frame, row)
        acc["crop_tensor_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    def wrapped_refine(*a, **kw):
        t0 = time.perf_counter()
        out = orig_refine(*a, **kw)
        acc["refine_total_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    def wrapped_face_frac(*a, **kw):
        t0 = time.perf_counter()
        out = orig_face_frac(*a, **kw)
        acc["face_frac_ms"] += (time.perf_counter() - t0) * 1000.0
        acc["n_face_frac"] += 1
        return out

    eng._detect = wrapped_detect
    eng._detect_hand_yolo = wrapped_hand_yolo
    eng._classify_tensors = wrapped_cls_tensors
    eng._table_crop_tensors = wrapped_crop_tensors
    eng._refine_table_rows = wrapped_refine
    va.tile_face_fraction = wrapped_face_frac

    inst_rows = []
    try:
        for mname, kw in modes:
            for ms in sample_ms:
                t = ms / 1000.0
                reset_acc()
                t0 = time.perf_counter()
                res = eng.analyze_frame(frames[t], rules, debug=True, **kw)
                wall = (time.perf_counter() - t0) * 1000.0
                a = dict(acc)
                a["wall_inst_ms"] = wall
                a["mode"] = mname
                a["t"] = t
                a["n_table"] = len(res.get("table") or [])
                a["seg"] = "40_100" if t <= 100 else "280_320"
                inst_rows.append(a)
    finally:
        eng._detect = orig_detect
        eng._detect_hand_yolo = orig_hand_det
        eng._classify_tensors = orig_cls_tensors
        eng._table_crop_tensors = orig_crop_tensors
        eng._refine_table_rows = orig_refine
        va.tile_face_fraction = orig_face_frac

    # 写 CSV：合并纯计时与插桩分项
    inst_map = {(r["mode"], r["t"]): r for r in inst_rows}
    fields = ["mode", "seg", "t", "wall_pure_ms", "wall_inst_ms", "n_table", "n_detect_full", "n_detect_roi",
              "detect_full_ms", "detect_roi_ms", "n_hand_yolo", "hand_yolo_ms", "n_cls_calls", "n_cls_tensors",
              "cls_infer_ms", "crop_tensor_ms", "refine_total_ms", "face_frac_ms"]
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for (mname, _), (wall_pure, res) in sorted(pure.items(), key=lambda x: (x[0][0], x[0][1])):
            ir = inst_map.get((mname, _)) or {}
            row = {
                "mode": mname, "seg": "40_100" if _ <= 100 else "280_320", "t": _,
                "wall_pure_ms": round(wall_pure, 1),
                "wall_inst_ms": round(ir.get("wall_inst_ms", 0.0), 1),
                "n_table": len(res.get("table") or []),
            }
            for k in fields[6:]:
                row[k] = round(float(ir.get(k, 0)), 2) if isinstance(ir.get(k, 0), float) else ir.get(k, 0)
            w.writerow(row)

    summary: dict[str, Any] = {
        "frames_total": len(sample_ms), "read_ms": _stats(read_ms),
        "ov_cls_enabled": eng._ov_cls is not None,
        "det_backend": getattr(eng._detector, "backend", None) or getattr(getattr(eng._detector, "predictor", None), "backend", None),
        "modes": {},
        "gt_pair_compare": {},
    }
    for mname, _ in modes:
        seg_all = {}
        for segname, lo, hi in (("all", 40, 320), ("40_100", 40, 100), ("280_320", 280, 320)):
            w_list = [v[0] for (mn, t), v in pure.items() if mn == mname and (lo <= t <= hi if segname == "all" else lo <= t <= hi)]
            sub_inst = [r for r in inst_rows if r["mode"] == mname and (lo <= r["t"] <= hi)]
            seg_all[segname] = {
                "n": len(w_list),
                "wall_pure_ms": _stats(w_list),
                "detect_full_ms_mean": round(statistics.mean(r["detect_full_ms"] for r in sub_inst), 1),
                "detect_roi_ms_mean": round(statistics.mean(r["detect_roi_ms"] for r in sub_inst), 1),
                "hand_yolo_ms_mean": round(statistics.mean(r["hand_yolo_ms"] for r in sub_inst), 1),
                "cls_infer_ms_mean": round(statistics.mean(r["cls_infer_ms"] for r in sub_inst), 1),
                "crop_tensor_ms_mean": round(statistics.mean(r["crop_tensor_ms"] for r in sub_inst), 1),
                "face_frac_ms_mean": round(statistics.mean(r["face_frac_ms"] for r in sub_inst), 1),
                "n_detect_full_mean": round(statistics.mean(r["n_detect_full"] for r in sub_inst), 2),
                "n_detect_roi_mean": round(statistics.mean(r["n_detect_roi"] for r in sub_inst), 2),
                "n_cls_tensors_mean": round(statistics.mean(r["n_cls_tensors"] for r in sub_inst), 1),
                "n_table_mean": round(statistics.mean(r["n_table"] for r in sub_inst), 1),
            }
        summary["modes"][mname] = seg_all
        fmap = {t: pure[(mname, t)][1].get("table") or [] for t in [ms / 1000.0 for ms in sample_ms]}
        summary["gt_pair_compare"][mname] = {
            "40_100": _eval_gt(fmap, gt, (40, 100)),
            "280_320": _eval_gt(fmap, gt, (280, 320)),
        }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
