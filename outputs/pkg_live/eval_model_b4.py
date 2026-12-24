# -*- coding: utf-8 -*-
"""分包 B4 综合评估：dedupe 吞并定位 + 多尺度 ROI 误检门控 A/B（同口径，只新增文件）。

口径与 analyze_ceiling.py 一致：每 GT 键取 |dt|<=0.45 最近缓存帧，45px 一对一贪心。
去噪口径剔 区域外 与同 GT 键内同牌名<=45px 重复标注（40–100s 分母 323）。

数据依赖：model_b4_tmp/roi_frames.json（由 collect_roi.py 采集）、
          model_b4_dedupe_locate.csv（由 locate_all.py 生成）。
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

from eval_dynamic_ab import load_gt, MATCH_PX, TOL_S, VIDEO  # noqa: E402
from mahjong.roi_fp_gate_v4 import RoiGateConfig, gate_extra_boxes  # noqa: E402
from mahjong.vision_auto import tile_face_fraction  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402

TMP = LIVE / "model_b4_tmp"
OUT = TMP / "eval_model_b4_summary.json"
SEGMENTS = [
    ("40_100", (40.0, 100.0), LIVE / "cache_dyn_40_100_s3.pkl"),
    ("280_320", (280.0, 320.0), LIVE / "cache_dyn_280_320.pkl"),
]


def _center(r):
    b = r["box"]
    return (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0


def _noise(g, seen):
    gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
    if str(g.get("zone") or "") == "区域外":
        return "区域外"
    if any(str(x.get("tile")) == gtile and
           math.hypot(float(x["cx"]) - gx, float(x["cy"]) - gy) <= 45.0 for x in seen):
        return "同牌重复"
    return ""


def status_detail(items, gt, seg):
    detail = []
    for gt_t, grows in sorted(gt.items()):
        gt_s = gt_t / 1000.0
        if not (seg[0] <= gt_s <= seg[1]):
            continue
        best = min(items, key=lambda s: abs(float(s["t"]) - gt_s))
        if abs(float(best["t"]) - gt_s) > TOL_S:
            continue
        rows = best["rows"]
        used = set()
        seen = []
        for g in grows:
            gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
            bj, bd = None, MATCH_PX
            for j, r in enumerate(rows):
                if j in used:
                    continue
                cx, cy = _center(r)
                d = math.hypot(cx - gx, cy - gy)
                if d <= bd:
                    bj, bd = j, d
            noise = _noise(g, seen)
            seen.append(g)
            pred = str(rows[bj].get("tile") or "") if bj is not None else ""
            status = "ok" if (pred and pred == gtile) else ("wrong" if pred else "miss")
            detail.append({"t": round(gt_s, 3), "gt_tile": gtile, "pred_tile": pred,
                           "status": status, "noise": noise})
            if bj is not None:
                used.add(bj)
    return detail


def pack(detail):
    def _p(c):
        n, o, w = c["total"], c["ok"], c["wrong"]
        return {"total": n, "ok": o, "wrong": w, "miss": c["miss"],
                "rate": round(o / max(n, 1), 4),
                "recall45": round((o + w) / max(n, 1), 4),
                "top1": round(o / max(o + w, 1), 4)}
    cr, cd = Counter(), Counter()
    for d in detail:
        cr["total"] += 1
        cr[d["status"]] += 1
        if not d["noise"]:
            cd["total"] += 1
            cd[d["status"]] += 1
    return {"raw": _p(cr), "denoised": _p(cd),
            "real_miss": sum(1 for d in detail if d["status"] == "miss" and not d["noise"])}


def ab(base, new):
    return {"damaged_ok": sum(1 for a, b in zip(base, new) if a["status"] == "ok" and b["status"] != "ok"),
            "gained_ok": sum(1 for a, b in zip(base, new) if a["status"] != "ok" and b["status"] == "ok"),
            "fixed_wrong": sum(1 for a, b in zip(base, new) if a["status"] == "wrong" and b["status"] == "ok"),
            "recovered_miss": sum(1 for a, b in zip(base, new) if a["status"] == "miss" and b["status"] == "ok"),
            "new_wrong": sum(1 for a, b in zip(base, new) if a["status"] != "wrong" and b["status"] == "wrong")}


def main():
    gt = load_gt()
    roi = json.loads((TMP / "roi_frames.json").read_text(encoding="utf-8"))
    reader = VideoFrameReader(str(VIDEO))
    summary = {"baseline": {}, "gate_scan": {}, "dedupe_locate": {}}
    try:
        for tag, seg, cache in SEGMENTS:
            items = pickle.loads(cache.read_bytes())
            base = status_detail(items, gt, seg)
            summary["baseline"][tag] = pack(base)
            # 帧索引（按 t）→ 门控后的行
            frame_map = {round(float(s["t"]), 2): s for s in roi[tag]}
            scans = []
            for tc, tf, cd, ms in [
                (0.45, 0.25, 0.55, False),
                (0.50, 0.30, 0.55, False),
                (0.55, 0.30, 0.60, False),
                (0.60, 0.35, 0.60, False),
                (0.45, 0.25, 0.55, True),
                (0.50, 0.30, 0.55, True),
            ]:
                cfg = RoiGateConfig(min_conf=tc, min_face=tf, min_center_ratio=cd,
                                    require_multiscale=ms)
                gated_items = []
                acc_total = rej_reasons = 0
                for s in items:
                    t = round(float(s["t"]), 2)
                    fm = frame_map.get(t)
                    if fm is None:
                        gated_items.append(s)
                        continue
                    frame = reader.read_at(max(0.0, t))
                    fcache = {"frame": frame}
                    def face_fn(_f, box, _fc=fcache):
                        return tile_face_fraction(_fc["frame"], box)
                    acc, rej = gate_extra_boxes(
                        fm["base"], fm["per_scale"],
                        median_w=fm["mw"], median_h=fm["mh"],
                        cfg=cfg, face_fn=face_fn,
                    )
                    acc_total += len(acc)
                    rej_reasons += len(rej)
                    gated_items.append({"t": s["t"], "rows": fm["base"] + acc})
                det = status_detail(gated_items, gt, seg)
                scans.append({"cfg": {"min_conf": tc, "min_face": tf,
                                      "min_center_ratio": cd, "require_multiscale": ms},
                              "metrics": pack(det), "ab": ab(base, det),
                              "accepted_boxes": acc_total, "rejected_boxes": rej_reasons})
            summary["gate_scan"][tag] = scans
    finally:
        reader.close()

    # dedupe 定位汇总
    import csv
    loc = list(csv.DictReader((LIVE / "model_b4_dedupe_locate.csv").open(encoding="utf-8-sig")))
    summary["dedupe_locate"] = {
        "frames_with_dedupe_near_gt": len({r["frame_t"] for r in loc}),
        "total_pairs": len(loc),
        "miss_pairs": sum(1 for r in loc if r["is_miss"] == "True"),
        "dedupe_rule": dict(Counter(r["dedupe_rule"] for r in loc)),
        "miss_dup_label_is_gt": sum(1 for r in loc if r["is_miss"] == "True" and r["dup_label_is_gt"] == "True"),
        "miss_dup_is_gt_no_kept_gt45": sum(1 for r in loc if r["is_miss"] == "True"
                                           and r["dup_label_is_gt"] == "True" and r["kept_gt_label_in45"] == "False"),
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
