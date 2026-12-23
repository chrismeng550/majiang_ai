# -*- coding: utf-8 -*-
"""Step 5A-R2：origin GT 辅助探针（只读视频，输出密帧运动统计，不改业务逻辑）。

对每个候选事件在 [t-1.0, t+0.8] 以 0.1s 密帧抽帧（640 宽），用 skin_mask + 帧差找运动中肤色块，
记录每个时刻离牌框最近的块（中心、面积、距牌框中心距离），并汇总：
  - 是否看到手（样本数）
  - 最接近牌框的时刻/距离/方位（相对牌框：top/bottom/left/right）
  - 最早样本方位与轨迹方向
输出 outputs/pkg_step5/gt_probe.json（供人工核对时参考，不直接当 GT）。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_step5"))

OUT = ROOT / "outputs" / "pkg_step5"
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
OFFSETS = [round(-1.0 + 0.1 * i, 2) for i in range(19)]   # -1.0 .. +0.8


def probe_event(reader, cache, e, skin_mask, cv2, np):
    box = [float(v) * (640.0 / 1920.0) for v in e["box"][:4]]
    tcx, tcy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    bw, bh = box[2] - box[0], box[3] - box[1]
    diag = math.hypot(640, 360)
    samples = []
    prev = None
    for off in OFFSETS:
        tt = round(e["t"] + off, 3)
        key = round(tt, 1)
        if key not in cache:
            try:
                f = reader.read_at(tt)
            except Exception:
                f = None
            if f is not None:
                f = cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA)
            cache[key] = f
        f = cache[key]
        if f is None:
            prev = None
            continue
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        mask = skin_mask(f)
        if mask is None:
            prev = gray
            continue
        moving = np.zeros_like(mask)
        if prev is not None:
            diff = cv2.absdiff(gray, prev)
            _, moved = cv2.threshold(diff, 12, 255, cv2.THRESH_BINARY)
            moving = cv2.bitwise_and(mask, moved)
            moving = cv2.dilate(moving, np.ones((5, 5), np.uint8), iterations=1)
        prev = gray
        cnts, _ = cv2.findContours(moving, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < 0.0006 * 640 * 360:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cx, cy = x + w / 2.0, y + h / 2.0
            dist = math.hypot(cx - tcx, cy - tcy)
            if dist > 0.75 * diag:
                continue
            if best is None or dist < best[0]:
                best = (dist, cx, cy, area)
        if best is not None:
            dist, cx, cy, area = best
            # 相对牌框方位（手在牌框哪一侧）
            side = "bottom" if (cy - tcy) > 0.5 * bh else ("top" if (tcy - cy) > 0.5 * bh else ("left" if (cx - tcx) < -0.5 * bw else ("right" if (cx - tcx) > 0.5 * bw else "on")))
            samples.append({"t": tt, "dist": round(dist, 1), "cx": round(cx, 1), "cy": round(cy, 1),
                            "area": round(area, 1), "side": side})
    out = {"eid": e["eid"], "t": e["t"], "tile": e["tile"], "box": e["box"],
           "n": len(samples), "samples": samples}
    if samples:
        k = min(range(len(samples)), key=lambda i: samples[i]["dist"])
        s0 = samples[k]
        out["closest"] = {"t": s0["t"], "off": round(s0["t"] - e["t"], 2), "dist": s0["dist"],
                          "side": s0["side"], "area": s0["area"]}
        out["first"] = {"t": samples[0]["t"], "off": round(samples[0]["t"] - e["t"], 2), "side": samples[0]["side"]}
        out["last"] = {"t": samples[-1]["t"], "off": round(samples[-1]["t"] - e["t"], 2), "side": samples[-1]["side"]}
        # 接近段（dist <= 60px）的方位序列
        near = [s for s in samples if s["dist"] <= 60]
        out["near_sides"] = [s["side"] for s in near]
        out["near_span"] = [round(near[0]["t"] - e["t"], 2), round(near[-1]["t"] - e["t"], 2)] if near else None
    return out


def main():
    import cv2
    import numpy as np
    from mahjong.table_regions import skin_mask
    from mahjong.video import VideoFrameReader
    import build_origin_gt as B

    ev = B.load_events()
    pick = B.pick_subset(ev)
    reader = VideoFrameReader(str(VIDEO))
    cache = {}
    rows = []
    for e in pick:
        rows.append(probe_event(reader, cache, e, skin_mask, cv2, np))
    reader.close()
    (OUT / "gt_probe.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        c = r.get("closest")
        print(r["eid"], r["t"], r["tile"], "n=", r["n"], "closest=", c, "near=", r.get("near_sides"), r.get("near_span"))


if __name__ == "__main__":
    main()
