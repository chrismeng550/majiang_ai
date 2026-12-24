# -*- coding: utf-8 -*-
"""第 4 步：牌背 / 侧面 / 立起正面 / 对照正面 候选预筛与小基准构建（低成本，不全量重标）。

输出：
  - outputs/pkg_live/main_readability_crops/*.jpg（上下文裁剪小图，供 ViewImage / 人工核对）
  - outputs/pkg_live/model_main_tmp/readability_candidates.json（候选元数据，含原始帧坐标与模型输出）
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import cv2
import numpy as np

import eval_dynamic_ab as E
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine
from mahjong.video import VideoFrameReader

CROP_DIR = LIVE / "main_readability_crops"
META_JSON = LIVE / "main_readability_candidates.json"

# 区间：对局密集段 + 留出段 + 理牌/牌墙段（含立牌背面）
WINDOWS = [(44.0, 99.0, 1.0), (280.0, 318.0, 2.0), (228.0, 235.0, 0.5), (389.0, 397.0, 0.5)]
QUOTA = {"back_cand": 90, "side_cand": 60, "upright_cand": 60, "control_front": 90}


def _center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def main():
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    eng = get_vision_engine()
    assert eng.warmup(), eng.load_error
    rules = load_ruleset_config("hainan_mahjong")
    reader = VideoFrameReader(str(E.VIDEO))
    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in QUOTA}
    # 每组内做 42px 位置去重（同位置只留置信度最高的候选，保证多样性）
    kept_centers: dict[str, list[tuple[float, float]]] = {k: [] for k in QUOTA}

    times = []
    for a, b, st in WINDOWS:
        t = a
        while t <= b + 1e-6:
            times.append(round(t, 2))
            t += st

    try:
        for t in times:
            fr = reader.read_at(t)
            if fr is None:
                continue
            res = eng.analyze_frame(fr, rules, fast=False, roi=True, debug=True)
            dd = res.get("det_diag") or []
            # 当前 table 行（用于记录该目标在普通模式下的最终输出牌名）
            table_rows = res.get("table") or []

            for d in dd:
                b = d["box"]
                bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
                cx, cy = _center(b)
                rr = str(d.get("reject_reason") or "")
                st = str(d.get("status") or "")
                grp = None
                if rr == "tile_back":
                    grp = "back_cand"
                elif rr in ("not_tile_face", "size", "oversize", "edge_sliver") and (bw / bh < 0.85):
                    grp = "side_cand"
                elif st in ("kept", "duplicate") and bh > 1.25 * bw and bw > 18 and bh > 30:
                    grp = "upright_cand"
                if grp is None or len(buckets[grp]) >= QUOTA[grp]:
                    continue
                if any(math.hypot(cx - x, cy - y) <= 42.0 for x, y in kept_centers[grp]):
                    continue
                # 是否已出现在 table 输出（非 debug 的 table 与 debug 一致，因 debug 只多分类信息不改非 trusted 逻辑）
                near_row = None
                for r in table_rows:
                    if _center(r["box"]) and math.hypot(_center(r["box"])[0] - cx, _center(r["box"])[1] - cy) <= 20.0:
                        near_row = r
                        break
                kept_centers[grp].append((cx, cy))
                buckets[grp].append({
                    "group": grp, "t": t, "box": [round(float(v), 1) for v in b],
                    "det_tile": d.get("tile"), "det_conf": d.get("conf"),
                    "status": st, "reject_reason": rr,
                    "cls_tile": d.get("class_tile"), "cls_conf": d.get("class_conf"),
                    "table_tile": (near_row or {}).get("tile"),
                })

            # 对照组正面牌：用已有 labels_v3 GT（只取明确真实牌名、非区域外）抽，自带 GT 牌名
            if len(buckets["control_front"]) < QUOTA["control_front"]:
                gt = E.load_gt()
                k_gt = min(gt.keys(), key=lambda k: abs(k / 1000.0 - t))
                if abs(k_gt / 1000.0 - t) <= 0.45:
                    for g in gt[k_gt]:
                        if len(buckets["control_front"]) >= QUOTA["control_front"]:
                            break
                        if str(g.get("zone") or "") == "区域外":
                            continue
                        gx, gy = float(g["cx"]), float(g["cy"])
                        if gy > 0.68 * 1080:
                            continue  # 手牌不取，专注桌面可读性基准
                        cx = gx
                        if any(math.hypot(cx - x, gy - y) <= 42.0 for x, y in kept_centers["control_front"]):
                            continue
                        # 找同帧模型输出（非 debug table）
                        near_row = None
                        for r in table_rows:
                            rcx, rcy = _center(r["box"])
                            if math.hypot(rcx - gx, rcy - gy) <= 30.0:
                                near_row = r
                                break
                        box = [gx - 45, gy - 24, gx + 45, gy + 24]
                        kept_centers["control_front"].append((cx, gy))
                        buckets["control_front"].append({
                            "group": "control_front", "t": t, "box": [round(v, 1) for v in box],
                            "gt_label_tile": str(g["tile"]), "gt_label_cx": gx, "gt_label_cy": gy,
                            "table_tile": (near_row or {}).get("tile"),
                        })
    finally:
        reader.close()

    all_items = []
    idx = 0
    for grp in QUOTA:
        for it in buckets[grp]:
            idx += 1
            cid = f"c{idx:03d}"
            it["id"] = cid
            all_items.append(it)

    # 重新读帧裁剪保存（带上下文，保证能看清环境）
    reader = VideoFrameReader(str(E.VIDEO))
    frame_cache: dict[float, Any] = {}
    try:
        for it in all_items:
            t = it["t"]
            if t not in frame_cache:
                frame_cache[t] = reader.read_at(t)
            fr = frame_cache[t]
            h, w = fr.shape[:2]
            x1, y1, x2, y2 = it["box"]
            bw, bh = x2 - x1, y2 - y1
            cx1 = max(0, int(round(x1 - 0.6 * bw)))
            cy1 = max(0, int(round(y1 - 0.7 * bh)))
            cx2 = min(w, int(round(x2 + 0.6 * bw)))
            cy2 = min(h, int(round(y2 + 0.7 * bh)))
            crop = fr[cy1:cy2, cx1:cx2].copy()
            if crop.size == 0:
                continue
            # 在裁剪图上画框标出目标位置（青框）
            cv2.rectangle(crop, (int(round(x1 - cx1)), int(round(y1 - cy1))), (int(round(x2 - cx1)), int(round(y2 - cy1))), (255, 255, 0), 2)
            ch, cw = crop.shape[:2]
            scale = min(1.0, 180.0 / max(cw, ch))
            small = cv2.resize(crop, (max(40, int(cw * scale)), max(40, int(ch * scale))))
            canvas = np.full((210, 200, 3), 30, np.uint8)
            oy, ox = 4, (200 - small.shape[1]) // 2
            canvas[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
            cv2.putText(canvas, it["id"], (6, 202), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(CROP_DIR / f"{it['id']}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    finally:
        reader.close()

    META_JSON.parent.mkdir(parents=True, exist_ok=True)
    META_JSON.write_text(json.dumps(all_items, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved candidates:", {k: len(v) for k, v in buckets.items()}, "total", len(all_items))
    sz_mb = sum(p.stat().st_size for p in CROP_DIR.glob("*.jpg")) / 1e6
    print(f"crops size: {sz_mb:.2f} MB")


if __name__ == "__main__":
    main()
