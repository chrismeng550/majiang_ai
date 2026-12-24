# -*- coding: utf-8 -*-
"""模型 C5 第 3 步：pool_shift_c 在 40–100s 稠密缓存序列上的几何/不抑制新牌评估。

只跑纯函数 estimate_pool_shift（不改生产），按相邻帧 rows（有 box/track_id）调用：
  - pred_pos 命中正确框数：预测位置 45px 内是否有同一 tid 的真实当前框；
  - unmatched_dets 里的 GT 新出牌数：用 labels_v3 45px 配对判定（新出牌应留在 unmatched，不被抑制）；
  - 对照「简单全局平移」（只扣 global_shift，不用局部簇）的命中数；
  - 摄像头整体平移帧占比、局部牌群事件数、pending/撞车数。

输出 outputs/pkg_live/model_c5_pool_shift_eval.json。
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E
import eval_phase_b as P
from mahjong.pool_shift_c import estimate_pool_shift, _shift_box

OUT = LIVE / "model_c5_pool_shift_eval.json"
CACHE = LIVE / "cache_dyn_40_100_s3.pkl"
MATCH_PX = 45.0


def _center(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def main():
    gt = E.load_gt()
    items = pickle.loads(CACHE.read_bytes())
    mem, frames, _ = P.run(items, P.A_B)   # 与 eval_phase_b A+B 同参，拿带 tid/box 的每帧
    # GT 新出牌集合（相对上一 GT 时刻离所有旧 GT > 80px）
    gt_items = [(k / 1000.0, g) for k in sorted(gt) if 40 <= k / 1000.0 <= 100 for g in gt[k]]
    grouped = {}
    for tt, g in gt_items:
        grouped.setdefault(round(tt, 2), []).append(g)
    times = sorted(grouped)
    new_gt = []
    for idx, tt in enumerate(times):
        prev_pts = [(float(g["cx"]), float(g["cy"])) for g in grouped[times[idx - 1]]] if idx > 0 else []
        for g in grouped[tt]:
            if idx == 0 or all(math.hypot(float(g["cx"]) - px, float(g["cy"]) - py) > 80.0 for px, py in prev_pts):
                new_gt.append((tt, g))

    stat = {
        "frame_pairs": 0, "pred_total": 0, "pred_hit_same_tid": 0,
        "global_pred_total": 0, "global_pred_hit_same_tid": 0,
        "unmatched_dets_total": 0, "unmatched_is_new_gt": 0,
        "local_group_events": 0, "global_only_frames": 0,
        "pending_total": 0, "group_moves_tids": 0,
    }
    examples = []
    for i in range(1, len(frames)):
        t_prev, rows_prev = frames[i - 1]
        t_cur, rows_cur = frames[i]
        prev_boxes = {int(r["tid"]): r["box"] for r in rows_prev
                      if r.get("tid") is not None and len(r["box"]) >= 4}
        curr_boxes = [r["box"] for r in rows_cur if len(r["box"]) >= 4]
        if not prev_boxes or not curr_boxes:
            continue
        r = estimate_pool_shift(prev_boxes, curr_boxes)
        stat["frame_pairs"] += 1
        gx, gy = r["global_shift"]
        if r["group_moves"]:
            stat["local_group_events"] += 1
            stat["group_moves_tids"] += sum(len(g["tids"]) for g in r["group_moves"])
        else:
            stat["global_only_frames"] += 1
        stat["pending_total"] += len(r["pending_tids"])
        # tid -> 当前真实框
        cur_by_tid = {int(q["tid"]): q["box"] for q in rows_cur
                      if q.get("tid") is not None and len(q["box"]) >= 4}
        # 局部簇 pred_pos 命中
        for tid, pb in r["pred_pos"].items():
            stat["pred_total"] += 1
            cb = cur_by_tid.get(tid)
            if cb is not None and math.hypot(_center(pb)[0] - _center(cb)[0], _center(pb)[1] - _center(cb)[1]) <= MATCH_PX:
                stat["pred_hit_same_tid"] += 1
        # 简单全局平移对照：prev 全加 global_shift
        for tid, pb in prev_boxes.items():
            gb = _shift_box(pb, gx, gy)
            stat["global_pred_total"] += 1
            cb = cur_by_tid.get(tid)
            if cb is not None and math.hypot(_center(gb)[0] - _center(cb)[0], _center(gb)[1] - _center(cb)[1]) <= MATCH_PX:
                stat["global_pred_hit_same_tid"] += 1
        # unmatched_dets 中 GT 新出牌数（该帧 ±0.45s 的新 GT 45px 命中）
        frame_new = [g for tt, g in new_gt if abs(tt - t_cur) <= 0.45]
        for j in r["unmatched_dets"]:
            stat["unmatched_dets_total"] += 1
            b = curr_boxes[j]
            cx, cy = _center(b)
            if any(math.hypot(cx - float(g["cx"]), cy - float(g["cy"])) <= MATCH_PX for g in frame_new):
                stat["unmatched_is_new_gt"] += 1
        if r["group_moves"] and len(examples) < 8:
            examples.append({"t": round(t_cur, 2), "global_shift": r["global_shift"],
                             "group_moves": r["group_moves"], "unmatched_dets": r["unmatched_dets"],
                             "pending": r["pending_tids"]})

    stat["pred_hit_rate"] = round(stat["pred_hit_same_tid"] / max(1, stat["pred_total"]), 4)
    stat["global_hit_rate"] = round(stat["global_pred_hit_same_tid"] / max(1, stat["global_pred_total"]), 4)
    out = {"stat": stat, "gt_new_total": len(new_gt), "examples": examples}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
