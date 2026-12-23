# -*- coding: utf-8 -*-
"""R8-P11B 阶段 B 评测：A（阶段A 牌名锁定） vs A+B（_revive_gone 放宽）。

指标：
  - all/recall/top1/correct（与 eval_dynamic_ab 同口径：45px 一对一贪心、|dt|<=0.45s 最近缓存帧）
  - false_revival：复活事件里，该时刻 GT 在复活的检测框 45px 内且 GT 牌名 != 复活轨迹牌名 → 误复活
  - new_discard_recall：GT 里“真正新出现”的出牌（相对上一 GT 时刻，离所有旧 GT > 1.0 张牌）被覆盖的比例；
    以及这些新出牌里被“复活轨迹”覆盖的条数（应为 0 附近：新出牌不能被复活吞掉）
  - first_correct_delay：每条 GT 从该 GT 时刻起，到系统首次在 45px 内给出正确牌名的时间差（秒）
  - final_label_accuracy：曾被 45px 匹配到的轨迹，其最终牌名 == 该 GT 牌名的比例
用法： python eval_phase_b.py [--caches a,b,c]
"""
from __future__ import annotations
import argparse, json, math, pickle, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
import eval_dynamic_ab as E
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

VARIANT = {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True,
           "strong_refresh": True, "tentative_min": 0.30}
A_ONLY = {"revive_gone_move_dist": 0.75, "revive_gone_conf": 0.50}
A_B = {}


def run(items, kw_extra):
    gt = E.load_gt()
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080), **kw_extra)
    frames = []   # (t, visible rows with track_id)
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        vis = [r for r in tracked if r.get("tile") != "?" and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= 0.30)]
        frames.append((float(t), [{"tile": str(r.get("tile") or ""), "tid": r.get("track_id"), "box": list(r.get("box") or [])} for r in vis]))
    return mem, frames, gt


def center(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def evaluate(items, seg, kw_extra):
    mem, frames, gt = run(items, kw_extra)
    a, b = seg
    keys = sorted(k for k in gt if a <= k / 1000.0 <= b)
    gt_items = [(k / 1000.0, g) for k in keys for g in gt[k]]
    # 1) 标准口径
    snaps = [{"t": t, "rows": [{
        "tile": r["tile"], "box": r["box"], "det": "",
        "cx": round((r["box"][0] + r["box"][2]) / 2.0, 1) if len(r["box"]) >= 4 else None,
        "cy": round((r["box"][1] + r["box"][3]) / 2.0, 1) if len(r["box"]) >= 4 else None,
    } for r in rows]} for t, rows in frames]
    r = E.eval_snaps(snaps, gt, seg)
    out = {"all": r["all_correct_rate"], "recall": r["recall"], "top1": r["top1"], "correct": r["correct"], "gt_total": r["gt_total"]}
    # 2) 复活 / false revival
    rev = list(mem.revivals)
    true_rev = false_rev = unknown_rev = 0
    for ev in rev:
        if not (a <= ev["t"] <= b):
            continue
        cx, cy = center(ev["box"])
        cands = [g for tt, g in gt_items if abs(tt - ev["t"]) <= 0.45 and math.hypot(float(g["cx"]) - cx, float(g["cy"]) - cy) <= 45]
        if not cands:
            unknown_rev += 1
        elif any(str(g["tile"]) == str(ev["label"]) for g in cands):
            true_rev += 1
        else:
            false_rev += 1
    out.update({"revivals": len(rev), "true_revival": true_rev, "false_revival": false_rev, "unknown_revival": unknown_rev,
                "revival_precision": round(true_rev / max(1, true_rev + false_rev), 3)})
    # 3) 新出牌 recall：GT 新出现（相对上一 GT 时刻，离所有旧 GT 位置 >1.0 张牌 = 80px）
    grouped: dict[float, list] = {}
    for tt, g in gt_items:
        grouped.setdefault(round(tt, 2), []).append(g)
    times = sorted(grouped)
    new_rows = []
    for idx, tt in enumerate(times):
        prev_pts = [(float(g["cx"]), float(g["cy"])) for g in grouped[times[idx - 1]]] if idx > 0 else []
        for g in grouped[tt]:
            if idx == 0 or all(math.hypot(float(g["cx"]) - px, float(g["cy"]) - py) > 80.0 for px, py in prev_pts):
                new_rows.append((tt, g))
    new_matched = new_via_revived = 0
    revived_by_tid = {}
    for ev in rev:
        revived_by_tid.setdefault(int(ev["track_id"]), []).append(float(ev["t"]))
    for tt, g in new_rows:
        if not frames:
            continue
        ft, rows = min(frames, key=lambda fr: abs(fr[0] - tt))
        if abs(ft - tt) > 0.45:
            continue
        hit = None
        for rr in rows:
            if len(rr["box"]) < 4:
                continue
            cx, cy = center(rr["box"])
            if math.hypot(cx - float(g["cx"]), cy - float(g["cy"])) <= 45:
                hit = rr
                break
        if hit is not None:
            new_matched += 1
            for rt in revived_by_tid.get(hit["tid"], []):
                if abs(rt - tt) <= 0.9:
                    new_via_revived += 1
                    break
    out.update({"new_gt": len(new_rows), "new_discard_recall": round(new_matched / max(1, len(new_rows)), 4),
                "new_via_revived": new_via_revived})
    # 4) first correct delay + 5) final label accuracy
    delays = []
    final_ok = final_n = 0
    all_tracks = {int(t.track_id): t for t in list(mem._tracks.values()) + list(mem._gone)}
    for tt, g in gt_items:
        gx, gy, gtl = float(g["cx"]), float(g["cy"]), str(g["tile"])
        # 找覆盖该 GT 的轨迹（45px 内最近的一帧）
        hit_tid = None
        best = None
        for ft, rows in frames:
            if abs(ft - tt) > 0.45:
                continue
            for rr in rows:
                if len(rr["box"]) < 4:
                    continue
                cx, cy = center(rr["box"])
                dd = math.hypot(cx - gx, cy - gy)
                if dd <= 45:
                    if best is None or dd < best:
                        best, hit_tid = dd, rr["tid"]
            if hit_tid is not None:
                break
        # 首次给出正确牌名的时间
        first_ok = None
        for ft, rows in frames:
            if ft < tt - 1e-6:
                continue
            for rr in rows:
                if len(rr["box"]) < 4 or rr["tile"] != gtl:
                    continue
                cx, cy = center(rr["box"])
                if math.hypot(cx - gx, cy - gy) <= 45:
                    first_ok = ft
                    break
            if first_ok is not None:
                break
        if first_ok is not None and first_ok - tt <= 10.0:
            delays.append(round(first_ok - tt, 3))
        # 5) 最终稳定牌名准确率（每条 GT 对应到的轨迹，其整段跑完后的最终牌名 == 该 GT 牌名的比例）
        if hit_tid is not None:
            tr_fin = all_tracks.get(int(hit_tid))
            if tr_fin is not None and tr_fin.label:
                final_n += 1
                if str(tr_fin.label) == gtl:
                    final_ok += 1
    out.update({
        "first_correct_n": len(delays),
        "first_correct_median_s": round(statistics.median(delays), 3) if delays else None,
        "first_correct_mean_s": round(statistics.mean(delays), 3) if delays else None,
        "first_correct_within_1s": round(sum(1 for x in delays if x <= 1.0) / max(1, len(gt_items)), 4),
        "final_label_accuracy": round(final_ok / max(1, final_n), 4),
        "final_label_n": final_n,
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", default="")
    args = ap.parse_args()
    gt = E.load_gt()
    spec = [("cache_dyn_40_100_s3.pkl", (40, 100), "40-100 dense"), ("cache_dyn_40_100.pkl", (40, 100), "40-100 sparse"),
            ("cache_dyn_280_320.pkl", (280, 320), "280-320 holdout")]
    if args.caches:
        spec = [(args.caches, (40, 100), "custom")]
    for name, seg, tag in spec:
        items = pickle.loads((LIVE / name).read_bytes())
        for label, kw in (("A", A_ONLY), ("A+B", A_B)):
            r = evaluate(items, seg, kw)
            print(f"[{tag}] {label:3s} {json.dumps(r, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
