# -*- coding: utf-8 -*-
"""RT 第十六轮：死牌冻结 v2 双轨离线量化——off/v1/v2 三态对照（静止率+P/R 双判）。

口径（接口 v2 §4 预声明）：
- 三态：off（生产完整链 baseline_frames）/ on_v1（track_motion=False）/ on_v2（track_motion=True）；
- 跳动：churn 三分项和；静止率：连续帧同 seq 槽位框中心位移 >45px 帧对占比（越低越稳）；
- 判读线：v2 相对 v1——churn 均 ≤v1 且 P/R 均高于 v1 且 静止率不高于 v1+20% → v2 生效方向确认；
- denom 小样本声明：GT 快照源 labels_v4.jsonl（pkg_annot）与麻将 GT 校对链
  （gt_checked_60-160_gt_v1.json sha16=7e876951792313d2）不同源，分母小=离线预案。
段：cache_dyn_40_100_s3.pkl（40–100s，motion 字段自带）；280–320 封存不碰。
argparse 防呆：无 --run 只打印判据。
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))

CACHE = "cache_dyn_40_100_s3.pkl"
SEG = (40.0, 100.0)

CRITERIA = {
    "三态": "off=baseline_frames / on_v1=track_motion False / on_v2=track_motion True（同一 cache 1.0x 重放）",
    "跳动": "eval_frames.churn 三分项和",
    "静止率": "连续帧同 seq 槽位框中心位移>45px 帧对数/总帧对数（越低越稳）",
    "判读线": "v2 vs v1: churn 均≤v1 且 P/R 均高于 v1 且 静止率≤v1+20% → v2 生效方向确认；任一不满足如实报 v1 维持候选",
    "denom声明": "GT 快照源 labels_v4.jsonl（pkg_annot）与麻将 GT 校对链（sha16=7e876951792313d2）不同源，snap_times/gt_rows 分母小=离线预案",
    "段": "cache_dyn_40_100_s3.pkl（40-100s）；280-320 封存不碰；60-160 整段缓存不存在",
}


def _stability(frames: list[tuple[float, list[dict]]], seg: tuple[float, float]) -> dict:
    """静止率：按 track_id/seq 匹配相邻帧，框中心位移>45px 计一次抖动。"""
    seg_a, seg_b = seg
    prev: dict[int, tuple[float, float]] = {}
    pairs = shakes = 0
    for t, rows in frames:
        if not (seg_a <= t <= seg_b):
            continue
        cur: dict[int, tuple[float, float]] = {}
        for r in rows:
            try:
                sid = int(r.get("track_id") if r.get("track_id") is not None else r.get("seq"))
            except (TypeError, ValueError):
                continue
            b = r.get("box") or []
            if len(b) < 4:
                continue
            cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            cur[sid] = (cx, cy)
            if sid in prev:
                pairs += 1
                if math.hypot(cx - prev[sid][0], cy - prev[sid][1]) > 45.0:
                    shakes += 1
        prev = cur
    return {"pairs": pairs, "shakes": shakes,
            "shake_rate": round(shakes / pairs, 4) if pairs else None}


def run_quant() -> dict:
    import dead_ledger_eval_lib as L
    import eval_dynamic_ab as E
    from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
    from mahjong.table_regions import meld_zone_of_box
    from mahjong.dead_freeze_view import DeadFreezeView

    off_frames = L.baseline_frames(CACHE)
    off_frames = [(t, r) for (t, r) in off_frames if SEG[0] <= t <= SEG[1]]
    off_eval = L.eval_frames(off_frames, SEG)

    items = pickle.loads((ROOT / "outputs" / "pkg_live" / CACHE).read_bytes())

    def _replay(track_motion: bool):
        mem = E.make_memory(
            row_box_mode="current", refresh_moved=True, strong_refresh=True,
            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
            meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
        )
        dfv = DeadFreezeView(freeze_delay_s=2.0, track_motion=track_motion)
        frames = []
        for it in items:
            t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
            if not (SEG[0] <= float(t) <= SEG[1]):
                continue
            ids = mem.pick_recheck_ids(t, 4)
            known = mem.locked_boxes(motion, exclude_ids=ids)
            rows_in = [E._strip_cls(r) if L._box_in_known(r["box"], known) else dict(r) for r in rows]
            mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
            h = mem.history_rows()
            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
            h = _filter_hand_band_history(h, [], 1920, 1080)
            h = [r for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
            frames.append((float(t), dfv.update(h, float(t), motion=motion)))
        return frames, dfv

    v1_frames, v1_dfv = _replay(track_motion=False)
    v2_frames, v2_dfv = _replay(track_motion=True)
    v1_eval = L.eval_frames(v1_frames, SEG)
    v2_eval = L.eval_frames(v2_frames, SEG)

    def _sum(ev):
        ch = ev["churn"]
        return int(ch["removed_events"] + ch["renamed_at_pos_events"] + ch["order_inversions"])

    stab = {"off": _stability(off_frames, SEG), "v1": _stability(v1_frames, SEG),
            "v2": _stability(v2_frames, SEG)}
    churn = {"off": _sum(off_eval), "v1": _sum(v1_eval), "v2": _sum(v2_eval)}
    checks = {
        "churn_v2_le_v1": churn["v2"] <= churn["v1"],
        "P_v2_gt_v1": v2_eval["precision"] > v1_eval["precision"],
        "R_v2_gt_v1": v2_eval["recall"] > v1_eval["recall"],
        "shake_v2_le_v1p20": (stab["v2"]["shake_rate"] is not None and stab["v1"]["shake_rate"] is not None
                              and stab["v2"]["shake_rate"] <= stab["v1"]["shake_rate"] * 1.2),
    }
    return {
        "cache": CACHE, "seg": SEG, "frames_n": len(v1_frames),
        "churn_sum": churn, "churn_detail": {k: v for k, v in (
            ("off", off_eval["churn"]), ("v1", v1_eval["churn"]), ("v2", v2_eval["churn"]))},
        "pr": {k: {"precision": ev["precision"], "recall": ev["recall"], "top1": ev["top1"]}
               for k, ev in (("off", off_eval), ("v1", v1_eval), ("v2", v2_eval))},
        "stability": stab,
        "stats": {"v1": {"added_n": v1_dfv.added_n, "removed_n": v1_dfv.removed_n,
                         "refill_n": v1_dfv.refill_n},
                  "v2": {"added_n": v2_dfv.added_n, "removed_n": v2_dfv.removed_n,
                         "refill_n": v2_dfv.refill_n}},
        "criteria_checks": checks,
        "criteria_pass": all(checks.values()),
        "denom_note": CRITERIA["denom声明"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="死牌冻结 v2 双轨三态量化（无 --run 只打印判据）")
    ap.add_argument("--run", action="store_true", help="实际重放三态出数")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "handoff_1710" / "RT" / "r16_dead_freeze_v2_quant.json"))
    args = ap.parse_args()
    print("[r16-freeze] 判据（预声明）：")
    for k, v in CRITERIA.items():
        print(f"  {k}: {v}")
    if not args.run:
        print("[r16-freeze] dry-run（无 --run）。实跑加 --run")
        return
    res = run_quant()
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[r16-freeze] 落盘 {args.out}")
    print(json.dumps({k: res[k] for k in ("churn_sum", "pr", "stability", "criteria_checks", "criteria_pass")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
