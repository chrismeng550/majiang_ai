# -*- coding: utf-8 -*-
"""验证 ``withhold_plain_white=True``（低纹理白板判名改 '?'，保位置框）的精度/端到端收益。

1) 单帧 A/B：精确 GT 时刻，对比 base 与 ww（'?' 单独计 withheld_n，同时给原口径 all/pair_top1）。
2) 端到端离线时序 A/B：同一进程内用同一 TableMemory 模块跑 eval_phase_b，
   base 行原样 vs ww 行（其中 '?' 会被 TableMemory 和 eval_phase_b 的 vis 过滤排除牌名但保留位置轨迹）。
输出 outputs/pkg_live/main_white_withhold_ab.json。
"""
from __future__ import annotations

import json
import math
import pickle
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
import eval_phase_b as P
from eval_main_speed_ab import _match_stats
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine
from mahjong.video import VideoFrameReader

OUT = LIVE / "main_white_withhold_ab.json"


def _apply_ww(rows: list[dict]) -> list[dict]:
    """与 analyze_frame(withhold_plain_white=True) 内的后处理完全等价的纯函数（用 base 行派生，省一半推理）。"""
    out_rows = []
    for r0 in rows:
        r = dict(r0)
        if str(r.get("tile") or "") == "白板" and float(r.get("sharpness") or 0.0) < 150.0:
            r["candidate_tile"] = "白板"
            r["withhold_reason"] = "low_texture_white"
            r["tile"] = "?"
            r["vis_state"] = "side"
            r["readable"] = False
            r["cls_top3"] = list(r.get("class_top3") or [])
        out_rows.append(r)
    out_rows.sort(key=lambda r: (-r["conf"], r["zone"]))
    return out_rows


def main():
    eng = get_vision_engine()
    assert eng.warmup()
    rules = load_ruleset_config("hainan_mahjong")
    gt = E.load_gt()
    reader = VideoFrameReader(str(E.VIDEO))
    out: dict[str, Any] = {"single_frame": {}, "e2e": {}}

    try:
        # 先验证 _apply_ww 与引擎开关逐字段一致（3 帧抽查）
        for probe_t in (43.0, 82.4, 290.0):
            fr = reader.read_at(probe_t)
            a = eng.analyze_frame(fr, rules, fast=False, debug=False, withhold_plain_white=True).get("table") or []
            b = _apply_ww(eng.analyze_frame(fr, rules, fast=False, debug=False).get("table") or [])
            assert a == b, f"_apply_ww mismatch at {probe_t}"

        # 1) 单帧精确 GT 时刻
        for seg, tag in (((40.0, 100.0), "40-100"), ((280.0, 320.0), "280-320")):
            keys = sorted(k for k in gt if seg[0] <= k / 1000.0 <= seg[1])
            rb: dict[int, list[dict]] = {}
            rw: dict[int, list[dict]] = {}
            times = []
            ww_detail = {"withheld_rows": 0, "withheld_on_white_gt": 0}
            for k in keys:
                fr = reader.read_at(k / 1000.0)
                t0 = time.perf_counter()
                r = eng.analyze_frame(fr, rules, fast=False)
                times.append((time.perf_counter() - t0) * 1000.0)
                rows = [dict(x) for x in (r.get("table") or [])]
                rb[k] = rows
                wrows = _apply_ww(rows)
                rw[k] = wrows
                wh = [x for x in wrows if x.get("withhold_reason") == "low_texture_white"]
                ww_detail["withheld_rows"] += len(wh)
                for x in wh:
                    bx = x["box"]
                    cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                    if any(
                        g.get("zone") != "区域外" and g.get("tile") == "白板"
                        and math.hypot(float(g["cx"]) - cx, float(g["cy"]) - cy) <= 45.0
                        for g in gt.get(k, [])
                    ):
                        ww_detail["withheld_on_white_gt"] += 1
            res = {"base": _match_stats(rb, gt, seg), "ww": _match_stats(rw, gt, seg), "ww_detail": ww_detail}
            res["base"]["ms_mean"] = round(statistics.mean(times), 1)
            res["base"]["ms_p90"] = round(sorted(times)[int(len(times) * 0.9)], 1)
            out["single_frame"][tag] = res
            print(tag, "single base raw", res["base"]["raw"], "ww raw", res["ww"]["raw"], ww_detail, flush=True)

        # 2) 端到端离线时序 A/B（同一 TableMemory 模块）
        spec = [
            ("cache_dyn_40_100_s3.pkl", (40, 100), "40-100 dense"),
            ("cache_dyn_40_100.pkl", (40, 100), "40-100 sparse"),
            ("cache_dyn_280_320.pkl", (280, 320), "280-320 holdout"),
        ]
        for fname, seg, tag in spec:
            items_orig = pickle.loads((LIVE / fname).read_bytes())
            items_base, items_ww = [], []
            base_white_pred = ww_white_pred = ww_withheld_total = 0
            times_base, times_ww = [], []
            for it in items_orig:
                t = float(it["t"])
                fr = reader.read_at(t)
                t0 = time.perf_counter()
                rb = eng.analyze_frame(fr, rules, fast=False, debug=False)
                times_base.append((time.perf_counter() - t0) * 1000.0)
                times_ww.append(0.0)
                rows_b = [dict(x) for x in (rb.get("table") or [])]
                rows_w = _apply_ww(rows_b)
                base_white_pred += sum(1 for x in rows_b if x.get("tile") == "白板")
                ww_white_pred += sum(1 for x in rows_w if x.get("tile") == "白板")
                ww_withheld_total += sum(1 for x in rows_w if x.get("withhold_reason") == "low_texture_white")
                items_base.append({"t": it["t"], "rows": rows_b, "hand": rb.get("hand_tiles") or [], "motion": it["motion"]})
                items_ww.append({"t": it["t"], "rows": rows_w, "hand": rw.get("hand_tiles") or [], "motion": it["motion"]})
            seg_res: dict[str, Any] = {
                "ms_mean_base": round(statistics.mean(times_base), 1),
                "ms_mean_ww": round(statistics.mean(times_ww), 1),
                "white_rows_base": base_white_pred, "white_rows_ww": ww_white_pred,
                "ww_withheld_total": ww_withheld_total,
                "variants": {},
            }
            for vname, items in (("Orig_cache", items_orig), ("Base_now", items_base), ("WW_now", items_ww)):
                ra = P.evaluate(items, seg, P.A_ONLY)
                rab = P.evaluate(items, seg, P.A_B)
                seg_res["variants"][vname] = {
                    "A": {k: ra.get(k) for k in ("all", "recall", "top1", "correct", "gt_total", "final_label_accuracy", "first_correct_within_1s")},
                    "A+B": {k: rab.get(k) for k in ("all", "recall", "top1", "correct", "gt_total", "final_label_accuracy", "first_correct_within_1s")},
                }
                print(f"[{tag}] {vname:10s} A+B all={rab.get('all')} rec={rab.get('recall')} top1={rab.get('top1')} final={rab.get('final_label_accuracy')}", flush=True)
            print(f"[{tag}] white_rows base={base_white_pred} ww={ww_white_pred} withheld={ww_withheld_total}", flush=True)
            out["e2e"][tag] = seg_res
            OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        reader.close()
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
