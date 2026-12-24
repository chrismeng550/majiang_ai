# -*- coding: utf-8 -*-
"""B-main 端到端离线确定性 A/B（单进程内同模块同 motion 对比，避免其它会话改 table_memory 污染）。

对比：
  - Orig_cache：原缓存 items（analyze_frame(fast=False, cluster_duplicates=False) 当时产物）
  - Prod_full（重跑）：生产参数 analyze_frame(fast=False, cluster_duplicates=True)
  - Prod_strict（同一次推理按 strict_readability 规则过滤不可读行，等价 strict_readability=True）
输出 outputs/pkg_live/main_e2e_ab.json。
"""
from __future__ import annotations

import json
import pickle
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E
import eval_phase_b as P
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine, classify_visibility
from mahjong.video import VideoFrameReader

OUT = LIVE / "main_e2e_ab.json"


def _filter_strict(rows):
    widths = sorted(
        float(r["box"][2]) - float(r["box"][0]) for r in rows
        if r.get("box") and len(r["box"]) >= 4 and float(r["box"][2]) > float(r["box"][0])
    )
    mw = widths[len(widths) // 2] if widths else None
    out = []
    for r in rows:
        vis = classify_visibility(None, r, median_w=mw)
        # 与 analyze_frame 内一致（face_score 已存于 row，is_back 已在过滤阶段排除）
        rr = dict(r)
        if vis["readable"]:
            out.append(rr)
    return out


def main():
    eng = get_vision_engine()
    assert eng.warmup()
    rules = load_ruleset_config("hainan_mahjong")
    reader = VideoFrameReader(str(E.VIDEO))
    spec = [
        ("cache_dyn_40_100_s3.pkl", (40, 100), "40-100 dense"),
        ("cache_dyn_40_100.pkl", (40, 100), "40-100 sparse"),
        ("cache_dyn_280_320.pkl", (280, 320), "280-320 holdout"),
    ]
    result = {"table_memory_hash_note": "single-process in-memory module shared by all variants", "segments": {}}
    try:
        for fname, seg, tag in spec:
            items_orig = pickle.loads((LIVE / fname).read_bytes())
            items_full = []
            items_strict = []
            times = []
            for it in items_orig:
                t = float(it["t"])
                fr = reader.read_at(t)
                t0 = time.perf_counter()
                r = eng.analyze_frame(fr, rules, fast=False, cluster_duplicates=True, debug=False)
                times.append((time.perf_counter() - t0) * 1000.0)
                rows_full = [dict(x) for x in (r.get("table") or [])]
                rows_strict = _filter_strict(r.get("table") or [])
                items_full.append({"t": it["t"], "rows": rows_full, "hand": r.get("hand_tiles") or [], "motion": it["motion"]})
                items_strict.append({"t": it["t"], "rows": rows_strict, "hand": r.get("hand_tiles") or [], "motion": it["motion"]})
            seg_res = {"vision_wall_ms_mean": round(statistics.mean(times), 1), "variants": {}}
            for vname, items in (("Orig_cache", items_orig), ("Prod_full", items_full), ("Prod_strict", items_strict)):
                # 注意：A_ONLY / A_B 均为当前 eval_phase_b 定义（阶段 A/B 开关在内存模块中固定）
                ra = P.evaluate(items, seg, P.A_ONLY)
                rab = P.evaluate(items, seg, P.A_B)
                seg_res["variants"][vname] = {
                    "A": {k: ra.get(k) for k in ("all", "recall", "top1", "correct", "gt_total", "final_label_accuracy", "first_correct_within_1s")},
                    "A+B": {k: rab.get(k) for k in ("all", "recall", "top1", "correct", "gt_total", "final_label_accuracy", "first_correct_within_1s")},
                }
                print(f"[{tag}] {vname:12s} A+B all={rab.get('all')} rec={rab.get('recall')} top1={rab.get('top1')} final={rab.get('final_label_accuracy')}", flush=True)
            result["segments"][tag] = seg_res
            OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        reader.close()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
