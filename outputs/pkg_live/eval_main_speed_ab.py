# -*- coding: utf-8 -*-
"""B-main 第 2/5 步单帧 A/B：精确 GT 时刻、同帧对比 vision_auto 各新开关的精度与速度。

单进程串行，所有变体在相同帧上顺序执行；默认项与生产参数 cluster_duplicates=True 对齐。
输出 outputs/pkg_live/main_speed_ab.json。
"""
from __future__ import annotations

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
from mahjong.perspective_crop import find_quad
from mahjong.vision_auto import get_vision_engine
from mahjong.video import VideoFrameReader

OUT = LIVE / "main_speed_ab.json"


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(len(s) * p))], 1) if s else 0.0


def _match_stats(rows_by_key: dict[int, list[dict]], gt: dict, seg: tuple[float, float]) -> dict[str, Any]:
    # 口径 1：原始 GT（仅排除 zone==区域外）；口径 2：去噪（再排除同牌 45px 重复 GT）
    for denoise in (False, True):
        pass
    res = {}
    for mode_name, denoise in (("raw", False), ("denoised", True)):
        n_gt = n_ok = n_wrong = n_pair = n_pred = 0
        for k, grows in sorted(gt.items()):
            gt_s = k / 1000.0
            if not (seg[0] <= gt_s <= seg[1]):
                continue
            rows = rows_by_key.get(k, [])
            n_pred += len(rows)
            valid_g = []
            seen = []
            for g in grows:
                gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
                if str(g.get("zone") or "") == "区域外":
                    continue
                is_dup = any(
                    str(x.get("tile")) == gtile and math.hypot(float(x["cx"]) - gx, float(x["cy"]) - gy) <= 45.0
                    for x in seen
                )
                seen.append(g)
                if denoise and is_dup:
                    continue
                valid_g.append(g)
            n_gt += len(valid_g)
            used: set[int] = set()
            for g in valid_g:
                gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
                bj, bd = None, E.MATCH_PX
                for j, r in enumerate(rows):
                    if j in used:
                        continue
                    b = r["box"]
                    d = math.hypot((b[0] + b[2]) / 2.0 - gx, (b[1] + b[3]) / 2.0 - gy)
                    if d <= bd:
                        bj, bd = j, d
                if bj is not None:
                    used.add(bj)
                    n_pair += 1
                    if str(rows[bj].get("tile") or "") == gtile:
                        n_ok += 1
                    else:
                        n_wrong += 1
        res[mode_name] = {
            "ok": n_ok, "wrong": n_wrong, "gt": n_gt, "pred": n_pred,
            "all_rate": round(n_ok / n_gt, 4) if n_gt else None,
            "recall45": round(n_pair / n_gt, 4) if n_gt else None,
            "pair_top1": round(n_ok / n_pair, 4) if n_pair else None,
            "precision": round(n_pair / n_pred, 4) if n_pred else None,
        }
    return res


def main():
    eng = get_vision_engine()
    assert eng.warmup(), eng.load_error
    rules = load_ruleset_config("hainan_mahjong")
    gt = E.load_gt()
    k40 = sorted(k for k in gt if 40 <= k / 1000.0 <= 100)
    k280 = sorted(k for k in gt if 280 <= k / 1000.0 <= 320)
    all_keys = k40 + k280

    reader = VideoFrameReader(str(E.VIDEO))
    frames: dict[int, Any] = {}
    for k in all_keys:
        frames[k] = reader.read_at(k / 1000.0)
    reader.close()

    variants = [
        ("B0_default", dict(fast=False, cluster_duplicates=True)),
        ("V_cascade", dict(fast=False, cluster_duplicates=True, cls_cascade=True)),
        ("V_wide", dict(fast=False, cluster_duplicates=True, table_detect_mode="wide_once")),
        ("V_wide_cascade", dict(fast=False, cluster_duplicates=True, table_detect_mode="wide_once", cls_cascade=True)),
        ("V_persp", dict(fast=False, cluster_duplicates=True, use_perspective_crop=True)),
        ("V_wide_persp", dict(fast=False, cluster_duplicates=True, table_detect_mode="wide_once", use_perspective_crop=True)),
        ("V_wide_skiphand", dict(fast=False, cluster_duplicates=True, table_detect_mode="wide_once", skip_hand=True)),
    ]

    out: dict[str, Any] = {"gt_counts": {"40_100": sum(len(gt[k]) for k in k40), "280_320": sum(len(gt[k]) for k in k280)}, "variants": {}}
    for vname, kw in variants:
        # 预热 2 帧
        for wk in (all_keys[0], all_keys[-1]):
            eng.analyze_frame(frames[wk], rules, debug=False, **kw)
        rows_map: dict[int, list[dict]] = {}
        times_all, times_40, times_280 = [], [], []
        quad_hit = 0
        quad_total = 0
        strict_gt_rows_ok = 0
        strict_gt_rows_total = 0
        for k in all_keys:
            f = frames[k]
            t0 = time.perf_counter()
            r = eng.analyze_frame(f, rules, debug=False, **kw)
            dt = (time.perf_counter() - t0) * 1000.0
            rows_map[k] = r["table"]
            times_all.append(dt)
            (times_40 if k in k40 else times_280).append(dt)
            if kw.get("use_perspective_crop"):
                for row in r["table"]:
                    quad_total += 1
                    if find_quad(f, row["box"]) is not None:
                        quad_hit += 1
        res40 = _match_stats(rows_map, gt, (40, 100))
        res280 = _match_stats(rows_map, gt, (280, 320))
        entry = {
            "kwargs": {k: v for k, v in kw.items()},
            "wall_ms": {
                "40_100": {"mean": round(statistics.mean(times_40), 1), "p50": _pct(times_40, 0.5), "p90": _pct(times_40, 0.9)},
                "280_320": {"mean": round(statistics.mean(times_280), 1), "p50": _pct(times_280, 0.5), "p90": _pct(times_280, 0.9)},
                "all": {"mean": round(statistics.mean(times_all), 1), "p50": _pct(times_all, 0.5), "p90": _pct(times_all, 0.9)},
            },
            "40_100": res40, "280_320": res280,
        }
        if quad_total:
            entry["quad_success_rate"] = round(quad_hit / quad_total, 4)
        # 严格可见性模式（同参数 + strict_readability=True）评估覆盖率/拒识
        if vname in ("B0_default", "V_wide"):
            sk_rows = {}
            for k in all_keys:
                rr = eng.analyze_frame(frames[k], rules, debug=False, strict_readability=True, **kw)
                sk_rows[k] = rr["table"]
            entry["strict_readability"] = {
                "40_100": _match_stats(sk_rows, gt, (40, 100)),
                "280_320": _match_stats(sk_rows, gt, (280, 320)),
            }
        out["variants"][vname] = entry
        print(f"[{vname}] wall mean {entry['wall_ms']['all']} | 40_100 raw {res40['raw']} den {res40['denoised']['all_rate']} | 280_320 raw {res280['raw']}", flush=True)
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
