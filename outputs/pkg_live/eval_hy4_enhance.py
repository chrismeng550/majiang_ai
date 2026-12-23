# -*- coding: utf-8 -*-
"""HY4 增强同口径 A/B：严格复制 analyze_ceiling.py 的选帧与 45px 一对一贪心配对。

评测「基线 vs 基线+tile_cls_enhance」，同时给原始口径与去噪口径
（剔除 zone==区域外 与 同GT键内同牌名<=45px重复标注）。

用法: .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_hy4_enhance.py 40:100 outputs/pkg_live/cache_dyn_40_100_s3.pkl
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dynamic_ab import load_gt, MATCH_PX, TOL_S  # noqa: E402
from mahjong.tile_cls_enhance import enhance_table_rows  # noqa: E402

LIVE = Path(__file__).resolve().parent
OUT = LIVE / "hy4_enhance_eval.json"
DUP_PX = 45.0


def _center(r: dict) -> tuple[float, float]:
    b = r["box"]
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def evaluate(items: list[dict], gt: dict, seg: tuple[float, float]) -> dict:
    stat = Counter()
    denoise = Counter()
    changed_ok = 0
    for gt_t, grows in sorted(gt.items()):
        gt_s = gt_t / 1000.0
        if not (seg[0] <= gt_s <= seg[1]):
            continue
        best = min(items, key=lambda s: abs(s["t"] - gt_s))
        if abs(best["t"] - gt_s) > TOL_S:
            continue
        rows = best["rows"]
        used = set()
        seen: list[dict] = []
        for g in grows:
            gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
            zone = str(g.get("zone") or "")
            bj, bd = None, MATCH_PX
            for j, r in enumerate(rows):
                if j in used:
                    continue
                cx, cy = _center(r)
                d = math.hypot(cx - gx, cy - gy)
                if d <= bd:
                    bj, bd = j, d
            is_out = zone == "区域外"
            is_dup = (not is_out) and any(
                str(x.get("tile")) == gtile and
                math.hypot(float(x["cx"]) - gx, float(x["cy"]) - gy) <= DUP_PX
                for x in seen
            )
            seen.append(g)
            noise = is_out or is_dup
            stat["total"] += 1
            if not noise:
                denoise["total"] += 1
            if bj is not None:
                used.add(bj)
                tile = str(rows[bj].get("tile") or "")
                if tile == gtile:
                    stat["ok"] += 1
                    if not noise:
                        denoise["ok"] += 1
                else:
                    stat["wrong"] += 1
                    if not noise:
                        denoise["wrong"] += 1
            else:
                stat["miss"] += 1
                if not noise:
                    denoise["miss"] += 1
    def pack(c: Counter) -> dict:
        n, o, w = c["total"], c["ok"], c["wrong"]
        return {"total": n, "ok": o, "wrong": w, "miss": c["miss"],
                "rate": round(o / max(n, 1), 4),
                "recall45": round((o + w) / max(n, 1), 4),
                "top1": round(o / max(o + w, 1), 4)}
    return {"raw": pack(stat), "denoised": pack(denoise)}


def main() -> None:
    seg = tuple(float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "40:100").split(":"))
    cache = Path(sys.argv[2]) if len(sys.argv) > 2 else (LIVE / "cache_dyn_40_100_s3.pkl")
    items = pickle.loads(cache.read_bytes())
    gt = load_gt()
    base = evaluate(items, gt, seg)

    enhanced_items, all_changes = [], []
    for s in items:
        nr, ch = enhance_table_rows(s["rows"])
        all_changes.extend([{"frame_t": s["t"], **c} for c in ch])
        ns = dict(s)
        ns["rows"] = nr
        enhanced_items.append(ns)
    enh = evaluate(enhanced_items, gt, seg)

    out = {
        "segment": list(seg), "cache": str(cache),
        "baseline": base, "enhanced": enh,
        "delta": {
            "raw_ok": enh["raw"]["ok"] - base["raw"]["ok"],
            "raw_rate": round(enh["raw"]["rate"] - base["raw"]["rate"], 4),
            "denoised_ok": enh["denoised"]["ok"] - base["denoised"]["ok"],
            "denoised_rate": round(enh["denoised"]["rate"] - base["denoised"]["rate"], 4),
        },
        "row_changes": len(all_changes),
        "changes_sample": all_changes[:20],
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
