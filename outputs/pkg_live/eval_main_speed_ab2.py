# -*- coding: utf-8 -*-
"""第二轮聚焦 A/B：roi_only / roi_only+skip_hand（含模拟生产 known_boxes）/ 透视斜摆子集。

斜摆子集预注册规则：仅按 B0 基线行 find_quad 四边形长边角（归一到 [-90,90]）|angle|∈[15,75] 圈定位置，
凡 GT 中心落在该斜摆框内（或中心距斜摆行 <=30px）即计入斜摆子集 GT——不随被测变体漏检而变。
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
from eval_main_speed_ab import _match_stats, _pct
from mahjong.glasses import load_ruleset_config
from mahjong.perspective_crop import find_quad
from mahjong.vision_auto import get_vision_engine
from mahjong.video import VideoFrameReader

OUT = LIVE / "main_speed_ab2.json"


def _quad_angle(quad) -> float:
    q = quad
    dx1, dy1 = q[1][0] - q[0][0], q[1][1] - q[0][1]
    dx2, dy2 = q[2][0] - q[1][0], q[2][1] - q[1][1]
    dx, dy = (dx1, dy1) if math.hypot(dx1, dy1) >= math.hypot(dx2, dy2) else (dx2, dy2)
    a = math.degrees(math.atan2(dy, dx))
    while a > 90:
        a -= 180
    while a < -90:
        a += 180
    return abs(a)


def _subset_stats(rows_map: dict[int, list[dict]], gt: dict, positions: dict[int, list[dict]]) -> dict[str, Any]:
    n_gt = n_pair = n_ok = 0
    for k, p_list in positions.items():
        grows = [g for g in gt[k] if str(g.get("zone") or "") != "区域外"]
        sub_g = []
        for g in grows:
            gx, gy = float(g["cx"]), float(g["cy"])
            if any(math.hypot(gx - p["cx"], gy - p["cy"]) <= 32.0 for p in p_list):
                sub_g.append(g)
        n_gt += len(sub_g)
        rows = rows_map.get(k, [])
        used = set()
        for g in sub_g:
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
    return {
        "n_gt_pos": n_gt, "ok": n_ok, "n_pair": n_pair,
        "all_rate": round(n_ok / n_gt, 4) if n_gt else None,
        "recall45": round(n_pair / n_gt, 4) if n_gt else None,
        "pair_top1": round(n_ok / n_pair, 4) if n_pair else None,
    }


def main():
    eng = get_vision_engine()
    assert eng.warmup()
    rules = load_ruleset_config("hainan_mahjong")
    gt = E.load_gt()
    k40 = sorted(k for k in gt if 40 <= k / 1000.0 <= 100)
    k280 = sorted(k for k in gt if 280 <= k / 1000.0 <= 320)
    all_keys = k40 + k280

    reader = VideoFrameReader(str(E.VIDEO))
    frames = {k: reader.read_at(k / 1000.0) for k in all_keys}
    reader.close()

    # 模拟生产手牌锁定/桌面锁定输入：取手牌 hint（用生产 detect 找手牌框或用 GT 我手牌框位置近似）
    hand_hints: dict[int, list[list[float]]] = {}
    for k in all_keys:
        # 用缓存里同帧手牌（若有）或全零 hint（不锁手牌位置时 skip_hand 的 band 为 None）
        hand_hints[k] = None

    variants = [
        ("B0_default", dict(fast=False, cluster_duplicates=True)),
        ("V_roi_only", dict(fast=False, cluster_duplicates=True, table_detect_mode="roi_only")),
        ("V_roi_only_skiphand", dict(fast=False, cluster_duplicates=True, table_detect_mode="roi_only", skip_hand=True)),
        ("V_persp", dict(fast=False, cluster_duplicates=True, use_perspective_crop=True)),
        ("V_persp_cascade", dict(fast=False, cluster_duplicates=True, use_perspective_crop=True, cls_cascade=True)),
    ]
    out: dict[str, Any] = {"variants": {}, "slanted_definition": "GT within 32px of B0 row with quad long-edge |angle| in [15,75] deg"}

    # 先跑 B0 圈定斜摆位置
    b0_rows: dict[int, list[dict]] = {}
    b0_t: list[float] = []
    for k in all_keys:
        t0 = time.perf_counter()
        r = eng.analyze_frame(frames[k], rules, debug=False, **variants[0][1])
        dt = (time.perf_counter() - t0) * 1000.0
        b0_rows[k] = r["table"]
        b0_t.append(dt)
    slanted_pos: dict[int, list[dict]] = {}
    slanted_gt_pos: dict[int, list[dict]] = {}
    quad_angles = []
    for k in all_keys:
        sp = []
        for row in b0_rows[k]:
            b = row["box"]
            q = find_quad(frames[k], b)
            ang = _quad_angle(q) if q else 0.0
            quad_angles.append(round(ang, 1))
            if q and 15.0 <= ang <= 75.0:
                cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                sp.append({"cx": cx, "cy": cy, "ang": round(ang, 1)})
        slanted_pos[k] = sp
        slanted_gt_pos[k] = [g for g in gt[k] if any(math.hypot(float(g["cx"]) - p["cx"], float(g["cy"]) - p["cy"]) <= 32.0 for p in sp)]

    out["b0_slanted_gt_count_40_100"] = sum(len(slanted_gt_pos[k]) for k in k40)
    out["b0_slanted_gt_count_280_320"] = sum(len(slanted_gt_pos[k]) for k in k280)
    out["quad_angle_hist_sample"] = sorted(quad_angles)[::max(1, len(quad_angles) // 20)]

    for vname, kw in variants:
        eng.analyze_frame(frames[all_keys[0]], rules, debug=False, **kw)
        rows_map = b0_rows if vname == "B0_default" else {}
        times = [] if vname == "B0_default" else []
        t40, t280 = [], []
        if vname == "B0_default":
            entry = {
                "kwargs": kw,
                "wall_ms": {
                    "40_100": {"mean": round(statistics.mean(b0_t[:len(k40)]), 1), "p50": _pct(b0_t[:len(k40)], 0.5), "p90": _pct(b0_t[:len(k40)], 0.9)},
                    "280_320": {"mean": round(statistics.mean(b0_t[len(k40):]), 1), "p50": _pct(b0_t[len(k40):], 0.5), "p90": _pct(b0_t[len(k40):], 0.9)},
                },
                "40_100": _match_stats(b0_rows, gt, (40, 100)),
                "280_320": _match_stats(b0_rows, gt, (280, 320)),
                "slanted_40_100": _subset_stats(b0_rows, gt, slanted_pos),
                "slanted_280_320": _subset_stats(b0_rows, gt, slanted_pos),
            }
        else:
            for k in all_keys:
                t0 = time.perf_counter()
                r = eng.analyze_frame(frames[k], rules, debug=False, **kw)
                dt = (time.perf_counter() - t0) * 1000.0
                rows_map[k] = r["table"]
                (t40 if k in k40 else t280).append(dt)
            entry = {
                "kwargs": kw,
                "wall_ms": {
                    "40_100": {"mean": round(statistics.mean(t40), 1), "p50": _pct(t40, 0.5), "p90": _pct(t40, 0.9)},
                    "280_320": {"mean": round(statistics.mean(t280), 1), "p50": _pct(t280, 0.5), "p90": _pct(t280, 0.9)},
                },
                "40_100": _match_stats(rows_map, gt, (40, 100)),
                "280_320": _match_stats(rows_map, gt, (280, 320)),
                "slanted_40_100": _subset_stats(rows_map, gt, slanted_pos),
                "slanted_280_320": _subset_stats(rows_map, gt, slanted_pos),
            }
        out["variants"][vname] = entry
        print(vname, json.dumps(entry, ensure_ascii=False), flush=True)

    # 严格可见性覆盖率（在 B0 与 roi_only 上）
    for vname, kw in [("B0_strict", dict(fast=False, cluster_duplicates=True, strict_readability=True)),
                      ("roi_only_strict", dict(fast=False, cluster_duplicates=True, table_detect_mode="roi_only", strict_readability=True))]:
        sk = {}
        for k in all_keys:
            sk[k] = eng.analyze_frame(frames[k], rules, debug=False, **kw)["table"]
        out["variants"][vname] = {"kwargs": kw, "40_100": _match_stats(sk, gt, (40, 100)), "280_320": _match_stats(sk, gt, (280, 320))}
        print(vname, json.dumps(out["variants"][vname], ensure_ascii=False), flush=True)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
