# -*- coding: utf-8 -*-
"""B6 第 1 步（场景库）+ 第 3 步（配准配对评测）。

场景库含：
  - 真实大晃动片段（扫描主素材中央牌堆牌数/米白占比/位移轨迹得到，纯几何特征，不用牌名）；
  - 合成视线偏移片段（对连续注视帧的「回来后」画面施加随机仿射：偏移/缩放/旋转，
    模拟视线离开再回来视角没对回原位；random seed 固定可复现）。

评测：以离开前最后一帧 analyze_frame 的 table 框为 old_boxes，回来后帧 table 框为 new_boxes，
跑 estimate_realign_matrix，统计 ok 比例、warp 后一对一配对率（牌名一致/不一致分开）与
误并新牌率；对照「不配准直接按原位置匹配」。所有数字实际跑出。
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

import cv2
import numpy as np

from eval_dynamic_ab import VIDEO, MATCH_PX
from mahjong.glasses import load_ruleset_config
from mahjong.realign_matrix import estimate_realign_matrix, warp_box, warp_points
from mahjong.vision_auto import get_vision_engine, _table_roi_box
from mahjong.video import VideoFrameReader

SCENARIOS_JSON = LIVE / "model_b6_gaze_scenarios.json"
EVAL_JSON = LIVE / "model_b6_realign_eval.json"
SEED = 20261224
W, H = 1920.0, 1080.0


def _sim_matrix(dx_ratio, dy_ratio, scale, deg, cx=W / 2, cy=H / 2):
    """绕画面中心做 平移(屏宽比例) + 缩放 + 旋转 的 2x3 仿射矩阵（原坐标 -> 合成回来坐标）。"""
    rad = math.radians(deg)
    a = scale * math.cos(rad)
    b = scale * math.sin(rad)
    tx = dx_ratio * W + cx - (a * cx - b * cy)
    ty = dy_ratio * H + cy - (b * cx + a * cy)
    return np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)


def _warp_img(frame, M):
    return cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def _boxes_of(res):
    return [{"box": [float(v) for v in r["box"]], "tile": str(r.get("tile") or "")}
            for r in (res.get("table") or []) if r.get("box") and len(r["box"]) >= 4]


def _center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def _greedy_match(old_boxes, new_boxes, thresh=MATCH_PX):
    """按 45px 一对一贪心匹配 old->new，返回 {old_idx: new_idx}。"""
    old_c = [_center(b["box"]) for b in old_boxes]
    new_c = [_center(b["box"]) for b in new_boxes]
    cand = []
    for i, (ox, oy) in enumerate(old_c):
        for j, (nx, ny) in enumerate(new_c):
            d = math.hypot(ox - nx, oy - ny)
            if d <= thresh:
                cand.append((d, i, j))
    cand.sort()
    used_o, used_n, match = set(), set(), {}
    for d, i, j in cand:
        if i in used_o or j in used_n:
            continue
        used_o.add(i); used_n.add(j); match[i] = j
    return match


def _matrix_error_tiles(est, truth_M, tile_w=113.0):
    """估计矩阵（3x3）与真值 2x3 矩阵在画面中心处的映射误差（张牌宽）+ 缩放/旋转误差。"""
    if est is None or truth_M is None:
        return None
    a, b, tx = float(est[0][0]), float(est[0][1]), float(est[0][2])
    c, d, ty = float(est[1][0]), float(est[1][1]), float(est[1][2])
    cx, cy = W / 2, H / 2
    ex, ey = a * cx + b * cy + tx, c * cx + d * cy + ty
    M = np.asarray(truth_M, dtype=np.float64)
    txp, typ = (M @ np.array([cx, cy, 1.0]))
    pos_err = math.hypot(ex - txp, ey - typ) / tile_w
    s_est, s_true = math.hypot(a, b), math.hypot(M[0, 0], M[1, 0])
    rot_err = abs(math.degrees(math.atan2(b, a) - math.atan2(M[1, 0], M[0, 0])))
    return {"center_err_tiles": round(pos_err, 4),
            "scale_err": round(abs(s_est - s_true), 4),
            "rot_err_deg": round(rot_err, 3)}


def _eval_pair(old_boxes, new_boxes, *, old_is_truth_new, truth_M=None):
    """跑配准 + 对照，返回位置配对率/牌名一致率/误并新牌率。

    old_is_truth_new: dict {new_idx: bool} 标记 new_boxes 中哪些是「离开后新出现的牌」（真值）。
    truth_M: 合成场景已知的真值仿射 2x3（仅用于测矩阵恢复精度，不参与配准）。
    """
    old_geom = [b["box"] for b in old_boxes]
    new_geom = [b["box"] for b in new_boxes]
    r = estimate_realign_matrix(old_geom, new_geom)
    # 对照：不配准，直接原位置匹配
    base_match = _greedy_match(old_boxes, new_boxes)
    base_n = len(base_match)
    base_tile_ok = sum(1 for i, j in base_match.items() if old_boxes[i]["tile"] == new_boxes[j]["tile"])
    base_new_false = sum(1 for i, j in base_match.items() if old_is_truth_new.get(j, False))

    warped = [{"box": warp_box(b["box"], r["matrix"]), "tile": b["tile"]} for b in old_boxes] if r["ok"] else None
    if warped is not None:
        w_match = _greedy_match(warped, new_boxes)
        w_n = len(w_match)
        w_tile_ok = sum(1 for i, j in w_match.items() if warped[i]["tile"] == new_boxes[j]["tile"])
        w_new_false = sum(1 for i, j in w_match.items() if old_is_truth_new.get(j, False))
    else:
        w_match, w_n, w_tile_ok, w_new_false = {}, 0, 0, 0
    # 理论配对上限：用真值 M warp old（合成场景），纯几何无估计误差
    ceiling = None
    if truth_M is not None:
        oracle = [{"box": warp_box(b["box"], truth_M), "tile": b["tile"]} for b in old_boxes]
        o_match = _greedy_match(oracle, new_boxes)
        ceiling = {"pairs": len(o_match),
                   "tile_same": sum(1 for i, j in o_match.items() if oracle[i]["tile"] == new_boxes[j]["tile"]),
                   "false_merge": sum(1 for i, j in o_match.items() if old_is_truth_new.get(j, False))}
    n_new = sum(1 for v in old_is_truth_new.values() if v)
    denom = max(1, min(len(old_boxes), len(new_boxes)))
    return {
        "ok": r["ok"], "n_inliers": r["n_inliers"], "inlier_ratio": r["inlier_ratio"],
        "mean_resid_tiles": r["mean_resid_tiles"],
        "matrix_err": _matrix_error_tiles(r["matrix"] if r["ok"] else None, truth_M),
        "oracle": ceiling,
        "n_old": len(old_boxes), "n_new": len(new_boxes), "n_new_tiles": n_new,
        "warp_pairs": w_n, "warp_pair_rate": round(w_n / denom, 4),
        "warp_tile_same": w_tile_ok, "warp_tile_diff": w_n - w_tile_ok,
        "warp_false_merge": w_new_false, "warp_false_merge_rate": round(w_new_false / max(1, n_new), 4),
        "base_pairs": base_n, "base_pair_rate": round(base_n / denom, 4),
        "base_tile_same": base_tile_ok, "base_false_merge": base_new_false,
        "base_false_merge_rate": round(base_new_false / max(1, n_new), 4),
    }


def main():
    rng = np.random.default_rng(SEED)
    scan = json.loads((LIVE / "model_b6_tmp" / "scan_gaze.json").read_text(encoding="utf-8"))
    eng = get_vision_engine(); assert eng.warmup(), eng.load_error
    rules = load_ruleset_config("hainan_mahjong")
    reader = VideoFrameReader(str(VIDEO))
    c40 = pickle.loads((LIVE / "cache_dyn_40_100_s3.pkl").read_bytes())
    c280 = pickle.loads((LIVE / "cache_dyn_280_320.pkl").read_bytes())

    def cache_frame(t):
        items = c40 if t < 150 else c280
        return min(items, key=lambda s: abs(float(s["t"]) - t))

    # ---------- 第 1 步：场景库 ----------
    # 真实大晃动段（牌数骤降 + 累计平移 > 0.35 屏宽 / 米白占比掉到基线 25% 以下）
    real_segments = [
        {"id": "R1", "t_away_start": 231.2, "t_back_start": 239.7, "t_end": 245.7,
         "evidence": "n_tiles 55->2, 232.23s shift=0.81 屏宽, 236.74s cream=0.131(基线0.304的43%), 239.24s shift=0.49",
         "note": "伴随收牌/换局，离开前后牌堆不对应，配准仅记录不作为配对成功样本"},
        {"id": "R2", "t_away_start": 391.9, "t_back_start": 396.9, "t_end": 400.0,
         "evidence": "n_tiles 83->2, 393.89s shift=0.72 屏宽, 394.89s shift=0.33, cream 0.41->0.81(看向非牌桌区)",
         "note": "伴随收牌/换局，离开前后牌堆不对应"},
    ]

    # 合成视线偏移段：从连续注视且牌数>=10 的时刻采样
    base_times = [69.1, 74.2, 84.4, 91.0, 96.1, 98.5, 298.0, 312.4]
    synth_segments = []
    for k, t_pre in enumerate(base_times):
        dx = float(rng.choice([-1, 1]) * rng.uniform(0.15, 0.42))
        dy = float(rng.choice([-1, 1]) * rng.uniform(0.05, 0.22))
        scale = float(rng.uniform(0.85, 1.15))
        deg = float(rng.uniform(-8.0, 8.0))
        gap = float(rng.uniform(2.0, 5.0))
        synth_segments.append({
            "id": f"S{k+1}", "t_pre": round(t_pre, 2),
            "t_away_start": round(t_pre + 0.1, 2), "t_back_start": round(t_pre + gap, 2),
            "t_end": round(t_pre + gap + 3.0, 2),
            "away_mode": "shift_zoom" if k % 2 == 0 else "crop_other",
            "back_transform": {"dx_ratio": round(dx, 4), "dy_ratio": round(dy, 4),
                               "scale": round(scale, 4), "deg": round(deg, 3)},
        })
    scenarios = {"seed": SEED, "video": str(VIDEO), "scan_step_s": 0.5,
                 "cream_baseline": 0.3044, "real": real_segments, "synthetic": synth_segments}
    SCENARIOS_JSON.write_text(json.dumps(scenarios, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 第 3 步：配准配对评测 ----------
    results = []
    try:
        # 真实大晃动段：直接取离开前/回来后真实帧；因牌堆已换，真值新牌=回来后全部框（无旧轨迹延续）
        for seg in real_segments:
            fr_pre = reader.read_at(seg["t_away_start"] - 0.3)
            pre = _boxes_of(eng.analyze_frame(fr_pre, rules, fast=False))
            ok_cnt = 0; agg = []
            for t in [seg["t_back_start"] + 0.3, seg["t_back_start"] + 1.5, seg["t_back_start"] + 3.0]:
                fr = reader.read_at(t)
                new = _boxes_of(eng.analyze_frame(fr, rules, fast=False))
                if len(pre) < 4 or len(new) < 4:
                    continue
                truth_new = {j: True for j in range(len(new))}
                m = _eval_pair(pre, new, old_is_truth_new=truth_new)
                # 真实换局段：任何配上的都算「误并」（旧牌已不在）
                m["real_scene"] = True
                ok_cnt += int(m["ok"])
                agg.append({"t": round(t, 2), **m})
                print(f"[{seg['id']}] t={t:.1f} ok={m['ok']} warp_pairs={m['warp_pairs']} false_merge={m['warp_false_merge']}/{m['n_new']}", flush=True)
            results.append({"id": seg["id"], "kind": "real", "ok_rate": round(ok_cnt / max(1, len(agg)), 4),
                            "frames": agg})
            print(f"  REAL {seg['id']} ok_rate={results[-1]['ok_rate']}", flush=True)

        # 合成视线偏移段：离开前=真实帧 old；回来后=真实帧施加合成仿射（模拟视角未对回）
        for seg in synth_segments:
            bt = seg["back_transform"]
            M = _sim_matrix(bt["dx_ratio"], bt["dy_ratio"], bt["scale"], bt["deg"])
            fr_pre = reader.read_at(seg["t_pre"])
            pre = _boxes_of(eng.analyze_frame(fr_pre, rules, fast=False))
            ok_cnt = 0; agg = []
            if len(pre) < 4:
                results.append({"id": seg["id"], "kind": "synthetic", "ok_rate": 0.0,
                                "back_transform": bt, "frames": [], "note": "离开前框数<4"})
                continue
            for dt in (0.0, 0.6, 1.2):
                t_post = min(seg["t_end"], seg["t_back_start"] + dt)
                fr_post = reader.read_at(t_post)
                # 未变换的回来后真实框（用于确定「哪些是离开后新出现的牌」真值）
                new_raw = _boxes_of(eng.analyze_frame(fr_post, rules, fast=False))
                # 真值：new_raw 中 45px 内匹配到 pre 的是旧轨迹延续，其余是「新牌」
                pre_match = _greedy_match(pre, new_raw)
                truth_new = {j: (j not in set(pre_match.values())) for j in range(len(new_raw))}
                # 对回来后画面施加合成视角变换，再跑 analyze_frame 得到 new_boxes
                fr_warp = _warp_img(fr_post, M)
                new = _boxes_of(eng.analyze_frame(fr_warp, rules, fast=False))
                # 把 new 中心逆变换回原坐标，重新判定真值新牌（与变换前一致）
                Minv = cv2.invertAffineTransform(M)
                new_back = []
                for b in new:
                    cx, cy = _center(b["box"])
                    bx, by = warp_points([[cx, cy]], Minv)[0]
                    new_back.append({"box": [bx - 50, by - 25, bx + 50, by + 25], "tile": b["tile"]})
                pre_match2 = _greedy_match(pre, new_back)
                truth_new2 = {j: (j not in set(pre_match2.values())) for j in range(len(new))}
                m = _eval_pair(pre, new, old_is_truth_new=truth_new2, truth_M=M)
                m["real_scene"] = False
                m["t_post"] = round(t_post, 2)
                ok_cnt += int(m["ok"])
                agg.append(m)
                print(f"[{seg['id']}] t={t_post:.1f} ok={m['ok']} inl={m['n_inliers']} warp={m['warp_pair_rate']}({m['warp_tile_same']}/{m['warp_tile_diff']}) base={m['base_pair_rate']} fmerge={m['warp_false_merge_rate']}", flush=True)
            results.append({"id": seg["id"], "kind": "synthetic", "ok_rate": round(ok_cnt / max(1, len(agg)), 4),
                            "back_transform": bt, "frames": agg})
            print(f"  SYNTH {seg['id']} ok_rate={results[-1]['ok_rate']}", flush=True)
    finally:
        reader.close()

    # ---------- 汇总 ----------
    def summarize(subset):
        frames = [f for r in subset for f in r["frames"] if f["n_old"] >= 4 and f["n_new"] >= 4]
        n = len(frames)
        if not n:
            return {}
        return {
            "scenes": len(subset), "frames": n,
            "ok_rate": round(sum(int(f["ok"]) for f in frames) / n, 4),
            "warp_pair_rate": round(sum(f["warp_pairs"] for f in frames) / max(1, sum(min(f["n_old"], f["n_new"]) for f in frames)), 4),
            "base_pair_rate": round(sum(f["base_pairs"] for f in frames) / max(1, sum(min(f["n_old"], f["n_new"]) for f in frames)), 4),
            "warp_tile_same": sum(f["warp_tile_same"] for f in frames),
            "warp_tile_diff": sum(f["warp_tile_diff"] for f in frames),
            "warp_false_merge": sum(f["warp_false_merge"] for f in frames),
            "base_false_merge": sum(f["base_false_merge"] for f in frames),
            "n_new_tiles": sum(f["n_new_tiles"] for f in frames),
            "oracle_pairs": sum((f.get("oracle") or {}).get("pairs", 0) for f in frames),
            "oracle_tile_same": sum((f.get("oracle") or {}).get("tile_same", 0) for f in frames),
            "matrix_center_err_tiles": round(sum((f.get("matrix_err") or {}).get("center_err_tiles", 0) for f in frames) / max(1, sum(1 for f in frames if f.get("matrix_err"))), 4),
        }
    real = [r for r in results if r["kind"] == "real"]
    synth = [r for r in results if r["kind"] == "synthetic"]
    out = {
        "seed": SEED, "scenarios": {"real": real_segments, "synthetic": synth_segments},
        "summary": {"real": summarize(real), "synthetic": summarize(synth), "all": summarize(results)},
        "details": results,
    }
    EVAL_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== SUMMARY ===", flush=True)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2), flush=True)
    print("wrote", EVAL_JSON, flush=True)


if __name__ == "__main__":
    main()
