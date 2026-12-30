# -*- coding: utf-8 -*-
"""RT 第 1340 轮阶段①：小目标高分辨率检测——纯离线四臂检测基准（不经过追踪层）。

背景：检测 ONNX 输入固定 640×640；生产 wide_once 的宽 ROI ≈1920×686，35×20px 的牌
letterbox 进 640 画布只剩 ~12×7px → 纯检测漏检（blink 归因 84% pure_miss）。

四臂（同一批 GT 快照帧、同一 45px 一对一贪心匹配、同一 DETECT_CONF）：
  A wide640  ：现行 wide_once 宽 ROI 一次 _detect（生产同款调用面）；
  B slice2x2 ：宽 ROI 2×2 重叠切片（各 ~0.55W×0.55H，重叠 18%），切片框合并去重（同类中心距 ≤40px NMS）；
  C slice3x2 ：宽 ROI 3×2 切片（各 ~0.37W×0.55H，更高有效分辨率，6 次/帧）；
  D central  ：现行中央 ROI（TABLE_ROI，无 hand_band 裁剪的参考臂）。

门禁（判定进阶段②）：B/C 的 Recall45 − A ≥ +5pp 且 ms/帧 ≤ 2×A。
产出：outputs/handoff_1340/RT/det_slice_ab.json
纪律：离线只读；CPU ms/帧只计 _detect 调用；禁 git 写；不读 cache_dyn_280_320.pkl。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))

import cv2  # noqa: E402

HERE = ROOT / "outputs" / "handoff_1340" / "RT"
VIDEO = ROOT / "data" / "uploads" / "麻将素材1.mp4"
MATCH_PX = 45.0
NMS_DIST_PX = 40.0
SEG = (60.0, 100.0)
MAX_FRAMES = 40          # 任务口径 30–50 帧
SLICE_OVERLAP = 0.18

os.environ.setdefault("MAHJONG_ORT_EP", "auto")


def center(box) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


def make_slices(roi, cols: int, rows: int, overlap: float = SLICE_OVERLAP):
    """把 roi 等分为 cols×rows 个重叠切片（重叠相对切片尺寸）。返回原图坐标 [(x1,y1,x2,y2)]。"""
    x1, y1, x2, y2 = roi
    W, H = float(x2 - x1), float(y2 - y1)
    sw = W / (cols - (cols - 1) * overlap)
    sh = H / (rows - (rows - 1) * overlap)
    xs = [x1 + i * sw * (1.0 - overlap) for i in range(cols)]
    ys = [y1 + i * sh * (1.0 - overlap) for i in range(rows)]
    out = []
    for sy in ys:
        for sx in xs:
            a, b = int(round(sx)), int(round(sy))
            out.append((a, b, min(int(x2), a + int(round(sw))), min(int(y2), b + int(round(sh)))))
    return out


def merge_dets(all_dets: list[dict], dist_px: float = NMS_DIST_PX) -> list[dict]:
    """跨切片合并去重：同类牌名、中心距 ≤ dist_px 视为重复，保留高置信。"""
    dets = sorted(all_dets, key=lambda d: -float(d.get("conf") or 0.0))
    kept: list[dict] = []
    for d in dets:
        cx, cy = center(d["box"])
        dup = False
        for k in kept:
            kx, ky = center(k["box"])
            if k.get("tile") == d.get("tile") and math.hypot(cx - kx, cy - ky) <= dist_px:
                dup = True
                break
        if not dup:
            kept.append(d)
    return kept


def pair_stats(rows: list[dict], grows: list[dict]) -> tuple[int, int, int]:
    """45px 一对一贪心匹配（生产同款口径）：返回 (matched, correct, fp)。"""
    used: set[int] = set()
    matched = correct = 0
    for g in grows:
        gx, gy = float(g["cx"]), float(g["cy"])
        bj, bd = None, MATCH_PX
        for j, r in enumerate(rows):
            if j in used or len(r.get("box") or []) < 4:
                continue
            cx, cy = center(r["box"])
            d = math.hypot(cx - gx, cy - gy)
            if d <= bd:
                bj, bd = j, d
        if bj is not None:
            used.add(bj)
            matched += 1
            if str(rows[bj].get("tile") or "") == str(g.get("tile") or ""):
                correct += 1
    return matched, correct, len(rows) - matched


def load_gt_times() -> dict[float, list[dict]]:
    from dead_ledger_eval_lib import gt_snapshots
    gt = gt_snapshots()
    return {t: gt[t] for t in sorted(gt) if SEG[0] - 0.45 <= t <= SEG[1] + 0.45}


def grab_frames(gt_times: list[float]) -> dict[float, "object"]:
    """按 GT 时刻逐个 seek 抓帧并缓存（解码一次，全臂共用）。"""
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames: dict[float, object] = {}
    for t in gt_times[:MAX_FRAMES]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, img = cap.read()
        if ok:
            frames[float(t)] = img
    cap.release()
    return frames


def main() -> None:
    from mahjong.glasses import load_ruleset_config
    from mahjong.vision_features import _table_roi_box, _wide_table_roi_box
    from mahjong.vision_auto import get_vision_engine, DETECT_CONF
    from dead_ledger_eval_lib import gt_snapshots

    HERE.mkdir(parents=True, exist_ok=True)
    gt_all = load_gt_times()
    times = sorted(gt_all)[:MAX_FRAMES]
    print(f"GT snapshots in [{SEG[0]},{SEG[1]}]: {len(gt_all)}, using {len(times)}", flush=True)

    eng = get_vision_engine()
    assert eng.warmup(), eng.load_error
    # 与生产预设同款后端（OpenVINO CPU / onnxruntime CPU），保证 ms/帧口径贴近生产
    try:
        from mahjong.river_live_preset import maybe_install_cpu_speedup
        info = maybe_install_cpu_speedup(eng, enabled=True)
        print("cpu_speedup:", info, flush=True)
    except Exception as exc:  # noqa: BLE001
        print("cpu_speedup skipped:", exc, flush=True)

    rules = load_ruleset_config("hainan_mahjong")
    frames = grab_frames(times)
    print(f"frames cached: {len(frames)}", flush=True)

    h, w = 1080, 1920
    wroi = _wide_table_roi_box(w, h, None)
    croi = _table_roi_box(w, h, None)
    assert wroi is not None and croi is not None
    arms_geom = {
        "A_wide640": {"type": "single", "roi": list(wroi)},
        "B_slice2x2": {"type": "sliced", "cols": 2, "rows": 2, "roi": list(wroi),
                        "slices": [list(s) for s in make_slices(wroi, 2, 2)]},
        "C_slice3x2": {"type": "sliced", "cols": 3, "rows": 2, "roi": list(wroi),
                        "slices": [list(s) for s in make_slices(wroi, 3, 2)]},
        "D_central": {"type": "single", "roi": list(croi)},
    }
    print("wide ROI:", wroi, "central ROI:", croi, flush=True)

    per_arm: dict[str, dict] = {}
    for arm, geom in arms_geom.items():
        tot = {"gt": 0, "matched": 0, "correct": 0, "fp": 0, "pred": 0}
        ms_all: list[float] = []
        per_frame: dict[str, dict] = {}
        for t in times:
            img = frames.get(t)
            if img is None:
                continue
            grows = gt_all[t]
            dets: list[dict] = []
            t_ms0 = time.perf_counter()
            if geom["type"] == "single":
                rx1, ry1, rx2, ry2 = geom["roi"]
                with eng._lock:
                    ds = eng._detect(img[ry1:ry2, rx1:rx2])
                for d in ds:
                    b = d["box"]
                    dets.append({"tile": d["tile"], "conf": float(d["conf"]),
                                 "box": [b[0] + rx1, b[1] + ry1, b[2] + rx1, b[3] + ry1]})
            else:
                for sx1, sy1, sx2, sy2 in geom["slices"]:
                    with eng._lock:
                        ds = eng._detect(img[sy1:sy2, sx1:sx2])
                    for d in ds:
                        b = d["box"]
                        dets.append({"tile": d["tile"], "conf": float(d["conf"]),
                                     "box": [b[0] + sx1, b[1] + sy1, b[2] + sx1, b[3] + sy1],
                                     "_slice": True})
                dets = merge_dets(dets)
            ms = (time.perf_counter() - t_ms0) * 1000.0
            ms_all.append(ms)
            m, c, fp = pair_stats(dets, grows)
            tot["gt"] += len(grows)
            tot["matched"] += m
            tot["correct"] += c
            tot["fp"] += fp
            tot["pred"] += len(dets)
            per_frame[str(t)] = {"gt": len(grows), "pred": len(dets), "matched": m,
                                 "correct": c, "ms": round(ms, 1)}
        rec = tot["matched"] / max(1, tot["gt"])
        prec = tot["correct"] / max(1, tot["pred"])
        top1 = tot["correct"] / max(1, tot["matched"])
        ms_mean = sum(ms_all) / max(1, len(ms_all))
        per_arm[arm] = {
            "geometry": geom,
            "totals": tot,
            "recall45": round(rec, 4),
            "precision45": round(prec, 4),
            "pair_top1": round(top1, 4),
            "ms_per_frame_mean": round(ms_mean, 1),
            "ms_per_frame_max": round(max(ms_all), 1) if ms_all else None,
            "detect_conf": float(DETECT_CONF),
            "per_frame": per_frame,
        }
        print(f"{arm}: R45={rec:.4f} P45={prec:.4f} top1={top1:.4f} "
              f"ms/frame={ms_mean:.1f} pred={tot['pred']}", flush=True)

    # 门禁：B/C 对 A 的 Recall 增量与耗时倍数
    base = per_arm["A_wide640"]
    gate = {}
    for cand in ("B_slice2x2", "C_slice3x2"):
        d_r = per_arm[cand]["recall45"] - base["recall45"]
        ratio = per_arm[cand]["ms_per_frame_mean"] / max(0.1, base["ms_per_frame_mean"])
        gate[cand] = {
            "d_recall_pp": round(d_r * 100, 2),
            "ms_ratio_vs_A": round(ratio, 3),
            "pass": bool(d_r > 0.05 and ratio <= 2.0),
        }
    chosen = next((k for k in ("B_slice2x2", "C_slice3x2") if gate[k]["pass"]), None)

    out = {
        "tag": "RT_1340_det_slice_ab",
        "seg": list(SEG), "video": str(VIDEO), "match_px": MATCH_PX,
        "nms_dist_px": NMS_DIST_PX, "slice_overlap": SLICE_OVERLAP,
        "n_frames": len(frames), "max_frames": MAX_FRAMES,
        "gt_rows_total": sum(len(gt_all[t]) for t in times),
        "arms": per_arm,
        "gate": gate, "chosen": chosen,
    }
    (HERE / "det_slice_ab.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("=== GATE ===", json.dumps(gate, ensure_ascii=False), "chosen:", chosen, flush=True)


if __name__ == "__main__":
    main()
