"""PERC_arch 移动前后等价性探针（只读，不改项目代码/模型）。

用法：
    .venv/Scripts/python.exe -X utf8 outputs/handoff_1226/PERC_arch/equivalence_probe.py <out.json>
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from mahjong import vision_auto as va
from mahjong.glasses import load_ruleset_config
from mahjong.live_server import _compute_fast


def _round_obj(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {str(k): _round_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_obj(v) for v in obj]
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    return repr(obj)


def _synth_frame() -> np.ndarray:
    rng = np.random.default_rng(20261226)
    img = np.full((720, 1280, 3), (94, 88, 82), dtype=np.uint8)
    # 米白牌面
    img[120:260, 200:400] = (232, 236, 240)
    img[140:240, 225:375] = (242, 244, 246)
    # 绿牌背
    img[300:440, 500:720] = (40, 165, 55)
    # 暗区
    img[480:620, 850:1050] = (30, 30, 35)
    noise = rng.integers(0, 12, size=img.shape, dtype=np.uint8)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def main(out_path: str) -> None:
    rng = np.random.default_rng(7)
    frame = _synth_frame()
    boxes = [
        [200.0, 120.0, 400.0, 260.0],
        [500.0, 300.0, 720.0, 440.0],
        [850.0, 480.0, 1050.0, 620.0],
        [210.0, 130.0, 390.0, 250.0],
        [620.0, 310.0, 840.0, 450.0],
    ]
    rows = [
        {"box": boxes[0], "tile": "5万", "conf": 0.92, "face_score": 0.61, "quality": 0.8},
        {"box": boxes[3], "tile": "5万", "conf": 0.71, "face_score": 0.58, "quality": 0.7},
        {"box": boxes[1], "tile": "东风", "conf": 0.83, "face_score": 0.12, "quality": 0.4},
        {"box": boxes[2], "tile": "?", "conf": 0.35, "face_score": 0.05, "quality": 0.2},
        {"box": boxes[4], "tile": "白板", "conf": 0.66, "face_score": 0.42, "quality": 0.6},
    ]

    out = {"providers": va._ort_providers()}
    out["consts"] = _round_obj({
        k: getattr(va, k) for k in (
            "CLS_INPUT_SIZE", "QUALITY_SHARP_MIN", "QUALITY_BRIGHT_MIN",
            "QUALITY_BRIGHT_MAX", "TABLE_FACE_MIN", "TABLE_ROI",
        )
    })
    out["pure"] = {}
    for i, b in enumerate(boxes):
        crop = va._crop_region(frame, b)
        out["pure"][f"crop_{i}"] = None if crop is None else {
            "shape": list(crop.shape), "sum": float(crop.astype(np.int64).sum()),
        }
        out["pure"][f"to_cls_tensor_letter_{i}"] = _round_obj(va._to_cls_tensor(crop, "letter").tolist()) if crop is not None else None
        out["pure"][f"to_cls_tensor_stretch_{i}"] = _round_obj(va._to_cls_tensor(crop, "stretch").tolist()) if crop is not None else None
        out["pure"][f"crop_quality_{i}"] = _round_obj(va._crop_quality(frame, b))
        out["pure"][f"tile_face_fraction_{i}"] = _round_obj(va.tile_face_fraction(frame, b))
        out["pure"][f"looks_like_tile_face_{i}"] = va._looks_like_tile_face(frame, b)
        out["pure"][f"looks_like_tile_back_{i}"] = va._looks_like_tile_back(frame, b)
        vis = va.classify_visibility(frame, rows[i])
        out["pure"][f"classify_visibility_{i}"] = _round_obj(vis)
        vis2 = va.classify_visibility(frame, {"box": b}, median_w=200.0)
        out["pure"][f"classify_visibility_default_{i}"] = _round_obj(vis2)
    out["pure"]["iou_pairs"] = _round_obj([[va._iou(a, b) for b in boxes] for a in boxes])
    out["pure"]["same_tile_pairs"] = _round_obj([[va._same_tile(a, b) for b in boxes] for a in boxes])
    out["pure"]["nms"] = _round_obj(va._nms_rows(rows, 0.45))
    out["pure"]["dedupe_default"] = _round_obj(va._dedupe_rows(rows))
    out["pure"]["dedupe_prod"] = _round_obj(va._dedupe_rows(rows, geometric=False, iou_thr=0.45))
    out["pure"]["box_in_known"] = _round_obj([va._box_in_known(b, boxes[:2]) for b in boxes])
    out["pure"]["hand_band"] = _round_obj(va._hand_band(rows[:3]))
    band = va._hand_band(rows[:3])
    out["pure"]["in_hand_band"] = _round_obj([va._in_hand_band(b, band) for b in boxes])
    out["pure"]["hand_band_overlap"] = _round_obj([va._hand_band_overlap(b, rows[:3]) for b in boxes])
    out["pure"]["table_roi_box"] = _round_obj([
        va._table_roi_box(1920, 1080, band),
        va._table_roi_box(640, 360, None),
        va._table_roi_box(100, 100, None),
    ])
    out["pure"]["wide_table_roi_box"] = _round_obj([
        va._wide_table_roi_box(1920, 1080, band),
        va._wide_table_roi_box(640, 360, None),
    ])
    out["compute_fast"] = _round_obj([
        _compute_fast(c, lts, lb, rt, afl, bf)
        for c in (0, 1, 3)
        for lts in (None, 41.0, 42.9)
        for lb in (None, 41, 42)
        for rt in (41.0, 43.0, 43.15, 43.3)
        for afl in (1.1, 1.8)
        for bf in (False, True)
    ])

    # 同一批缓存的检测行，过纯函数与真实帧像素
    cache = pickle.loads((ROOT / "outputs/pkg_live/cache_dyn_40_100_v5.pkl").read_bytes())
    cache_sig = []
    for item in cache[:12]:
        t = item["t"]
        crows = item["rows"]
        cache_sig.append({
            "t": t,
            "n_rows": len(crows),
            "dedupe_prod": _round_obj(va._dedupe_rows(crows, geometric=False, iou_thr=0.45)),
            "nms": _round_obj(va._nms_rows(crows, 0.45)),
        })
    out["cache_pure"] = cache_sig

    # analyze_frame 调用链：同一批真实帧，比较 table 行
    rules = load_ruleset_config("hainan_mahjong")
    engine = va.get_vision_engine()
    frame_files = [
        "outputs/eval_bench/frames/f0001_0000000ms_normal.jpg",
        "outputs/eval_bench/frames/f0002_0000500ms_normal.jpg",
        "outputs/eval_bench/frames/f0004_0001028ms_meld.jpg",
    ]
    af = []
    for rel in frame_files:
        img = cv2.imread(str(ROOT / rel))
        for fast in (False, True):
            res = engine.analyze_frame(img, rules, fast=fast)
            af.append({
                "frame": rel, "fast": fast,
                "table": _round_obj(res.get("table", [])),
                "hand": _round_obj(res.get("hand", [])),
                "table_rejected": _round_obj(res.get("table_rejected", {})),
            })
    out["analyze_frame"] = af

    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print("WROTE", out_path, "bytes=", Path(out_path).stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1])
