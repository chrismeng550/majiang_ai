"""PERC_arch P2 分类 Mixin 拆包前后帧级等价性探针（只读）。

用法：
    .venv/Scripts/python.exe -X utf8 outputs/handoff_1226/PERC_arch/classify_probe.py <before|after> <out.json>
第一次运行（before）从麻将素材1.mp4 抽取固定时刻帧并落盘，after 复用同一批帧文件。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from mahjong import vision_auto as va
from mahjong.glasses import load_ruleset_config

FRAME_DIR = ROOT / "outputs/handoff_1226/PERC_arch/classify_frames"
TIMES_S = (10.5, 45.0, 67.2, 96.0)


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {str(k): _round(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v) for v in obj]
    if isinstance(obj, (bool, int, str)) or obj is None:
        return obj
    return repr(obj)


def _rows_sig(rows):
    return [_round({"tile": r.get("tile"), "conf": r.get("conf"), "box": r.get("box")}) for r in rows or ()]


def _synthetic_frame() -> np.ndarray:
    rng = np.random.default_rng(20261227)
    img = np.full((1080, 1920, 3), (92, 88, 84), dtype=np.uint8)
    img[300:420, 800:960] = (230, 235, 240)
    img[300:420, 1000:1160] = (235, 238, 242)
    img[700:860, 600:780] = (40, 165, 55)
    img[120:240, 300:460] = (225, 230, 235)
    noise = rng.integers(0, 10, size=img.shape, dtype=np.uint8)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def extract_frames():
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    video = ROOT / "data/uploads/麻将素材1.mp4"
    cap = cv2.VideoCapture(str(video))
    assert cap.isOpened(), f"cannot open {video}"
    try:
        for t in TIMES_S:
            out = FRAME_DIR / f"t_{t:06.1f}s.jpg"
            if out.exists():
                continue
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            assert ok and frame is not None, f"seek failed at {t}s"
            cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print("EXTRACTED", out.name, frame.shape)
    finally:
        cap.release()


def main(mode: str, out_path: str) -> None:
    if mode == "before":
        extract_frames()
    engine = va.get_vision_engine()
    rules = load_ruleset_config("hainan_mahjong")
    out = {
        "providers": va._ort_providers(),
        "classify_probs": [],
        "refine_table_rows": [],
        "analyze_frame": [],
    }
    # 固定输入：_classify_probs（3 张纯色裁片）
    crops = [
        np.full((96, 96, 3), (235, 238, 242), dtype=np.uint8),
        np.full((96, 96, 3), (35, 165, 45), dtype=np.uint8),
        np.full((96, 96, 3), (30, 30, 35), dtype=np.uint8),
    ]
    probs = engine._classify_probs(crops)
    out["classify_probs"] = _round([p.tolist() for p in probs])

    # 固定输入：_refine_table_rows（合成帧 + 3 个候选行，改动前后的入参深拷贝）
    frame_syn = _synthetic_frame()
    rows = [
        {"tile": "5万", "conf": 0.92, "box": [800.0, 300.0, 960.0, 420.0]},
        {"tile": "东风", "conf": 0.45, "box": [1000.0, 300.0, 1160.0, 420.0]},
        {"tile": "白板", "conf": 0.33, "box": [300.0, 120.0, 460.0, 240.0]},
    ]
    engine._refine_table_rows(frame_syn, rows, set(va.CLS_ORDER))
    out["refine_table_rows"] = _round(rows)

    # 真实视频帧 + 合成帧 × fast=False/True
    targets = [(f"t_{t:06.1f}s.jpg", cv2.imread(str(FRAME_DIR / f"t_{t:06.1f}s.jpg"))) for t in TIMES_S]
    targets.append(("synthetic.jpg", frame_syn))
    for name, img in targets:
        assert img is not None, name
        for fast in (False, True):
            res = engine.analyze_frame(img, rules, fast=fast)
            out["analyze_frame"].append({
                "frame": name, "fast": fast,
                "table": _rows_sig(res.get("table", [])),
                "hand": _rows_sig(res.get("hand", [])),
                "table_rejected": _round(res.get("table_rejected", {})),
            })
            print("ANALYZED", name, "fast=", fast,
                  "table=", len(res.get("table", [])), "hand=", len(res.get("hand", [])))
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print("WROTE", out_path, "bytes=", Path(out_path).stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
