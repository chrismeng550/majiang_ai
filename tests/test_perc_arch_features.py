"""PERC_arch 第一步：vision_features 纯函数拆包的等价性与后端护栏。"""
from __future__ import annotations

import inspect

import numpy as np

from mahjong import vision_auto as va
from mahjong import vision_features as vf
from mahjong.live_server import _compute_fast

MOVED_SYMBOLS = (
    "_crop_region", "_to_cls_tensor", "_crop_quality", "tile_face_fraction",
    "_looks_like_tile_face", "_looks_like_tile_back", "classify_visibility",
    "_iou", "_same_tile", "_nms_rows", "_dedupe_rows", "_box_in_known",
    "_table_roi_box", "_hand_band", "_in_hand_band", "_hand_band_overlap",
    "_wide_table_roi_box",
)
MOVED_CONSTANTS = (
    "CLS_INPUT_SIZE", "QUALITY_SHARP_MIN", "QUALITY_BRIGHT_MIN",
    "QUALITY_BRIGHT_MAX", "TABLE_FACE_MIN", "TABLE_ROI",
)


def test_moved_symbols_are_identical_objects_with_same_signatures():
    for name in MOVED_SYMBOLS + MOVED_CONSTANTS + ("cv2", "MELD_ZONES"):
        assert getattr(va, name) is getattr(vf, name), name
    for name in MOVED_SYMBOLS:
        assert inspect.signature(getattr(va, name)) == inspect.signature(getattr(vf, name)), name


def test_pure_features_behavior_smoke():
    frame = np.full((240, 320, 3), (90, 85, 80), dtype=np.uint8)
    face_box = [40.0, 30.0, 140.0, 130.0]
    back_box = [160.0, 30.0, 280.0, 130.0]
    frame[30:130, 40:140] = (235, 238, 242)
    frame[30:130, 160:280] = (40, 170, 50)

    crop = va._crop_region(frame, face_box)
    assert crop is not None and crop.shape[:2] == (100, 100)
    tensor = va._to_cls_tensor(crop)
    assert tensor.shape == (3, vf.CLS_INPUT_SIZE, vf.CLS_INPUT_SIZE)
    assert va.tile_face_fraction(frame, face_box) > va.tile_face_fraction(frame, back_box)
    assert va._looks_like_tile_face(frame, face_box) is True
    assert va._looks_like_tile_back(frame, back_box) is True
    assert va.classify_visibility(frame, {"box": face_box})["vis_state"] == "front"
    assert va.classify_visibility(frame, {"box": back_box})["vis_state"] == "back"

    rows = [
        {"box": face_box, "tile": "5万", "conf": 0.9},
        {"box": [45.0, 35.0, 135.0, 125.0], "tile": "5万", "conf": 0.7},
    ]
    assert len(va._dedupe_rows(rows, geometric=False, iou_thr=0.45)) == 1
    assert va._iou(face_box, face_box) == 1.0
    assert va._same_tile(face_box, face_box) is True
    assert va._nms_rows(rows, 0.45)[0]["conf"] == 0.9
    assert va._box_in_known([45.0, 35.0, 135.0, 125.0], [face_box]) is True
    assert va._crop_quality(frame, face_box)["quality"] >= 0.0


def test_compute_fast_smoke():
    assert _compute_fast(0, 42.9, 42, 43.15, 1.1, bucket_fix=False) is True
    assert _compute_fast(0, 42.9, 42, 43.15, 1.1, bucket_fix=True) is False


def test_ort_providers_never_include_directml():
    import onnxruntime as ort

    providers = va._ort_providers()
    assert not any("Dml" in p or "DirectML" in p for p in providers)
    if "CUDAExecutionProvider" in ort.get_available_providers():
        assert "CUDAExecutionProvider" in providers
