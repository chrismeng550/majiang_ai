# -*- coding: utf-8 -*-
"""mahjong.vision_auto 可见性分级与 strict_readability 单测（不依赖真实模型权重）。"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mahjong.vision_auto import classify_visibility, _wide_table_roi_box, get_vision_engine


def _canvas():
    return np.full((600, 1000, 3), (45, 80, 50), np.uint8)


def test_front_face_readable():
    img = _canvas()
    img[200:254, 300:413] = (210, 232, 238)
    cv2.rectangle(img, (345, 212), (365, 242), (20, 20, 20), -1)
    r = {"box": [300, 200, 413, 254], "tile": "9万", "quality": 0.8}
    v = classify_visibility(img, r)
    assert v["vis_state"] in ("front", "tilted") and v["readable"] is True
    assert v["face_score"] >= 0.20 and 0 <= v["quality"] <= 1


def test_green_back_not_readable():
    img = _canvas()
    img[200:254, 300:413] = (40, 150, 45)
    r = {"box": [300, 200, 413, 254], "tile": "白板", "quality": 0.6}
    v = classify_visibility(img, r)
    assert v["vis_state"] == "back" and v["readable"] is False


def test_narrow_side_strip_classified_side():
    img = _canvas()
    # 窄高侧面（米白侧条但宽高比很窄、无牌面刻字）
    img[150:270, 200:232] = (220, 226, 230)
    r = {"box": [200, 150, 232, 270], "tile": "白板", "quality": 0.7}
    v = classify_visibility(img, r)
    assert v["vis_state"] == "side" and v["readable"] is False


def test_blurry_dark_unreadable():
    img = _canvas()
    img[200:254, 300:413] = (95, 100, 96)  # 暗灰非米白，face_score 低
    r = {"box": [300, 200, 413, 254], "tile": "?", "quality": 0.2}
    v = classify_visibility(img, r)
    assert v["vis_state"] in ("unreadable", "occluded_partial") and v["readable"] is False


def test_merged_suspect_wide_box():
    img = _canvas()
    img[200:254, 200:500] = (210, 232, 238)
    r = {"box": [200, 200, 500, 254], "tile": "5筒", "quality": 0.8}
    v = classify_visibility(img, r, median_w=110)
    assert v["vis_state"] == "merged_suspect" and v["readable"] is False


def test_angle_persp_field_used():
    img = _canvas()
    img[200:254, 300:413] = (210, 232, 238)
    r = {"box": [300, 200, 413, 254], "tile": "3条", "quality": 0.8, "_persp_angle_deg": 23.5}
    v = classify_visibility(img, r)
    assert v["angle_deg"] == 23.5 and v["angle_kind"] == "perspective_quad_long_edge"


def test_wide_roi_covers_meld_zones():
    roi = _wide_table_roi_box(1920, 1080)
    assert roi is not None
    rx1, ry1, rx2, ry2 = roi
    # 上家副露左部（x=0.16W）与我副露（y=0.60H）都应落在宽 ROI 内
    assert rx1 <= 0.16 * 1920 and ry2 >= 0.60 * 1080


def _fake_engine(monkeypatch):
    eng = get_vision_engine()
    fake_dets = [
        {"tile": "5万", "raw_name": "Character 5", "conf": 0.9, "box": [200, 300, 320, 360]},
    ]
    monkeypatch.setattr(eng, "_detect", lambda frame: [dict(d) for d in fake_dets])
    # 构造一个确定的 34 维 one-hot 概率（让分类结果确定且高置信）
    vec = np.zeros(34, dtype=np.float32)
    # 找到 5万 在 CLS_ORDER 中的下标
    from mahjong.vision_auto import CLS_ORDER
    idx = CLS_ORDER.index("Character 5")
    vec[idx] = 0.99
    monkeypatch.setattr(eng, "_classify_tensors", lambda ts, batch_size=None: [vec.copy() for _ in ts])
    return eng


def test_analyze_frame_default_keeps_tile_and_fields(monkeypatch):
    eng = _fake_engine(monkeypatch)
    img = _canvas()
    img[300:360, 200:320] = (210, 232, 238)
    r = eng.analyze_frame(img, {}, fast=False, skip_hand=True, debug=False)
    assert "table_withheld" not in r
    assert len(r["table"]) == 1 and r["table"][0]["tile"] == "5万"
    row = r["table"][0]
    for k in ("vis_state", "readable", "angle_deg", "face_score", "cls_top3", "quality"):
        assert k in row
    assert isinstance(row["cls_top3"], list) and row["cls_top3"][0]["tile"] == "5万"


def test_strict_readability_isolates_non_readable_and_cascade(monkeypatch):
    eng = _fake_engine(monkeypatch)
    img = _canvas()
    img[300:360, 200:320] = (210, 232, 238)
    # 加一个不通过 face 的模糊框进不来（过滤拦截），改为让分类置信度改判不出：直接 monkeypatch classify_visibility
    import mahjong.vision_auto as va
    orig_cv = va.classify_visibility
    def fake_cv(frame, row, median_w=None):
        d = orig_cv(frame, row, median_w=median_w)
        if row.get("zone") == row.get("zone"):
            d["vis_state"] = "occluded_partial"
            d["readable"] = False
        return d
    monkeypatch.setattr(va, "classify_visibility", fake_cv)
    r_def = eng.analyze_frame(img, {}, fast=False, skip_hand=True, debug=False, strict_readability=False, cls_cascade=True)
    assert len(r_def["table"]) == 1  # 默认模式不移除
    r_strict = eng.analyze_frame(img, {}, fast=False, skip_hand=True, debug=False, strict_readability=True, cls_cascade=True)
    assert len(r_strict["table"]) == 0
    assert len(r_strict["table_withheld"]) == 1
    assert r_strict["table_withheld"][0]["candidate_tile"] == "5万"
    assert r_strict["table_by_zone"] == {}


def test_withhold_plain_white_switch(monkeypatch):
    eng = get_vision_engine()
    # 无纹理纯白块：sharpness 极低，模拟侧面白墙被误判白板
    fake_dets = [{"tile": "白板", "raw_name": "White", "conf": 0.9, "box": [200, 300, 320, 360]}]
    monkeypatch.setattr(eng, "_detect", lambda frame: [dict(d) for d in fake_dets])
    from mahjong.vision_auto import CLS_ORDER
    vec = np.zeros(34, dtype=np.float32)
    vec[CLS_ORDER.index("White")] = 0.99
    monkeypatch.setattr(eng, "_classify_tensors", lambda ts, batch_size=None: [vec.copy() for _ in ts])
    img = _canvas()
    img[300:360, 200:320] = (222, 232, 236)  # 平滑米白，无纹理

    r_def = eng.analyze_frame(img, {}, fast=False, skip_hand=True, debug=False)
    assert len(r_def["table"]) == 1 and r_def["table"][0]["tile"] == "白板"

    r_ww = eng.analyze_frame(img, {}, fast=False, skip_hand=True, debug=False, withhold_plain_white=True)
    assert len(r_ww["table"]) == 1  # 位置框保留，不删行
    row = r_ww["table"][0]
    assert row["tile"] == "?" and row["candidate_tile"] == "白板"
    assert row["withhold_reason"] == "low_texture_white" and row["readable"] is False



def test_ghost_white_guard_rows_helper():
    from mahjong.vision_auto import is_ghost_white_row, withhold_ghost_white_rows
    rows = [
        {"tile": "白板", "det_conf": 0.30, "sharpness": 60.0, "conf": 0.9},
        {"tile": "白板", "det_conf": 0.45, "sharpness": 60.0},   # 检测置信够高：不动
        {"tile": "白板", "det_conf": 0.20, "sharpness": 400.0},  # 有边框/刻字纹理：真白板不动
        {"tile": "9万", "det_conf": 0.20, "sharpness": 40.0},    # 非白板不动
    ]
    assert is_ghost_white_row(rows[0]) is True
    assert is_ghost_white_row(rows[1]) is False
    assert is_ghost_white_row(rows[2]) is False
    assert is_ghost_white_row(rows[3]) is False
    assert withhold_ghost_white_rows(rows) == 1
    r = rows[0]
    assert r["tile"] == "?" and r["candidate_tile"] == "白板"
    assert r["withhold_reason"] == "low_conf_low_texture_white"
    assert r["vis_state"] == "side" and r["readable"] is False
    assert rows[1]["tile"] == "白板" and rows[2]["tile"] == "白板" and rows[3]["tile"] == "9万"


def test_analyze_frame_withhold_ghost_white_switch(monkeypatch):
    eng = get_vision_engine()
    # 低检测置信（0.25）+ 无纹理白色块：幽灵白板典型特征
    fake_dets = [{"tile": "白板", "raw_name": "White", "conf": 0.25, "box": [200, 300, 320, 360]}]
    monkeypatch.setattr(eng, "_detect", lambda frame: [dict(d) for d in fake_dets])
    from mahjong.vision_auto import CLS_ORDER
    vec = np.zeros(34, dtype=np.float32)
    vec[CLS_ORDER.index("White")] = 0.99
    monkeypatch.setattr(eng, "_classify_tensors", lambda ts, batch_size=None: [vec.copy() for _ in ts])
    img = _canvas()
    img[300:360, 200:320] = (222, 232, 236)

    r_def = eng.analyze_frame(img, {}, fast=False, skip_hand=True, debug=False)
    assert len(r_def["table"]) == 1 and r_def["table"][0]["tile"] == "白板"  # 默认行为不变

    r_g = eng.analyze_frame(img, {}, fast=False, skip_hand=True, debug=False, withhold_ghost_white=True)
    assert len(r_g["table"]) == 1  # 位置框保留
    row = r_g["table"][0]
    assert row["tile"] == "?" and row["candidate_tile"] == "白板"
    assert row["withhold_reason"] == "low_conf_low_texture_white" and row["readable"] is False


def test_meld_from_labels_ignores_placeholder_tile():
    from mahjong.table_memory import TableMemory
    assert TableMemory._meld_from_labels(["?", "?", "?"]) is None
    assert TableMemory._meld_from_labels(["?", "5万", "6万", "7万"]) == ("chi", "5万", ["5万", "6万", "7万"])
    assert TableMemory._meld_from_labels(["?", "9筒", "9筒", "9筒"]) == ("peng", "9筒", ["9筒", "9筒", "9筒"])
