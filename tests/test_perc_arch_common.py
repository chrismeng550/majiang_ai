"""PERC_arch 第八步：vision_common 正规依赖下沉与红线护栏。"""
from __future__ import annotations

import ast
import os
from pathlib import Path

from mahjong import vision_auto as va
from mahjong import vision_analyze as van
from mahjong import vision_backend as vb
from mahjong import vision_common as vc
from mahjong import vision_gates as vg

ROOT = Path(__file__).resolve().parents[1]
COMMON_SYMBOLS = (
    "CLS_ORDER", "HAND_BAND_OVERLAP", "HAND_CLS_MIN", "HAND_TTA_CONF",
    "HAND_ZONE_Y", "TABLE_FACE_MIN", "TABLE_MAX_AREA_FRAC", "TABLE_MIN_CONF",
    "TABLE_NMS_IOU", "TABLE_SAME_LABEL_IOU", "_CLASS_TO_TILE",
    "_box_in_known", "_crop_quality", "_dedupe_rows", "_hand_band_overlap",
    "_in_hand_band", "_iou", "_looks_like_tile_back", "_meld_roi_boxes",
    "_table_roi_box", "_wide_table_roi_box", "class_to_tile",
    "tile_face_fraction", "zone_of_box",
)
GATE_SYMBOLS = (
    "_apply_tile_gate", "_fast_wind_full_enabled", "_hand_back_gate_enabled",
    "_hand_back_reject", "_meld_roi_enabled", "_partition_fast_rows",
    "_roi_redetect_cfg", "_roi_redetect_enabled", "_roi_redetect_subboxes",
    "_split_merged_enabled", "_tile_gate_enabled", "_white_fix_enabled",
    "_white_fixture_reject", "withhold_ghost_white_rows",
)
DECLARED_PROXIES = ("_fast_new_cls_enabled", "classify_visibility", "TABLE_CLS_ROTATIONS")


def test_common_module_has_no_back_reference_and_no_injection_loop():
    ctree = ast.parse((ROOT / "mahjong/vision_common.py").read_text(encoding="utf-8"))
    for node in ast.walk(ctree):
        if isinstance(node, ast.ImportFrom):
            assert node.module not in ("mahjong.vision_auto", "mahjong.vision_analyze"), node.lineno
        if isinstance(node, ast.Import):
            assert all(a.name not in ("mahjong.vision_auto", "mahjong.vision_analyze")
                       for a in node.names), node.lineno
    auto_src = (ROOT / "mahjong/vision_auto.py").read_text(encoding="utf-8")
    assert "setattr(_vision_analyze" not in auto_src
    assert "for _name in (" not in auto_src
    analyze_src = (ROOT / "mahjong/vision_analyze.py").read_text(encoding="utf-8")
    assert "setattr(" not in analyze_src
    assert "from mahjong.vision_common import" in analyze_src
    assert "from mahjong.vision_gates import" in analyze_src


def test_symbol_identity_across_modules():
    for name in COMMON_SYMBOLS:
        assert getattr(va, name) is getattr(vc, name), name
    for name in GATE_SYMBOLS:
        assert getattr(van, name) is getattr(vg, name) is getattr(va, name), name
    for name in DECLARED_PROXIES:
        assert hasattr(van, name) and hasattr(va, name), name
    assert van.TABLE_CLS_ROTATIONS is va.TABLE_CLS_ROTATIONS
    assert van._fast_new_cls_enabled is va._va_fast_new_cls_enabled
    assert van.classify_visibility is va._va_classify_visibility


def test_group_a_definitions_verbatim_against_backup():
    bak = (ROOT / "outputs/handoff_1226/PERC_arch/vision_auto.py.bak_before_common").read_text(encoding="utf-8")
    new = (ROOT / "mahjong/vision_common.py").read_text(encoding="utf-8")

    def syms(src):
        d = {}
        for n in ast.parse(src).body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                d[n.name] = ast.dump(n, include_attributes=False)
            elif isinstance(n, ast.Assign):
                for tg in n.targets:
                    if isinstance(tg, ast.Name):
                        d[tg.id] = ast.dump(n, include_attributes=False)
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                d[n.target.id] = ast.dump(n, include_attributes=False)
        return d

    b, c = syms(bak), syms(new)
    for name in ("CLS_ORDER", "HAND_ZONE_Y", "HAND_TTA_CONF", "HAND_CLS_MIN",
                 "TABLE_MIN_CONF", "TABLE_NMS_IOU", "TABLE_SAME_LABEL_IOU",
                 "HAND_BAND_OVERLAP", "TABLE_MAX_AREA_FRAC", "_CLASS_TO_TILE",
                 "class_to_tile", "zone_of_box", "_meld_roi_boxes"):
        assert b[name] == c[name], name


def test_declared_proxies_propagate_monkeypatch(monkeypatch):
    monkeypatch.setattr(va, "_fast_new_cls_enabled", lambda: False)
    assert van._fast_new_cls_enabled() is False
    calls = []
    orig_vf = va.classify_visibility

    def fake_cv(frame, row, *, median_w=None):
        calls.append(1)
        return orig_vf(frame, row, median_w=median_w)

    monkeypatch.setattr(va, "classify_visibility", fake_cv)
    van.classify_visibility(None, {"box": [0, 0, 10, 10]})
    assert len(calls) == 1


def test_providers_and_singleton_red_line_unchanged():
    old = os.environ.get("MAHJONG_ORT_EP")
    try:
        os.environ.pop("MAHJONG_ORT_EP", None)
        providers = va._ort_providers()
        assert providers == vb._ort_providers()
        assert not any("Dml" in p or "DirectML" in p for p in providers)
        if "CUDAExecutionProvider" in __import__("onnxruntime").get_available_providers():
            assert providers[0] == "CUDAExecutionProvider"
        os.environ["MAHJONG_ORT_EP"] = "cpu"
        assert va._ort_providers() == ["CPUExecutionProvider"]
        assert vb._ort_providers() == ["CPUExecutionProvider"]
    finally:
        if old is None:
            os.environ.pop("MAHJONG_ORT_EP", None)
        else:
            os.environ["MAHJONG_ORT_EP"] = old
    assert va.get_vision_engine() is vb.get_vision_engine()
