"""PERC_arch 第二步：vision_gates 门控拆包的等价性与后端护栏。"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

from mahjong import vision_auto as va
from mahjong import vision_gates as vg

GATE_NAMES = (
    "is_ghost_white_row", "withhold_ghost_white_rows", "_tile_gate_enabled",
    "_apply_tile_gate", "_white_fix_enabled", "_white_fixture_reject",
    "_hand_back_gate_enabled", "_hand_back_reject", "_fast_wind_full_enabled",
    "_partition_fast_rows", "_split_merged_enabled", "_roi_redetect_enabled",
    "_roi_redetect_cfg", "_roi_redetect_subboxes", "_perc_fast1_gate",
    "_perc_fast1_accept", "_perc_rot4_gate", "_perc_rot4_needed",
    "_fast_new_cls_enabled", "_meld_roi_enabled",
)
GATE_CONSTS = ("TABLE_GHOST_WHITE_DET_CONF", "TABLE_GHOST_WHITE_SHARPNESS", "_WIND_TILES")
BACKEND_FUNCS = ("_ort_providers", "_register_cuda_dll_dirs", "default_classifier_path")


def test_gate_symbols_are_identical_objects_with_same_signatures():
    for name in GATE_NAMES + GATE_CONSTS:
        assert getattr(va, name) is getattr(vg, name), name
    for name in GATE_NAMES:
        assert inspect.signature(getattr(va, name)) == inspect.signature(getattr(vg, name)), name


def test_gate_defaults_and_fixed_input_smoke(monkeypatch):
    for key in list(__import__("os").environ):
        if key.startswith("MAHJONG_"):
            monkeypatch.delenv(key, raising=False)

    assert va._perc_fast1_gate() is False
    assert va._perc_rot4_gate() is False
    assert va._white_fix_enabled() is True
    assert va._hand_back_gate_enabled() is True
    assert va._fast_new_cls_enabled() is True
    assert va._meld_roi_enabled() is True
    assert va._roi_redetect_cfg() == (1.5, 0.25, 6, 2)

    ghost = [
        {"tile": "白板", "det_conf": 0.31, "sharpness": 140.0, "class_top3": [{"tile": "白板", "p": 0.9}]},
        {"tile": "白板", "det_conf": 0.55, "sharpness": 140.0},
    ]
    assert va.is_ghost_white_row(ghost[0]) is True
    assert va.withhold_ghost_white_rows([dict(r) for r in ghost]) == 1

    white = [
        {"tile": "白板", "det_conf": 0.18, "face_score": 0.30},
        {"tile": "白板", "det_conf": 0.18, "face_score": 0.88},
        {"tile": "5万", "det_conf": 0.18, "face_score": 0.30},
    ]
    kept, rej = va._white_fixture_reject([dict(r) for r in white])
    assert rej == 1 and [r["tile"] for r in kept] == ["白板", "5万"]

    rows = [{"det_tile": "东风"}, {"det_tile": "西风"}, {"det_tile": "5万"}]
    wind, other = va._partition_fast_rows([dict(r) for r in rows], True)
    assert [r["det_tile"] for r in wind] == ["东风", "西风"]
    assert [r["det_tile"] for r in other] == ["5万"]
    assert va._partition_fast_rows([dict(r) for r in rows], False)[0] == []


def test_analyze_frame_gate_call_order_stable():
    from collections import Counter

    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "mahjong/vision_auto.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
    af = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "analyze_frame")
    stage_order = ["_stage_hand_rows", "_stage_table_dets", "_stage_table_filter",
                   "_stage_table_refine", "_stage_table_finalize", "_assemble_result"]
    calls = [n.func.attr for n in ast.walk(af)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"
             and n.func.attr in stage_order]
    assert calls == stage_order
    atree = ast.parse((root / "mahjong/vision_analyze.py").read_text(encoding="utf-8"))
    acls = next(n for n in atree.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVisionAnalyzeMixin")
    am = {n.name: n for n in acls.body if isinstance(n, ast.FunctionDef)}
    seq = [n.func.id for nm in stage_order for n in ast.walk(am[nm])
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in GATE_NAMES]
    assert len(seq) == 17
    assert Counter(seq) == Counter([
        "_hand_back_gate_enabled", "_hand_back_gate_enabled", "_split_merged_enabled",
        "_white_fix_enabled", "_tile_gate_enabled", "_hand_back_reject", "_hand_back_reject",
        "_roi_redetect_enabled", "_roi_redetect_cfg", "withhold_ghost_white_rows",
        "_white_fixture_reject", "_apply_tile_gate", "_meld_roi_enabled",
        "_roi_redetect_subboxes", "_fast_new_cls_enabled", "_partition_fast_rows",
        "_fast_wind_full_enabled",
    ])


def test_backend_providers_and_functions_stay_in_vision_auto():
    import onnxruntime as ort

    for name in BACKEND_FUNCS:
        assert hasattr(va, name) and not hasattr(vg, name), name
    providers = va._ort_providers()
    assert not any("Dml" in p or "DirectML" in p for p in providers)
    if "CUDAExecutionProvider" in ort.get_available_providers():
        assert "CUDAExecutionProvider" in providers
