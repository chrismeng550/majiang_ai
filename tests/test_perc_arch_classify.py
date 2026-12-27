"""PERC_arch 第三步：分类 Mixin 拆包的身份、行为与后端护栏。"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np

from mahjong import vision_auto as va
from mahjong import vision_classify as vc

MOVED_METHODS = (
    "_classify_tensors", "_classify_probs", "embed_crop", "_classify_crops",
    "_table_crop_tensors", "_rows_likely_same", "_classify_boxes_single",
    "_refine_table_rows",
)
VOTE_FUNCS = ("_can_early_stop_row", "_apply_cls_vote_row")
# _detect / _detect_hand_yolo 已在后续步骤搬入 GlassesVisionDetectMixin
STAY_IN_CLASS = ("__init__", "available", "warmed", "analyze_frame")
BACKEND_FUNCS = ("_ort_providers", "_register_cuda_dll_dirs", "default_classifier_path")
ROOT = Path(__file__).resolve().parents[1]


def test_mixin_identity_signatures_and_class_ownership():
    assert vc.GlassesVisionClassifyMixin in va.GlassesVision.__bases__
    for name in MOVED_METHODS + VOTE_FUNCS:
        got = getattr(va.GlassesVision, name)
        assert got is getattr(vc.GlassesVisionClassifyMixin, name), name
        assert inspect.signature(got) == inspect.signature(getattr(vc.GlassesVisionClassifyMixin, name)), name
    for name in VOTE_FUNCS:
        assert getattr(vc.GlassesVisionClassifyMixin, name) is getattr(va, name), name
    for name in STAY_IN_CLASS:
        assert name in va.GlassesVision.__dict__, name
        assert name not in vc.GlassesVisionClassifyMixin.__dict__, name
    assert va.CLS_BATCH_SIZE is vc.CLS_BATCH_SIZE
    assert va.TABLE_CLS_ROTATIONS is vc.TABLE_CLS_ROTATIONS


def test_moved_methods_ast_verbatim_against_backup():
    bak = ROOT / "outputs/handoff_1226/PERC_arch/vision_auto.py.bak_before_classify"
    assert bak.exists(), bak
    bt = ast.parse(bak.read_text(encoding="utf-8"))
    nt = ast.parse((ROOT / "mahjong/vision_classify.py").read_text(encoding="utf-8"))
    bcls = next(n for n in bt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
    mcls = next(n for n in nt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVisionClassifyMixin")
    bm = {n.name: ast.dump(n, include_attributes=False) for n in bcls.body if isinstance(n, ast.FunctionDef)}
    nm = {n.name: ast.dump(n, include_attributes=False) for n in mcls.body if isinstance(n, ast.FunctionDef)}
    assert set(nm) == set(MOVED_METHODS)
    for name in MOVED_METHODS:
        assert bm[name] == nm[name], name
    # 两个模块级投票函数在 vision_auto 中逐字不变
    btop = {n.name: ast.dump(n, include_attributes=False) for n in bt.body if isinstance(n, ast.FunctionDef)}
    ntop_tree = ast.parse((ROOT / "mahjong/vision_auto.py").read_text(encoding="utf-8"))
    ntop = {n.name: ast.dump(n, include_attributes=False) for n in ntop_tree.body if isinstance(n, ast.FunctionDef)}
    for name in VOTE_FUNCS:
        assert btop[name] == ntop[name], name


def test_classify_probs_and_refine_table_rows_smoke(monkeypatch):
    engine = va.GlassesVision()

    def fake_classify_tensors(tensors, batch_size=va.CLS_BATCH_SIZE):
        vec = np.full(len(va.CLS_ORDER), 0.01, dtype=np.float32)
        vec[va.CLS_ORDER.index("Character 5")] = 0.99
        return [vec.copy() for _ in tensors]

    monkeypatch.setattr(engine, "_classify_tensors", fake_classify_tensors)
    crops = [np.full((64, 64, 3), 220, dtype=np.uint8) for _ in range(2)]
    probs = engine._classify_probs(crops)
    assert len(probs) == 2 and probs[0].shape == (len(va.CLS_ORDER),)
    assert va.CLS_ORDER[int(np.argmax(probs[0]))] == "Character 5"

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[100:180, 200:300] = (230, 235, 240)
    rows = [{"tile": "东风", "det_conf": 0.30, "conf": 0.30, "box": [200.0, 100.0, 300.0, 180.0]}]
    engine._refine_table_rows(frame, rows, set(va._TILE_CLASSES))
    assert rows[0]["tile"] == "5万"


def test_backend_providers_stay_in_vision_auto_and_never_directml():
    import onnxruntime as ort

    for name in BACKEND_FUNCS:
        assert hasattr(va, name) and not hasattr(vc, name), name
    providers = va._ort_providers()
    assert not any("Dml" in p or "DirectML" in p for p in providers)
    if "CUDAExecutionProvider" in ort.get_available_providers():
        assert "CUDAExecutionProvider" in providers
