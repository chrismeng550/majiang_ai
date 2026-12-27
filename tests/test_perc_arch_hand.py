"""PERC_arch 第五步：手牌 Mixin 拆包的身份、行为与后端护栏。"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np

from mahjong import vision_auto as va
from mahjong import vision_hand as vh

MOVED_METHODS = (
    "_hand_candidates", "_cluster_candidates", "_hand_stage1_tensors",
    "_hand_tta_tensors", "_rescue_hand_oversize", "_repair_hand_rows",
)
# _ensure_loaded / warmup 已在后续步骤搬入 GlassesVisionBackendMixin
STAY_IN_CLASS = ("__init__", "available", "warmed", "analyze_frame")
BACKEND_FUNCS = ("_ort_providers", "_register_cuda_dll_dirs", "default_classifier_path")
ROOT = Path(__file__).resolve().parents[1]


def test_mixin_identity_signatures_mro_and_ownership():
    mro = [c.__name__ for c in va.GlassesVision.__mro__]
    assert mro[:4] == ["GlassesVision", "GlassesVisionClassifyMixin", "GlassesVisionDetectMixin",
                       "GlassesVisionHandMixin"]
    assert mro[-1] == "object"
    for name in MOVED_METHODS:
        got = getattr(va.GlassesVision, name)
        assert got is getattr(vh.GlassesVisionHandMixin, name)
        assert inspect.signature(got) == inspect.signature(getattr(vh.GlassesVisionHandMixin, name))
        assert name in vh.GlassesVisionHandMixin.__dict__
        assert name not in va.GlassesVision.__dict__
    for name in STAY_IN_CLASS:
        assert name in va.GlassesVision.__dict__, name
        assert name not in vh.GlassesVisionHandMixin.__dict__, name


def test_moved_methods_ast_verbatim_against_backup():
    bak = ROOT / "outputs/handoff_1226/PERC_arch/vision_auto.py.bak_before_hand"
    assert bak.exists(), bak
    bt = ast.parse(bak.read_text(encoding="utf-8"))
    nt = ast.parse((ROOT / "mahjong/vision_hand.py").read_text(encoding="utf-8"))
    bcls = next(n for n in bt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
    hcls = next(n for n in nt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVisionHandMixin")
    bm = {n.name: ast.dump(n, include_attributes=False) for n in bcls.body if isinstance(n, ast.FunctionDef)}
    hm = {n.name: ast.dump(n, include_attributes=False) for n in hcls.body if isinstance(n, ast.FunctionDef)}
    assert set(hm) == set(MOVED_METHODS)
    for name in MOVED_METHODS:
        assert bm[name] == hm[name], name
    ncls = next(n for n in ast.parse(
        (ROOT / "mahjong/vision_auto.py").read_text(encoding="utf-8")).body
        if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
    nm = {n.name: ast.dump(n, include_attributes=False) for n in ncls.body if isinstance(n, ast.FunctionDef)}
    assert set(nm).issubset(set(bm) - set(MOVED_METHODS))
    assert not (set(MOVED_METHODS) & set(nm))
    for name, dump in nm.items():
        if name == "analyze_frame":
            continue  # 已在后续步骤拆为阶段方法，逐字校验见 test_perc_arch_analyze.py
        assert bm[name] == dump, name


def test_hand_candidates_cluster_and_tensors_smoke(monkeypatch):
    engine = va.GlassesVision()
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[760:880, 300:380] = (235, 238, 242)
    allowed = {"5万", "9筒"}
    dets = [
        {"tile": "5万", "conf": 0.9, "box": [300.0, 760.0, 380.0, 880.0]},
        {"tile": "东", "conf": 0.9, "box": [400.0, 760.0, 480.0, 880.0]},
    ]
    monkeypatch.setattr(engine, "_detect_hand_yolo", lambda f: [])
    cands = engine._hand_candidates(frame, dets, allowed)
    assert len(cands) == 1 and cands[0]["src"] == "det" and cands[0]["tile"] == "5万"

    clusters = engine._cluster_candidates([
        {"conf": 0.9, "box": [300.0, 760.0, 380.0, 860.0]},
        {"conf": 0.7, "box": [305.0, 765.0, 378.0, 858.0]},
    ])
    assert len(clusters) == 1 and len(clusters[0]) == 2
    assert len(engine._hand_stage1_tensors(frame, clusters[0])) == 2
    assert len(engine._hand_tta_tensors(frame, clusters[0])) > 0


def test_backend_providers_stay_in_vision_auto_and_never_directml():
    import onnxruntime as ort

    for name in BACKEND_FUNCS:
        assert hasattr(va, name) and not hasattr(vh, name), name
    providers = va._ort_providers()
    assert not any("Dml" in p or "DirectML" in p for p in providers)
    if "CUDAExecutionProvider" in ort.get_available_providers():
        assert "CUDAExecutionProvider" in providers
