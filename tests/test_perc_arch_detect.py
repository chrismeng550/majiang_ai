"""PERC_arch 第四步：检测 Mixin 拆包的身份、行为与后端护栏。"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np

from mahjong import vision_auto as va
from mahjong import vision_detect as vd

MOVED_METHODS = ("_detect", "_detect_hand_yolo")
STAY_IN_CLASS = ("__init__", "available", "warmed", "analyze_frame")
BACKEND_FUNCS = ("_ort_providers", "_register_cuda_dll_dirs", "default_classifier_path")
ROOT = Path(__file__).resolve().parents[1]


def test_mixin_identity_signatures_mro_and_ownership():
    bases = va.GlassesVision.__bases__
    assert va.GlassesVisionClassifyMixin in bases
    assert vd.GlassesVisionDetectMixin in bases
    mro = [c.__name__ for c in va.GlassesVision.__mro__]
    # 后续步骤可追加新 Mixin（如 GlassesVisionHandMixin），但主类与已有 Mixin 顺序、object 收尾不变
    assert mro[:3] == ["GlassesVision", "GlassesVisionClassifyMixin", "GlassesVisionDetectMixin"]
    assert mro[-1] == "object"
    for name in MOVED_METHODS:
        got = getattr(va.GlassesVision, name)
        assert got is getattr(vd.GlassesVisionDetectMixin, name)
        assert inspect.signature(got) == inspect.signature(getattr(vd.GlassesVisionDetectMixin, name))
        assert name in vd.GlassesVisionDetectMixin.__dict__
        assert name not in va.GlassesVision.__dict__
    for name in STAY_IN_CLASS:
        assert name in va.GlassesVision.__dict__, name
        assert name not in vd.GlassesVisionDetectMixin.__dict__, name


def test_moved_methods_ast_verbatim_against_backup():
    bak = ROOT / "outputs/handoff_1226/PERC_arch/vision_auto.py.bak_before_detect"
    assert bak.exists(), bak
    bt = ast.parse(bak.read_text(encoding="utf-8"))
    nt = ast.parse((ROOT / "mahjong/vision_detect.py").read_text(encoding="utf-8"))
    bcls = next(n for n in bt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
    dcls = next(n for n in nt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVisionDetectMixin")
    bm = {n.name: ast.dump(n, include_attributes=False) for n in bcls.body if isinstance(n, ast.FunctionDef)}
    dm = {n.name: ast.dump(n, include_attributes=False) for n in dcls.body if isinstance(n, ast.FunctionDef)}
    assert set(dm) == set(MOVED_METHODS)
    for name in MOVED_METHODS:
        assert bm[name] == dm[name], name
    # 主类其余方法与顶层符号逐字不变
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


def test_detect_methods_behavior_smoke(monkeypatch):
    engine = va.GlassesVision()

    class _Item:
        def __init__(self, name, conf, box):
            self._d = {"name": name, "confidence": conf, "box": box}

        def get(self, key, default=None):
            return self._d.get(key, default)

    class _Result:
        def summary(self):
            return [_Item("Character 5", 0.88, {"x1": 10, "y1": 20, "x2": 60, "y2": 80}),
                    _Item("Unknown", 0.99, {"x1": 0, "y1": 0, "x2": 10, "y2": 10})]

    monkeypatch.setattr(engine, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(engine, "_detector", lambda frame, conf: [_Result()])
    dets = engine._detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert len(dets) == 1 and dets[0]["tile"] == "5万"
    assert dets[0]["box"] == [10.0, 20.0, 60.0, 80.0]
    assert abs(dets[0]["conf"] - 0.88) < 1e-6

    engine._hand_detector = None
    assert engine._detect_hand_yolo(np.zeros((100, 100, 3), dtype=np.uint8)) == []


def test_backend_providers_stay_in_vision_auto_and_never_directml():
    import onnxruntime as ort

    for name in BACKEND_FUNCS:
        assert hasattr(va, name) and not hasattr(vd, name), name
    providers = va._ort_providers()
    assert not any("Dml" in p or "DirectML" in p for p in providers)
    if "CUDAExecutionProvider" in ort.get_available_providers():
        assert "CUDAExecutionProvider" in providers
