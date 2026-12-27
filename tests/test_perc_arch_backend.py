"""PERC_arch 第六步：后端层拆包的 providers 红线、单例与逐字等价护栏。"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

from mahjong import vision_auto as va
from mahjong import vision_backend as vb

ROOT = Path(__file__).resolve().parents[1]
RED_LINE_FUNCS = (
    "_register_cuda_dll_dirs", "_ort_providers", "get_vision_engine", "reset_vision_engine",
)
MOVED_METHODS = ("_ensure_loaded", "warmup")
REEXPORTED = ("default_classifier_path", "_ENGINE_LOCK", "_ort_providers",
              "_register_cuda_dll_dirs", "get_vision_engine", "reset_vision_engine")


def test_backend_mixin_identity_ownership_and_singleton():
    assert vb.GlassesVisionBackendMixin in va.GlassesVision.__bases__
    assert [c.__name__ for c in va.GlassesVision.__mro__][:5] == [
        "GlassesVision", "GlassesVisionClassifyMixin", "GlassesVisionDetectMixin",
        "GlassesVisionHandMixin", "GlassesVisionBackendMixin",
    ]
    for name in MOVED_METHODS:
        got = getattr(va.GlassesVision, name)
        assert got is getattr(vb.GlassesVisionBackendMixin, name)
        assert inspect.signature(got) == inspect.signature(getattr(vb.GlassesVisionBackendMixin, name))
        assert name in vb.GlassesVisionBackendMixin.__dict__
        assert name not in va.GlassesVision.__dict__
    for name in ("__init__", "available", "warmed", "analyze_frame"):
        assert name in va.GlassesVision.__dict__
    for name in REEXPORTED:
        assert getattr(va, name) is getattr(vb, name), name
    assert vb.GlassesVision is va.GlassesVision
    eng1 = va.get_vision_engine()
    eng2 = vb.get_vision_engine()
    assert eng1 is eng2 and isinstance(eng1, va.GlassesVision)
    assert va._ENGINE is vb._ENGINE is eng1


def test_reset_vision_engine_keeps_single_source(monkeypatch):
    eng = va.get_vision_engine()
    va.reset_vision_engine()
    assert vb._ENGINE is None and va._ENGINE is None
    monkeypatch.setattr(vb, "_ENGINE", eng)
    assert va._ENGINE is eng and va.get_vision_engine() is eng


def test_providers_red_line_cuda_and_cpu_fallback(monkeypatch):
    import onnxruntime as ort

    monkeypatch.delenv("MAHJONG_ORT_EP", raising=False)
    providers = va._ort_providers()
    assert providers == vb._ort_providers()
    assert not any("Dml" in p or "DirectML" in p for p in providers)
    if "CUDAExecutionProvider" in ort.get_available_providers():
        assert "CUDAExecutionProvider" in providers
        assert providers[0] == "CUDAExecutionProvider"

    monkeypatch.setenv("MAHJONG_ORT_EP", "cpu")
    assert va._ort_providers() == ["CPUExecutionProvider"]
    assert vb._ort_providers() == ["CPUExecutionProvider"]


def test_backup_ast_verbatim_for_red_line_symbols():
    bak = ROOT / "outputs/handoff_1226/PERC_arch/vision_auto.py.bak_before_backend"
    assert bak.exists(), bak
    bt = ast.parse(bak.read_text(encoding="utf-8"))
    nt = ast.parse((ROOT / "mahjong/vision_backend.py").read_text(encoding="utf-8"))
    bf = {n.name: ast.dump(n, include_attributes=False) for n in bt.body if isinstance(n, ast.FunctionDef)}
    nf = {n.name: ast.dump(n, include_attributes=False) for n in nt.body if isinstance(n, ast.FunctionDef)}
    for name in RED_LINE_FUNCS:
        assert bf[name] == nf[name], name
    bc = next(n for n in bt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
    nc = next(n for n in nt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVisionBackendMixin")
    bm = {n.name: ast.dump(n, include_attributes=False) for n in bc.body if isinstance(n, ast.FunctionDef)}
    nm = {n.name: ast.dump(n, include_attributes=False) for n in nc.body if isinstance(n, ast.FunctionDef)}
    assert set(nm) == set(MOVED_METHODS)
    for name in MOVED_METHODS:
        assert bm[name] == nm[name], name
    b_assign = [ast.get_source_segment(bak.read_text(encoding="utf-8"), n)
                for n in bt.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id in ("_ENGINE_LOCK", "_ENGINE") for t in n.targets)]
    n_src = (ROOT / "mahjong/vision_backend.py").read_text(encoding="utf-8")
    n_assign = [ast.get_source_segment(n_src, n)
                for n in nt.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id in ("_ENGINE_LOCK", "_ENGINE") for t in n.targets)]
    assert b_assign == n_assign


def test_default_classifier_path_monkeypatch_contract(monkeypatch, tmp_path):
    monkeypatch.delenv("MAHJONG_CLS_MODEL", raising=False)
    probe = tmp_path / "probe.onnx"
    probe.write_bytes(b"x")
    monkeypatch.setattr(va, "PROBE_CLASSIFIER_MODEL", probe)
    assert va.default_classifier_path() is vb.default_classifier_path() == probe
    monkeypatch.setattr(va, "PROBE_CLASSIFIER_MODEL", tmp_path / "missing.onnx")
    assert va.default_classifier_path() == va.CLASSIFIER_MODEL
