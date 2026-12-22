# -*- coding: utf-8 -*-
"""分类器探针头（线性头重训）模型选择与数值一致性测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong import vision_auto  # noqa: E402

PROBE = ROOT / "models" / "mahjong-cls-ed-s-224-probe.onnx"
BASE = ROOT / "models" / "mahjong-cls-ed-s-224.onnx"
# 部署中的探针头是 v3（2026-12-21 起，head_weights_v3.npz → models/mahjong-cls-ed-s-224-probe.onnx）；
# v1（head_weights.npz）/ v2（head_weights_v2.npz）仅作回退保留。
WEIGHTS = ROOT / "outputs" / "pkg_finetune" / "head_weights_v3.npz"


def test_default_classifier_path_env_override(monkeypatch, tmp_path):
    fake = tmp_path / "custom.onnx"
    monkeypatch.setenv("MAHJONG_CLS_MODEL", str(fake))
    assert vision_auto.default_classifier_path() == fake


def test_default_classifier_path_prefers_probe(monkeypatch, tmp_path):
    monkeypatch.delenv("MAHJONG_CLS_MODEL", raising=False)
    probe = tmp_path / "probe.onnx"
    probe.write_bytes(b"x")
    monkeypatch.setattr(vision_auto, "PROBE_CLASSIFIER_MODEL", probe)
    assert vision_auto.default_classifier_path() == probe


def test_default_classifier_path_falls_back_to_base(monkeypatch, tmp_path):
    monkeypatch.delenv("MAHJONG_CLS_MODEL", raising=False)
    monkeypatch.setattr(vision_auto, "PROBE_CLASSIFIER_MODEL", tmp_path / "missing.onnx")
    assert vision_auto.default_classifier_path() == vision_auto.CLASSIFIER_MODEL


def test_glasses_vision_explicit_classifier_path(tmp_path):
    p = tmp_path / "cls.onnx"
    eng = vision_auto.GlassesVision(classifier_path=p)
    assert eng.classifier_path == p


def test_glasses_vision_default_uses_default_classifier_path(monkeypatch, tmp_path):
    monkeypatch.setenv("MAHJONG_CLS_MODEL", str(tmp_path / "env.onnx"))
    eng = vision_auto.GlassesVision()
    assert eng.classifier_path == tmp_path / "env.onnx"


@pytest.mark.skipif(not (PROBE.exists() and BASE.exists() and WEIGHTS.exists()),
                    reason="本地无探针模型/权重（models/*.onnx 不入库，按 outputs/pkg_finetune/ 复算）")
def test_probe_model_matches_head_weights():
    import onnx
    import onnxruntime as ort

    d = np.load(WEIGHTS)
    W = np.asarray(d["W"], dtype=np.float32)
    b = np.asarray(d["b"], dtype=np.float32)
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, size=(2, 3, 224, 224)).astype(np.float32)
    s_probe = ort.InferenceSession(str(PROBE), providers=["CPUExecutionProvider"])
    probs_probe = s_probe.run(None, {"image": x})[0]

    import tempfile
    m = onnx.load(str(BASE))
    m.graph.output.append(onnx.helper.make_tensor_value_info("/net/Flatten_output_0", onnx.TensorProto.FLOAT, None))
    tmp = Path(tempfile.gettempdir()) / "_mahjong_cls_feat_test.onnx"
    onnx.save(m, str(tmp))
    s_feat = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
    _, feat = s_feat.run(None, {"image": x})
    logits = feat @ W.T + b
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    probs_ref = e / e.sum(axis=1, keepdims=True)
    assert float(np.abs(probs_probe - probs_ref).max()) < 1e-4
    assert probs_probe.shape == (2, 34)
    assert float(np.abs(probs_probe.sum(axis=1) - 1.0).max()) < 1e-4
