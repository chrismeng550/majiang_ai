# -*- coding: utf-8 -*-
"""把探针头权重写回 ONNX 分类器，生成新模型（只替换 net.fc 的权重/偏置，图结构不变）。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/make_probe_model.py \
      --weights outputs/pkg_finetune/head_weights.npz --out models/mahjong-cls-ed-s-224-probe.onnx

输入输出契约与原模型完全一致：image [N,3,224,224] float(RGB, [-1,1]) → probs [N,34] softmax。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "models" / "mahjong-cls-ed-s-224.onnx"


def patch_model(weights_npz: Path, out_path: Path) -> Path:
    d = np.load(weights_npz)
    W = np.asarray(d["W"], dtype=np.float32)
    b = np.asarray(d["b"], dtype=np.float32)
    assert W.shape == (34, 1024) and b.shape == (34,), (W.shape, b.shape)
    m = onnx.load(str(BASE))
    replaced = set()
    for i, init in enumerate(m.graph.initializer):
        if init.name == "net.fc.weight":
            m.graph.initializer[i].CopyFrom(numpy_helper.from_array(W, name="net.fc.weight"))
            replaced.add(init.name)
        elif init.name == "net.fc.bias":
            m.graph.initializer[i].CopyFrom(numpy_helper.from_array(b, name="net.fc.bias"))
            replaced.add(init.name)
    assert replaced == {"net.fc.weight", "net.fc.bias"}, replaced
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out_path))
    return out_path


def verify(weights_npz: Path, probe_path: Path) -> float:
    """用原模型的 1024 维特征 + 探针权重，与改写后模型输出的 probs 逐元素对比。"""
    d = np.load(weights_npz)
    W = np.asarray(d["W"], dtype=np.float32); b = np.asarray(d["b"], dtype=np.float32)
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(4, 3, 224, 224)).astype(np.float32)
    s_probe = ort.InferenceSession(str(probe_path), providers=["CPUExecutionProvider"])
    probs_new = s_probe.run(None, {"image": x})[0]

    # 原模型 + 暴露 Flatten 输出
    m = onnx.load(str(BASE))
    m.graph.output.append(onnx.helper.make_tensor_value_info("/net/Flatten_output_0", onnx.TensorProto.FLOAT, None))
    import tempfile
    tmp = Path(tempfile.gettempdir()) / "_mahjong_cls_feat_verify.onnx"
    onnx.save(m, str(tmp))
    s_feat = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
    probs0, feat = s_feat.run(None, {"image": x})
    logits = feat @ W.T + b
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    probs_ref = e / e.sum(axis=1, keepdims=True)
    err = float(np.abs(probs_new - probs_ref).max())
    changed = float(np.abs(probs_new - probs0).max())
    print(f"parity max|probe-probe_ref|={err:.3e}  max|probe-base|={changed:.3f}")
    assert err < 1e-4, err
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=HERE / "head_weights.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "mahjong-cls-ed-s-224-probe.onnx")
    args = ap.parse_args()
    out = patch_model(args.weights, args.out)
    print(f"written {out} ({out.stat().st_size/1e6:.1f} MB)")
    verify(args.weights, out)


if __name__ == "__main__":
    main()
