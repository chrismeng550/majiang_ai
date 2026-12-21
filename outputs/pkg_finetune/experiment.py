# -*- coding: utf-8 -*-
"""探针配方对比（时间分块 CV + 帧 4 折 CV）：标准化/残差头/是否抖动增强/特征归一化。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/experiment.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from probe_cv import T2I, TILE_CLASSES, softmax  # noqa: E402


def train_head(X, y, lam, W0=None, b0=None, epochs=400, lr=0.05):
    n, d = X.shape
    C = 34
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    W = np.zeros((d, C)) if W0 is None else W0.copy()
    b = np.zeros(C) if b0 is None else b0.copy()
    base_W = W.copy(); base_b = b.copy()
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, epochs + 1):
        P = softmax(X @ W + b)
        G = (P - Y) / n
        gW = X.T @ G + lam * (W - base_W)
        gb = G.sum(axis=0) + lam * (b - base_b)
        mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW * gW
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb * gb
        W -= lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    return W, b


def eval_cv(F, P, tile_idx, groups, eval_feats, train_feats, lam, mode="std", residual=False, W0=None, b0=None):
    n = len(tile_idx)
    pred = np.zeros(n, dtype=int)
    for g in sorted(set(groups.tolist())):
        tr = groups != g; te = groups == g
        tr_idx = np.concatenate([train_feats[i] for i in np.where(tr)[0]])
        mu = F[tr_idx].mean(axis=0); sd = F[tr_idx].std(axis=0) + 1e-6
        def prep(A):
            if mode == "std":
                return (A - mu) / sd
            if mode == "l2":
                A2 = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-6)
                return A2
            return A
        Xtr = prep(F[tr_idx])
        ytr = np.concatenate([np.full(len(train_feats[i]), tile_idx[i]) for i in np.where(tr)[0]])
        w0 = b0_ = None
        if residual:
            # 原头权重映射到当前特征空间
            if mode == "std":
                w0 = W0.T * sd[:, None]  # (1024,34)
                b0_ = b0 - (mu / sd) @ W0.T
            else:
                w0 = W0.T.copy(); b0_ = b0.copy()
        W, b = train_head(Xtr, ytr, lam, W0=w0, b0=b0_)
        for i in np.where(te)[0]:
            Xte = prep(F[eval_feats[i]])
            pred[i] = int(np.argmax((Xte @ W + b).mean(axis=0)))
    return pred


def main():
    data = np.load(HERE / "features.npz")
    F, P, VM = data["F"].astype(np.float64), data["P"].astype(np.float64), data["VM"]
    rows = list(csv.DictReader(open(HERE / "rows.csv", encoding="utf-8-sig")))
    n = len(rows)
    li_of, rot_of, deg_of = VM[:, 0], VM[:, 1], VM[:, 2]
    eval_mask = deg_of == 0
    tile_idx = np.array([T2I[r["tile"]] for r in rows])
    t_ms = np.array([int(r["t_ms"]) for r in rows])
    fold_frame = np.array([int(r["fold"]) for r in rows])
    frames = [r["frame"] for r in rows]
    uniq_frames = sorted(set(frames), key=lambda f: (min(t_ms[i] for i in range(n) if frames[i] == f), f))
    blk_of_frame = {f: (k * 4) // len(uniq_frames) for k, f in enumerate(uniq_frames)}
    blk = np.array([blk_of_frame[f] for f in frames])

    base_pred = np.array([int(np.argmax(P[(li_of == i) & eval_mask].mean(axis=0))) for i in range(n)])
    base_ok = int((base_pred == tile_idx).sum())
    print(f"基线 {base_ok}/{n}")

    eval_feats = [np.where((li_of == i) & eval_mask)[0] for i in range(n)]
    train_feats_all = [np.where(li_of == i)[0] for i in range(n)]
    train_feats_nojit = [np.where((li_of == i) & (deg_of == 0))[0] for i in range(n)]

    m = onnx.load(str(ROOT / "models" / "mahjong-cls-ed-s-224.onnx"))
    W0 = np.array([t for t in m.graph.initializer if t.name == "net.fc.weight"][0].float_data or
                  onnx.numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.weight"][0]),
                  dtype=np.float64).reshape(34, 1024)
    b0 = onnx.numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.bias"][0]).astype(np.float64)

    configs = [
        ("std_jit_lam3e-4", dict(lam=3e-4, mode="std"), train_feats_all),
        ("std_jit_lam1e-3", dict(lam=1e-3, mode="std"), train_feats_all),
        ("std_jit_lam3e-3", dict(lam=3e-3, mode="std"), train_feats_all),
        ("std_jit_lam1e-2", dict(lam=1e-2, mode="std"), train_feats_all),
        ("std_nojit_lam1e-3", dict(lam=1e-3, mode="std"), train_feats_nojit),
        ("raw_jit_lam1e-3", dict(lam=1e-3, mode="raw"), train_feats_all),
        ("raw_jit_lam1e-2", dict(lam=1e-2, mode="raw"), train_feats_all),
        ("l2_jit_lam3e-4", dict(lam=3e-4, mode="l2"), train_feats_all),
        ("l2_jit_lam1e-3", dict(lam=1e-3, mode="l2"), train_feats_all),
        ("resid_std_jit_lam1e-3", dict(lam=1e-3, mode="std", residual=True), train_feats_all),
        ("resid_std_jit_lam1e-2", dict(lam=1e-2, mode="std", residual=True), train_feats_all),
        ("resid_std_jit_lam1e-1", dict(lam=1e-1, mode="std", residual=True), train_feats_all),
    ]
    out = {"baseline": base_ok, "n": n, "configs": {}}
    for name, kw, tfeats in configs:
        p_blk = eval_cv(F, P, tile_idx, blk, eval_feats, tfeats, W0=W0, b0=b0, **kw)
        p_frm = eval_cv(F, P, tile_idx, fold_frame, eval_feats, tfeats, W0=W0, b0=b0, **kw)
        a_blk = int((p_blk == tile_idx).sum()); a_frm = int((p_frm == tile_idx).sum())
        out["configs"][name] = {"timeblock": a_blk, "frame4": a_frm}
        print(f"{name:26s} timeblock={a_blk:3d} ({a_blk/n*100:.1f}%)  frame4={a_frm:3d} ({a_frm/n*100:.1f}%)")
    (HERE / "experiment.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written experiment.json")


if __name__ == "__main__":
    main()
