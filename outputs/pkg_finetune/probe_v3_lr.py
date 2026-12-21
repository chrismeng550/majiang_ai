# -*- coding: utf-8 -*-
"""探针训练稳定性检查 + v3 在稳定学习率下的 λ 扫描（分类器级）。

背景：v2/v3 初版用 Adam lr=0.05 / 400 轮，对 1e-12 级浮点扰动敏感（b1 fold1 93→88），
说明 lr 过大进入混沌振荡；lr<=0.02 时收敛稳定且略优（94/100）。
本脚本：
- 稳定性网格（b1 fold1）：lr 0.05/0.02/0.01 × epochs 400/800，含 X+1e-12 扰动；
- λ 扫描（lr=0.02, epochs=400）：b1 2 折、b2 2 折，λ ∈ {0.001, 0.003, 0.01, 0.03}。
输出 probe_v3_lr.json。
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from experiment import train_head  # noqa: E402
from probe_cv import T2I  # noqa: E402


def main():
    data = np.load(HERE / "features_v3.npz")
    F, VM = data["F"].astype(np.float64), data["VM"]
    rows = list(csv.DictReader(open(HERE / "rows_v3.csv", encoding="utf-8-sig")))
    n = len(rows)
    li_of, deg = VM[:, 0], VM[:, 2]
    ev = deg == 0
    tile = np.array([T2I[r["tile"]] for r in rows])
    seg = np.array([r["segment"] for r in rows])
    frames = [r["frame"] for r in rows]
    t_ms = np.array([int(r["t_ms"]) for r in rows])
    tf = [np.where(li_of == i)[0] for i in range(n)]
    ef = [np.where((li_of == i) & ev)[0] for i in range(n)]

    m = onnx.load(str(ROOT / "models" / "mahjong-cls-ed-s-224.onnx"))
    W0 = numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.weight"][0]).astype(np.float64).reshape(34, 1024)
    b0 = numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.bias"][0]).astype(np.float64)

    def fit(train_rows, lam, lr, epochs):
        idx = np.concatenate([tf[i] for i in train_rows])
        mu = F[idx].mean(0); sd = F[idx].std(0) + 1e-6
        X = (F[idx] - mu) / sd
        y = np.concatenate([np.full(len(tf[i]), tile[i]) for i in train_rows])
        W, b = train_head(X, y, lam, W0=W0.T * sd[:, None], b0=b0 - (mu / sd) @ W0.T, epochs=epochs, lr=lr)
        return (W / sd[:, None]).T, b - (mu / sd) @ W

    def pred(W, b, idx):
        return np.array([int(np.argmax((F[ef[i]] @ W.T + b).mean(0))) for i in idx])

    idx_old = np.where(seg == "old")[0]
    idx_b1 = np.where(seg == "b1")[0]
    idx_b2 = np.where(seg == "b2")[0]
    b1u = sorted({(frames[i], t_ms[i]) for i in idx_b1}, key=lambda x: (x[1], x[0]))
    h1 = len(b1u) // 2
    hm1 = {f: (0 if k < h1 else 1) for k, (f, _) in enumerate(b1u)}
    b2u = sorted({(frames[i], t_ms[i]) for i in idx_b2}, key=lambda x: (x[1], x[0]))
    h2 = len(b2u) // 2
    hm2 = {f: (0 if k < h2 else 1) for k, (f, _) in enumerate(b2u)}

    def eval_folds(lam, lr, epochs, which):
        out = {}
        if which in ("b1", "both"):
            ok = 0
            for h in (0, 1):
                te = np.array([i for i in idx_b1 if hm1[frames[i]] == h])
                tr = np.concatenate([idx_old, idx_b2, np.array([i for i in idx_b1 if hm1[frames[i]] != h])])
                W, b = fit(tr, lam, lr, epochs)
                ok += int((pred(W, b, te) == tile[te]).sum())
            out["b1_2fold"] = ok
        if which in ("b2", "both"):
            ok = 0
            for h in (0, 1):
                te = np.array([i for i in idx_b2 if hm2[frames[i]] == h])
                tr = np.concatenate([idx_old, idx_b1, np.array([i for i in idx_b2 if hm2[frames[i]] != h])])
                W, b = fit(tr, lam, lr, epochs)
                ok += int((pred(W, b, te) == tile[te]).sum())
            out["b2_2fold"] = ok
        return out

    res = {"stability": {}, "lambda_sweep": {}}
    # 稳定性：b1 fold1
    te = np.array([i for i in idx_b1 if hm1[frames[i]] == 1])
    tr = np.concatenate([idx_old, idx_b2, np.array([i for i in idx_b1 if hm1[frames[i]] != 1])])
    idx = np.concatenate([tf[i] for i in tr]); mu = F[idx].mean(0); sd = F[idx].std(0) + 1e-6
    X = (F[idx] - mu) / sd; y = np.concatenate([np.full(len(tf[i]), tile[i]) for i in tr])
    for lr, ep in ((0.05, 400), (0.02, 400), (0.01, 400), (0.01, 800)):
        vals = []
        for pert in (0.0, 1e-12):
            W, b = train_head(X + pert, y, 0.003, W0=W0.T * sd[:, None], b0=b0 - (mu / sd) @ W0.T, epochs=ep, lr=lr)
            We = (W / sd[:, None]).T; be = b - (mu / sd) @ W
            vals.append(int((pred(We, be, te) == tile[te]).sum()))
        key = f"lr={lr},epochs={ep}"
        res["stability"][key] = {"clean": vals[0], "perturbed": vals[1], "n": int(len(te))}
        print("stability", key, vals, flush=True)
    # λ 扫描
    for lam in (0.001, 0.003, 0.01, 0.03):
        t0 = time.time()
        r = eval_folds(lam, 0.02, 400, "both")
        res["lambda_sweep"][str(lam)] = r
        print(f"lr=0.02 epochs=400 lam={lam}: {r} ({time.time()-t0:.0f}s)", flush=True)
    (HERE / "probe_v3_lr.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
