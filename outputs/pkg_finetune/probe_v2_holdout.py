# -*- coding: utf-8 -*-
"""新时段（batch1 7 帧）诚实端到端验证用的两个折模型 + 旧 4 块 CV 对照。

- fold0：训练 = 旧 294 + 新帧前 3 帧（f0304/f0306/f0308），测试 = 后 4 帧（f0310/f0315/f0319/f0320）
- fold1：训练 = 旧 294 + 新帧后 4 帧，测试 = 前 3 帧
输出 head_weights_v2_fold0.npz / head_weights_v2_fold1.npz（W/b 与原模型同契约，可直接 make_probe_model.py）。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/probe_v2_holdout.py
"""
from __future__ import annotations

import csv
import json
import sys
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

LAM = 0.003
EPOCHS = 400
LR = 0.05


def main():
    data = np.load(HERE / "features_v2.npz")
    F, VM = data["F"].astype(np.float64), data["VM"]
    rows = list(csv.DictReader(open(HERE / "rows_v2.csv", encoding="utf-8-sig")))
    n = len(rows)
    li_of, deg_of = VM[:, 0], VM[:, 2]
    eval_mask = deg_of == 0
    tile_idx = np.array([T2I[r["tile"]] for r in rows])
    seg = np.array([r["segment"] for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])
    frames = [r["frame"] for r in rows]
    t_ms = np.array([int(r["t_ms"]) for r in rows])
    train_feats = [np.where(li_of == i)[0] for i in range(n)]
    eval_feats = [np.where((li_of == i) & eval_mask)[0] for i in range(n)]

    m = onnx.load(str(ROOT / "models" / "mahjong-cls-ed-s-224.onnx"))
    W0 = numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.weight"][0]).astype(np.float64).reshape(34, 1024)
    b0 = numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.bias"][0]).astype(np.float64)

    def fit(train_rows):
        idx = np.concatenate([train_feats[i] for i in train_rows])
        mu = F[idx].mean(axis=0)
        sd = F[idx].std(axis=0) + 1e-6
        X = (F[idx] - mu) / sd
        y = np.concatenate([np.full(len(train_feats[i]), tile_idx[i]) for i in train_rows])
        W, b = train_head(X, y, LAM, W0=W0.T * sd[:, None], b0=b0 - (mu / sd) @ W0.T, epochs=EPOCHS, lr=LR)
        return (W / sd[:, None]).T, b - (mu / sd) @ W

    def top1(W_eff, b_eff, rows_idx):
        ok = 0
        for i in rows_idx:
            p = int(np.argmax((F[eval_feats[i]] @ W_eff.T + b_eff).mean(axis=0)))
            ok += int(p == tile_idx[i])
        return int(ok), len(rows_idx)

    idx_old = np.where(seg == "old")[0]
    idx_new = np.where(seg == "new")[0]
    new_frames = sorted({(frames[i], t_ms[i]) for i in idx_new}, key=lambda x: (x[1], x[0]))
    half = len(new_frames) // 2
    half_of = {f: (0 if k < half else 1) for k, (f, _) in enumerate(new_frames)}
    out = {"new_frames_sorted": [f for f, _ in new_frames], "fold_of_frame": half_of}
    for h in (0, 1):
        tr_new = [i for i in idx_new if half_of[frames[i]] != h]
        te_new = [i for i in idx_new if half_of[frames[i]] == h]
        W_eff, b_eff = fit(np.concatenate([idx_old, np.array(tr_new)]))
        np.savez_compressed(HERE / f"head_weights_v2_fold{h}.npz",
                            W=W_eff.astype(np.float32), b=b_eff.astype(np.float32), lam=LAM)
        ok_new, n_new = top1(W_eff, b_eff, te_new)
        ok_old, n_old = top1(W_eff, b_eff, idx_old)
        out[f"fold{h}"] = {"train_new_frames": sorted({frames[i] for i in tr_new}),
                           "test_new_frames": sorted({frames[i] for i in te_new}),
                           "test_new_top1": [ok_new, n_new], "old_insample": [ok_old, n_old]}
        print(f"fold{h}: test_new {ok_new}/{n_new}  old(in-sample) {ok_old}/{n_old}")

    # 旧 4 块 CV 对照（只用旧 294，残差 λ=0.003）——确认与历史 236/294 同口径
    old_uniq = sorted({(frames[i], t_ms[i]) for i in idx_old}, key=lambda x: (x[1], x[0]))
    blk_of = {f: (k * 4) // len(old_uniq) for k, (f, _) in enumerate(old_uniq)}
    ok = 0
    for g in range(4):
        te = [i for i in idx_old if blk_of[frames[i]] == g]
        tr = [i for i in idx_old if blk_of[frames[i]] != g]
        W_eff, b_eff = fit(np.array(tr))
        o, _ = top1(W_eff, b_eff, te)
        ok += o
    out["old_timeblock4_probe"] = [ok, len(idx_old)]
    print(f"旧 4 块 CV（只用旧 294）: {ok}/{len(idx_old)}")
    (HERE / "probe_v2_holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
