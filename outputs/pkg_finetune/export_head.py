# -*- coding: utf-8 -*-
"""训练最终线性头（残差式：从原 fc 权重出发，只惩罚偏移量），导出可写回 ONNX 的权重。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/export_head.py            # 全量 294 行（部署）
  .venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/export_head.py --train-folds 1,2,3   # 留出 fold0（干净评测）

配方（由 experiment.py 的时间分块 CV 选出）：
- 特征：现有分类器 /net/Flatten_output_0（1024 维）；
- 训练样本：每条标注 × 旋转（桌面 0/90/180/270、手牌 0/180）× 角度抖动（-15/0/+15°）；
- 标准化（均值/方差取训练行）+ 残差 softmax 线性头（W = W_orig + Δ，L2 只惩罚 Δ，λ=0.003，Adam 400 轮）。
"""
from __future__ import annotations

import argparse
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
from probe_cv import T2I, TILE_CLASSES  # noqa: E402
from experiment import train_head  # noqa: E402

LAM = 0.003
EPOCHS = 400
LR = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-folds", default="0,1,2,3", help="参与训练的 fold 列表（逗号分隔）")
    ap.add_argument("--out", default="head_weights.npz", help="输出权重文件名（相对本目录）")
    args = ap.parse_args()
    train_folds = {int(x) for x in args.train_folds.split(",") if x.strip() != ""}

    data = np.load(HERE / "features.npz")
    F, VM = data["F"].astype(np.float64), data["VM"]
    rows = list(csv.DictReader(open(HERE / "rows.csv", encoding="utf-8-sig")))
    n = len(rows)
    li_of, deg_of = VM[:, 0], VM[:, 2]
    tile_idx = np.array([T2I[r["tile"]] for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])
    tr_rows = np.where(np.isin(fold, sorted(train_folds)))[0]
    tr_feats = [np.where(li_of == i)[0] for i in tr_rows]

    idx = np.concatenate(tr_feats)
    mu = F[idx].mean(axis=0)
    sd = F[idx].std(axis=0) + 1e-6
    X = (F[idx] - mu) / sd
    y = np.concatenate([np.full(len(tr_feats[k]), tile_idx[i]) for k, i in enumerate(tr_rows)])
    print(f"train rows={len(tr_rows)} samples={len(idx)} lam={LAM}")

    m = onnx.load(str(ROOT / "models" / "mahjong-cls-ed-s-224.onnx"))
    W0 = numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.weight"][0]).astype(np.float64).reshape(34, 1024)
    b0 = numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.bias"][0]).astype(np.float64)
    # 原头映射到标准化特征空间
    W0z = W0.T * sd[:, None]
    b0z = b0 - (mu / sd) @ W0.T
    W, b = train_head(X, y, LAM, W0=W0z, b0=b0z, epochs=EPOCHS, lr=LR)

    # 还原到原始特征空间：logits = f @ W_eff.T + b_eff
    W_eff = (W / sd[:, None]).T            # (34,1024)
    b_eff = b - (mu / sd) @ W              # (34,)
    np.savez_compressed(HERE / args.out, W=W_eff.astype(np.float32), b=b_eff.astype(np.float32),
                        mu=mu.astype(np.float32), sd=sd.astype(np.float32),
                        lam=LAM, train_folds=np.array(sorted(train_folds)), n_train_rows=len(tr_rows))
    # 自检：原始空间 logits 与标准化空间一致
    err = np.abs((F[idx][:50] @ W_eff.T + b_eff) - (X[:50] @ W + b)).max()
    print(f"saved {args.out}: W={W_eff.shape} max_space_err={err:.2e}")

    # 训练集/留出行上的分类器级准确率（便于记录）
    eval_mask = deg_of == 0
    eval_feats = [np.where((li_of == i) & eval_mask)[0] for i in range(n)]
    pred = np.array([int(np.argmax((F[eval_feats[i]] @ W_eff.T + b_eff).mean(axis=0))) for i in range(n)])
    ok = pred == tile_idx
    meta = {
        "out": args.out, "train_folds": sorted(train_folds), "n_train_rows": int(len(tr_rows)),
        "lam": LAM, "epochs": EPOCHS, "lr": LR,
        "train_rows_top1": int(ok[np.isin(fold, sorted(train_folds))].sum()),
        "train_rows_n": int(np.isin(fold, sorted(train_folds)).sum()),
        "heldout_rows_top1": int(ok[~np.isin(fold, sorted(train_folds))].sum()),
        "heldout_rows_n": int((~np.isin(fold, sorted(train_folds))).sum()),
    }
    (HERE / (Path(args.out).stem + ".json")).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
