# -*- coding: utf-8 -*-
"""分类器微调实验（线性探针）：用 1024 维特征 + 旋转/抖动增强训练新线性头，按帧 4 折 CV。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/probe_cv.py

对比：
- 基线：原 ONNX 分类器（eval 变体=桌面 4 方向 / 手牌 0°/180° 的平均概率 argmax）；
- 探针：标准化后的 1024 维特征 → 34 类 softmax 线性头（L2 正则），训练用全部变体（含 ±15° 抖动）。
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys_path_ok = True
import sys  # noqa: E402
sys.path.insert(0, str(HERE.parents[1]))
from mahjong.vision_auto import CLS_ORDER, class_to_tile  # noqa: E402

TILE_CLASSES = [class_to_tile(c) or "" for c in CLS_ORDER]
T2I = {t: i for i, t in enumerate(TILE_CLASSES)}
LAMBDAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
EPOCHS = 400
LR = 0.05


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_softmax(X, y, lam, epochs=EPOCHS, lr=LR, seed=0):
    n, d = X.shape
    C = 34
    rng = np.random.default_rng(seed)
    W = np.zeros((d, C), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.zeros((n, C), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, epochs + 1):
        P = softmax(X @ W + b)
        G = (P - Y) / n
        gW = X.T @ G + lam * W
        gb = G.sum(axis=0)
        mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW * gW
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb * gb
        mWh = mW / (1 - b1 ** t); vWh = vW / (1 - b2 ** t)
        mbh = mb / (1 - b1 ** t); vbh = vb / (1 - b2 ** t)
        W -= lr * mWh / (np.sqrt(vWh) + eps)
        b -= lr * mbh / (np.sqrt(vbh) + eps)
    return W, b


def main():
    data = np.load(HERE / "features.npz")
    F, P, VM = data["F"].astype(np.float64), data["P"].astype(np.float64), data["VM"]
    rows = list(csv.DictReader(open(HERE / "rows.csv", encoding="utf-8-sig")))
    n_rows = len(rows)
    assert len(rows) == 294
    # VM: (li, rot, deg) 与 F/P 行一一对应
    li_of = VM[:, 0]
    rot_of = VM[:, 1]
    deg_of = VM[:, 2]
    eval_mask = deg_of == 0
    tile_idx = np.array([T2I[r["tile"]] for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])
    kind = np.array([r["kind"] for r in rows])
    orient = np.array([r["orient"] for r in rows])
    zone = np.array([r["zone"] for r in rows])
    frames = np.array([r["frame"] for r in rows])

    # 基线：eval 变体平均概率
    base_pred = np.zeros(n_rows, dtype=int)
    for i in range(n_rows):
        m = (li_of == i) & eval_mask
        p = P[m].mean(axis=0)
        base_pred[i] = int(np.argmax(p))
    base_ok = base_pred == tile_idx

    # 每行 eval 变体的特征索引（用于测试时聚合）
    eval_feats = [np.where((li_of == i) & eval_mask)[0] for i in range(n_rows)]
    train_feats = [np.where(li_of == i)[0] for i in range(n_rows)]

    print(f"rows={n_rows} feats={F.shape} eval_variants={int(eval_mask.sum())}")
    print(f"基线 top1: {base_ok.sum()}/{n_rows} = {base_ok.mean()*100:.1f}%")

    # 标准化参数（每折只用训练行统计，避免泄漏）
    results = {}
    best = None
    for lam in LAMBDAS:
        pred = np.zeros(n_rows, dtype=int)
        for k in range(4):
            tr = fold != k
            te = fold == k
            tr_idx = np.concatenate([train_feats[i] for i in np.where(tr)[0]])
            mu = F[tr_idx].mean(axis=0)
            sd = F[tr_idx].std(axis=0) + 1e-6
            Xtr = (F[tr_idx] - mu) / sd
            ytr = np.concatenate([np.full(len(train_feats[i]), tile_idx[i]) for i in np.where(tr)[0]])
            W, b = train_softmax(Xtr, ytr, lam)
            for i in np.where(te)[0]:
                Xte = (F[eval_feats[i]] - mu) / sd
                logits = Xte @ W + b
                pred[i] = int(np.argmax(logits.mean(axis=0)))
        acc = (pred == tile_idx).mean()
        results[lam] = (acc, pred.copy())
        print(f"lam={lam:<6g} CV top1={int((pred == tile_idx).sum())}/{n_rows} = {acc*100:.1f}%  delta={(pred == tile_idx).sum() - base_ok.sum():+d}")
        if best is None or acc > best[0]:
            best = (acc, lam, pred.copy())

    acc, lam, pred = best
    print(f"\n最优 lam={lam} CV top1={int((pred == tile_idx).sum())}/{n_rows} = {acc*100:.1f}% (基线 {base_ok.sum()})")

    # 分层对比
    strata = {
        "ALL": np.ones(n_rows, dtype=bool),
        "table": kind == "table", "hand": kind == "hand",
        "正": orient == "正", "横": orient == "横", "斜": orient == "斜", "倒": orient == "倒",
        "风牌": np.isin(tile_idx, [T2I[t] for t in ("东风", "南风", "西风", "北风")]),
        "西风": tile_idx == T2I["西风"], "南风": tile_idx == T2I["南风"], "北风": tile_idx == T2I["北风"],
    }
    print("\n分层 top1（基线 -> 探针）:")
    strata_out = {}
    for name, m in strata.items():
        b_ = int(base_ok[m].sum()); p_ = int((pred[m] == tile_idx[m]).sum()); tot = int(m.sum())
        strata_out[name] = {"n": tot, "base": b_, "probe": p_}
        print(f"  {name:4s} n={tot:3d}  base={b_:3d}  probe={p_:3d}  delta={p_ - b_:+d}")

    fixed = [(rows[i]["frame"], rows[i]["tile"], rows[i]["orient"], rows[i]["zone"],
              TILE_CLASSES[base_pred[i]], TILE_CLASSES[pred[i]])
             for i in range(n_rows) if (not base_ok[i]) and pred[i] == tile_idx[i]]
    broken = [(rows[i]["frame"], rows[i]["tile"], rows[i]["orient"], rows[i]["zone"],
               TILE_CLASSES[base_pred[i]], TILE_CLASSES[pred[i]])
              for i in range(n_rows) if base_ok[i] and pred[i] != tile_idx[i]]
    print(f"\n修好 {len(fixed)} 条，改坏 {len(broken)} 条")
    for x in fixed[:25]:
        print("  +", x)
    for x in broken[:25]:
        print("  -", x)

    # 混淆（探针在风牌上的主要错误）
    conf = Counter()
    for i in range(n_rows):
        if pred[i] != tile_idx[i]:
            conf[(TILE_CLASSES[tile_idx[i]], TILE_CLASSES[pred[i]])] += 1
    print("\n探针剩余错误 Top10:", conf.most_common(10))

    out = {
        "n": n_rows, "baseline_top1": int(base_ok.sum()),
        "lambdas": {str(k): int((v[1] == tile_idx).sum()) for k, v in results.items()},
        "best_lambda": lam, "probe_top1": int((pred == tile_idx).sum()),
        "strata": strata_out,
        "fixed": fixed, "broken": broken,
        "confusion_top": [[list(k), v] for k, v in conf.most_common(12)],
    }
    (HERE / "probe_cv.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(HERE / "probe_cases.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "tile", "orient", "zone", "kind", "fold", "base_pred", "probe_pred", "base_ok", "probe_ok"])
        for i in range(n_rows):
            w.writerow([rows[i]["frame"], rows[i]["tile"], rows[i]["orient"], rows[i]["zone"], kind[i], fold[i],
                        TILE_CLASSES[base_pred[i]], TILE_CLASSES[pred[i]], int(base_ok[i]), int(pred[i] == tile_idx[i])])
    print("written probe_cv.json / probe_cases.csv")


if __name__ == "__main__":
    main()
