# -*- coding: utf-8 -*-
"""训练"是否牌面"门：numpy 手写 L2 逻辑回归 + 2 折（按时间）交叉验证。
输出 OOF AUC、召回≥98% 阈值下的非牌拦截率、各阈值(0.3/0.4/0.5)的 FP 拦截 vs 真牌误拒，
并把最终模型（在全量上训练）存成 model_gate.json 供 tile_gate.py 加载。CPU，无需锁。"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

OUT = Path(r"D:\AI-Projects\mahjong_ai_v1\outputs/handoff_1226/C_perception_r2")
d = np.load(OUT / "dataset.npz", allow_pickle=True)
X = d["X"].astype(np.float32); y = d["y"].astype(np.int32); fold = d["fold"].astype(np.int32)
FEAT_NAMES = ["face_fraction", "aspect", "sharpness", "brightness", "contrast"]
N = X.shape[1]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train_lr(Xtr, ytr, l2=1e-3, iters=3000, lr=0.2):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-6] = 1.0
    Z = (Xtr - mu) / sd
    Z = np.hstack([Z, np.ones((Z.shape[0], 1), np.float32)])
    w = np.zeros(Z.shape[1], np.float32)
    n = Z.shape[0]
    pos = int(ytr.sum()); neg = n - pos
    # 类别权重平衡
    wpos = (n / (2.0 * max(pos, 1))); wneg = (n / (2.0 * max(neg, 1)))
    cw = np.where(ytr == 1, wpos, wneg).astype(np.float32)
    for _ in range(iters):
        p = sigmoid(Z @ w)
        g = (Z.T @ (p - ytr)) / n + l2 * w
        g[-1] -= l2 * w[-1]  # 偏置不正则
        w -= lr * g
    return w, mu, sd


def predict(Xe, w, mu, sd):
    Z = (Xe - mu) / sd
    Z = np.hstack([Z, np.ones((Z.shape[0], 1), np.float32)])
    return sigmoid(Z @ w)


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores), np.float64)
    s = np.asarray(scores)[order]
    # 处理并列：平均秩
    i = 0
    r = np.empty(len(scores), np.float64)
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        avg = (i + j) / 2.0 + 1
        r[i:j + 1] = avg
        i = j + 1
    ranks[order] = r
    pos = labels == 1; npos = int(pos.sum()); nneg = int((~pos).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    return (ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def main():
    # 2 折 OOF
    oof = np.zeros(len(y), np.float32)
    fold_auc = {}
    for f in (0, 1):
        tr = fold != f; te = fold == f
        w, mu, sd = train_lr(X[tr], y[tr])
        p = predict(X[te], w, mu, sd)
        oof[te] = p
        fold_auc[f"fold{f}_auc"] = round(auc(p, y[te]), 4)
        fold_auc[f"fold{f}_n"] = int(te.sum())
    oof_auc = round(auc(oof, y), 4)

    # 阈值扫描：真牌召回>=98% 的最高拦截
    pos = y == 1; neg = ~pos
    scan = []
    for thr in np.round(np.arange(0.02, 0.99, 0.02), 2):
        rec = float((oof[pos] >= thr).mean()); rej = float((oof[neg] < thr).mean())
        scan.append({"thr": float(thr), "recall": round(rec, 4), "reject": round(rej, 4)})
    best = None
    for s in scan:
        if s["recall"] >= 0.98:
            if best is None or s["reject"] > best["reject"]:
                best = s
    # 指定阈值表
    table = {}
    for thr in (0.3, 0.4, 0.5):
        rec = float((oof[pos] >= thr).mean()); rej = float((oof[neg] < thr).mean())
        table[str(thr)] = {"真牌召回": round(rec, 4), "真牌误拒数": int((oof[pos] < thr).sum()),
                           "非牌拦截率": round(rej, 4), "拦截非牌数": int((oof[neg] < thr).sum()),
                           "非牌总数": int(neg.sum()), "真牌总数": int(pos.sum())}

    # 最终模型（全量训练）
    w, mu, sd = train_lr(X, y)
    if best and best["reject"] > 0:
        thr_final = best["thr"]
    else:
        thr_final = 0.3
    model = {"version": 1, "feat_dim": int(N), "feat_names": FEAT_NAMES,
             "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(),
             "threshold": float(thr_final),
             "feature_source": "row_fields",
             "scales": {"sharpness": 1000.0, "brightness": 255.0, "contrast": 255.0},
             "train_n": int(len(d["y"])), "trained_at": "C_perc_r2"}
    (OUT / "model_gate.json").write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")

    res = {"oof_auc": oof_auc, "fold_auc": fold_auc, "recall98_threshold": best,
           "threshold_table": table, "final_threshold": thr_final,
           "n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
           "neg_by_src_learn": 9, "scan": scan}
    (OUT / "gate_cv.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("OOF AUC:", oof_auc, "| per-fold:", json.dumps(fold_auc, ensure_ascii=False))
    print("recall>=98% best:", json.dumps(best, ensure_ascii=False))
    print("threshold table:", json.dumps(table, ensure_ascii=False, indent=2))
    print("final threshold:", thr_final)


if __name__ == "__main__":
    main()
