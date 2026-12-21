# -*- coding: utf-8 -*-
"""探针稳健性验证：时间分块 CV（相邻帧不跨折）、A1 固定划分、全量训练（参考上限）。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/validate_probe.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from probe_cv import T2I, TILE_CLASSES, train_softmax  # noqa: E402

LAMS = [1e-4, 3e-4, 1e-3, 3e-3]


def run_cv(F, P, VM, tile_idx, groups, lam, eval_mask, train_feats, eval_feats):
    n = len(tile_idx)
    pred = np.zeros(n, dtype=int)
    for g in sorted(set(groups.tolist())):
        tr = groups != g
        te = groups == g
        tr_idx = np.concatenate([train_feats[i] for i in np.where(tr)[0]])
        mu = F[tr_idx].mean(axis=0)
        sd = F[tr_idx].std(axis=0) + 1e-6
        Xtr = (F[tr_idx] - mu) / sd
        ytr = np.concatenate([np.full(len(train_feats[i]), tile_idx[i]) for i in np.where(tr)[0]])
        W, b = train_softmax(Xtr, ytr, lam)
        for i in np.where(te)[0]:
            Xte = (F[eval_feats[i]] - mu) / sd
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

    base_pred = np.zeros(n, dtype=int)
    for i in range(n):
        p = P[(li_of == i) & eval_mask].mean(axis=0)
        base_pred[i] = int(np.argmax(p))
    base_ok = base_pred == tile_idx
    print(f"基线 top1: {base_ok.sum()}/{n} = {base_ok.mean()*100:.1f}%")

    eval_feats = [np.where((li_of == i) & eval_mask)[0] for i in range(n)]
    train_feats = [np.where(li_of == i)[0] for i in range(n)]

    # 1) 时间分块 CV：按帧的 t_ms 排序切成 4 个连续时间段
    uniq_frames = sorted(set(frames), key=lambda f: (min(t_ms[i] for i in range(n) if frames[i] == f), f))
    nb = 4
    blk_of_frame = {f: (k * nb) // len(uniq_frames) for k, f in enumerate(uniq_frames)}
    blk = np.array([blk_of_frame[f] for f in frames])
    out = {"baseline": int(base_ok.sum()), "n": n}
    for name, groups in (("frame4fold", fold_frame), ("timeblock4", blk)):
        line = {}
        for lam in LAMS:
            pred = run_cv(F, P, VM, tile_idx, groups, lam, eval_mask, train_feats, eval_feats)
            ok = int((pred == tile_idx).sum())
            line[str(lam)] = ok
            print(f"{name} lam={lam:<6g} top1={ok}/{n} = {ok/n*100:.1f}%  (delta {ok - base_ok.sum():+d})")
        out[name] = line

    # 2) 全量训练、样本内（参考上限，非泛化估计）
    for lam in (3e-4, 1e-3):
        tr_idx = np.concatenate(train_feats)
        mu = F[tr_idx].mean(axis=0); sd = F[tr_idx].std(axis=0) + 1e-6
        Xtr = (F[tr_idx] - mu) / sd
        ytr = np.concatenate([np.full(len(train_feats[i]), tile_idx[i]) for i in range(n)])
        W, b = train_softmax(Xtr, ytr, lam)
        pred = np.array([int(np.argmax((((F[eval_feats[i]] - mu) / sd) @ W + b).mean(axis=0))) for i in range(n)])
        ok = int((pred == tile_idx).sum())
        print(f"全量训练(样本内, 仅参考) lam={lam:<6g} top1={ok}/{n}")
        out[f"insample_{lam}"] = ok

    # 3) 按 A1 固定划分（train 251 / val 43）
    a1 = np.array([r.get("split", "") for r in rows]) if "split" in rows[0] else None
    print("rows.csv 无 split 列" if a1 is None else "有 split 列")
    (HERE / "validate_probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written validate_probe.json")


if __name__ == "__main__":
    main()
