# -*- coding: utf-8 -*-
"""扩展标注集 v3（labels_v3：old 294 + b1 163 + b2 535 = 992 条 / 94 帧）的探针训练与诚实评估。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/probe_v3.py

口径（分类器级：dump 配对框裁剪特征，eval 变体平均）：
- base / v1（仅 old 294，head_weights.npz）/ v2（old+b1 457，head_weights_v2.npz）直接复用权重；
- probe_v3：old+b1+b2 992 条训练（样本内上限，仅参考）；
- 5 段时间分块 CV：old+b2 按时间 4 块 + b1(300s) 1 块，每折留出一整块；
- 诚实留出：
  - b2 留出：train old+b1（= v2 部署头）→ test b2 535；另做 b2 块内 2 折（old+b1+另半 b2 → 这半 b2）；
  - b1 留出：train old+b2 → test b1 163；另做 b1 2 折（old+b2+另半 b1 → 这半 b1，对齐 v2 的 147/163 口径）；
- 保存 head_weights_v3.npz（W/b 全量、W_b1 训练 old+b2、W_b2 训练 old+b1）与 b2 两折权重 head_weights_v3_b2fold{0,1}.npz。
- 训练超参（稳定性修正）：Adam lr=0.02、400 轮、λ=0.03；见 probe_v3_lr.json（lr=0.05 对 1e-12 扰动敏感、会混沌振荡）。
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from experiment import train_head  # noqa: E402
from probe_cv import T2I, TILE_CLASSES  # noqa: E402

LAM = 0.03
EPOCHS = 400
LR = 0.02


def main():
    data = np.load(HERE / "features_v3.npz")
    F, P, VM = data["F"].astype(np.float64), data["P"].astype(np.float64), data["VM"]
    rows = list(csv.DictReader(open(HERE / "rows_v3.csv", encoding="utf-8-sig")))
    n = len(rows)
    li_of, deg_of = VM[:, 0], VM[:, 2]
    eval_mask = deg_of == 0
    tile_idx = np.array([T2I[r["tile"]] for r in rows])
    seg = np.array([r["segment"] for r in rows])
    frames = [r["frame"] for r in rows]
    t_ms = np.array([int(r["t_ms"]) for r in rows])
    kind = np.array([r["kind"] for r in rows])
    orient = np.array([r["orient"] for r in rows])

    eval_feats = [np.where((li_of == i) & eval_mask)[0] for i in range(n)]
    train_feats = [np.where(li_of == i)[0] for i in range(n)]

    m = onnx.load(str(ROOT / "models" / "mahjong-cls-ed-s-224.onnx"))
    W0 = numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.weight"][0]).astype(np.float64).reshape(34, 1024)
    b0 = numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.bias"][0]).astype(np.float64)

    def base_preds(idx):
        out = np.zeros(len(idx), dtype=int)
        for k, i in enumerate(idx):
            out[k] = int(np.argmax(P[eval_feats[i]].mean(axis=0)))
        return out

    def train_probe(train_rows, lam=LAM):
        idx = np.concatenate([train_feats[i] for i in train_rows])
        mu = F[idx].mean(axis=0)
        sd = F[idx].std(axis=0) + 1e-6
        X = (F[idx] - mu) / sd
        y = np.concatenate([np.full(len(train_feats[i]), tile_idx[i]) for i in train_rows])
        W, b = train_head(X, y, lam, W0=W0.T * sd[:, None], b0=b0 - (mu / sd) @ W0.T, epochs=EPOCHS, lr=LR)
        return (W / sd[:, None]).T, b - (mu / sd) @ W

    def probe_preds(W_eff, b_eff, idx):
        out = np.zeros(len(idx), dtype=int)
        for k, i in enumerate(idx):
            out[k] = int(np.argmax((F[eval_feats[i]] @ W_eff.T + b_eff).mean(axis=0)))
        return out

    def acc(pred, idx):
        return int((pred == tile_idx[idx]).sum())

    idx_all = np.arange(n)
    idx_old = np.where(seg == "old")[0]
    idx_b1 = np.where(seg == "b1")[0]
    idx_b2 = np.where(seg == "b2")[0]
    res = {}

    # ---- 1) 已有头：base / v1 / v2 ----
    b_all = base_preds(idx_all)
    w1 = np.load(HERE / "head_weights.npz")
    w2 = np.load(HERE / "head_weights_v2.npz")
    p_v1 = probe_preds(w1["W"].astype(np.float64), w1["b"].astype(np.float64), idx_all)
    p_v2 = probe_preds(w2["W"].astype(np.float64), w2["b"].astype(np.float64), idx_all)

    def by_seg(pred):
        return {"old": acc(pred[idx_old], idx_old), "b1": acc(pred[idx_b1], idx_b1),
                "b2": acc(pred[idx_b2], idx_b2), "all": acc(pred, idx_all)}

    res["base"] = {**by_seg(b_all), "n": {"old": len(idx_old), "b1": len(idx_b1), "b2": len(idx_b2)}}
    res["probe_v1"] = by_seg(p_v1)
    res["probe_v2"] = by_seg(p_v2)

    # ---- 2) v3 全量（样本内上限） ----
    W_v3, b_v3 = train_probe(idx_all)
    p_v3 = probe_preds(W_v3, b_v3, idx_all)
    res["probe_v3_insample"] = by_seg(p_v3)
    print("== 分类器级 Top1 ==")
    for name in ("base", "probe_v1", "probe_v2", "probe_v3_insample"):
        d = res[name]
        print(f"  {name:18s} old {d['old']}/{len(idx_old)}  b1 {d['b1']}/{len(idx_b1)}  "
              f"b2 {d['b2']}/{len(idx_b2)}  all {d['all']}/{n}")

    # ---- 3) 5 段时间分块 CV（old+b2 4 块 + b1 1 块） ----
    non_b1 = sorted({(frames[i], t_ms[i]) for i in range(n) if seg[i] != "b1"}, key=lambda x: (x[1], x[0]))
    blk_of_frame = {f: (k * 4) // len(non_b1) for k, (f, _) in enumerate(non_b1)}
    blk = np.array([4 if seg[i] == "b1" else blk_of_frame[frames[i]] for i in range(n)])
    pred_cv = np.zeros(n, dtype=int)
    pred_cv_base = np.zeros(n, dtype=int)
    per_blk = {}
    for g in sorted(set(blk.tolist())):
        tr = np.where(blk != g)[0]
        te = np.where(blk == g)[0]
        Wg, bg = train_probe(tr)
        pred_cv[te] = probe_preds(Wg, bg, te)
        pred_cv_base[te] = base_preds(te)
        per_blk[int(g)] = {
            "n": int(len(te)), "probe": acc(pred_cv[te], te), "base": acc(pred_cv_base[te], te),
            "old_n": int((seg[te] == "old").sum()), "b1_n": int((seg[te] == "b1").sum()),
            "b2_n": int((seg[te] == "b2").sum()),
            "probe_by_seg": {s: [acc(pred_cv[te][seg[te] == s], te[seg[te] == s]), int((seg[te] == s).sum())]
                             for s in ("old", "b1", "b2") if (seg[te] == s).any()},
            "base_by_seg": {s: [acc(pred_cv_base[te][seg[te] == s], te[seg[te] == s]), int((seg[te] == s).sum())]
                            for s in ("old", "b1", "b2") if (seg[te] == s).any()},
        }
    res["timeblock5"] = {
        "probe": acc(pred_cv, idx_all), "base": acc(pred_cv_base, idx_all), "n": n,
        "old_probe": acc(pred_cv[idx_old], idx_old), "old_base": acc(pred_cv_base[idx_old], idx_old),
        "b1_probe": acc(pred_cv[idx_b1], idx_b1), "b1_base": acc(pred_cv_base[idx_b1], idx_b1),
        "b2_probe": acc(pred_cv[idx_b2], idx_b2), "b2_base": acc(pred_cv_base[idx_b2], idx_b2),
        "per_block": per_blk,
    }
    print("\n== 5 段时间分块 CV（每折留出一整块）==")
    print(f"  probe {acc(pred_cv, idx_all)}/{n} = {acc(pred_cv, idx_all)/n*100:.1f}%  "
          f"(old {res['timeblock5']['old_probe']}/{len(idx_old)}, b1 {res['timeblock5']['b1_probe']}/{len(idx_b1)}, "
          f"b2 {res['timeblock5']['b2_probe']}/{len(idx_b2)})")
    print(f"  base  {acc(pred_cv_base, idx_all)}/{n} = {acc(pred_cv_base, idx_all)/n*100:.1f}%  "
          f"(old {res['timeblock5']['old_base']}/{len(idx_old)}, b1 {res['timeblock5']['b1_base']}/{len(idx_b1)}, "
          f"b2 {res['timeblock5']['b2_base']}/{len(idx_b2)})")
    for g, d in per_blk.items():
        print(f"   block{g} n={d['n']:3d} (old {d['old_n']}, b1 {d['b1_n']}, b2 {d['b2_n']})  "
              f"probe={d['probe']:3d}  base={d['base']:3d}  probe_seg={d['probe_by_seg']}")

    # ---- 4) b2 留出：train old+b1（= v2 部署头）→ test b2 ----
    res["holdout_b2"] = {
        "n": int(len(idx_b2)),
        "base": acc(b_all[idx_b2], idx_b2),
        "probe_v1": acc(p_v1[idx_b2], idx_b2),
        "probe_v2": acc(p_v2[idx_b2], idx_b2),
    }
    print(f"\n== b2 留出（train old+b1 457 → test b2 {len(idx_b2)}）==")
    print(f"  base {res['holdout_b2']['base']}  v1(仅old) {res['holdout_b2']['probe_v1']}  v2(old+b1) {res['holdout_b2']['probe_v2']}")

    # b2 块内 2 折（按时间前后切），对齐 v2 的 new_2fold 口径
    b2_uniq = sorted({(frames[i], t_ms[i]) for i in idx_b2}, key=lambda x: (x[1], x[0]))
    half = len(b2_uniq) // 2
    b2_half = {f: (0 if k < half else 1) for k, (f, _) in enumerate(b2_uniq)}
    pred_b2f = np.zeros(len(idx_b2), dtype=int)
    pred_b2f_base = np.zeros(len(idx_b2), dtype=int)
    for h in (0, 1):
        te_pos = np.array([k for k, i in enumerate(idx_b2) if b2_half[frames[i]] == h])
        tr_rows = np.concatenate([idx_old, idx_b1, np.array([i for k, i in enumerate(idx_b2) if b2_half[frames[i]] != h])])
        Wh, bh = train_probe(tr_rows)
        np.savez_compressed(HERE / f"head_weights_v3_b2fold{h}.npz",
                            W=Wh.astype(np.float32), b=bh.astype(np.float32), lam=LAM)
        te_rows = idx_b2[te_pos]
        pred_b2f[te_pos] = probe_preds(Wh, bh, te_rows)
        pred_b2f_base[te_pos] = base_preds(te_rows)
    res["b2_2fold"] = {"probe": int((pred_b2f == tile_idx[idx_b2]).sum()),
                       "base": int((pred_b2f_base == tile_idx[idx_b2]).sum()), "n": int(len(idx_b2))}
    print(f"== b2 块内 2 折（old+b1+另半 b2 → 这半 b2）==\n  probe {res['b2_2fold']['probe']}/{len(idx_b2)}  "
          f"base {res['b2_2fold']['base']}/{len(idx_b2)}")

    # ---- 5) b1 留出：train old+b2 → test b1 ----
    W_b1, b_b1 = train_probe(np.concatenate([idx_old, idx_b2]))
    p_b1hold = probe_preds(W_b1, b_b1, idx_b1)
    res["holdout_b1"] = {"n": int(len(idx_b1)), "base": acc(b_all[idx_b1], idx_b1),
                         "probe_v2": acc(p_v2[idx_b1], idx_b1),
                         "probe_old_b2": acc(p_b1hold, idx_b1)}
    print(f"\n== b1 留出（train old+b2 829 → test b1 {len(idx_b1)}）==")
    print(f"  base {res['holdout_b1']['base']}  v2(old+b1 样本内) {res['holdout_b1']['probe_v2']}  "
          f"probe(old+b2) {res['holdout_b1']['probe_old_b2']}")

    # b1 2 折（train old+b2+另半 b1 → 这半 b1），与 v2 new_2fold 同口径
    b1_uniq = sorted({(frames[i], t_ms[i]) for i in idx_b1}, key=lambda x: (x[1], x[0]))
    half1 = len(b1_uniq) // 2
    b1_half = {f: (0 if k < half1 else 1) for k, (f, _) in enumerate(b1_uniq)}
    pred_b1f = np.zeros(len(idx_b1), dtype=int)
    pred_b1f_base = np.zeros(len(idx_b1), dtype=int)
    for h in (0, 1):
        te_pos = np.array([k for k, i in enumerate(idx_b1) if b1_half[frames[i]] == h])
        tr_rows = np.concatenate([idx_old, idx_b2, np.array([i for k, i in enumerate(idx_b1) if b1_half[frames[i]] != h])])
        Wh, bh = train_probe(tr_rows)
        te_rows = idx_b1[te_pos]
        pred_b1f[te_pos] = probe_preds(Wh, bh, te_rows)
        pred_b1f_base[te_pos] = base_preds(te_rows)
    res["b1_2fold"] = {"probe": int((pred_b1f == tile_idx[idx_b1]).sum()),
                       "base": int((pred_b1f_base == tile_idx[idx_b1]).sum()), "n": int(len(idx_b1))}
    print(f"== b1 块内 2 折（old+b2+另半 b1 → 这半 b1）==\n  probe {res['b1_2fold']['probe']}/{len(idx_b1)}  "
          f"base {res['b1_2fold']['base']}/{len(idx_b1)}")

    # ---- 6) 混淆/分层（b2 留出：base vs v2） ----
    def wrong_pairs(pred, idx):
        c = Counter()
        for k, i in enumerate(idx):
            if pred[k] != tile_idx[i]:
                c[(TILE_CLASSES[tile_idx[i]], TILE_CLASSES[pred[k]])] += 1
        return c

    res["b2_wrong_base"] = [[a, b, c] for (a, b), c in wrong_pairs(b_all[idx_b2], idx_b2).most_common(15)]
    res["b2_wrong_v2"] = [[a, b, c] for (a, b), c in wrong_pairs(p_v2[idx_b2], idx_b2).most_common(15)]
    res["b2_wrong_v3_2fold"] = [[a, b, c] for (a, b), c in wrong_pairs(pred_b2f, idx_b2).most_common(15)]
    print("\n== b2 留出 Top 混淆（base）==", res["b2_wrong_base"][:8])
    print("== b2 留出 Top 混淆（v2）==", res["b2_wrong_v2"][:8])
    for name, msk in (("table", kind[idx_b2] == "table"), ("hand", kind[idx_b2] == "hand"),
                      ("正", orient[idx_b2] == "正"), ("横/斜/倒", orient[idx_b2] != "正")):
        sub = idx_b2[msk]
        if len(sub):
            res.setdefault("b2_strata", {})[name] = {
                "n": int(len(sub)), "base": acc(b_all[sub], sub), "probe_v2": acc(p_v2[sub], sub),
                "probe_v3_2fold": int((pred_b2f[msk] == tile_idx[sub]).sum())}
            print(f"  b2 分层 {name:6s} n={len(sub):3d}  base={acc(b_all[sub], sub):3d}  "
                  f"v2={acc(p_v2[sub], sub):3d}  v3_2fold={res['b2_strata'][name]['probe_v3_2fold']:3d}")

    # 保存权重
    np.savez_compressed(HERE / "head_weights_v3.npz",
                        W=W_v3.astype(np.float32), b=b_v3.astype(np.float32),
                        W_b1=W_b1.astype(np.float32), b_b1=b_b1.astype(np.float32),
                        W_b2=w2["W"].astype(np.float32), b_b2=w2["b"].astype(np.float32),
                        lam=LAM, n_train_rows=n)
    (HERE / "probe_v3.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nwritten probe_v3.json / head_weights_v3.npz / head_weights_v3_b2fold{0,1}.npz")


if __name__ == "__main__":
    main()
