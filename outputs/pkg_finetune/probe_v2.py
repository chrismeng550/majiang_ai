# -*- coding: utf-8 -*-
"""扩展标注集（labels_v2：旧 294 条 + batch1 新时段 163 条）的探针训练与诚实评估。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/probe_v2.py

口径（都是分类器级：用 dump 配对框裁剪出的特征，eval 变体取平均）：
- base：原版 ONNX 分类器头；
- probe_old：只用旧 294 条训练（= 当前部署配方，λ=0.003 残差头）→ 在 new 163 条上是跨时段留出；
- probe_v2：旧 + new 457 条训练（样本内，仅参考上限）；
- 5 段时间分块 CV：旧 4 块 + new 1 块，每折用其余 4 块训练、残差 λ=0.003；
- 跨时段迁移：train old→test new、train new→test old；
- new 块内 2 折（按时间前后切）：train old + 另半 new → test 这半 new；
- 诊断：base 与 probe 的平均 logits 在 new 留出上的表现。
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

LAM = 0.003
EPOCHS = 400
LR = 0.05


def main():
    data = np.load(HERE / "features_v2.npz")
    F, P, VM = data["F"].astype(np.float64), data["P"].astype(np.float64), data["VM"]
    rows = list(csv.DictReader(open(HERE / "rows_v2.csv", encoding="utf-8-sig")))
    n = len(rows)
    li_of, deg_of = VM[:, 0], VM[:, 2]
    eval_mask = deg_of == 0
    tile_idx = np.array([T2I[r["tile"]] for r in rows])
    seg = np.array([r["segment"] for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])
    frames = [r["frame"] for r in rows]
    t_ms = np.array([int(r["t_ms"]) for r in rows])
    kind = np.array([r["kind"] for r in rows])
    orient = np.array([r["orient"] for r in rows])
    zone = np.array([r["zone"] for r in rows])

    eval_feats = [np.where((li_of == i) & eval_mask)[0] for i in range(n)]
    train_feats = [np.where(li_of == i)[0] for i in range(n)]

    # 原版头
    m = onnx.load(str(ROOT / "models" / "mahjong-cls-ed-s-224.onnx"))
    W0 = numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.weight"][0]).astype(np.float64).reshape(34, 1024)
    b0 = numpy_helper.to_array([t for t in m.graph.initializer if t.name == "net.fc.bias"][0]).astype(np.float64)

    def base_preds(idx):
        out = np.zeros(len(idx), dtype=int)
        for k, i in enumerate(idx):
            out[k] = int(np.argmax(P[eval_feats[i]].mean(axis=0)))
        return out

    def base_logits(idx):
        out = np.zeros((len(idx), 34))
        for k, i in enumerate(idx):
            out[k] = (F[eval_feats[i]] @ W0.T + b0).mean(axis=0)
        return out

    def train_probe(train_rows, lam=LAM):
        idx = np.concatenate([train_feats[i] for i in train_rows])
        mu = F[idx].mean(axis=0)
        sd = F[idx].std(axis=0) + 1e-6
        X = (F[idx] - mu) / sd
        y = np.concatenate([np.full(len(train_feats[i]), tile_idx[i]) for i in train_rows])
        W0z = W0.T * sd[:, None]
        b0z = b0 - (mu / sd) @ W0.T
        W, b = train_head(X, y, lam, W0=W0z, b0=b0z, epochs=EPOCHS, lr=LR)
        W_eff = (W / sd[:, None]).T
        b_eff = b - (mu / sd) @ W
        return W_eff, b_eff

    def probe_preds(W_eff, b_eff, idx):
        out = np.zeros(len(idx), dtype=int)
        for k, i in enumerate(idx):
            out[k] = int(np.argmax((F[eval_feats[i]] @ W_eff.T + b_eff).mean(axis=0)))
        return out

    def probe_logits(W_eff, b_eff, idx):
        out = np.zeros((len(idx), 34))
        for k, i in enumerate(idx):
            out[k] = (F[eval_feats[i]] @ W_eff.T + b_eff).mean(axis=0)
        return out

    idx_all = np.arange(n)
    idx_old = np.where(seg == "old")[0]
    idx_new = np.where(seg == "new")[0]
    res = {}

    def acc(pred, idx):
        return int((pred == tile_idx[idx]).sum())

    # ---- 1) base / probe_old / probe_v2 ----
    b_all = base_preds(idx_all)
    res["base"] = {"old": acc(b_all[idx_old], idx_old), "old_n": len(idx_old),
                   "new": acc(b_all[idx_new], idx_new), "new_n": len(idx_new),
                   "all": acc(b_all, idx_all)}
    W_old, b_old = train_probe(idx_old)
    p_old_all = probe_preds(W_old, b_old, idx_all)
    res["probe_old"] = {"old": acc(p_old_all[idx_old], idx_old), "new": acc(p_old_all[idx_new], idx_new),
                        "all": acc(p_old_all, idx_all)}
    W_v2, b_v2 = train_probe(idx_all)
    p_v2_all = probe_preds(W_v2, b_v2, idx_all)
    res["probe_v2_insample"] = {"old": acc(p_v2_all[idx_old], idx_old), "new": acc(p_v2_all[idx_new], idx_new),
                                "all": acc(p_v2_all, idx_all)}

    print("== 分类器级 Top1 ==")
    for name in ("base", "probe_old", "probe_v2_insample"):
        d = res[name]
        print(f"  {name:18s} old {d['old']}/{len(idx_old)}  new {d['new']}/{len(idx_new)}  all {d['all']}/{n}")

    # ---- 2) 5 段时间分块 CV（old 4 块 + new 块） ----
    uniq_old = sorted({(frames[i], t_ms[i]) for i in idx_old}, key=lambda x: (x[1], x[0]))
    blk_of_frame = {f: (k * 4) // len(uniq_old) for k, (f, _) in enumerate(uniq_old)}
    blk = np.array([4 if seg[i] == "new" else blk_of_frame[frames[i]] for i in range(n)])
    pred_cv = np.zeros(n, dtype=int)
    pred_cv_base = np.zeros(n, dtype=int)
    per_blk = {}
    for g in sorted(set(blk.tolist())):
        tr = np.where(blk != g)[0]
        te = np.where(blk == g)[0]
        Wg, bg = train_probe(tr)
        pred_cv[te] = probe_preds(Wg, bg, te)
        pred_cv_base[te] = base_preds(te)
        per_blk[int(g)] = {"n": int(len(te)), "probe": acc(pred_cv[te], te),
                           "base": acc(pred_cv_base[te], te),
                           "segment": "new" if g == 4 else "old"}
    res["timeblock5"] = {
        "probe": acc(pred_cv, idx_all), "base": acc(pred_cv_base, idx_all), "n": n,
        "old_probe": acc(pred_cv[idx_old], idx_old), "old_base": acc(pred_cv_base[idx_old], idx_old),
        "new_probe": acc(pred_cv[idx_new], idx_new), "new_base": acc(pred_cv_base[idx_new], idx_new),
        "per_block": per_blk,
    }
    print("\n== 5 段时间分块 CV（每折留出一整块）==")
    print(f"  probe {acc(pred_cv, idx_all)}/{n} = {acc(pred_cv, idx_all)/n*100:.1f}%  "
          f"(old {acc(pred_cv[idx_old], idx_old)}/{len(idx_old)}, new {acc(pred_cv[idx_new], idx_new)}/{len(idx_new)})")
    print(f"  base  {acc(pred_cv_base, idx_all)}/{n} = {acc(pred_cv_base, idx_all)/n*100:.1f}%  "
          f"(old {acc(pred_cv_base[idx_old], idx_old)}/{len(idx_old)}, new {acc(pred_cv_base[idx_new], idx_new)}/{len(idx_new)})")
    for g, d in per_blk.items():
        print(f"   block{g} ({d['segment']}) n={d['n']:3d}  probe={d['probe']:3d}  base={d['base']:3d}")

    # ---- 3) 跨时段迁移：train new -> test old ----
    W_new, b_new = train_probe(idx_new)
    p_new_all = probe_preds(W_new, b_new, idx_all)
    res["train_new_test_old"] = {"old": acc(p_new_all[idx_old], idx_old), "old_n": len(idx_old),
                                 "new": acc(p_new_all[idx_new], idx_new)}
    print(f"\n== 跨时段迁移 ==\n  train new({len(idx_new)}) -> test old: {res['train_new_test_old']['old']}/{len(idx_old)}"
          f"（train new 样本内 {res['train_new_test_old']['new']}/{len(idx_new)}）")
    print(f"  train old({len(idx_old)}) -> test new: {res['probe_old']['new']}/{len(idx_new)}")

    # ---- 4) new 块内 2 折（按时间前后切） ----
    new_uniq = sorted({(frames[i], t_ms[i]) for i in idx_new}, key=lambda x: (x[1], x[0]))
    half = len(new_uniq) // 2
    new_half = {f: (0 if k < half else 1) for k, (f, _) in enumerate(new_uniq)}
    pred_n2 = np.zeros(len(idx_new), dtype=int)
    pred_n2_base = np.zeros(len(idx_new), dtype=int)
    for h in (0, 1):
        te_pos = np.array([k for k, i in enumerate(idx_new) if new_half[frames[i]] == h])
        tr_rows = np.concatenate([idx_old, np.array([i for k, i in enumerate(idx_new) if new_half[frames[i]] != h])])
        Wh, bh = train_probe(tr_rows)
        te_rows = idx_new[te_pos]
        pred_n2[te_pos] = probe_preds(Wh, bh, te_rows)
        pred_n2_base[te_pos] = base_preds(te_rows)
    res["new_2fold"] = {"probe": int((pred_n2 == tile_idx[idx_new]).sum()), "base": int((pred_n2_base == tile_idx[idx_new]).sum()),
                        "n": int(len(idx_new))}
    print(f"\n== new 块内 2 折（train old + 另半 new -> test 这半 new）==")
    print(f"  probe {res['new_2fold']['probe']}/{len(idx_new)}  base {res['new_2fold']['base']}/{len(idx_new)}")

    # ---- 5) 诊断：base 与 probe_old 平均 logits 在 new 留出 ----
    zb = base_logits(idx_new)
    zp = probe_logits(W_old, b_old, idx_new)
    for w in (0.25, 0.5, 0.75):
        pred = np.argmax((1 - w) * zb + w * zp, axis=1)
        res.setdefault("ens_new", {})[str(w)] = int((pred == tile_idx[idx_new]).sum())
    print("\n== new 留出上 base/probe_old logits 加权（w=probe 权重）==")
    print("  ", res["ens_new"], f"base={res['base']['new']} probe_old={res['probe_old']['new']}")

    # ---- 6) 混淆/分层 ----
    def wrong_pairs(pred, idx):
        c = Counter()
        for k, i in enumerate(idx):
            if pred[k] != tile_idx[i]:
                c[(TILE_CLASSES[tile_idx[i]], TILE_CLASSES[pred[k]])] += 1
        return c

    wp_base = wrong_pairs(b_all[idx_new], idx_new)
    wp_old = wrong_pairs(p_old_all[idx_new], idx_new)
    res["new_wrong_base"] = [[a, b, c] for (a, b), c in wp_base.most_common(12)]
    res["new_wrong_probe_old"] = [[a, b, c] for (a, b), c in wp_old.most_common(12)]
    print("\n== new 留出 Top 混淆（base）==", res["new_wrong_base"][:8])
    print("== new 留出 Top 混淆（probe_old）==", res["new_wrong_probe_old"][:8])

    for name, m in (("table", kind[idx_new] == "table"), ("hand", kind[idx_new] == "hand"),
                    ("正", orient[idx_new] == "正"), ("横/斜/倒", orient[idx_new] != "正")):
        sub = idx_new[m]
        if len(sub):
            print(f"  new 分层 {name:6s} n={len(sub):3d}  base={acc(b_all[sub], sub):3d}  probe_old={acc(p_old_all[sub], sub):3d}")
            res.setdefault("new_strata", {})[name] = {
                "n": int(len(sub)), "base": acc(b_all[sub], sub), "probe_old": acc(p_old_all[sub], sub)}

    # 保存权重（部署候选）
    np.savez_compressed(HERE / "head_weights_v2.npz",
                        W=W_v2.astype(np.float32), b=b_v2.astype(np.float32),
                        W_old=W_old.astype(np.float32), b_old=b_old.astype(np.float32),
                        lam=LAM, n_train_rows=n)
    (HERE / "probe_v2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nwritten probe_v2.json / head_weights_v2.npz")


if __name__ == "__main__":
    main()
