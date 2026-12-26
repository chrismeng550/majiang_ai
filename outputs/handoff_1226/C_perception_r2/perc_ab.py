# -*- coding: utf-8 -*-
"""Task 4A 感知层行级 A/B：直接在稠密缓存的检测输出行上跑门（analyze_frame 产出的同一批行字段），
统计各阈值下 FP 非牌框被拦截数(fixed) vs 真牌误拒数(broken)、真牌保留率、非GT框拦截率。纯 CPU。"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong"))
OUT = ROOT / "outputs/handoff_1226/C_perception_r2"
LABELS = ROOT / "outputs/pkg_annot/labels_v4.jsonl"
CACHE = ROOT / "outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl"
MATCH_PX = 45.0
TABLE_ZONES = ("中间出牌区", "上家副露带", "下家副露带", "我副露带")
from mahjong import tile_gate  # noqa: E402


def main():
    gt = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    gt_table: dict[float, list] = {}
    for r in gt:
        t = round(float(r["t_ms"]) / 1000.0, 2)
        if str(r.get("zone")) in TABLE_ZONES and str(r.get("tile")) not in ("", "未知", "None"):
            gt_table.setdefault(t, []).append(r)
    gt_times = sorted(gt_table)
    items = pickle.loads(CACHE.read_bytes())
    model = tile_gate.load()

    rows = []  # (p, is_real)
    for it in items:
        t = round(float(it["t"]), 2)
        near = [tt for tt in gt_times if abs(tt - t) <= 0.6]
        if not near:
            continue
        gtrs = gt_table[min(near, key=lambda x: abs(x - t))]
        for r in it.get("rows") or []:
            box = r.get("box") or []
            if len(box) < 4:
                continue
            p = tile_gate.score_row(r, model)
            if p is None:
                continue
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            real = any((float(g["cx"]) - cx) ** 2 + (float(g["cy"]) - cy) ** 2 <= MATCH_PX ** 2 for g in gtrs)
            rows.append((p, real))
    P = np.array([p for p, _ in rows]); R = np.array([r for _, r in rows])
    n_real = int(R.sum()); n_fp = int((~R).sum())
    out = {"n_real_rows": n_real, "n_fp_rows": n_fp, "thresholds": {}}
    print(f"感知层候选行：真牌行={n_real} 非牌行={n_fp}（有GT覆盖帧）")

    def auc(scores, labels):
        order = np.argsort(scores); s = scores[order]; r = np.empty(len(s), float); i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            r[i:j + 1] = (i + j) / 2.0 + 1; i = j + 1
            # guard
        ranks = np.empty(len(s)); ranks[order] = r
        pos = labels; npos = int(pos.sum()); nneg = int((~pos).sum())
        return (ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    auc_val = round(auc(P, R.astype(bool)), 4)
    out["row_auc"] = auc_val
    print("行级 AUC(真牌 vs 非牌):", auc_val)

    for thr in (0.12, 0.3, 0.4, 0.5):
        drop = P < thr
        broken = int((drop & R).sum())
        fixed = int((drop & ~R).sum())
        keep_real = n_real - broken
        out["thresholds"][str(thr)] = {
            "真牌保留率": round(keep_real / max(1, n_real), 4),
            "真牌误拒数broken": broken,
            "非牌拦截数fixed": fixed,
            "非牌拦截率": round(fixed / max(1, n_fp), 4),
        }
        print(f"  thr={thr}: 真牌保留 {keep_real/n_real:.3f} broken={broken} | 拦截非牌 {fixed} ({fixed/n_fp:.3f})")

    (OUT / "perc_ab.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote perc_ab.json")


if __name__ == "__main__":
    main()
