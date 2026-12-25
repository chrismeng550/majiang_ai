# -*- coding: utf-8 -*-
"""确定性离线实验 v2：有效帧率 → 识别/账本精度的可比曲线 + 「变化驱动选帧」对比「同帧率均匀抽帧」。

方法论修正（v1 的问题）：
  1) 抽稀后若用固定 0.45s 时间容差，部分真值帧会因附近无结果被**静默剔除**，分母从 273 掉到 130，
     等于换到更容易的子集打分 → 曲线不可比。本版**固定真值帧集合**（以稠密基准覆盖到的 GT 帧为准），
     每个配置的时间容差放宽到「该配置平均间隔的一半 + 0.05s」，并在结果里同时报覆盖率。
  2) 变化驱动选帧必须限住最高帧率，否则各档都退化成同一速率。本版按 target 设硬下限间隔。

本脚本不调用真实模型（只读 0-90s 稠密缓存），完全可复现。
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
import eval_accuracy_0_90 as ACC  # noqa: E402

MATCH_PX = 45.0
SEG = (0.0, 90.0)


def center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def row_signature(rows):
    out = set()
    for r in rows or ():
        b = r.get("box") or []
        if len(b) < 4:
            continue
        out.add((round((b[0] + b[2]) / 2 / 25.0), round((b[1] + b[3]) / 2 / 25.0), str(r.get("tile") or "")))
    return out


def select_uniform(items, target):
    out, next_t = [], float(items[0]["t"])
    for it in items:
        if float(it["t"]) + 1e-6 >= next_t:
            out.append(it)
            next_t = float(it["t"]) + target
    return out


def select_change(items, target, big_change=2):
    """变化驱动：两次取帧最小间隔 = target（与 uniform 同帧率预算）；
    到点后若画面变化 >= big_change 行则立即取，否则继续等到 2*target 保活取。"""
    out = [items[0]]
    prev = items[0]
    prev_sig = row_signature(prev.get("rows"))
    for it in items[1:]:
        t = float(it["t"])
        dt = t - float(prev["t"])
        if dt < target:
            continue
        sig = row_signature(it.get("rows"))
        changed = len(sig - prev_sig) + len(prev_sig - sig)
        if changed >= big_change or dt >= 2.0 * target:
            out.append(it)
            prev, prev_sig = it, sig
    return out


def score(rows_snaps, gt, tol):
    """固定容差打分（自实现，不用 eval_snaps 的静默剔除逻辑）：每个 GT 帧取最近 snap，超 tol 记为未覆盖。"""
    total = hit = matched = covered = 0
    per_bucket = {}
    fp = 0
    for gt_t, grows in sorted(gt.items()):
        gs = gt_t / 1000.0
        if not (SEG[0] <= gs <= SEG[1]):
            continue
        best = min(rows_snaps, key=lambda s: abs(s["t"] - gs))
        if abs(best["t"] - gs) > tol:
            continue
        covered += 1
        rows = best["rows"]
        used = set()
        pairs = []
        for i, r in enumerate(rows):
            if r["cx"] is None:
                continue
            for j, g in enumerate(grows):
                d = math.hypot(r["cx"] - float(g["cx"]), r["cy"] - float(g["cy"]))
                if d <= MATCH_PX:
                    pairs.append((d, i, j))
        pairs.sort()
        up = set()
        for d, i, j in pairs:
            if i in up or j in used:
                continue
            up.add(i); used.add(j)
            matched += 1
            total += 0
            if rows[i]["tile"] == str(grows[j]["tile"]):
                hit += 1
        total += len(grows)
        fp += len(rows) - len(up)
        b = int(gs // 10) * 10
        st = per_bucket.setdefault(b, [0, 0, 0])
        st[0] += len(grows)
    gt_frames_total = len([1 for k in gt if SEG[0] <= k / 1000.0 <= SEG[1]])
    return {"gt_total": total, "hits": hit, "matched": matched, "fp_rows": fp,
            "all_correct": round(hit / max(1, total), 4), "recall": round(matched / max(1, total), 4),
            "top1": round(hit / max(1, matched), 4),
            "covered_frames": covered, "gt_frames": gt_frames_total,
            "coverage": round(covered / max(1, gt_frames_total), 3)}


def run(items, gt4, label, tol):
    rows_snaps, ledger_snaps, obj = ACC.replay(items)
    s = score(rows_snaps, gt4, tol)
    lg = ACC.score_ledger(ledger_snaps, gt4, SEG)
    rate = round(len(items) / (items[-1]["t"] - items[0]["t"]), 2)
    return {"label": label, "n_frames": len(items), "rate_per_s": rate, "tol": round(tol, 2),
            "rows": s, "ledger": {k: lg[k] for k in ("precision_pos", "recall_pos", "top1_pos")},
            "jumps": len(obj["jump_relabels"]), "ledger_pred": lg["pred_total"]}


def main():
    dense = pickle.loads((LIVE / "cache_dyn_0_90_s3_20261224.pkl").read_bytes())
    gt4 = ACC.load_gt_v4()
    res = [run(dense, gt4, "稠密 0.3s（离线上界）", 0.45)]
    for iv in (0.9, 1.2, 1.6, 2.2, 3.0):
        tol = max(0.45, iv / 2.0 + 0.05)
        res.append(run(select_uniform(dense, iv), gt4, f"均匀抽帧 {iv}s", tol))
        res.append(run(select_change(dense, iv), gt4, f"变化驱动 {iv}s", tol))
    for r in res:
        s = r["rows"]
        print(f"{r['label']:22s} n={r['n_frames']:3d} rate={r['rate_per_s']:4.2f}/s tol={r['tol']:.2f} 覆盖={s['coverage']:.2f} | "
              f"识别 all/recall/top1={s['all_correct']}/{s['recall']}/{s['top1']} (hit {s['hits']}/{s['gt_total']}) fp={s['fp_rows']} | "
              f"账本P/R={r['ledger']['precision_pos']}/{r['ledger']['recall_pos']} | 跳位改名={r['jumps']} 账本条数={r['ledger_pred']}", flush=True)
    (LIVE / "sampling_rate_curve.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote sampling_rate_curve.json")


if __name__ == "__main__":
    main()
